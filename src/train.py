"""Clean Zero-Label 4-Phase Distillation Pipeline for `SAM3StudentModel` (`--phase pyramid | grounding | interactive | text_align`).

100% Zero Human Labels — trained strictly on unlabeled RGB images + frozen SAM 3 teacher predictions:
  1. `pyramid` (Batched Dual/Shared Pyramid KD, `bs=8..32`):
     - Aligns `[fpn0, fpn1, fpn2]` to SAM 3 `backbone_fpn` AND `[hr0, hr1, emb2]` to `sam2_backbone_out`
       with vectorized letterbox-weighted KD (`pad_weight=0.25` on global-attention maps `fpn2`/`emb2`
       and `pad_weight=0.10` on high-res conv pyramid maps `fpn1`/`fpn0`/`hr1`/`hr0`).
  2. `grounding` (Zero-Label Open-Vocab Teacher-Scored Grounding + `text_encoder` + `F_fused` + `UniversalSegmentationHead` KD):
     - Samples candidate phrases from a flat leak-free open-vocabulary concept bank (with teacher embedding-space
       cosine hard-negative mining — zero human annotation JSON reads, zero string-template heuristics),
       applies `25%` multi-scale random crop augmentation (`scale in [0.55, 0.85]`), and distills DETR boxes/scores,
       `model.text_encoder` (including `"visual"`), `F_fused`, and `UniversalSegmentationHead` end-to-end.
  3. `interactive` (Zero-Label Batched `R`-Proposal `MaskDecoder` KD, `0.00%` Grounding Drift):
     - Freezes `trunk`, `encode_p2`, concept-only neck heads, `grounding_head`, and `text_encoder`.
     - Applies multi-scale random crop augmentation (`--multiscale_crop_prob`) and batches `R` SAM 3 teacher `4x4`
       point-grid proposals (`min_area_224=4`) across `1/2/3-click` DT corrective rollouts and `box` in `5` passes.
  4. `text_align` (Standalone `<15s` `model.text_encoder` Alignment Including `"visual"`, Zero Sidecars):
     - Aligns `model.text_encoder` token-wise (`MSE + 1 - Cosine` over `~lm`) to SAM 3's text encoder on random
       open-vocab batches + `"visual"` every step and saves a self-contained `strict=True` checkpoint.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import os
import random
import re
import sys
import time
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from PIL import Image
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader, Dataset

from model import (
    AUTO_DATA_DIR,
    AUTO_REPOS_DIR,
    LazyZipReader,
    SAM3StudentModel,
    _patch_decoder_layers_on_module,
    build_sam3_tokenizer,
    collate_text_cache,
    cuda_supports_hw_bf16,
    ensure_repo_paths,
    letterbox_rgb,
    load_student_model,
    preprocess_letterbox,
    reset_leaked_cuda_autocast,
)

Image.MAX_IMAGE_PIXELS = None
POS_CONCEPTS_FILENAME = "pos_concepts.json"


def build_lr_lambda(warmup_steps: int, total_steps: int):
    """Linear warmup followed by cosine decay down to `0.05 * lr`."""
    def _fn(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))
    return _fn


def valid_mask_loss(
    logits: torch.Tensor, target_logits: torch.Tensor, target_bin: torch.Tensor, nh: int, nw: int
) -> torch.Tensor:
    """Branchless per-slot `(B, K)` `BCE + 0.5*soft_BCE + Dice + 0.4*boundary_BCE` inside `[:nh, :nw]` (zero GPU syncs)."""
    lg = logits[..., :nh, :nw].float()
    tb = target_bin[..., :nh, :nw].float()
    ts = torch.sigmoid(target_logits[..., :nh, :nw].float())

    bce_bk = (
        F.binary_cross_entropy_with_logits(lg, tb, reduction="none").flatten(-2).mean(dim=-1)
        + 0.5 * F.binary_cross_entropy_with_logits(lg, ts, reduction="none").flatten(-2).mean(dim=-1)
    )
    pr = lg.sigmoid().flatten(-2)
    tg = tb.flatten(-2)
    inter = (pr * tg).sum(dim=-1)
    denom = pr.sum(dim=-1) + tg.sum(dim=-1)
    dice_bk = 1.0 - (2.0 * inter + 1e-5) / (denom + 1e-5)

    lead_shape = dice_bk.shape
    n_slots = max(1, int(dice_bk.numel()))
    lg_4d = lg.reshape(n_slots, 1, nh, nw)
    tb_4d = tb.reshape(n_slots, 1, nh, nw)
    dil = F.max_pool2d(tb_4d, kernel_size=3, stride=1, padding=1)
    ero = -F.max_pool2d(-tb_4d, kernel_size=3, stride=1, padding=1)
    bnd = ((dil - ero) > 0.5).float()
    bnd_cnt = bnd.flatten(1).sum(dim=1)
    px_bce = F.binary_cross_entropy_with_logits(lg_4d, tb_4d, reduction="none")
    bnd_bce_bk = torch.where(
        bnd_cnt > 0.5,
        (px_bce * bnd).flatten(1).sum(dim=1) / bnd_cnt.clamp(min=1.0),
        torch.zeros_like(bnd_cnt),
    ).reshape(lead_shape)
    return (bce_bk + dice_bk + 0.4 * bnd_bce_bk).mean()


def valid_dice_only(logits: torch.Tensor, target_bin: torch.Tensor, nh: int, nw: int) -> torch.Tensor:
    pr = logits[..., :nh, :nw].float().sigmoid().flatten(-2)
    tg = target_bin[..., :nh, :nw].float().flatten(-2)
    inter = (pr * tg).sum(dim=-1)
    denom = pr.sum(dim=-1) + tg.sum(dim=-1)
    return (1.0 - (2.0 * inter + 1e-5) / (denom + 1e-5)).mean()


def multimask_iou_kl_loss(
    iou_preds: torch.Tensor,
    s_iou: torch.Tensor,
    t_iou: torch.Tensor,
    temp: float = 0.15,
) -> torch.Tensor:
    """Temperature-scaled KL ranking loss over multimask `iou_preds` `(B, K)`."""
    inv_t = 1.0 / float(temp)
    tgt = (0.5 * s_iou.float() + 0.5 * t_iou.float()).detach()
    return F.kl_div(
        F.log_softmax(iou_preds.float() * inv_t, dim=-1),
        F.softmax(tgt * inv_t, dim=-1),
        reduction="batchmean",
    )


def compute_text_align_loss(
    lf_s: torch.Tensor,
    lm_s: torch.Tensor,
    lf_t: torch.Tensor,
    lm_t: torch.Tensor | None = None,
) -> torch.Tensor:
    """Branchless token-wise `MSE + (1 - Cosine)` over non-padded tokens (`~lm`) for `(L, B, D)` text features."""
    seq_len = min(int(lf_s.shape[0]), int(lf_t.shape[0]), int(lm_s.shape[1]))
    s_bld = lf_s[:seq_len].float().transpose(0, 1)
    t_bld = lf_t[:seq_len].float().detach().transpose(0, 1)
    pad_bl = lm_s[:, :seq_len] if lm_t is None else (lm_s[:, :seq_len] | lm_t[:, :seq_len])
    w = (~pad_bl).float()
    n_tok = w.sum().clamp(min=1.0)
    d_dim = float(s_bld.shape[-1])
    mse = (((s_bld - t_bld) ** 2) * w.unsqueeze(-1)).sum() / (n_tok * d_dim)
    cos = ((1.0 - F.cosine_similarity(s_bld, t_bld, dim=-1, eps=1e-8)) * w).sum() / n_tok
    return mse + cos


def pool_text_embeddings(lf: torch.Tensor, lm: torch.Tensor) -> torch.Tensor:
    """Extract L2-normalized `(B, D)` `<eot>` sequence embeddings from `(L, B, D)` features and `(B, L)` pad mask."""
    eot_idx = (~lm).long().sum(dim=-1).sub(1).clamp(min=0, max=max(0, int(lf.shape[0]) - 1))
    pooled = lf[eot_idx, torch.arange(lf.shape[1], device=lf.device)].float()
    return F.normalize(pooled, p=2, dim=-1, eps=1e-6)


@torch.no_grad()
def build_vocab_embeddings(
    phrases: list[str],
    sam3: Any,
    device: str,
    amp_dtype: torch.dtype = torch.float16,
    chunk_size: int = 256,
) -> tuple[torch.Tensor, dict[str, int]]:
    """Encode `phrases` once with frozen `sam3` text tower into L2-normalized `(N_vocab, D)` CPU tensor (`<0.2s` on GPU)."""
    phrase_to_idx = {p: i for i, p in enumerate(phrases)}
    if not phrases:
        return torch.zeros((0, 256), dtype=torch.float32), phrase_to_idx
    parts: list[torch.Tensor] = []
    step = max(1, int(chunk_size))
    with _amp_ctx(device, amp_dtype):
        for s in range(0, len(phrases), step):
            td = sam3.backbone.forward_text(phrases[s : s + step], device=device)
            parts.append(pool_text_embeddings(td["language_features"], td["language_mask"]).cpu())
    return torch.cat(parts, dim=0), phrase_to_idx


@torch.no_grad()
def compute_actual_iou(logits: torch.Tensor, target_bin: torch.Tensor, nh: int, nw: int) -> torch.Tensor:
    """Compute binary IoU `(B, K)` between student mask logits and target inside `[:nh, :nw]`."""
    p = (logits[..., :nh, :nw] > 0.0).float()
    t = (target_bin[..., :nh, :nw] > 0.5).float()
    inter = (p * t).flatten(-2).sum(dim=-1)
    union = ((p + t) > 0.0).float().flatten(-2).sum(dim=-1).clamp(min=1.0)
    return inter / union


def _sample_dt_peak(region_bool: np.ndarray, rng: random.Random, top_frac: float = 0.65) -> tuple[float, int, int]:
    """Compute Euclidean distance transform on `region_bool` and sample near its interior center."""
    if not region_bool.any():
        return 0.0, 0, 0
    h, w = region_bool.shape
    padded = np.pad(region_bool.astype(np.uint8), ((1, 1), (1, 1)), mode="constant", constant_values=0)
    dt = cv2.distanceTransform(padded, cv2.DIST_L2, 0)[1 : h + 1, 1 : w + 1]
    max_dt = float(dt.max())
    if max_dt <= 0.0:
        ys, xs = np.nonzero(region_bool)
        k = rng.randrange(len(ys))
        return 0.5, int(xs[k]), int(ys[k])
    ys, xs = np.nonzero(dt >= top_frac * max_dt)
    k = rng.randrange(len(ys))
    return max_dt, int(xs[k]), int(ys[k])


def _sample_error_click_arrays(
    tgt: np.ndarray,
    prd: np.ndarray,
    nh224: int,
    nw224: int,
    rng: random.Random,
    fallback_xy: tuple[float, float],
    clicked_yx: set[tuple[int, int]] | None = None,
) -> tuple[float, float, int]:
    """Distance-transform corrective click (`fn_dt >= fp_dt` + interior jitter) on `(nh224, nw224)` bool arrays."""
    not_clicked = np.ones_like(tgt, dtype=bool)
    if clicked_yx:
        for cy, cx in clicked_yx:
            not_clicked[max(0, cy - 1) : min(nh224, cy + 2), max(0, cx - 1) : min(nw224, cx + 2)] = False
    fn = tgt & (~prd) & not_clicked
    fp = (~tgt) & prd & not_clicked
    fn_dt, fn_x, fn_y = _sample_dt_peak(fn, rng)
    fp_dt, fp_x, fp_y = _sample_dt_peak(fp, rng)
    if fn_dt == 0.0 and fp_dt == 0.0:
        return fallback_xy[0], fallback_xy[1], 1
    x, y, lbl = (fn_x, fn_y, 1) if (fn_dt >= fp_dt and fn_dt > 0.0) else (fp_x, fp_y, 0)
    if clicked_yx is not None:
        clicked_yx.add((y, x))
    return float(x) * 4.0 + 2.0, float(y) * 4.0 + 2.0, lbl


def sample_error_click(
    target_bin: torch.Tensor,
    pred_logits: torch.Tensor,
    nh224: int,
    nw224: int,
    rng: random.Random,
    fallback_xy: tuple[float, float],
    clicked_yx: set[tuple[int, int]] | None = None,
) -> tuple[float, float, int]:
    """Distance-transform corrective click (`fn_dt >= fp_dt` + interior jitter)."""
    tgt = (target_bin[:nh224, :nw224] > 0.5).cpu().numpy()
    prd = (pred_logits[:nh224, :nw224] > 0.0).cpu().numpy()
    return _sample_error_click_arrays(tgt, prd, nh224, nw224, rng, fallback_xy, clicked_yx=clicked_yx)


BANNED_SUBSTRINGS: frozenset[str] = frozenset({
    "baseball helmet", "double decker", "wearing glasses", "wooden furniture",
    "front wheel", "white shirt", "green grass", "traffic sign", "brick wall",
    "animal head", "metallic pole", "blue sky", "building facade", "tree branch",
    "car headlight", "footwear", "baseball cap", "wooden bench", "eyeglasses", "striped animal",
})


def is_leaked(phrase: str) -> bool:
    pl = phrase.lower().strip()
    return any(b in pl for b in BANNED_SUBSTRINGS)


DEFAULT_ZERO_LABEL_VOCAB: tuple[str, ...] = (
    "person", "man", "woman", "child", "car", "truck", "bus", "bicycle", "motorcycle", "chair",
    "table", "couch", "bed", "bottle", "cup", "bowl", "plate", "glass", "window", "door",
    "wall", "floor", "ceiling", "building", "house", "road", "sidewalk", "tree", "plant", "grass",
    "sky", "cloud", "water", "light", "lamp", "sign", "pole", "fence", "bag", "backpack",
    "shirt", "jacket", "pants", "shoes", "hat", "hand", "face", "hair", "dog", "puppy",
    "cat", "kitten", "bird", "horse", "pony", "foal", "cow", "calf", "bull", "ox",
    "sheep", "lamb", "goat", "pig", "piglet", "boar", "donkey", "mule", "camel", "llama",
    "alpaca", "elephant", "bear", "polar bear", "panda", "red panda", "koala", "kangaroo", "wallaby", "zebra",
    "giraffe", "hippopotamus", "rhinoceros", "lion", "tiger", "leopard", "cheetah", "jaguar", "cougar", "lynx",
    "bobcat", "wolf", "fox", "coyote", "hyena", "badger", "otter", "beaver", "raccoon", "skunk",
    "ferret", "weasel", "meerkat", "squirrel", "chipmunk", "hamster", "guinea pig", "rabbit", "hare", "hedgehog",
    "porcupine", "armadillo", "sloth", "anteater", "bat", "monkey", "chimpanzee", "gorilla", "orangutan", "baboon",
    "lemur", "deer", "fawn", "elk", "moose", "reindeer", "antelope", "gazelle", "bison", "buffalo",
    "yak", "whale", "dolphin", "orca", "seal", "sea lion", "walrus", "manatee", "duck", "duckling",
    "goose", "swan", "chicken", "hen", "rooster", "chick", "turkey", "peacock", "pigeon", "dove",
    "sparrow", "robin", "crow", "raven", "magpie", "blue jay", "cardinal", "finch", "canary", "swallow",
    "hummingbird", "woodpecker", "kingfisher", "toucan", "parrot", "macaw", "cockatoo", "parakeet", "owl", "eagle",
    "hawk", "falcon", "vulture", "osprey", "pelican", "seagull", "albatross", "puffin", "penguin", "flamingo",
    "heron", "egret", "stork", "crane", "ibis", "ostrich", "emu", "pheasant", "quail", "fish",
    "goldfish", "koi", "salmon", "trout", "tuna", "clownfish", "angelfish", "swordfish", "shark", "stingray",
    "manta ray", "eel", "seahorse", "octopus", "squid", "jellyfish", "starfish", "sea urchin", "crab", "lobster",
    "shrimp", "clam", "oyster", "snail", "slug", "turtle", "sea turtle", "tortoise", "sedan", "coupe",
    "hatchback", "convertible", "station wagon", "suv", "crossover", "minivan", "van", "cargo van", "camper van", "pickup truck",
    "semi truck", "dump truck", "tow truck", "fire truck", "garbage truck", "cement mixer", "tanker truck", "box truck", "delivery truck", "ambulance",
    "police car", "taxi", "limousine", "sports car", "race car", "go kart", "golf cart", "atv", "dune buggy", "snowmobile",
    "school bus", "city bus", "tour bus", "shuttle bus", "minibus", "trolleybus", "tram", "streetcar", "cable car", "subway train",
    "passenger train", "freight train", "bullet train", "locomotive", "train", "train car", "monorail", "mountain bike", "road bike", "tandem bicycle",
    "bmx bike", "tricycle", "unicycle", "scooter", "kick scooter", "electric scooter", "moped", "dirt bike", "chopper motorcycle", "sidecar",
    "rickshaw", "tuk tuk", "horse carriage", "wagon", "handcart", "wheelbarrow", "shopping cart", "luggage cart", "stroller", "baby carriage",
    "wheelchair", "skateboard", "longboard", "roller skates", "inline skates", "surfboard", "paddleboard", "windsurf board", "wakeboard", "snowboard",
    "skis", "sled", "toboggan", "tractor", "combine harvester", "plow", "forklift", "bulldozer", "excavator", "backhoe",
    "crane truck", "road roller", "cherry picker", "trailer", "caravan", "rv", "motorhome", "boat", "rowboat", "canoe",
    "kayak", "raft", "dinghy", "inflatable boat", "speedboat", "motorboat", "fishing boat", "sailboat", "catamaran", "yacht",
    "houseboat", "ferry", "tugboat", "barge", "cargo ship", "container ship", "cruise ship", "ship", "submarine", "jet ski",
    "gondola", "hovercraft", "airplane", "airliner", "propeller plane", "biplane", "seaplane", "fighter jet", "private jet", "glider",
    "helicopter", "hot air balloon", "blimp", "armchair", "recliner", "rocking chair", "office chair", "swivel chair", "folding chair", "dining chair",
    "high chair", "lawn chair", "deck chair", "lounge chair", "beanbag chair", "barber chair", "stool", "bar stool", "footstool", "step stool",
    "ottoman", "pouf", "bench", "park bench", "pew", "piano bench", "sofa", "loveseat", "sectional sofa", "futon",
    "daybed", "chaise longue", "settee", "dining table", "coffee table", "side table", "end table", "console table", "picnic table", "folding table",
    "patio table", "pool table", "ping pong table", "foosball table", "changing table", "vanity table", "dressing table", "desk", "writing desk", "standing desk",
    "computer desk", "school desk", "lectern", "podium", "bunk bed", "canopy bed", "crib", "bassinet", "cradle", "hammock",
    "cot", "mattress", "headboard", "bedspread", "duvet", "comforter", "quilt", "blanket", "throw blanket", "bed sheet",
    "pillow", "throw pillow", "cushion", "seat cushion", "bolster", "nightstand", "bedside table", "dresser", "chest of drawers", "wardrobe",
    "armoire", "closet", "cabinet", "kitchen cabinet", "medicine cabinet", "filing cabinet", "display cabinet", "china cabinet", "tv stand", "sideboard",
    "buffet", "credenza", "cupboard", "pantry", "hutch", "shelf", "bookshelf", "bookcase", "floating shelf", "spice rack",
    "shoe rack", "coat rack", "hat stand", "magazine rack", "wine rack", "towel rack", "drying rack", "drawer", "storage chest", "trunk",
    "room divider", "folding screen", "curtain", "drapes", "shower curtain", "blinds", "window shade", "shutters", "rug", "area rug",
    "carpet", "doormat", "bath mat", "runner rug", "tapestry", "mirror", "wall mirror", "vanity mirror", "full length mirror", "clock",
    "wall clock", "grandfather clock", "alarm clock", "hourglass", "vase", "flower pot", "planter", "potted plant", "terrarium", "table lamp",
    "desk lamp", "floor lamp", "bedside lamp", "chandelier", "pendant light", "ceiling light", "wall sconce", "lampshade", "ceiling fan", "fireplace",
    "mantelpiece", "radiator", "bathtub", "shower", "toilet", "bidet", "bathroom sink", "pedestal sink", "towel", "towel bar",
    "soap dispenser", "laundry hamper", "ironing board", "water bottle", "thermos", "flask", "wine bottle", "beer bottle", "milk bottle", "spray bottle",
    "jar", "mason jar", "cookie jar", "canister", "jug", "pitcher", "carafe", "decanter", "teapot", "kettle",
    "electric kettle", "teacup", "coffee cup", "coffee mug", "mug", "paper cup", "plastic cup", "tumbler", "goblet", "drinking glass",
    "wine glass", "champagne flute", "beer mug", "pint glass", "cocktail glass", "shot glass", "straw", "coaster", "soup bowl", "salad bowl",
    "mixing bowl", "cereal bowl", "ramen bowl", "fruit bowl", "dinner plate", "paper plate", "saucer", "platter", "serving tray", "tray",
    "cake stand", "fork", "knife", "steak knife", "butter knife", "cleaver", "chef knife", "spoon", "wooden spoon", "ladle",
    "spatula", "whisk", "tongs", "chopsticks", "skewer", "peeler", "grater", "can opener", "corkscrew", "bottle opener",
    "rolling pin", "measuring cup", "colander", "strainer", "sieve", "funnel", "mortar and pestle", "cutting board", "pot", "cooking pot",
    "stockpot", "dutch oven", "saucepan", "pan", "frying pan", "skillet", "wok", "griddle", "baking sheet", "roasting pan",
    "cake pan", "muffin tin", "casserole dish", "pie dish", "oven", "stove", "cooktop", "gas burner", "microwave", "toaster",
    "toaster oven", "blender", "food processor", "stand mixer", "coffee maker", "espresso machine", "juicer", "rice cooker", "slow cooker", "air fryer",
    "waffle iron", "grill", "barbecue grill", "refrigerator", "freezer", "dishwasher", "sink", "kitchen sink", "faucet", "sponge",
    "dish rack", "napkin", "paper towel", "tablecloth", "placemat", "salt shaker", "pepper mill", "apple", "green apple", "banana",
    "orange", "tangerine", "lemon", "lime", "grapefruit", "strawberry", "blueberry", "raspberry", "blackberry", "cherry",
    "grape", "watermelon", "cantaloupe", "pineapple", "mango", "papaya", "peach", "plum", "apricot", "pear",
    "kiwi", "pomegranate", "fig", "avocado", "tomato", "potato", "sweet potato", "carrot", "broccoli", "cauliflower",
    "cabbage", "lettuce", "spinach", "kale", "celery", "cucumber", "zucchini", "eggplant", "bell pepper", "chili pepper",
    "onion", "red onion", "garlic", "ginger", "corn", "corn cob", "peas", "green beans", "asparagus", "artichoke",
    "radish", "beet", "pumpkin", "squash", "mushroom", "bread", "loaf of bread", "baguette", "croissant", "bagel",
    "muffin", "toast", "bun", "pretzel", "tortilla", "pita bread", "pancake", "waffle", "french toast", "pizza",
    "pizza slice", "sandwich", "sub sandwich", "grilled cheese", "burger", "cheeseburger", "hot dog", "taco", "burrito", "quesadilla",
    "nachos", "sushi", "dumpling", "spring roll", "noodles", "spaghetti", "pasta", "lasagna", "ravioli", "rice",
    "fried rice", "soup", "stew", "curry", "salad", "french fries", "onion rings", "potato chips", "popcorn", "steak",
    "roast chicken", "fried chicken", "sausage", "boy", "girl", "baby", "toddler", "teenager", "elderly person", "pedestrian",
    "cyclist", "skater", "skier", "surfer", "swimmer", "runner", "athlete", "soccer player", "basketball player", "tennis player",
    "baseball player", "chef", "waiter", "doctor", "nurse", "police officer", "firefighter", "construction worker", "soldier", "musician",
    "bride", "groom", "passenger", "driver", "rider", "t-shirt", "polo shirt", "dress shirt", "flannel shirt", "blouse",
    "tunic", "tank top", "camisole", "jersey", "sweater", "pullover", "cardigan", "turtleneck", "hoodie", "sweatshirt",
    "vest", "waistcoat", "life jacket", "safety vest", "denim jacket", "leather jacket", "bomber jacket", "puffer jacket", "windbreaker", "blazer",
    "suit jacket", "suit", "tuxedo", "coat", "trench coat", "overcoat", "raincoat", "poncho", "parka", "robe",
    "bathrobe", "kimono", "apron", "overalls", "jumpsuit", "trousers", "jeans", "cargo pants", "sweatpants", "leggings",
    "slacks", "shorts", "denim shorts", "skirt", "miniskirt", "pleated skirt", "dress", "evening gown", "wedding dress", "sundress",
    "swimsuit", "bikini", "wetsuit", "pajamas", "uniform", "sneakers", "running shoes", "tennis shoes", "dress shoes", "loafers",
    "high heels", "boots", "ankle boots", "rain boots", "hiking boots", "work boots", "snow boots", "cowboy boots", "sandals", "flip flops",
    "slippers", "clogs", "socks", "stockings", "sun hat", "straw hat", "cowboy hat", "fedora", "top hat", "beret",
    "beanie", "knit cap", "visor", "bucket hat", "chef hat", "hard hat", "helmet", "bicycle helmet", "motorcycle helmet", "football helmet",
    "ski helmet", "crown", "tiara", "headband", "earmuffs", "bandana", "turban", "hijab", "veil", "scarf",
    "necktie", "tie", "bow tie", "gloves", "mittens", "oven mitt", "boxing gloves", "belt", "suspenders", "watch",
    "wristwatch", "smartwatch", "bracelet", "necklace", "pendant", "earring", "ring", "sunglasses", "spectacles", "goggles",
    "ski goggles", "swim goggles", "face mask", "rucksack", "duffel bag", "gym bag", "handbag", "purse", "tote bag", "shoulder bag",
    "crossbody bag", "clutch bag", "messenger bag", "briefcase", "laptop bag", "fanny pack", "shopping bag", "paper bag", "television", "flat screen tv",
    "computer monitor", "monitor", "laptop", "notebook computer", "desktop computer", "computer tower", "tablet", "e-reader", "cell phone", "smartphone",
    "flip phone", "telephone", "landline phone", "payphone", "walkie talkie", "keyboard", "computer keyboard", "computer mouse", "mousepad", "trackpad",
    "webcam", "printer", "scanner", "photocopier", "router", "modem", "hard drive", "flash drive", "power bank", "charger",
    "power strip", "extension cord", "power outlet", "light switch", "thermostat", "smoke detector", "security camera", "camera", "dslr camera", "video camera",
    "camcorder", "action camera", "instant camera", "tripod", "camera lens", "binoculars", "telescope", "microscope", "magnifying glass", "projector",
    "remote control", "game controller", "joystick", "arcade machine", "vr headset", "headphones", "earbuds", "headset", "microphone", "speaker",
    "bluetooth speaker", "subwoofer", "soundbar", "turntable", "record player", "radio", "boombox", "amplifier", "calculator", "cash register",
    "vending machine", "atm", "washing machine", "clothes dryer", "vacuum cleaner", "robot vacuum", "steam iron", "sewing machine", "hair dryer", "electric shaver",
    "toothbrush", "electric toothbrush", "fan", "desk fan", "space heater", "air conditioner", "humidifier", "water cooler", "weighing scale", "flashlight",
    "lantern", "headlamp", "battery", "solar panel", "hammer", "mallet", "sledgehammer", "screwdriver", "wrench", "adjustable wrench",
    "socket wrench", "pliers", "wire cutters", "tweezer", "scissors", "shears", "pruning shears", "utility knife", "pocket knife", "saw",
    "handsaw", "chainsaw", "circular saw", "hacksaw", "drill", "power drill", "sander", "angle grinder", "soldering iron", "welding torch",
    "glue gun", "stapler", "nail gun", "chisel", "clamp", "vise", "crowbar", "tape measure", "ruler", "spirit level",
    "caliper", "compass", "thermometer", "stethoscope", "syringe", "first aid kit", "fire extinguisher", "broom", "mop", "dustpan",
    "bucket", "pail", "plunger", "watering can", "garden hose", "sprinkler", "shovel", "spade", "rake", "hoe",
    "pitchfork", "trowel", "axe", "hatchet", "lawn mower", "leaf blower", "ladder", "stepladder", "scaffolding", "toolbox",
    "paintbrush", "paint roller", "paint can", "palette", "easel", "pen", "fountain pen", "marker", "highlighter", "pencil",
    "colored pencil", "crayon", "chalk", "eraser", "paper clip", "clipboard", "binder", "envelope", "book", "hardcover book",
    "notebook", "journal", "textbook", "comic book", "magazine", "newspaper", "map", "globe", "calendar", "whiteboard",
    "chalkboard", "guitar", "acoustic guitar", "electric guitar", "ukulele", "banjo", "violin", "cello", "harp", "piano",
    "grand piano", "keyboard instrument", "accordion", "trumpet", "trombone", "french horn", "saxophone", "clarinet", "flute", "harmonica",
    "drum", "snare drum", "drum kit", "tambourine", "xylophone", "cymbal", "sports ball", "soccer ball", "basketball", "football",
    "volleyball", "baseball", "tennis ball", "golf ball", "bowling ball", "bowling pin", "billiard ball", "ping pong paddle", "tennis racket", "badminton racket",
    "shuttlecock", "baseball bat", "baseball glove", "cricket bat", "hockey stick", "hockey puck", "golf club", "fishing rod", "skyscraper", "office building",
    "apartment building", "cottage", "cabin", "log cabin", "bungalow", "mansion", "villa", "townhouse", "barn", "shed",
    "greenhouse", "gazebo", "pergola", "pavilion", "pagoda", "castle", "palace", "church", "cathedral", "chapel",
    "mosque", "minaret", "temple", "synagogue", "shrine", "monastery", "lighthouse", "windmill", "wind turbine", "water tower",
    "clock tower", "bell tower", "tower", "radio tower", "cooling tower", "silo", "factory", "warehouse", "hangar", "garage",
    "gas station", "car wash", "train station", "bus stop", "bus shelter", "subway entrance", "airport terminal", "control tower", "pier", "dock",
    "jetty", "marina", "boathouse", "bridge", "suspension bridge", "arch bridge", "footbridge", "overpass", "viaduct", "tunnel",
    "dam", "aqueduct", "stadium", "arena", "bleachers", "grandstand", "tent", "circus tent", "camping tent", "canopy",
    "awning", "market stall", "kiosk", "phone booth", "toll booth", "stone wall", "concrete wall", "retaining wall", "partition", "hardwood floor",
    "tile floor", "roof", "shingle roof", "tile roof", "thatched roof", "dome", "spire", "chimney", "skylight", "gutter",
    "downspout", "balcony", "terrace", "patio", "porch", "veranda", "deck", "courtyard", "archway", "column",
    "pillar", "colonnade", "stairs", "staircase", "spiral staircase", "steps", "escalator", "elevator", "handrail", "banister",
    "railing", "guardrail", "picket fence", "chain link fence", "wire fence", "hedge", "gate", "iron gate", "turnstile", "barrier",
    "bollard", "barricade", "traffic cone", "jersey barrier", "front door", "revolving door", "sliding door", "screen door", "garage door", "barn door",
    "bay window", "stained glass window", "window sill", "shopfront", "storefront", "display window", "highway", "freeway", "street", "alley",
    "cobblestone street", "dirt road", "gravel road", "driveway", "roundabout", "intersection", "crosswalk", "zebra crossing", "pavement", "curb",
    "median", "bike lane", "parking lot", "parking space", "parking garage", "train track", "railroad track", "runway", "helipad", "boardwalk",
    "trail", "footpath", "traffic light", "pedestrian signal", "stop sign", "street sign", "road sign", "yield sign", "one way sign", "speed limit sign",
    "directional sign", "billboard", "neon sign", "banner", "shop sign", "signpost", "utility pole", "telephone pole", "light pole", "flagpole",
    "street lamp", "lamppost", "floodlight", "fire hydrant", "mailbox", "post box", "parking meter", "dumpster", "recycling bin", "trash can",
    "fountain", "water fountain", "drinking fountain", "birdbath", "statue", "sculpture", "monument", "obelisk", "memorial", "gravestone",
    "plaque", "flag", "pennant", "windsock", "playground", "slide", "swing", "seesaw", "jungle gym", "sandbox",
    "carousel", "ferris wheel", "roller coaster", "swimming pool", "diving board", "tennis court", "basketball hoop", "soccer goal", "box", "cardboard box",
    "wooden crate", "crate", "pallet", "oak tree", "pine tree", "palm tree", "birch tree", "willow tree", "maple tree", "cherry blossom tree",
    "apple tree", "cactus", "bamboo", "bonsai", "fern", "moss", "ivy", "vine", "bush", "shrub",
    "succulent", "houseplant", "seaweed", "kelp", "lily pad", "reed", "tall grass", "lawn", "meadow", "pasture",
    "wheat field", "cornfield", "rice paddy", "vineyard", "orchard", "forest", "woods", "jungle", "grove", "flower",
    "rose", "tulip", "sunflower", "daisy", "lily", "orchid", "dandelion", "lavender", "hibiscus", "lotus",
    "poppy", "marigold", "peony", "hydrangea", "cherry blossom", "bouquet", "wreath", "garland", "pinecone", "acorn",
    "seed pod", "wild mushroom", "toadstool", "log", "fallen log", "tree stump", "driftwood", "firewood", "twig", "stick",
    "foliage", "tree canopy", "undergrowth", "mountain", "mountain peak", "mountain range", "hill", "hillside", "cliff", "rock face",
    "canyon", "gorge", "valley", "plateau", "mesa", "volcano", "crater", "cave", "cavern", "stalactite",
    "boulder", "rock", "stone", "pebble", "gravel", "sand", "sand dune", "beach", "shoreline", "coastline",
    "reef", "coral reef", "island", "peninsula", "mud", "soil", "dirt", "clay", "desert", "glacier",
    "iceberg", "snow", "snowbank", "snowdrift", "icicle", "frost", "ice", "frozen lake", "ocean", "sea",
    "wave", "ocean wave", "surf", "sea foam", "tide pool", "lake", "pond", "lagoon", "reservoir", "river",
    "stream", "creek", "brook", "rapids", "waterfall", "cascade", "geyser", "hot spring", "swamp", "marsh",
    "wetland", "puddle", "reflection", "wheel", "car wheel", "rear wheel", "bicycle wheel", "motorcycle wheel", "wagon wheel", "caster wheel",
    "tire", "spare tire", "hubcap", "wheel rim", "spoke", "fender", "mudguard", "windshield", "windshield wiper", "car door",
    "car window", "sunroof", "car roof", "car hood", "car trunk", "car bumper", "grille", "radiator grille", "side mirror", "rearview mirror",
    "license plate", "steering wheel", "dashboard", "gear shift", "car seat", "seatbelt", "headrest", "headlight", "taillight", "brake light",
    "turn signal", "exhaust pipe", "muffler", "roof rack", "spoiler", "truck bed", "trailer hitch", "bicycle frame", "bicycle seat", "bicycle handlebar",
    "bicycle pedal", "bicycle chain", "kickstand", "propeller", "airplane wing", "tail fin", "jet engine", "landing gear", "cockpit", "rudder",
    "sail", "mast", "anchor", "oar", "paddle", "hull", "ship bow", "ship deck", "porthole", "person head",
    "forehead", "cheek", "chin", "jaw", "eye", "eyebrow", "eyelash", "nose", "nostril", "ear",
    "mouth", "lips", "teeth", "tongue", "beard", "mustache", "ponytail", "braid", "bun hair", "neck",
    "shoulder", "person arm", "elbow", "wrist", "palm", "finger", "thumb", "fingernail", "fist", "chest",
    "back", "waist", "hip", "person leg", "thigh", "knee", "ankle", "person foot", "heel", "toe",
    "dog head", "dog ear", "dog nose", "dog snout", "dog paw", "dog tail", "dog leg", "cat head", "cat ear", "cat whisker",
    "cat paw", "cat tail", "horse head", "horse mane", "horse leg", "hoof", "horn", "antler", "tusk", "elephant trunk",
    "bird wing", "bird beak", "feather", "talon", "claw", "fin", "dorsal fin", "fish tail", "gill", "shell",
    "turtle shell", "snail shell", "insect wing", "antenna", "shirt sleeve", "jacket collar", "shirt collar", "lapel", "cuff", "hood",
    "pocket", "zipper", "button", "buckle", "belt buckle", "shoelace", "shoe sole", "boot heel", "strap", "shoulder strap",
    "bag strap", "watch strap", "handle", "bag handle", "door handle", "doorknob", "hinge", "keyhole", "padlock", "latch",
    "cup handle", "pot lid", "lid", "bottle cap", "cork", "bottle neck", "bottle label", "label", "spout", "nozzle",
    "trigger", "blade", "knife blade", "handlebar", "chair back", "chair leg", "armrest", "table leg", "tabletop", "drawer handle",
    "drawer knob", "lamp base", "light bulb", "filament", "clock face", "clock hand", "screen", "display screen", "camera flash", "keypad",
    "power cord", "plug", "tree trunk", "tree bark", "tree root", "pine branch", "olive branch", "leaf", "maple leaf", "palm frond",
    "flower petal", "flower stem", "thorn", "house roof", "house window", "window frame", "window pane", "door frame", "threshold", "arch",
    "red car", "white car", "black car", "silver car", "blue car", "yellow taxi", "red truck", "white van", "yellow bus", "black motorcycle",
    "red bicycle", "white boat", "white airplane", "parked car", "moving car", "vintage car", "convertible car", "wooden table", "glass table", "marble table",
    "round table", "wooden chair", "plastic chair", "metal chair", "folding metal chair", "leather armchair", "leather couch", "fabric sofa", "velvet sofa", "wooden desk",
    "wooden bed", "wooden cabinet", "wooden shelf", "metal shelf", "glass cabinet", "wooden door", "glass door", "metal door", "red door", "open door",
    "closed door", "glass window", "open window", "closed window", "arched window", "wooden fence", "metal fence", "metal gate", "wrought iron fence", "stone bridge",
    "wooden bridge", "steel bridge", "paved road", "wet road", "snowy road", "tall building", "modern building", "brick building", "glass building", "stone building",
    "wooden house", "white house", "stone church", "brick chimney", "tiled roof", "wooden floor", "marble floor", "checkered floor", "concrete sidewalk", "painted wall",
    "glass bottle", "green bottle", "plastic bottle", "clear bottle", "ceramic bowl", "wooden bowl", "glass bowl", "metal bowl", "white bowl", "ceramic plate",
    "white plate", "ceramic mug", "white mug", "red cup", "stainless steel pot", "cast iron skillet", "wooden cutting board", "plastic cutting board", "silver fork", "metal spoon",
    "wicker chair", "rattan basket", "cardboard carton", "metal bucket", "plastic bucket", "leather bag", "canvas bag", "black backpack", "red suitcase", "black umbrella",
    "red umbrella", "striped umbrella", "red shirt", "blue shirt", "black shirt", "plaid shirt", "striped shirt", "blue jeans", "black pants", "blue jacket",
    "black jacket", "brown jacket", "yellow raincoat", "white dress", "red dress", "black dress", "black shoes", "white sneakers", "brown boots", "black hat",
    "straw sun hat", "leather belt", "silver watch", "gold ring", "small dog", "large dog", "black dog", "white dog", "brown dog", "golden dog",
    "black cat", "white cat", "orange cat", "gray cat", "brown horse", "white horse", "black horse", "spotted cow", "white bird", "black bird",
    "colorful bird", "tropical fish", "walking person", "sitting person", "standing person", "running person", "sleeping dog", "flying bird", "swimming duck", "sliced bread",
    "sliced pizza", "peeled banana", "sliced apple", "halved orange", "melted cheese", "roasted vegetables", "fresh fruit", "iced coffee", "folded towel", "rolled towel",
    "stacked books", "open book", "open laptop", "lit candle", "glowing lamp", "illuminated sign", "rusty metal", "polished metal", "corrugated metal", "woven fabric",
    "knitted sweater", "denim fabric", "brick archway", "cobblestone path", "mossy rock", "snowy mountain", "calm water", "rippling water", "dry leaves", "autumn leaves",
    "blooming flower", "potted cactus", "hanging plant", "red object", "white object", "black object", "blue object", "yellow object", "green object", "wooden object",
    "metal object", "plastic object", "glass object", "ceramic object", "leather object", "stone object", "fabric object", "paper object", "rubber object",
)


def load_zero_label_vocab(vocab_file: str | Path = "") -> dict[str, list[str]]:
    """Load standalone open-vocabulary concept lists from `--vocab_file` (`.json`/`.txt`) or flat built-in bank."""
    vf = str(vocab_file).strip()
    if vf:
        p = Path(vf)
        if not p.exists():
            alt = Path(__file__).resolve().parent.parent / vf
            if alt.exists():
                p = alt
            else:
                raise FileNotFoundError(f"Missing --vocab_file: {p}")
        if p.suffix.lower() == ".json":
            raw = json.loads(p.read_text())
            if isinstance(raw, dict):
                seq = raw.get("phrases") or raw.get("concepts") or raw.get("vocab") or []
            elif isinstance(raw, list):
                seq = raw
            else:
                raise ValueError(f"Unsupported JSON format in {p}")
            phrases = [" ".join(str(x).strip().lower().split()) for x in seq if str(x).strip()]
        else:
            phrases = [
                " ".join(ln.strip().lower().split())
                for ln in p.read_text().splitlines()
                if ln.strip() and not ln.lstrip().startswith("#")
            ]
        clean = [ph for ph in dict.fromkeys(phrases) if len(ph) >= 2 and not is_leaked(ph)]
        if not clean:
            raise ValueError(f"No valid leak-free concept phrases found in {p}")
        return {"custom": clean, "all": clean}
    return {"all": list(DEFAULT_ZERO_LABEL_VOCAB)}


SYNTH_COMPOSITIONAL_TEMPLATES: tuple[str, ...] = (
    "{n} on the left",
    "{n} on the right",
    "{n} in the center",
    "{n} in the foreground",
    "{n} in the background",
    "white {n}",
    "black {n}",
    "red {n}",
    "blue {n}",
    "brown {n}",
    "yellow {n}",
    "green {n}",
    "large {n}",
    "small {n}",
)


def sample_zero_label_candidates(
    vocab: dict[str, list[str]],
    rng: random.Random,
    k_pool: int,
    known_pos: list[str] | None = None,
    v_emb: torch.Tensor | None = None,
    phrase_to_idx: dict[str, int] | None = None,
    sim_range: tuple[float, float] = (0.55, 0.92),
    compositional_prob: float = 0.50,
) -> list[str]:
    """Sample `k_pool` open-vocab candidates with cosine hard negatives + zero-label compositional referring/attribute templates."""
    k_eff = max(1, int(k_pool))
    all_pool = vocab.get("custom") or vocab["all"]
    out: list[str] = []
    seen: set[str] = set()

    def _push(ph: str) -> None:
        s = " ".join(ph.strip().lower().split())
        if s and s not in seen and not is_leaked(s):
            seen.add(s)
            out.append(s)

    pos_clean = [" ".join(kp.strip().lower().split()) for kp in dict.fromkeys(known_pos or []) if kp.strip() and not is_leaked(kp)]
    known_set = set(pos_clean)
    if pos_clean:
        pos_shuf = list(pos_clean)
        rng.shuffle(pos_shuf)
        for kp in pos_shuf[: (min(2, len(pos_shuf), k_eff) if len(pos_shuf) >= 2 else min(1, k_eff))]:
            _push(kp)

        # Synthesize 1-2 zero-label spatial/attribute referring phrases from teacher-verified nouns (`RefCOCO`/`SA-Co` contrast)
        if len(out) < k_eff and compositional_prob > 0.0 and rng.random() < compositional_prob:
            base_nouns = [p for p in pos_shuf if len(p.split()) <= 2]
            if base_nouns:
                n_synth = min(2, max(1, k_eff - len(out) - 1))
                for _ in range(n_synth):
                    bn = rng.choice(base_nouns)
                    tmpl = rng.choice(SYNTH_COMPOSITIONAL_TEMPLATES)
                    _push(tmpl.format(n=bn))

        rem_after_pos = k_eff - len(out)
        if rem_after_pos > 0 and v_emb is not None and int(v_emb.shape[0]) == len(all_pool):
            p2i = phrase_to_idx if phrase_to_idx is not None else {p: i for i, p in enumerate(all_pool)}
            pos_ids = [p2i[kp] for kp in pos_shuf if kp in p2i]
            if pos_ids:
                emb_cpu = v_emb.detach().float().cpu() if v_emb.device.type != "cpu" else v_emb.float()
                max_sim = (emb_cpu[pos_ids] @ emb_cpu.T).max(dim=0).values
                sim_lo, sim_hi = float(sim_range[0]), float(sim_range[1])
                hard_ids = torch.nonzero((max_sim >= sim_lo) & (max_sim <= sim_hi), as_tuple=False).squeeze(-1).tolist()
                hard_cands = [all_pool[i] for i in hard_ids if all_pool[i] not in known_set and all_pool[i] not in seen]
                if hard_cands:
                    n_hard = min(len(hard_cands), 1 if rem_after_pos <= 2 else 2)
                    for ph in rng.sample(hard_cands, k=n_hard):
                        _push(ph)

    if len(out) < k_eff and all_pool:
        neg_pool = [p for p in all_pool if p not in known_set and p not in seen]
        if neg_pool:
            for ph in rng.sample(neg_pool, k=min(len(neg_pool), k_eff - len(out))):
                _push(ph)
        for ph in all_pool:
            if len(out) >= min(k_eff, len(all_pool)):
                break
            _push(ph)
    return out[:k_eff]


def resolve_step_candidates(
    base_cand_ps: list[list[str]],
    step_img_keys: list[str],
    pos_memory: dict[str, list[str]],
    vocab: dict[str, list[str]],
    rng: random.Random,
    m_per_img: int,
    vocab_pool_size: int = 8,
    v_emb: torch.Tensor | None = None,
    phrase_to_idx: dict[str, int] | None = None,
    is_cropped: list[bool] | None = None,
) -> list[list[str]]:
    """Explore full candidate pool on 50% of steps even when `pos_memory >= 2` so rare & compositional phrases keep growing."""
    m_eff = max(1, int(m_per_img))
    full_pool = max(m_eff, int(vocab_pool_size))
    out: list[list[str]] = []
    for bi, base_cp in enumerate(base_cand_ps):
        cropped_bi = bool(is_cropped[bi]) if (is_cropped is not None and bi < len(is_cropped)) else False
        known = pos_memory.get(step_img_keys[bi]) if bi < len(step_img_keys) else None
        if known and len(known) >= 2 and not cropped_bi and rng.random() < 0.50:
            out.append(sample_zero_label_candidates(vocab, rng, k_pool=m_eff, known_pos=known, v_emb=v_emb, phrase_to_idx=phrase_to_idx))
        elif known:
            out.append(
                sample_zero_label_candidates(
                    vocab, rng, k_pool=max(len(base_cp), full_pool), known_pos=known, v_emb=v_emb, phrase_to_idx=phrase_to_idx
                )
            )
        else:
            out.append(list(base_cp))
    return out


def load_pos_concepts_cache(cache_dir: str | Path = "") -> dict[str, list[str]]:
    """Safely reload persisted `{img_key: [verified_pos_phrases...]}` from `<cache_dir>/pos_concepts.json`."""
    if not str(cache_dir).strip():
        return {}
    p = Path(cache_dir) / POS_CONCEPTS_FILENAME
    if not p.is_file():
        return {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}
    if not isinstance(raw, dict):
        return {}
    entries = raw.get("pos_concepts", raw) if isinstance(raw.get("pos_concepts"), dict) else raw
    out: dict[str, list[str]] = {}
    for k, vals in entries.items():
        if not isinstance(k, str) or not k.strip() or not isinstance(vals, list):
            continue
        clean = [s.strip().lower() for s in vals if isinstance(s, str) and len(s.strip()) >= 2 and not is_leaked(s)]
        dedup = list(dict.fromkeys(clean))[:12]
        if dedup:
            out[k.strip()] = dedup
    return out


def save_pos_concepts_cache(
    cache_dir: str | Path,
    pos_memory: dict[str, list[str]],
    rank: int = 0,
) -> Path | None:
    """Atomically write `<cache_dir>/pos_concepts.json` on rank 0 (merging any previously persisted entries)."""
    if rank != 0 or not str(cache_dir).strip():
        return None
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    out_p = cdir / POS_CONCEPTS_FILENAME
    merged = load_pos_concepts_cache(cdir)
    for k, vals in pos_memory.items():
        if not isinstance(k, str) or not k.strip() or not isinstance(vals, list):
            continue
        clean = [s.strip().lower() for s in vals if isinstance(s, str) and len(s.strip()) >= 2 and not is_leaked(s)]
        if clean:
            prev = merged.get(k.strip(), [])
            merged[k.strip()] = list(dict.fromkeys([*clean, *prev]))[:12]
    tmp_p = cdir / f".{POS_CONCEPTS_FILENAME}.tmp.{os.getpid()}"
    tmp_p.write_text(json.dumps(merged, sort_keys=True), encoding="utf-8")
    os.replace(tmp_p, out_p)
    return out_p


def _sync_and_save_pos_concepts(
    cache_dir: str | Path,
    pos_memory: dict[str, list[str]],
    rank: int = 0,
    world_size: int = 1,
) -> Path | None:
    """Merge `pos_memory` across distributed ranks (when active) and atomically persist on rank 0."""
    if not str(cache_dir).strip():
        return None
    if world_size > 1 and dist.is_available() and dist.is_initialized():
        gathered: list[dict[str, list[str]]] = [{} for _ in range(world_size)]
        dist.all_gather_object(gathered, pos_memory)
        for d in gathered:
            if isinstance(d, dict):
                for k, vals in d.items():
                    if vals:
                        prev = pos_memory.get(k, [])
                        pos_memory[k] = list(dict.fromkeys([*prev, *vals]))[:12]
    return save_pos_concepts_cache(cache_dir, pos_memory, rank=rank)


def select_prompts_from_teacher_scores(
    cand_phrases: list[str],
    pres_probs: np.ndarray | list[float],
    max_joint_probs: np.ndarray | list[float],
    m_select: int,
    pos_joint_thr: float = 0.12,
    strong_pos_thr: float = 0.30,
    neg_pres_thr: float = 0.12,
) -> tuple[list[int], list[str], list[str]]:
    """Select `m_select` prompts per image from SAM 3 teacher scores (verified positives + hardest negatives)."""
    m_eff = max(1, int(m_select))
    uniq_idx: list[int] = []
    seen_p: set[str] = set()
    for i, ph in enumerate(cand_phrases):
        if ph not in seen_p:
            seen_p.add(ph)
            uniq_idx.append(i)

    pres_arr = np.asarray(pres_probs, dtype=np.float32)
    joint_arr = np.asarray(max_joint_probs, dtype=np.float32)

    pos_idx = [i for i in uniq_idx if float(pres_arr[i]) > pos_joint_thr and float(joint_arr[i]) > pos_joint_thr]
    pos_idx.sort(
        key=lambda i: (
            1 if float(joint_arr[i]) >= strong_pos_thr else 0,
            float(joint_arr[i]) + (0.04 if (" " in cand_phrases[i] and float(joint_arr[i]) >= strong_pos_thr) else 0.0),
        ),
        reverse=True,
    )
    strong_pos = [cand_phrases[i] for i in pos_idx if float(joint_arr[i]) >= strong_pos_thr]

    if len(uniq_idx) <= m_eff:
        return uniq_idx, [cand_phrases[i] for i in uniq_idx], strong_pos

    neg_idx = [i for i in uniq_idx if float(pres_arr[i]) < neg_pres_thr and i not in pos_idx]
    neg_idx.sort(key=lambda i: max(float(pres_arr[i]), float(joint_arr[i])), reverse=True)
    pos_neg_set = set(pos_idx) | set(neg_idx)
    ambig_idx = [i for i in uniq_idx if i not in pos_neg_set]
    ambig_idx.sort(key=lambda i: float(joint_arr[i]), reverse=True)

    reserve_neg = 1 if (m_eff >= 2 and len(neg_idx) > 0) else 0
    max_pos = max(1, m_eff - reserve_neg)
    chosen: list[int] = list(pos_idx[:max_pos])
    for pool in (neg_idx, pos_idx[max_pos:], ambig_idx):
        for i in pool:
            if len(chosen) >= m_eff:
                break
            chosen.append(i)
    return chosen[:m_eff], [cand_phrases[i] for i in chosen[:m_eff]], strong_pos


UNLABELED_ZIP_BLOCKLIST: tuple[str, ...] = (
    "val2017",
    "dis-vd",
    "dis_vd",
    "dis-te",
    "dis_te",
    "thinobject5k-te",
    "thinobject5k_test",
    "images_test",
    "coift",
    "hrsod_test",
    "hrsod",
    "saco",
    "lvis_v1_val",
    "duts-te",
    "duts_te",
    "ecssd",
    "/gt/",
    "/masks/",
    "masks_train",
    "masks_test",
    "masks_max255",
    "__macosx",
)


def is_blocked_unlabeled_path(path_or_member: str | Path, is_archive: bool = False) -> bool:
    """Return True if an archive path or zip member matches any eval split, GT mask folder, or macOS resource entry."""
    norm = str(path_or_member).replace("\\", "/").strip()
    if not norm:
        return False
    if is_archive:
        p = Path(norm)
        tail = "/".join(p.parts[-2:]) if len(p.parts) >= 2 else p.name
        probe = f"/{tail.lower()}/"
        return any(b in probe for b in UNLABELED_ZIP_BLOCKLIST)
    if Path(norm).name.startswith("._"):
        return True
    probe = f"/{norm.lstrip('/').lower()}"
    return any(b in probe for b in UNLABELED_ZIP_BLOCKLIST)


def list_unlabeled_zip_images(zip_path: str | Path, prefix_filter: str = "") -> list[str]:
    """List unlabeled `.jpg`/`.jpeg` RGB members from a `.zip` archive with hard eval-split & GT-mask blocklist."""
    if is_blocked_unlabeled_path(zip_path, is_archive=True):
        return []
    pref = prefix_filter.replace("\\", "/").lstrip("/") if prefix_filter else ""
    if pref and is_blocked_unlabeled_path(pref, is_archive=False):
        return []
    with zipfile.ZipFile(zip_path, "r") as zf:
        out: list[str] = []
        for n in zf.namelist():
            if n.endswith("/"):
                continue
            n_norm = n.replace("\\", "/").lstrip("/")
            if pref and not n_norm.startswith(pref):
                continue
            if is_blocked_unlabeled_path(n_norm, is_archive=False):
                continue
            if n_norm.lower().endswith((".jpg", ".jpeg")):
                out.append(n)
        return sorted(out)


def parse_extra_unlabeled_zips(
    extra_zips: str | list[str | tuple[str | Path, str]] = "",
    data_dir: str | Path | None = None,
) -> list[tuple[Path, str]]:
    """Parse `--extra_unlabeled_zips` (`'zip_path[:prefix_filter],...'`) into `(resolved_zip_path, prefix_filter)`."""
    raw_specs: list[tuple[str, str]] = []
    if isinstance(extra_zips, str):
        for tok in extra_zips.split(","):
            s = tok.strip()
            if not s:
                continue
            colon_pos = s.find(":", 2 if (len(s) >= 2 and s[1] == ":") else 0)
            if colon_pos >= 0:
                raw_specs.append((s[:colon_pos].strip(), s[colon_pos + 1 :].strip()))
            else:
                raw_specs.append((s, ""))
    else:
        for item in extra_zips:
            if isinstance(item, tuple | list) and len(item) == 2:
                raw_specs.append((str(item[0]).strip(), str(item[1]).strip()))
            elif str(item).strip():
                s = str(item).strip()
                colon_pos = s.find(":", 2 if (len(s) >= 2 and s[1] == ":") else 0)
                if colon_pos >= 0:
                    raw_specs.append((s[:colon_pos].strip(), s[colon_pos + 1 :].strip()))
                else:
                    raw_specs.append((s, ""))

    resolved: list[tuple[Path, str]] = []
    dd = Path(data_dir) if (data_dir is not None and str(data_dir).strip()) else None
    for zp_s, pref in raw_specs:
        if not zp_s:
            continue
        cand = Path(zp_s)
        if not cand.exists() and dd is not None:
            for alt in (dd / zp_s, dd / "datasets" / zp_s):
                if alt.exists():
                    cand = alt
                    break
        if is_blocked_unlabeled_path(cand, is_archive=True) or (pref and is_blocked_unlabeled_path(pref, is_archive=False)):
            continue
        if not cand.exists():
            raise FileNotFoundError(f"Missing unlabeled zip archive in --extra_unlabeled_zips: {zp_s}")
        resolved.append((cand, pref))
    return resolved


def resolve_primary_coco_zip(data_dir: Path) -> Path:
    """Resolve `train2017.zip` under `data_dir / 'datasets'` or directly under `data_dir`."""
    p1 = data_dir / "datasets" / "train2017.zip"
    if p1.exists():
        return p1
    p2 = data_dir / "train2017.zip"
    if p2.exists():
        return p2
    return p1


class MultiZipUnlabeledPool:
    """PID-safe multi-archive unlabeled RGB reader with hard eval-split blocklist and namespaced cache keys."""

    def __init__(
        self,
        primary_zip: str | Path = "",
        extra_zips: str | list[str | tuple[str | Path, str]] = "",
        data_dir: str | Path | None = None,
    ):
        self.zip_paths: list[str] = []
        self.zip_stems: list[str] = []
        self.members_by_zip: list[list[str]] = []
        self.items: list[tuple[int, str]] = []
        self._readers: dict[tuple[int, int], LazyZipReader] = {}

        idx_by_resolved: dict[str, int] = {}
        seen_per_zip: dict[int, set[str]] = {}

        def _register_spec(zp: Path, pref: str) -> None:
            if is_blocked_unlabeled_path(zp, is_archive=True) or (pref and is_blocked_unlabeled_path(pref, is_archive=False)):
                return
            if not zp.exists():
                return
            imgs = list_unlabeled_zip_images(zp, prefix_filter=pref)
            if not imgs:
                return
            rkey = str(zp.resolve())
            z_idx = idx_by_resolved.get(rkey)
            if z_idx is None:
                z_idx = len(self.zip_paths)
                idx_by_resolved[rkey] = z_idx
                self.zip_paths.append(str(zp))
                self.zip_stems.append(zp.stem)
                self.members_by_zip.append([])
                seen_per_zip[z_idx] = set()
            seen_z = seen_per_zip[z_idx]
            for m in imgs:
                if m not in seen_z:
                    seen_z.add(m)
                    self.members_by_zip[z_idx].append(m)
                    self.items.append((z_idx, m))

        if str(primary_zip).strip():
            pz = Path(primary_zip)
            if not pz.exists() and not is_blocked_unlabeled_path(pz, is_archive=True):
                raise FileNotFoundError(f"Missing primary unlabeled zip archive: {pz}")
            _register_spec(pz, "")

        for ez_p, ez_pref in parse_extra_unlabeled_zips(extra_zips, data_dir=data_dir):
            _register_spec(ez_p, ez_pref)

    def __len__(self) -> int:
        return len(self.items)

    def __getstate__(self) -> dict[str, Any]:
        return {
            "zip_paths": self.zip_paths,
            "zip_stems": self.zip_stems,
            "members_by_zip": self.members_by_zip,
            "items": self.items,
            "_readers": {},
        }

    def _normalize_ref(self, ref: tuple[int, str] | str) -> tuple[int, str]:
        if isinstance(ref, str):
            return 0, ref
        return int(ref[0]), str(ref[1])

    def read_rgb(self, ref: tuple[int, str] | str) -> np.ndarray:
        z_idx, rel_p = self._normalize_ref(ref)
        rk = (os.getpid(), z_idx)
        reader = self._readers.get(rk)
        if reader is None:
            reader = LazyZipReader(self.zip_paths[z_idx])
            self._readers[rk] = reader
        return reader.read_rgb(rel_p)

    def cache_id(self, ref: tuple[int, str] | str) -> str:
        """Return cache lookup ID: bare `rel_path` for single-zip / `train2017.zip` (`zip_idx=0`), else `'{stem}:{rel_path}'`."""
        if isinstance(ref, str):
            return ref
        z_idx, rel_p = int(ref[0]), str(ref[1])
        if z_idx == 0 and (len(self.zip_paths) == 1 or self.zip_stems[0] == "train2017"):
            return rel_p
        return f"{self.zip_stems[z_idx]}:{rel_p}"

    def teacher_cache_key(self, ref: tuple[int, str] | str) -> str:
        return teacher_cache_key(self.cache_id(ref))

    def select_schedule(
        self,
        teacher_cache: TeacherTrunkCache | None = None,
        seed: int = 42,
        min_cached_pool: int = 128,
    ) -> list[tuple[int, str]]:
        """Deterministically shuffle per-archive pools (preserving cache hits per archive) and interleave extra zips."""
        if not self.members_by_zip:
            return []
        per_zip: list[list[tuple[int, str]]] = []
        for z_idx, members in enumerate(self.members_by_zip):
            shuf = [(z_idx, m) for m in members]
            random.Random(seed + z_idx * 1009).shuffle(shuf)
            if teacher_cache is not None and teacher_cache.enabled:
                cached = [r for r in shuf if teacher_cache.has(self.cache_id(r))]
                if cached and (len(cached) >= min_cached_pool or len(cached) == len(shuf)):
                    sel = cached
                elif cached:
                    cset = set(cached)
                    sel = cached + [r for r in shuf if r not in cset]
                else:
                    sel = shuf
            else:
                sel = shuf
            if sel:
                per_zip.append(sel)

        if not per_zip:
            return []
        if len(per_zip) == 1:
            return per_zip[0]

        primary = per_zip[0]
        extras = per_zip[1:]
        total_extra = sum(len(g) for g in extras)
        n_slots = max(len(primary) + total_extra, 3 * max(1, len(extras)))
        out: list[tuple[int, str]] = []
        p_cur = 0
        e_curs = [0] * len(extras)
        e_group = 0
        for slot in range(n_slots):
            if slot % 3 == 2:
                g = extras[e_group % len(extras)]
                out.append(g[e_curs[e_group % len(extras)] % len(g)])
                e_curs[e_group % len(extras)] += 1
                e_group += 1
            else:
                out.append(primary[p_cur % len(primary)])
                p_cur += 1
        return out


def list_unlabeled_hqseg_train_images(
    dis_zip_path: str | Path,
    thin_zip_path: str | Path,
) -> list[tuple[str, str]]:
    """Index raw train-split `.jpg`/`.jpeg` RGB members `(zip_path, img_member)` from HQSeg archives (zero GT masks)."""
    items: list[tuple[str, str]] = []
    if os.path.exists(dis_zip_path) and not is_blocked_unlabeled_path(dis_zip_path, is_archive=True):
        zp = str(dis_zip_path)
        for n in list_unlabeled_zip_images(zp):
            low = n.lower()
            if "dis-tr/" in low and "/im/" in low:
                items.append((zp, n))

    if os.path.exists(thin_zip_path) and not is_blocked_unlabeled_path(thin_zip_path, is_archive=True):
        zp = str(thin_zip_path)
        for n in list_unlabeled_zip_images(zp):
            low = n.lower()
            if "thinobject5k/" in low and "/images_train/" in low:
                items.append((zp, n))
    return items


class UnlabeledMultiZipDataset(Dataset):
    """PID-safe raw RGB loader over `(zip_path, img_member)` pairs (zero mask files opened)."""

    def __init__(self, items: list[tuple[str, str]]):
        self.items = items
        self._readers: dict[tuple[int, str], LazyZipReader] = {}

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        zp, img_m = self.items[idx]
        rk = (os.getpid(), zp)
        reader = self._readers.get(rk)
        if reader is None:
            reader = LazyZipReader(zp)
            self._readers[rk] = reader
        return {
            "id": f"{Path(zp).stem}:{img_m}",
            "image": reader.read_rgb(img_m),
        }


def _amp_ctx(device: str, amp_dtype: torch.dtype):
    if str(device).startswith("cuda"):
        return torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False)
    return contextlib.nullcontext()


def _fp32_ctx(device: str):
    if str(device).startswith("cuda"):
        return torch.autocast("cuda", enabled=False)
    return contextlib.nullcontext()


def _student_ctx(device: str, amp_dtype: torch.dtype, student_amp: bool):
    if student_amp and str(device).startswith("cuda"):
        return torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False)
    return _fp32_ctx(device)


def _make_grad_scaler(device: str, amp_dtype: torch.dtype, student_amp: bool) -> torch.amp.GradScaler:
    enabled = bool(student_amp and str(device).startswith("cuda") and amp_dtype == torch.float16)
    return torch.amp.GradScaler("cuda", enabled=enabled)


def _use_student_amp(args: argparse.Namespace, device: str) -> bool:
    val = getattr(args, "student_amp", None)
    if val is None:
        return str(device).startswith("cuda")
    return bool(val) and str(device).startswith("cuda")


def init_distributed() -> tuple[int, int, int, str]:
    """Initialize `torch.distributed` when launched via `torchrun` (`WORLD_SIZE > 1`); single-GPU unchanged."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        use_cuda = torch.cuda.is_available()
        backend = "nccl" if use_cuda else "gloo"
        if use_cuda:
            torch.cuda.set_device(local_rank)
            device = f"cuda:{local_rank}"
        else:
            device = "cpu"
        if not dist.is_initialized():
            dist.init_process_group(backend=backend)
        return rank, local_rank, world_size, device
    return 0, 0, 1, ("cuda" if torch.cuda.is_available() else "cpu")


def broadcast_model_state(model: torch.nn.Module, world_size: int) -> None:
    """Broadcast parameters and buffers from rank 0 so all ranks start with identical weights."""
    if world_size <= 1 or not (dist.is_available() and dist.is_initialized()):
        return
    for t in (*model.parameters(), *model.buffers()):
        dist.broadcast(t.data, src=0)


def all_reduce_grads(params: list[torch.nn.Parameter], world_size: int) -> None:
    """Average gradients across ranks over `params` before gradient clipping (zero DDP wrapper overhead)."""
    if world_size <= 1 or not (dist.is_available() and dist.is_initialized()):
        return
    use_avg = dist.get_backend() == "nccl"
    inv_ws = 1.0 / float(world_size)
    for p in params:
        if not p.requires_grad:
            continue
        if p.grad is None:
            # Ensure every rank participates in the exact same collective sequence even if a submodule had no loss.
            p.grad = torch.zeros_like(p)
        if use_avg:
            dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
        else:
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            p.grad.mul_(inv_ws)


def _sync_gn_finite(gn: torch.Tensor, device: str, world_size: int) -> bool:
    """Ensure all distributed ranks agree on whether `gn` is finite before `opt.step()`."""
    ok = bool(torch.isfinite(gn).item())
    if world_size <= 1 or not (dist.is_available() and dist.is_initialized()):
        return ok
    flag = torch.tensor([1 if ok else 0], dtype=torch.int32, device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    return bool(flag.item() == 1)


def _backward_and_step(
    loss: torch.Tensor,
    opt: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    params: list[torch.nn.Parameter],
    device: str,
    world_size: int,
    max_norm: float = 1.0,
    skip_backward: bool = False,
) -> tuple[bool, torch.Tensor]:
    """Run (scaled) backward, cross-rank grad sync, unscale before `clip_grad_norm_`, and guarded optimizer step."""
    opt.zero_grad(set_to_none=True)
    if skip_backward:
        dummy = params[0].sum() * 0.0 if params else torch.tensor(0.0, device=device, requires_grad=True)
        scaler.scale(dummy).backward()
    else:
        scaler.scale(loss).backward()
    all_reduce_grads(params, world_size)
    scaler.unscale_(opt)
    gn = torch.nn.utils.clip_grad_norm_(params, max_norm)
    finite = _sync_gn_finite(gn, device, world_size)
    if scaler.is_enabled():
        scale_before = scaler.get_scale()
        if finite:
            scaler.step(opt)
            scaler.update()
            return bool(scaler.get_scale() >= scale_before), gn
        scaler.update(new_scale=max(1.0, scale_before * 0.5))
        return False, gn
    if finite:
        opt.step()
        return True, gn
    return False, gn


def _step_ckpt_path(out_ckpt: str | Path, step: int) -> Path:
    p = Path(out_ckpt)
    return p.with_name(f"{p.stem}_step{step}{p.suffix}")


def preprocess_teacher_letterbox(lb_rgb: np.ndarray, resolution: int = 1008) -> torch.Tensor:
    """Bit-exact tensor equivalent of `Sam3Processor.transform` on an `(img_size, img_size, 3)` uint8 letterbox."""
    t = torch.from_numpy(np.ascontiguousarray(lb_rgb)).permute(2, 0, 1)  # (3, H, W) uint8
    t = F.interpolate(
        t.unsqueeze(0), size=(resolution, resolution), mode="bilinear", align_corners=False, antialias=True
    ).squeeze(0)
    return t.to(torch.float32).mul_(2.0 / 255.0).sub_(1.0)


def extract_teacher_trunk_feat(sam3: torch.nn.Module, x_teach: torch.Tensor) -> torch.Tensor:
    """Run SAM 3 ViT-H trunk and return its terminal SimpleFPN feature map `xs[-1]` `(B, 1024, 72, 72)`."""
    xs = sam3.backbone.vision_backbone.trunk(x_teach)
    last = xs[-1]
    return getattr(last, "tensors", last)


def reconstruct_teacher_from_trunk_feat(sam3: torch.nn.Module, xs_last: torch.Tensor) -> dict[str, Any]:
    """Reconstruct all 6 SAM 3 + SAM 2 teacher FPN maps in ~2 ms from cached ViT-H `xs[-1]` `(B, 1024, 72, 72)`."""
    neck = sam3.backbone.vision_backbone
    scalp = int(getattr(sam3.backbone, "scalp", 0))
    n_levels = len(neck.convs) - scalp if scalp > 0 else len(neck.convs)

    x = xs_last.unsqueeze(0) if xs_last.ndim == 3 else xs_last
    w_param = next(neck.convs[0].parameters())
    if not (x.is_cuda and torch.is_autocast_enabled()):
        if x.dtype != w_param.dtype:
            x = x.to(dtype=w_param.dtype)
    if x.device != w_param.device:
        x = x.to(device=w_param.device)

    sam3_features: list[torch.Tensor] = []
    sam3_pos: list[torch.Tensor] = []
    sam2_features: list[torch.Tensor] | None = [] if neck.sam2_convs is not None else None
    sam2_pos: list[torch.Tensor] | None = [] if neck.sam2_convs is not None else None
    for i in range(n_levels):
        s3_out = neck.convs[i](x)
        sam3_features.append(s3_out)
        sam3_pos.append(neck.position_encoding(s3_out).to(device=s3_out.device, dtype=s3_out.dtype))
        if neck.sam2_convs is not None and sam2_features is not None and sam2_pos is not None:
            s2_out = neck.sam2_convs[i](x)
            sam2_features.append(s2_out)
            sam2_pos.append(neck.position_encoding(s2_out).to(device=s2_out.device, dtype=s2_out.dtype))

    sam2_output = None
    if sam2_features is not None and sam2_pos is not None:
        if getattr(sam3, "inst_interactive_predictor", None) is not None:
            dec = sam3.inst_interactive_predictor.model.sam_mask_decoder
            sam2_features[0] = dec.conv_s0(sam2_features[0])
            sam2_features[1] = dec.conv_s1(sam2_features[1])
        sam2_output = {
            "vision_features": sam2_features[-1],
            "vision_pos_enc": sam2_pos,
            "backbone_fpn": sam2_features,
        }
    return {
        "vision_features": sam3_features[-1],
        "vision_pos_enc": sam3_pos,
        "backbone_fpn": sam3_features,
        "sam2_backbone_out": sam2_output,
    }


def forward_teacher_image_batch(sam3: torch.nn.Module, x_teach: torch.Tensor) -> dict[str, Any]:
    """Direct GPU tensor teacher vision pass matching `Sam3Processor.set_image_batch` (including SAM2 `conv_s0`/`conv_s1`)."""
    backbone_out = sam3.backbone.forward_image(x_teach)
    if getattr(sam3, "inst_interactive_predictor", None) is not None and "sam2_backbone_out" in backbone_out:
        sam2_out = backbone_out["sam2_backbone_out"]
        dec = sam3.inst_interactive_predictor.model.sam_mask_decoder
        sam2_out["backbone_fpn"][0] = dec.conv_s0(sam2_out["backbone_fpn"][0])
        sam2_out["backbone_fpn"][1] = dec.conv_s1(sam2_out["backbone_fpn"][1])
    return backbone_out


def teacher_cache_key(item_id: str) -> str:
    """Canonical stem/id cache key (`'train2017/000000000009.jpg' -> '000000000009'`, `'DIS5K:...' -> 'DIS5K_...'`)."""
    s = str(item_id).strip()
    if ":" in s:
        prefix, member = s.split(":", 1)
        rel_no_ext = Path(member).with_suffix("").as_posix().lstrip("/")
        raw = f"{prefix}_{rel_no_ext}"
    else:
        raw = Path(s).stem
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", raw)


class TeacherTrunkCache:
    """PID-safe reader for precomputed FP16 `xs[-1]` `(1024, 72, 72)` shards or per-image `.pt`/`.npy` files."""

    def __init__(self, cache_dir: str | Path = ""):
        self.cache_dir = Path(cache_dir) if str(cache_dir).strip() else None
        self.enabled = bool(self.cache_dir is not None and self.cache_dir.exists())
        self.shard_map: dict[str, tuple[str, str]] = {}
        self._loose_keys: set[str] = set()
        self._readers: dict[tuple[int, str], LazyZipReader] = {}
        if self.enabled and self.cache_dir is not None:
            idx_p = self.cache_dir / "index.json"
            if idx_p.exists():
                self._merge_manifest(json.loads(idx_p.read_text()))
            for mp in sorted(self.cache_dir.glob("manifest_r*.json")):
                self._merge_manifest(json.loads(mp.read_text()))
            if not self.shard_map:
                for p in self.cache_dir.glob("*.pt"):
                    self._loose_keys.add(p.stem)
                for p in self.cache_dir.glob("*.npy"):
                    self._loose_keys.add(p.stem)

    def _merge_manifest(self, data: dict[str, Any]) -> None:
        entries = data.get("entries", data)
        for k, val in entries.items():
            if isinstance(val, list | tuple) and len(val) == 2:
                self.shard_map[str(k)] = (str(val[0]), str(val[1]))
            elif isinstance(val, str):
                self.shard_map[str(k)] = (val, f"{k}.npy")

    def has(self, item_id: str) -> bool:
        """Lustre-safe O(1) check whether `item_id` is indexed in this cache (zero per-item `stat()` RPCs)."""
        if not self.enabled:
            return False
        key = teacher_cache_key(item_id)
        return (key in self.shard_map) or (key in self._loose_keys)

    def _get_shard_reader(self, shard_name: str) -> LazyZipReader:
        assert self.cache_dir is not None
        pid = os.getpid()
        rk = (pid, shard_name)
        reader = self._readers.get(rk)
        if reader is None:
            reader = LazyZipReader(self.cache_dir / shard_name)
            self._readers[rk] = reader
        return reader

    def get(self, item_id: str) -> torch.Tensor | None:
        if not self.enabled or self.cache_dir is None:
            return None
        key = teacher_cache_key(item_id)
        loc = self.shard_map.get(key)
        if loc is not None:
            shard_fn, member = loc
            shard_p = self.cache_dir / shard_fn
            if shard_p.exists():
                raw = self._get_shard_reader(shard_fn)._get_zf().read(member)
                if member.endswith(".npy"):
                    t = torch.from_numpy(np.load(io.BytesIO(raw), allow_pickle=False))
                else:
                    t = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
                return t.squeeze(0) if t.ndim == 4 and t.shape[0] == 1 else t

        for cand in (
            self.cache_dir / f"{key}.pt",
            self.cache_dir / key[:2] / f"{key}.pt",
            self.cache_dir / f"{key}.npy",
            self.cache_dir / key[:2] / f"{key}.npy",
        ):
            if cand.exists():
                if cand.suffix == ".npy":
                    t = torch.from_numpy(np.load(cand, allow_pickle=False))
                else:
                    t = torch.load(cand, map_location="cpu", weights_only=True)
                return t.squeeze(0) if t.ndim == 4 and t.shape[0] == 1 else t
        return None


def forward_or_cached_teacher_batch(
    sam3: torch.nn.Module,
    batch: dict[str, Any],
    device: str,
    non_block: bool = False,
) -> dict[str, Any]:
    """Compute teacher FPN/SAM2 maps from cached `xs[-1]` when available, seamlessly falling back to live ViT-H."""
    xs_opt: list[torch.Tensor | None] | None = batch.get("xs_cached")
    if not xs_opt or all(t is None for t in xs_opt):
        x_teach = batch["x_teach"].to(device, non_blocking=non_block)
        return forward_teacher_image_batch(sam3, x_teach)

    if all(t is not None for t in xs_opt):
        xs_batch = torch.stack([t for t in xs_opt if t is not None], dim=0).to(device, non_blocking=non_block)
        return reconstruct_teacher_from_trunk_feat(sam3, xs_batch)

    # Partial cache hit within a batch: run ViT-H trunk ONLY on cache-miss items, then reconstruct all B together
    xt_opt: list[torch.Tensor | None] = batch["x_teach_opt"]
    miss_idx = [i for i, t in enumerate(xs_opt) if t is None]
    x_miss = torch.stack([xt_opt[i] for i in miss_idx if xt_opt[i] is not None], dim=0).to(device, non_blocking=non_block)
    xs_miss = extract_teacher_trunk_feat(sam3, x_miss)
    merged: list[torch.Tensor] = []
    mi = 0
    for t in xs_opt:
        if t is None:
            merged.append(xs_miss[mi])
            mi += 1
        else:
            merged.append(t.to(device=device, dtype=xs_miss.dtype, non_blocking=non_block))
    return reconstruct_teacher_from_trunk_feat(sam3, torch.stack(merged, dim=0))


class _CacheBuildZipDataset(Dataset):
    """Rank-sharded image loader for `--build_teacher_cache`."""

    def __init__(self, items: list[tuple[str, str, str]], img_size: int = 896, teacher_resolution: int = 1008):
        self.items = items  # (zip_path, member, cache_key)
        self.img_size = int(img_size)
        self.teacher_resolution = int(teacher_resolution)
        self._zip_readers: dict[tuple[int, str], LazyZipReader] = {}

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[str, torch.Tensor]:
        zp, member, key = self.items[idx]
        rk = (os.getpid(), zp)
        reader = self._zip_readers.get(rk)
        if reader is None:
            reader = LazyZipReader(zp)
            self._zip_readers[rk] = reader
        rgb = reader.read_rgb(member)
        lb_rgb, _, _ = letterbox_rgb(rgb, img_size=self.img_size)
        x_teach = preprocess_teacher_letterbox(lb_rgb, resolution=self.teacher_resolution)
        return key, x_teach


def _collate_cache_build(batch: list[tuple[str, torch.Tensor]]) -> tuple[list[str], torch.Tensor]:
    keys, x_t = zip(*batch)
    return list(keys), torch.stack(x_t, dim=0)


def select_unlabeled_images_with_cache(
    imgs: list[str],
    teacher_cache: TeacherTrunkCache | None = None,
    seed: int = 42,
    min_cached_pool: int = 128,
) -> list[str]:
    """Deterministically shuffle unlabeled `imgs`, prioritizing pre-cached entries when `teacher_cache` is active."""
    shuf = list(imgs)
    random.Random(seed).shuffle(shuf)
    if teacher_cache is None or not teacher_cache.enabled:
        return shuf
    cached = [p for p in shuf if teacher_cache.has(p)]
    if not cached:
        return shuf
    if len(cached) >= min_cached_pool:
        return cached
    cached_set = set(cached)
    return cached + [p for p in shuf if p not in cached_set]


def select_unlabeled_hqseg_with_cache(
    hq_items: list[tuple[str, str]],
    teacher_cache: TeacherTrunkCache | None = None,
    seed: int = 99,
    min_cached_pool: int = 64,
) -> list[tuple[str, str]]:
    """Deterministically shuffle unlabeled `(zip_path, img_member)` HQSeg items, prioritizing pre-cached entries."""
    shuf = list(hq_items)
    random.Random(seed).shuffle(shuf)
    if teacher_cache is None or not teacher_cache.enabled:
        return shuf
    cached = [it for it in shuf if teacher_cache.has(f"{Path(it[0]).stem}:{it[1]}")]
    if not cached:
        return shuf
    if len(cached) >= min_cached_pool or len(cached) == len(shuf):
        return cached
    cached_set = set(cached)
    return cached + [it for it in shuf if it not in cached_set]


def build_teacher_cache(
    args: argparse.Namespace,
    sam3: torch.nn.Module,
    proc,
    data_dir: Path,
    device: str,
    amp_dtype: torch.dtype,
    rank: int = 0,
    world_size: int = 1,
) -> None:
    """Precompute FP16 SAM 3 `xs[-1]` `(1024, 72, 72)` shards across `1..N` GPUs (train2017 + optional HQSeg RGBs)."""
    cache_dir = Path(args.teacher_cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    existing = TeacherTrunkCache(cache_dir)

    coco_zip = resolve_primary_coco_zip(data_dir)
    rel_imgs = list_unlabeled_zip_images(coco_zip) if coco_zip.exists() else []
    random.Random(42).shuffle(rel_imgs)

    include_hqseg = bool(getattr(args, "include_hqseg_cache", True))
    hq_pairs: list[tuple[str, str]] = []
    if include_hqseg:
        hq_pairs.extend(
            list_unlabeled_hqseg_train_images(
                data_dir / "datasets" / "DIS5K.zip",
                data_dir / "datasets" / "thin_object_detection.zip",
            )
        )
    for ez_p, ez_pref in parse_extra_unlabeled_zips(getattr(args, "extra_unlabeled_zips", ""), data_dir=data_dir):
        for m in list_unlabeled_zip_images(ez_p, prefix_filter=ez_pref):
            hq_pairs.append((str(ez_p), m))
    if hq_pairs:
        hq_pairs = list(dict.fromkeys(hq_pairs))
        random.Random(99).shuffle(hq_pairs)

    max_imgs = int(getattr(args, "cache_max_images", 0))
    if max_imgs > 0:
        if hq_pairs and rel_imgs:
            n_hq_cap = min(len(hq_pairs), max(1, max_imgs // 3))
            n_coco_cap = min(len(rel_imgs), max(1, max_imgs - n_hq_cap))
            rem_cap = max(0, max_imgs - n_coco_cap - n_hq_cap)
            if n_coco_cap < len(rel_imgs):
                n_coco_cap = min(len(rel_imgs), n_coco_cap + rem_cap)
            elif n_hq_cap < len(hq_pairs):
                n_hq_cap = min(len(hq_pairs), n_hq_cap + rem_cap)
            rel_imgs = rel_imgs[:n_coco_cap]
            hq_pairs = hq_pairs[:n_hq_cap]
        elif rel_imgs:
            rel_imgs = rel_imgs[:max_imgs]
        elif hq_pairs:
            hq_pairs = hq_pairs[:max_imgs]

    all_items: list[tuple[str, str, str]] = []
    seen_keys: set[str] = set()
    for rel_p in rel_imgs:
        k = teacher_cache_key(rel_p)
        if k not in seen_keys and not existing.has(rel_p):
            seen_keys.add(k)
            all_items.append((str(coco_zip), rel_p, k))

    for zp, img_m in hq_pairs:
        hq_id = f"{Path(zp).stem}:{img_m}"
        k = teacher_cache_key(hq_id)
        if k not in seen_keys and not existing.has(hq_id):
            seen_keys.add(k)
            all_items.append((zp, img_m, k))

    my_items = all_items[rank::world_size]
    teacher_res = int(getattr(proc, "resolution", 1008))
    shard_sz = max(1, int(args.cache_shard_size))
    manifest_p = cache_dir / f"manifest_r{rank:02d}.json"
    rank_entries: dict[str, list[str]] = {}
    if manifest_p.exists():
        prev = json.loads(manifest_p.read_text()).get("entries", {})
        rank_entries.update(prev)

    if my_items:
        ds = _CacheBuildZipDataset(my_items, img_size=args.img_size, teacher_resolution=teacher_res)
        loader = _make_dataloader(ds, batch_size=args.batch_size, num_workers=args.num_workers, device=device, collate_fn=_collate_cache_build)
        non_block = str(device).startswith("cuda")

        existing_shards = sorted(cache_dir.glob(f"shard_r{rank:02d}_*.zip"))
        shard_idx = len(existing_shards)
        cur_shard_name = f"shard_r{rank:02d}_{shard_idx:04d}.zip"
        cur_zf: zipfile.ZipFile | None = None
        cur_count = 0
        done_imgs = 0
        t0 = time.perf_counter()

        if rank == 0:
            print(
                f"[build_teacher_cache] Caching {len(all_items)} images across {world_size} GPU(s) "
                f"(bs={args.batch_size}, shard_size={shard_sz}) -> {cache_dir}",
                flush=True,
            )

        def _flush_manifest() -> None:
            tmp_p = cache_dir / f".manifest_r{rank:02d}.json.tmp"
            tmp_p.write_text(json.dumps({"entries": rank_entries}))
            tmp_p.replace(manifest_p)

        try:
            for keys, x_teach in loader:
                x_teach = x_teach.to(device, non_blocking=non_block)
                with torch.no_grad(), _amp_ctx(device, amp_dtype):
                    xs_last = extract_teacher_trunk_feat(sam3, x_teach).to(torch.float16).cpu().numpy()

                for bi, k in enumerate(keys):
                    if cur_zf is None or cur_count >= shard_sz:
                        if cur_zf is not None:
                            cur_zf.close()
                            _flush_manifest()
                            shard_idx += 1
                        cur_shard_name = f"shard_r{rank:02d}_{shard_idx:04d}.zip"
                        cur_zf = zipfile.ZipFile(cache_dir / cur_shard_name, "w", compression=zipfile.ZIP_STORED)
                        cur_count = 0
                    member_name = f"{k}.npy"
                    buf = io.BytesIO()
                    np.save(buf, xs_last[bi], allow_pickle=False)
                    cur_zf.writestr(member_name, buf.getvalue())
                    rank_entries[k] = [cur_shard_name, member_name]
                    cur_count += 1
                    done_imgs += 1

                if rank == 0 and (done_imgs % max(1, 20 * args.batch_size) == 0 or done_imgs == len(my_items)):
                    dt = max(1e-6, time.perf_counter() - t0)
                    print(
                        f"[build_teacher_cache] rank0 {done_imgs}/{len(my_items)} imgs ({done_imgs / dt:.1f} img/s)",
                        flush=True,
                    )
        finally:
            if cur_zf is not None:
                cur_zf.close()
            _flush_manifest()

    if world_size > 1 and dist.is_available() and dist.is_initialized():
        dist.barrier()

    if rank == 0:
        merged: dict[str, Any] = dict(existing.shard_map)
        for mp in sorted(cache_dir.glob("manifest_r*.json")):
            merged.update(json.loads(mp.read_text()).get("entries", {}))
        tmp_idx = cache_dir / ".index.json.tmp"
        tmp_idx.write_text(json.dumps({"entries": merged}))
        tmp_idx.replace(cache_dir / "index.json")
        print(f"[build_teacher_cache] Indexed {len(merged)} cached FP16 trunk features in {cache_dir / 'index.json'}", flush=True)


class _PIDSafeZipDataset(Dataset):
    """Base Dataset wrapping `LazyZipReader` or `MultiZipUnlabeledPool` (isolated ZipFile handle per worker PID)."""

    def __init__(self, zip_path: str | Path | MultiZipUnlabeledPool):
        if isinstance(zip_path, MultiZipUnlabeledPool):
            self._pool: MultiZipUnlabeledPool | None = zip_path
            self._reader: LazyZipReader | None = None
        else:
            self._pool = None
            self._reader = LazyZipReader(zip_path)

    def _get_reader(self) -> LazyZipReader:
        assert self._reader is not None
        return self._reader

    def _read_rgb(self, ref: tuple[int, str] | str) -> np.ndarray:
        if self._pool is not None:
            return self._pool.read_rgb(ref)
        assert self._reader is not None
        rel_p = ref[1] if isinstance(ref, tuple) else ref
        return self._reader.read_rgb(rel_p)

    def _cache_id(self, ref: tuple[int, str] | str) -> str:
        if self._pool is not None:
            return self._pool.cache_id(ref)
        return ref[1] if isinstance(ref, tuple) else str(ref)


class PyramidZipDataset(_PIDSafeZipDataset):
    """Multi-worker CPU prefetch dataset for Phase 1 (`pyramid`) with rank-sharded deterministic indexing."""

    def __init__(
        self,
        zip_path: str | Path | MultiZipUnlabeledPool,
        imgs: list[Any],
        steps: int,
        batch_size: int,
        img_size: int = 896,
        teacher_resolution: int = 1008,
        rank: int = 0,
        world_size: int = 1,
        teacher_cache_dir: str | Path = "",
    ):
        super().__init__(zip_path)
        self.imgs = imgs
        self.steps = int(steps)
        self.batch_size = int(batch_size)
        self.img_size = int(img_size)
        self.teacher_resolution = int(teacher_resolution)
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        self.teacher_cache = TeacherTrunkCache(teacher_cache_dir)

    def __len__(self) -> int:
        return self.steps * self.batch_size

    def __getitem__(self, idx: int):
        step_idx, bi = divmod(idx, self.batch_size)
        global_idx = ((step_idx * self.world_size + self.rank) * self.batch_size + bi) % len(self.imgs)
        rel_p = self.imgs[global_idx]
        rgb = self._read_rgb(rel_p)
        x_s, (nh, nw), _ = preprocess_letterbox(rgb, img_size=self.img_size)
        xs_cached = self.teacher_cache.get(self._cache_id(rel_p))
        if xs_cached is None:
            lb_rgb, _, _ = letterbox_rgb(rgb, img_size=self.img_size)
            x_teach: torch.Tensor | None = preprocess_teacher_letterbox(lb_rgb, resolution=self.teacher_resolution)
        else:
            x_teach = None
        hw56 = (max(2, round(nh / 16.0)), max(2, round(nw / 16.0)))
        hw112 = (max(2, round(nh / 8.0)), max(2, round(nw / 8.0)))
        hw224 = (max(2, round(nh / 4.0)), max(2, round(nw / 4.0)))
        return x_s, x_teach, xs_cached, hw56, hw112, hw224


def _collate_pyramid(batch: list[tuple[Any, ...]]) -> dict[str, Any]:
    x_s, x_teach, xs_cached, hw56, hw112, hw224 = zip(*batch)
    out: dict[str, Any] = {
        "x_s": torch.stack(x_s, dim=0),
        "xs_cached": list(xs_cached),
        "x_teach_opt": list(x_teach),
        "hw56": list(hw56),
        "hw112": list(hw112),
        "hw224": list(hw224),
    }
    if all(t is not None for t in x_teach):
        out["x_teach"] = torch.stack(x_teach, dim=0)
    return out


def apply_multiscale_crop(
    rgb: np.ndarray,
    rng: random.Random,
    scale_range: tuple[float, float] = (0.55, 0.85),
) -> np.ndarray:
    """Deterministic multi-scale random crop (`scale in [0.55, 0.85]`) before letterbox resize."""
    h, w = rgb.shape[:2]
    if h < 8 or w < 8:
        return rgb
    sc = rng.uniform(float(scale_range[0]), float(scale_range[1]))
    ch = max(4, min(h, int(round(h * sc))))
    cw = max(4, min(w, int(round(w * sc))))
    y0 = rng.randint(0, max(0, h - ch))
    x0 = rng.randint(0, max(0, w - cw))
    return np.ascontiguousarray(rgb[y0 : y0 + ch, x0 : x0 + cw])


class GroundingZipDataset(_PIDSafeZipDataset):
    """Multi-worker CPU prefetch dataset for Phase 2 (`grounding`) with deterministic multi-scale crop support."""

    def __init__(
        self,
        zip_path: str | Path | MultiZipUnlabeledPool,
        items: list[tuple[Any, list[str]]],
        img_size: int = 896,
        teacher_resolution: int = 1008,
        teacher_cache_dir: str | Path = "",
        multiscale_crop_prob: float = 0.25,
        seed: int = 42,
    ):
        super().__init__(zip_path)
        self.items = items
        self.img_size = int(img_size)
        self.teacher_resolution = int(teacher_resolution)
        self.teacher_cache = TeacherTrunkCache(teacher_cache_dir)
        self.multiscale_crop_prob = max(0.0, min(1.0, float(multiscale_crop_prob)))
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        rel_p, cand_p = self.items[idx]
        rgb = self._read_rgb(rel_p)
        item_rng = random.Random((self.seed * 1000003) + int(idx) * 9176 + 17)
        is_cropped = (self.multiscale_crop_prob > 0.0) and (item_rng.random() < self.multiscale_crop_prob)
        if is_cropped:
            rgb = apply_multiscale_crop(rgb, item_rng, scale_range=(0.55, 0.85))
            xs_cached = None
        else:
            xs_cached = self.teacher_cache.get(self._cache_id(rel_p))
        x_s, (nh, nw), _ = preprocess_letterbox(rgb, img_size=self.img_size)
        if xs_cached is None:
            lb_rgb, _, _ = letterbox_rgb(rgb, img_size=self.img_size)
            x_teach: torch.Tensor | None = preprocess_teacher_letterbox(lb_rgb, resolution=self.teacher_resolution)
        else:
            x_teach = None
        hw56 = (max(2, round(nh / 16.0)), max(2, round(nw / 16.0)))
        hw112 = (max(2, round(nh / 8.0)), max(2, round(nw / 8.0)))
        hw224 = (max(2, round(nh / 4.0)), max(2, round(nw / 4.0)))
        return x_s, x_teach, xs_cached, hw56, hw112, hw224, cand_p, is_cropped


def _collate_grounding(batch: list[tuple[Any, ...]]) -> dict[str, Any]:
    cols = list(zip(*batch))
    x_s, x_teach, xs_cached, hw56, hw112, hw224, cand_ps = cols[:7]
    is_cropped = [bool(c) for c in cols[7]] if len(cols) >= 8 else [False] * len(x_s)
    out: dict[str, Any] = {
        "x_s": torch.stack(x_s, dim=0),
        "xs_cached": list(xs_cached),
        "x_teach_opt": list(x_teach),
        "hw56": list(hw56),
        "hw112": list(hw112),
        "hw224": list(hw224),
        "cand_ps": [list(cp) for cp in cand_ps],
        "is_cropped": is_cropped,
    }
    if all(t is not None for t in x_teach):
        out["x_teach"] = torch.stack(x_teach, dim=0)
    return out


def _make_dataloader(
    dataset: Dataset,
    batch_size: int,
    num_workers: int,
    device: str,
    collate_fn,
) -> DataLoader:
    nw = max(0, int(num_workers))
    kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "shuffle": False,
        "drop_last": False,
        "num_workers": nw,
        "pin_memory": str(device).startswith("cuda"),
        "collate_fn": collate_fn,
    }
    if nw > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    return DataLoader(dataset, **kwargs)


def valid_feature_kd_loss(
    s_map: torch.Tensor,
    t_map: torch.Tensor,
    valid_hw: list[tuple[int, int]] | None = None,
    raw_weight: float = 0.5,
    pad_weight: float = 0.25,
) -> torch.Tensor:
    """Vectorized masked LN-MSE + Cosine + Raw MSE + `0.5x` Spatial Grad KD with configurable `pad_weight`.

    Use `pad_weight=0.25` on global-attention maps (`fpn2`, `s_fused`, `emb2`) so letterbox border tokens stay
    anchored to the teacher (preventing frozen DETR attention poisoning when `use_padding_mask=False`), and
    `pad_weight=0.10` on conv pyramid maps (`fpn1`, `fpn0`, `hr1`, `hr0`) for clean GroupNorm border statistics.
    """
    b, c_dim, h, w = s_map.shape
    s_f = s_map.float()
    t_res = F.interpolate(t_map.float(), size=(h, w), mode="bilinear", align_corners=False)

    if valid_hw is not None:
        w_mask = torch.full((b, h, w, 1), float(pad_weight), device=s_map.device, dtype=torch.float32)
        for bi, (vh, vw) in enumerate(valid_hw):
            vh_c = max(1, min(h, int(vh)))
            vw_c = max(1, min(w, int(vw)))
            w_mask[bi, :vh_c, :vw_c, :] = 1.0
    else:
        w_mask = torch.ones((b, h, w, 1), device=s_map.device, dtype=torch.float32)

    w_pix = w_mask.sum().clamp(min=1e-6)
    w_elem = w_pix * float(c_dim)

    s_bhwc = s_f.permute(0, 2, 3, 1)
    t_bhwc = t_res.permute(0, 2, 3, 1)

    cos_map = 1.0 - F.cosine_similarity(s_bhwc, t_bhwc, dim=-1, eps=1e-6)
    cos = (cos_map * w_mask.squeeze(-1)).sum() / w_pix
    raw_mse = (((s_bhwc - t_bhwc) ** 2) * w_mask).sum() / w_elem

    s_ln = F.layer_norm(s_bhwc, (c_dim,))
    t_ln = F.layer_norm(t_bhwc, (c_dim,))
    ln_mse = (((s_ln - t_ln) ** 2) * w_mask).sum() / w_elem

    if w > 1:
        gx_s = s_ln[:, :, 1:, :] - s_ln[:, :, :-1, :]
        gx_t = t_ln[:, :, 1:, :] - t_ln[:, :, :-1, :]
        wx = w_mask[:, :, 1:, :]
        grad_x = (((gx_s - gx_t) ** 2) * wx).sum() / (wx.sum().clamp(min=1e-6) * float(c_dim))
    else:
        grad_x = torch.tensor(0.0, device=s_map.device)

    if h > 1:
        gy_s = s_ln[:, 1:, :, :] - s_ln[:, :-1, :, :]
        gy_t = t_ln[:, 1:, :, :] - t_ln[:, :-1, :, :]
        wy = w_mask[:, 1:, :, :]
        grad_y = (((gy_s - gy_t) ** 2) * wy).sum() / (wy.sum().clamp(min=1e-6) * float(c_dim))
    else:
        grad_y = torch.tensor(0.0, device=s_map.device)

    return ln_mse + 0.35 * cos + raw_weight * raw_mse + 0.5 * (grad_x + grad_y)


def valid_raw_embed_loss(
    s_emb: torch.Tensor,
    t_emb: torch.Tensor,
    valid_hw: list[tuple[int, int]],
) -> torch.Tensor:
    """Raw scale+direction KD on `256`-ch `instance_embeds` (`q · instance_embeds` requires exact unnormalized scale & offset)."""
    b, _, h, w = s_emb.shape
    t_res = F.interpolate(t_emb.float(), size=(h, w), mode="bilinear", align_corners=False)
    total = torch.tensor(0.0, device=s_emb.device)
    for bi in range(b):
        vh = max(2, min(h, int(valid_hw[bi][0])))
        vw = max(2, min(w, int(valid_hw[bi][1])))
        sv = s_emb[bi, :, :vh, :vw].float()
        tv = t_res[bi, :, :vh, :vw]
        cos = 1.0 - F.cosine_similarity(sv, tv, dim=0, eps=1e-6).mean()
        total = total + (F.mse_loss(sv, tv) + 0.25 * cos)
    return total / float(max(1, b))


def forward_seg_with_embeds(
    seg_head: torch.nn.Module,
    backbone_feats: list[torch.Tensor],
    obj_queries: torch.Tensor,
    image_ids: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    prompt: torch.Tensor,
    prompt_mask: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Run `UniversalSegmentationHead` and also return intermediate `256`-ch `instance_embeds`."""
    ehs = encoder_hidden_states
    if seg_head.cross_attend_prompt is not None:
        tgt2 = seg_head.cross_attn_norm(ehs)
        tgt2 = seg_head.cross_attend_prompt(query=tgt2, key=prompt, value=prompt, key_padding_mask=prompt_mask)[0]
        ehs = tgt2 + ehs
    pixel_embed = seg_head._embed_pixels(backbone_feats=backbone_feats, image_ids=image_ids, encoder_hidden_states=ehs)
    inst_emb = seg_head.instance_seg_head(pixel_embed)
    mask_pred = seg_head.mask_predictor(obj_queries, inst_emb) if seg_head.aux_masks else seg_head.mask_predictor(obj_queries[-1], inst_emb)
    return {
        "pred_masks": mask_pred,
        "semantic_seg": seg_head.semantic_seg_head(pixel_embed),
        "instance_embeds": inst_emb,
    }


def _infer_text_ckpt_arch(text_ckpt: str | Path, fallback_student_ckpt: str | Path = "") -> tuple[int, int, int]:
    """Infer `(text_rank, text_layers, text_loops)` from a standalone SVD text checkpoint (or student warmstart ckpt)."""
    p = Path(text_ckpt) if str(text_ckpt).strip() else None
    if p is not None and p.is_file():
        raw = torch.load(str(p), map_location="cpu", weights_only=True)
        sd = raw.get("state_dict", raw) if isinstance(raw, dict) else {}
        rank = int(sd["emb_u.weight"].shape[1]) if "emb_u.weight" in sd else 192
        layer_ids = [int(k.split(".")[2]) for k in sd if k.startswith("transformer.resblocks.") and k.split(".")[2].isdigit()]
        layers = (max(layer_ids) + 1) if layer_ids else 12
        loops = int(sd["loop_embed"].shape[0]) if ("loop_embed" in sd and sd["loop_embed"].ndim >= 1) else 1
        return rank, layers, loops

    ws_p = Path(fallback_student_ckpt) if str(fallback_student_ckpt).strip() else None
    if ws_p is not None and ws_p.is_file():
        ck_ws = torch.load(str(ws_p), map_location="cpu", weights_only=False)
        ws_sd = ck_ws.get("state_dict", ck_ws) if isinstance(ck_ws, dict) else {}
        rank = int(ws_sd["text_encoder.emb_u.weight"].shape[1]) if "text_encoder.emb_u.weight" in ws_sd else int(ck_ws.get("text_rank", 192))
        txt_ids = {int(k.split(".")[3]) for k in ws_sd if k.startswith("text_encoder.transformer.resblocks.") and k.split(".")[3].isdigit()}
        layers = len(txt_ids) if txt_ids else int(ck_ws.get("text_layers", 12))
        loops = (
            int(ws_sd["text_encoder.loop_embed"].shape[0])
            if ("text_encoder.loop_embed" in ws_sd and ws_sd["text_encoder.loop_embed"] is not None)
            else int(ck_ws.get("text_loops", 1))
        )
        return rank, layers, loops
    return 192, 12, 1


def prepare_frozen_sam3_teacher(sam3: torch.nn.Module) -> torch.nn.Module:
    """Freeze `sam3` teacher in eval mode, disable teacher mask post-processing, and attach fastpath patches."""
    sam3.eval()
    for p in sam3.parameters():
        p.requires_grad_(False)
    inst_pred = getattr(sam3, "inst_interactive_predictor", None)
    transforms = getattr(inst_pred, "_transforms", None) if inst_pred is not None else None
    if transforms is not None:
        transforms.max_hole_area = 0.0
        transforms.max_sprinkle_area = 0.0
    _patch_decoder_layers_on_module(sam3)
    return sam3


def _select_strided_layer_indices(n_target: int, n_source: int) -> list[int]:
    """Select `n_target` strictly increasing layer indices from `0..n_source-1`, always ending at `n_source-1`."""
    t = max(1, int(n_target))
    s = max(1, int(n_source))
    if t >= s:
        return list(range(s))
    return [((i + 1) * s) // t - 1 for i in range(t)]


def _remap_detr_layer_state_dict(
    src_sd: Mapping[str, torch.Tensor],
    dst_sd: Mapping[str, torch.Tensor],
    prefix: str = "",
) -> dict[str, torch.Tensor]:
    """Copy `encoder.layers.*` and `decoder.layers.*` using final-anchored strided layer selection when depths differ."""
    enc_pref = f"{prefix}encoder.layers."
    dec_pref = f"{prefix}decoder.layers."
    src_enc_n = len({int(k[len(enc_pref):].split(".", 1)[0]) for k in src_sd if k.startswith(enc_pref) and k[len(enc_pref):].split(".", 1)[0].isdigit()})
    dst_enc_n = len({int(k[len(enc_pref):].split(".", 1)[0]) for k in dst_sd if k.startswith(enc_pref) and k[len(enc_pref):].split(".", 1)[0].isdigit()})
    src_dec_n = len({int(k[len(dec_pref):].split(".", 1)[0]) for k in src_sd if k.startswith(dec_pref) and k[len(dec_pref):].split(".", 1)[0].isdigit()})
    dst_dec_n = len({int(k[len(dec_pref):].split(".", 1)[0]) for k in dst_sd if k.startswith(dec_pref) and k[len(dec_pref):].split(".", 1)[0].isdigit()})

    enc_map = {dst_i: src_i for dst_i, src_i in enumerate(_select_strided_layer_indices(dst_enc_n, src_enc_n))} if (src_enc_n and dst_enc_n) else {}
    dec_map = {dst_i: src_i for dst_i, src_i in enumerate(_select_strided_layer_indices(dst_dec_n, src_dec_n))} if (src_dec_n and dst_dec_n) else {}

    out: dict[str, torch.Tensor] = {}
    for k, dst_v in dst_sd.items():
        src_k = k
        if k.startswith(enc_pref):
            rest = k[len(enc_pref):]
            lid_s, tail = rest.split(".", 1)
            if lid_s.isdigit() and int(lid_s) in enc_map:
                src_k = f"{enc_pref}{enc_map[int(lid_s)]}.{tail}"
        elif k.startswith(dec_pref):
            rest = k[len(dec_pref):]
            lid_s, tail = rest.split(".", 1)
            if lid_s.isdigit() and int(lid_s) in dec_map:
                src_k = f"{dec_pref}{dec_map[int(lid_s)]}.{tail}"
        if src_k in src_sd and tuple(src_sd[src_k].shape) == tuple(dst_v.shape):
            sv = src_sd[src_k]
            out[k] = sv.to(dtype=dst_v.dtype) if sv.is_floating_point() else sv
    return out


def copy_sam3_pretrained_heads(
    model: SAM3StudentModel,
    sam3: torch.nn.Module,
    text_ckpt: str | Path,
    args: argparse.Namespace | None = None,
) -> None:
    """Populate `grounding_head` (including `UniversalSegmentationHead`), interactive heads, and compact text tower."""
    gh = model.grounding_head
    gh_tr_sd = gh.transformer.state_dict()
    gh.transformer.load_state_dict(_remap_detr_layer_state_dict(sam3.transformer.state_dict(), gh_tr_sd, prefix=""), strict=True)
    gh.dot_prod_scoring.load_state_dict(sam3.dot_prod_scoring.state_dict(), strict=True)
    gh_geo_sd = gh.geometry_encoder.state_dict()
    geo_sd = {
        k: v
        for k, v in sam3.geometry_encoder.state_dict().items()
        if not k.startswith("mask_encoder.") and k in gh_geo_sd and v.shape == gh_geo_sd[k].shape
    }
    gh.geometry_encoder.load_state_dict(geo_sd, strict=True)
    gh_seg_sd = gh.segmentation_head.state_dict()
    seg_sd = {k: v for k, v in sam3.segmentation_head.state_dict().items() if k in gh_seg_sd and v.shape == gh_seg_sd[k].shape}
    gh.segmentation_head.load_state_dict(seg_sd, strict=True)

    model.prompt_encoder.load_state_dict(sam3.inst_interactive_predictor.model.sam_prompt_encoder.state_dict(), strict=True)
    model.mask_decoder.load_state_dict(sam3.inst_interactive_predictor.model.sam_mask_decoder.state_dict(), strict=True)
    model.prompt_encoder.image_embedding_size = (model.grid_size, model.grid_size)
    model.prompt_encoder.input_image_size = (model.img_size, model.img_size)
    model.prompt_encoder.mask_input_size = (4 * model.grid_size, 4 * model.grid_size)
    dms = bool(getattr(args, "dynamic_multimask_stability", False))
    model.dynamic_multimask_stability = dms
    model.mask_decoder.dynamic_multimask_via_stability = dms

    txt_p = Path(text_ckpt) if str(text_ckpt).strip() else None
    if txt_p is not None and txt_p.is_file():
        raw_txt = torch.load(str(txt_p), map_location="cpu", weights_only=True)
        txt_sd = raw_txt.get("state_dict", raw_txt) if isinstance(raw_txt, dict) and "state_dict" in raw_txt else raw_txt
        model.text_encoder.load_state_dict(txt_sd, strict=True)
    elif not bool(getattr(args, "warmstart_student_ckpt", "")):
        raise FileNotFoundError(f"Missing --text_ckpt: {text_ckpt}")


def warmstart_from_student_ckpt(
    model: SAM3StudentModel,
    warmstart_ckpt: str | Path,
) -> dict[str, int]:
    """Warm-start `model` (e.g. `SharedLite` / `SharedGlobal` at `1024^2`) from an existing `SAM3StudentModel` checkpoint."""
    ws_p = Path(warmstart_ckpt)
    if not ws_p.is_file():
        raise FileNotFoundError(f"Missing --warmstart_student_ckpt: {ws_p}")
    ck_ws = torch.load(str(ws_p), map_location="cpu", weights_only=False)
    ws_sd = ck_ws.get("state_dict", ck_ws) if isinstance(ck_ws, dict) else {}

    ws_txt_ids = {int(k.split(".")[3]) for k in ws_sd if k.startswith("text_encoder.transformer.resblocks.") and k.split(".")[3].isdigit()}
    ws_t_layers = len(ws_txt_ids) if ws_txt_ids else int(ck_ws.get("text_layers", -1) if isinstance(ck_ws, dict) else -1)
    ws_t_rank = (
        int(ws_sd["text_encoder.emb_u.weight"].shape[1])
        if "text_encoder.emb_u.weight" in ws_sd
        else int(ck_ws.get("text_rank", -1) if isinstance(ck_ws, dict) else -1)
    )
    ws_t_loops = (
        int(ws_sd["text_encoder.loop_embed"].shape[0])
        if ("text_encoder.loop_embed" in ws_sd and ws_sd["text_encoder.loop_embed"] is not None)
        else int(ck_ws.get("text_loops", 1) if isinstance(ck_ws, dict) else 1)
    )
    copy_text = (ws_t_rank, ws_t_layers, ws_t_loops) == (model.text_rank, model.text_layers, model.text_loops)

    cur_sd = model.state_dict()
    matched_sd: dict[str, torch.Tensor] = {}
    counts: dict[str, int] = {}
    remapped_tr = _remap_detr_layer_state_dict(ws_sd, cur_sd, prefix="grounding_head.transformer.")
    for k, v in ws_sd.items():
        if k.startswith("text_encoder.") and not copy_text:
            continue
        if k.startswith("grounding_head.transformer."):
            continue
        if k in cur_sd and tuple(v.shape) == tuple(cur_sd[k].shape):
            matched_sd[k] = v.to(dtype=cur_sd[k].dtype) if v.is_floating_point() else v
            top_prefix = k.split(".", 1)[0]
            counts[top_prefix] = counts.get(top_prefix, 0) + 1
    for k, v in remapped_tr.items():
        if k.startswith("grounding_head.transformer."):
            matched_sd[k] = v
            counts["grounding_head"] = counts.get("grounding_head", 0) + 1

    model.load_state_dict(matched_sd, strict=False)
    model.prompt_encoder.image_embedding_size = (model.grid_size, model.grid_size)
    model.prompt_encoder.input_image_size = (model.img_size, model.img_size)
    model.prompt_encoder.mask_input_size = (4 * model.grid_size, 4 * model.grid_size)
    if isinstance(ck_ws, dict):
        dms = bool(ck_ws.get("dynamic_multimask_stability", model.dynamic_multimask_stability))
        model.dynamic_multimask_stability = dms
        model.mask_decoder.dynamic_multimask_via_stability = dms
    model._locked_shared_stem = True  # type: ignore[attr-defined]
    print(f"Warm-started student ({sum(counts.values())}/{len(cur_sd)} tensors: {counts}) from {ws_p}", flush=True)
    return counts


def enable_frozen_detr_act_ckpt(gh: torch.nn.Module) -> None:
    """Enable SAM 3's built-in encoder/decoder activation checkpointing (`7x` lower VRAM) while keeping
    weights frozen, all Dropout rates `0.0`, and `dac = False` (no 400-query O2M duplication).
    """
    for p in gh.transformer.parameters():
        p.requires_grad_(False)
    for m in gh.transformer.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
        if hasattr(m, "dropout") and isinstance(getattr(m, "dropout"), float):
            m.dropout = 0.0
    gh.transformer.decoder.dac = False
    gh.transformer.train()


def init_vision_trunk(model: SAM3StudentModel, data_dir: Path, warmstart_v2_ckpt: str = "") -> None:
    """Initialize `VisionTrunk` from `v2` warmstart (optional), `efficientvit_sam_l1.pt`, or `convnext_base_w_laion2b.pt`."""
    if warmstart_v2_ckpt and Path(warmstart_v2_ckpt).exists():
        ck_raw = torch.load(warmstart_v2_ckpt, map_location="cpu", weights_only=False)
        ck_v2 = ck_raw["state_dict"]
        body_sd = {k[len("image_encoder.backbone."):]: v for k, v in ck_v2.items() if k.startswith("image_encoder.backbone.")}
        model.trunk.body.load_state_dict(body_sd, strict=True)
        cur_neck_sd = model.neck.state_dict()
        neck_sd = {
            k[len("neck."):]: v
            for k, v in ck_v2.items()
            if k.startswith("neck.")
            and k[len("neck."):] in cur_neck_sd
            and tuple(v.shape) == tuple(cur_neck_sd[k[len("neck."):]].shape)
        }
        model.neck.load_state_dict(neck_sd, strict=False)
        pe_sd = {k[len("prompt_encoder."):]: v for k, v in ck_v2.items() if k.startswith("prompt_encoder.")}
        md_sd = {k[len("mask_decoder."):]: v for k, v in ck_v2.items() if k.startswith("mask_decoder.")}
        if pe_sd and md_sd:
            model.prompt_encoder.load_state_dict(pe_sd, strict=True)
            model.mask_decoder.load_state_dict(md_sd, strict=True)
            model.prompt_encoder.image_embedding_size = (model.grid_size, model.grid_size)
            model.prompt_encoder.input_image_size = (model.img_size, model.img_size)
            model.prompt_encoder.mask_input_size = (4 * model.grid_size, 4 * model.grid_size)
            dms = bool(ck_raw.get("dynamic_multimask_stability", False))
            model.dynamic_multimask_stability = dms
            model.mask_decoder.dynamic_multimask_via_stability = dms
        print(f"Warm-started VisionTrunk + neck ({len(neck_sd)} tensors) + interactive decoder from {warmstart_v2_ckpt}", flush=True)
        return

    if model.backbone_name == "efficientvit_l1":
        raw = torch.load(data_dir / "checkpoints" / "efficientvit_sam_l1.pt", map_location="cpu", weights_only=False)
        sd = raw.get("state_dict", raw)
        body_sd = {k[len("image_encoder.backbone."):]: v for k, v in sd.items() if k.startswith("image_encoder.backbone.")}
        model.trunk.body.load_state_dict(body_sd, strict=True)
        print("Initialized EfficientViT-L1 trunk from efficientvit_sam_l1.pt", flush=True)
    elif model.backbone_name == "convnext_base_w":
        cn_path = data_dir / "checkpoints" / "convnext_base_w_laion2b.pt"
        if not cn_path.exists():
            raise FileNotFoundError(f"Missing cached OpenCLIP ConvNeXt trunk: {cn_path}")
        sd = torch.load(cn_path, map_location="cpu", weights_only=False)
        model.trunk.body.load_state_dict(sd, strict=True)
        print(f"Initialized OpenCLIP ConvNeXt-Base trunk from {cn_path}", flush=True)


class _BNCalibZipDataset(_PIDSafeZipDataset):
    """Lightweight student-only `(x_s)` dataset for post-training exact cumulative `BatchNorm` recalibration."""

    def __init__(self, zip_path: str | Path | MultiZipUnlabeledPool, imgs: list[Any], img_size: int = 896):
        super().__init__(zip_path)
        self.imgs = imgs
        self.img_size = int(img_size)

    def __len__(self) -> int:
        return len(self.imgs)

    def __getitem__(self, idx: int) -> torch.Tensor:
        rgb = self._read_rgb(self.imgs[idx % len(self.imgs)])
        x_s, _, _ = preprocess_letterbox(rgb, img_size=self.img_size)
        return x_s


def _extract_student_batch_tensor(batch: Any) -> torch.Tensor:
    if isinstance(batch, torch.Tensor):
        return batch
    if isinstance(batch, dict):
        return batch["x_s"] if "x_s" in batch else next(v for v in batch.values() if isinstance(v, torch.Tensor))
    if isinstance(batch, tuple | list):
        return batch[0]
    raise TypeError(f"Unsupported batch type for BN recalibration: {type(batch)!r}")


def recalibrate_bn_stats(
    model: torch.nn.Module,
    loader: Any,
    device: str,
    max_batches: int = 32,
) -> int:
    """Recompute exact cumulative (`momentum=None`) `BatchNorm` running stats in FP32 and sync across DDP ranks."""
    target = getattr(model, "trunk", model)
    bn_mods = [
        m for m in target.modules()
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm) and m.track_running_stats
    ]
    if not bn_mods or max_batches <= 0:
        return 0

    is_dist = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    rank = dist.get_rank() if is_dist else 0
    n_seen = 0

    if rank == 0:
        was_training = {m: m.training for m in target.modules()}
        had_freeze = hasattr(target, "_freeze_bn")
        prev_freeze = bool(getattr(target, "_freeze_bn", False))
        orig_momenta = {m: m.momentum for m in bn_mods}
        saved_stats = [
            (
                m.running_mean.detach().clone() if m.running_mean is not None else None,
                m.running_var.detach().clone() if m.running_var is not None else None,
                m.num_batches_tracked.detach().clone() if m.num_batches_tracked is not None else None,
            )
            for m in bn_mods
        ]
        try:
            if had_freeze:
                target._freeze_bn = False
            # Keep non-BN layers (e.g. DropPath / Dropout) in eval mode while enabling exact cumulative BN updates
            target.eval()
            for m in bn_mods:
                m.reset_running_stats()
                m.momentum = None
                m.train(True)

            with torch.no_grad(), _fp32_ctx(device):
                for bi, batch in enumerate(loader):
                    if bi >= max_batches:
                        break
                    x = _extract_student_batch_tensor(batch).to(device).float()
                    target(x)
                    n_seen += 1

            if n_seen == 0:
                for m, (rm, rv, nbt) in zip(bn_mods, saved_stats):
                    if rm is not None and m.running_mean is not None:
                        m.running_mean.copy_(rm)
                    if rv is not None and m.running_var is not None:
                        m.running_var.copy_(rv)
                    if nbt is not None and m.num_batches_tracked is not None:
                        m.num_batches_tracked.copy_(nbt)
        finally:
            for m, mom in orig_momenta.items():
                m.momentum = mom
            for m, mode in was_training.items():
                torch.nn.Module.train(m, mode)
            if had_freeze:
                target._freeze_bn = prev_freeze

    if is_dist:
        cnt_t = torch.tensor([n_seen], dtype=torch.int32, device=device)
        dist.broadcast(cnt_t, src=0)
        n_seen = int(cnt_t.item())
        for m in bn_mods:
            for buf in (m.running_mean, m.running_var, m.num_batches_tracked):
                if buf is not None:
                    if buf.device != torch.device(device):
                        tmp = buf.data.to(device)
                        dist.broadcast(tmp, src=0)
                        buf.data.copy_(tmp.to(buf.device))
                    else:
                        dist.broadcast(buf.data, src=0)
    return n_seen


def save_student_ckpt(model: SAM3StudentModel, out_path: str | Path, extra_meta: dict | None = None) -> None:
    bf16_sd = {
        k: (v.detach().to(torch.bfloat16).cpu() if (v.is_floating_point() and v.ndim >= 2) else v.detach().cpu())
        for k, v in model.state_dict().items()
    }
    tr = getattr(getattr(model, "grounding_head", None), "transformer", None)
    enc_l = getattr(getattr(tr, "encoder", None), "layers", None)
    dec_l = getattr(getattr(tr, "decoder", None), "layers", None)
    te = getattr(model, "text_encoder", None)
    te_res = getattr(getattr(te, "transformer", None), "resblocks", None)

    num_enc_layers = (
        len(enc_l)
        if isinstance(enc_l, (list, tuple, torch.nn.ModuleList))
        else int(getattr(model, "num_enc_layers", 6))
    )
    num_dec_layers = (
        len(dec_l)
        if isinstance(dec_l, (list, tuple, torch.nn.ModuleList))
        else int(getattr(model, "num_dec_layers", 6))
    )
    text_rank = int(getattr(te, "rank", getattr(model, "text_rank", 192)))
    text_layers = (
        len(te_res)
        if isinstance(te_res, (list, tuple, torch.nn.ModuleList))
        else int(getattr(te, "num_layers", getattr(model, "text_layers", 12)))
    )
    text_loops = int(getattr(te, "num_loops", getattr(model, "text_loops", 1)))

    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "arch": "SAM3StudentModel",
        "backbone_name": model.backbone_name,
        "neck_variant": getattr(model, "neck_variant", "dual"),
        "img_size": int(model.img_size),
        "num_enc_layers": num_enc_layers,
        "num_dec_layers": num_dec_layers,
        "text_rank": text_rank,
        "text_layers": text_layers,
        "text_loops": text_loops,
        "pixel_decoder_stages": int(getattr(model, "pixel_decoder_stages", 3)),
        "use_padding_mask": bool(model.use_padding_mask),
        "dynamic_multimask_stability": bool(getattr(model, "dynamic_multimask_stability", False)),
        "state_dict": bf16_sd,
    }
    if bool(getattr(model, "_locked_shared_stem", False)):
        payload["warmstarted_shared_stem"] = True
    if extra_meta:
        payload.update(extra_meta)
    torch.save(payload, p)
    print(f"Saved BF16 student checkpoint to {p}", flush=True)


def _get_seg_cal_neck_modules(model: SAM3StudentModel, args: argparse.Namespace) -> list[torch.nn.Module]:
    """Select trainable high-res neck modules for `--only_seg_head` / `--only_concept_highres`.

    When `neck_variant in ("shared_lite", "shared_global")` and the shared interactive stem was warm-started
    (`--warmstart_v2_ckpt`, `--warmstart_student_ckpt`, or persisted `warmstarted_shared_stem`), train only
    `concept_proj_modules()` (`[cfpn1_proj, cfpn0_proj]`, 99.3K params) so interactive heads stay 100% locked.
    """
    has_warm_stem = (
        bool(getattr(args, "warmstart_v2_ckpt", ""))
        or bool(getattr(args, "warmstart_student_ckpt", ""))
        or bool(getattr(model, "_locked_shared_stem", False))
    )
    if getattr(model, "neck_variant", "dual") in ("shared_lite", "shared_global") and has_warm_stem:
        return list(model.neck.concept_proj_modules())
    return list(model.neck.concept_highres_modules())


def _should_tune_text_encoder(args: argparse.Namespace, model: SAM3StudentModel) -> bool:
    """Default `tune_text_encoder` to `True` when `model.text_layers < 12` unless explicitly overridden."""
    val = getattr(args, "tune_text_encoder", None)
    if val is None:
        return int(getattr(model, "text_layers", 12)) < 12
    return bool(val)


def setup_text_encoder_tuning(model: SAM3StudentModel) -> list[torch.nn.Parameter]:
    """Unfreeze `model.text_encoder` while keeping the `49,408`-token orthogonal SVD basis `emb_u` fixed."""
    te = model.text_encoder
    te.train()
    for sub in te.modules():
        if isinstance(sub, torch.nn.Dropout):
            sub.p = 0.0
    params: list[torch.nn.Parameter] = []
    for name, p in te.named_parameters():
        if name.startswith("emb_u."):
            p.requires_grad_(False)
        else:
            p.requires_grad_(True)
            params.append(p)
    model._visual_text_cache = None
    return params


def _get_interactive_modules(model: SAM3StudentModel) -> list[torch.nn.Module]:
    """Return interactive-only trainable modules (`0.00%` grounding drift) for both `dual` and `shared_lite` necks."""
    return [*model.neck.interactive_modules(), model.prompt_encoder, model.mask_decoder]


def get_readout_modules(model: SAM3StudentModel) -> list[torch.nn.Module]:
    """Return DETR presence + dot-product readout modules (`~1.31M` params) for `--tune_readout`."""
    gh = model.grounding_head
    dec = gh.transformer.decoder
    return [
        m
        for m in (
            getattr(dec, "presence_token", None),
            getattr(dec, "presence_token_out_norm", None),
            getattr(dec, "presence_token_head", None),
            getattr(gh, "dot_prod_scoring", None),
        )
        if m is not None
    ]


def setup_readout_tuning(model: SAM3StudentModel) -> tuple[list[torch.nn.Parameter], list[torch.Tensor]]:
    """Unfreeze DETR readout modules (`0.0` dropout) and snapshot `theta_init` for L2 anchor regularization."""
    readout_params: list[torch.nn.Parameter] = []
    seen_ids: set[int] = set()
    for mod in get_readout_modules(model):
        for sub in mod.modules():
            if isinstance(sub, torch.nn.Dropout):
                sub.p = 0.0
        for p in mod.parameters():
            if id(p) not in seen_ids:
                seen_ids.add(id(p))
                p.requires_grad_(True)
                readout_params.append(p)
    theta_init = [p.detach().float().clone() for p in readout_params]
    return readout_params, theta_init


def setup_detr_tuning(
    model: SAM3StudentModel,
    exclude_params: list[torch.nn.Parameter] | None = None,
) -> tuple[list[torch.nn.Parameter], list[torch.Tensor]]:
    """Unfreeze `grounding_head.transformer` (`0.0` dropout, `dac=False`, `use_act_checkpoint=True`) with L2 anchor snapshot."""
    gh = model.grounding_head
    for m in gh.transformer.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
        if hasattr(m, "dropout") and isinstance(getattr(m, "dropout"), float):
            m.dropout = 0.0
    gh.transformer.decoder.dac = False
    gh.transformer.train()
    seen_ids: set[int] = {id(p) for p in (exclude_params or [])}
    detr_params: list[torch.nn.Parameter] = []
    for p in gh.transformer.parameters():
        if id(p) not in seen_ids:
            seen_ids.add(id(p))
            p.requires_grad_(True)
            detr_params.append(p)
    for p in (exclude_params or []):
        p.requires_grad_(True)
    theta_init = [p.detach().float().clone() for p in detr_params]
    return detr_params, theta_init


def setup_box_geometry_tuning(model: SAM3StudentModel) -> tuple[list[torch.nn.Parameter], list[torch.Tensor]]:
    """Unfreeze ONLY box/point submodules of `geometry_encoder` (never called on text prompts -> 0.00% text drift)."""
    geo = model.grounding_head.geometry_encoder
    box_mods = [
        getattr(geo, name, None)
        for name in (
            "boxes_pool_project",
            "boxes_direct_project",
            "boxes_pos_enc_project",
            "points_pool_project",
            "points_direct_project",
            "points_pos_enc_project",
            "label_embed",
        )
    ]
    params: list[torch.nn.Parameter] = []
    seen_ids: set[int] = set()
    for mod in box_mods:
        if mod is None:
            continue
        mod.train()
        for sub in mod.modules():
            if isinstance(sub, torch.nn.Dropout):
                sub.p = 0.0
        for p in mod.parameters():
            if id(p) not in seen_ids:
                seen_ids.add(id(p))
                p.requires_grad_(True)
                params.append(p)
    theta_init = [p.detach().float().clone() for p in params]
    return params, theta_init


def compute_readout_anchor_loss(
    readout_params: list[torch.nn.Parameter],
    theta_init: list[torch.Tensor],
    anchor_w: float = 100.0,
) -> torch.Tensor:
    """Compute `anchor_w * mean((theta - theta_init)**2)` over all tuned readout parameters."""
    if not readout_params or anchor_w <= 0.0:
        dev = readout_params[0].device if readout_params else "cpu"
        return torch.tensor(0.0, device=dev)
    sq_sum = torch.tensor(0.0, device=readout_params[0].device, dtype=torch.float32)
    n_elem = 0
    for p, p0 in zip(readout_params, theta_init):
        ref = p0 if p0.device == p.device else p0.to(device=p.device, dtype=torch.float32)
        sq_sum = sq_sum + (p.float() - ref).pow(2).sum()
        n_elem += p.numel()
    return float(anchor_w) * (sq_sum / float(max(1, n_elem)))


def logit_kd_bce(z_s: torch.Tensor, z_t: torch.Tensor) -> torch.Tensor:
    """50/50 combination of exact probability BCE (`T=1`) and dark-knowledge softened logit BCE (`T=2`)."""
    l1 = F.binary_cross_entropy_with_logits(z_s, torch.sigmoid(z_t))
    l2 = 4.0 * F.binary_cross_entropy_with_logits(0.5 * z_s, torch.sigmoid(0.5 * z_t))
    return 0.5 * (l1 + l2)


def _giou_matrix_np(b1: np.ndarray, b2: np.ndarray) -> np.ndarray:
    """Exact numpy equivalent of `generalized_box_iou(b1, b2)` for `(Q, 4)` vs `(K, 4)` xyxy boxes."""
    lt = np.maximum(b1[:, None, :2], b2[None, :, :2])
    rb = np.minimum(b1[:, None, 2:], b2[None, :, 2:])
    wh = np.maximum(rb - lt, 0.0)
    inter = wh[..., 0] * wh[..., 1]
    a1 = np.maximum(b1[:, 2] - b1[:, 0], 0.0) * np.maximum(b1[:, 3] - b1[:, 1], 0.0)
    a2 = np.maximum(b2[:, 2] - b2[:, 0], 0.0) * np.maximum(b2[:, 3] - b2[:, 1], 0.0)
    union = a1[:, None] + a2[None, :] - inter
    iou = inter / np.maximum(union, 1e-7)
    enc_lt = np.minimum(b1[:, None, :2], b2[None, :, :2])
    enc_rb = np.maximum(b1[:, None, 2:], b2[None, :, 2:])
    enc_wh = np.maximum(enc_rb - enc_lt, 0.0)
    enc_area = enc_wh[..., 0] * enc_wh[..., 1]
    return iou - (enc_area - union) / np.maximum(enc_area, 1e-7)


def smooth_grounding_loss(
    z_pres_s: torch.Tensor,
    z_cond_s: torch.Tensor,
    box_s: torch.Tensor,
    hs_s: torch.Tensor,
    z_pres_t: torch.Tensor,
    z_cond_t: torch.Tensor,
    box_t: torch.Tensor,
    hs_t: torch.Tensor,
    precomputed: dict[str, Any] | None = None,
    return_tensor_score: bool = False,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None, float | torch.Tensor, str]:
    """Cliff-free factorized grounding KD returning `(loss, (s_idx, t_matched, w_norm, pair_iou) | None, max_joint_s, tag)`.

    When `precomputed` is provided (from `batch_smooth_grounding_loss`), runs with zero per-prompt
    CUDA-to-CPU sync stalls (`cand`, Hungarian matching, `w_gate`, `pair_iou`, and branchless `neg_mask` all sync-free).
    """
    from sam3.model.box_ops import generalized_box_iou

    l_pres = 2.0 * logit_kd_bce(z_pres_s, z_pres_t)
    pres_s = z_pres_s.sigmoid()
    cond_s = z_cond_s.sigmoid()
    joint_s = (pres_s * cond_s).clamp(1e-5, 1.0 - 1e-5)

    pres_t = z_pres_t.sigmoid()
    cond_t = z_cond_t.sigmoid()
    joint_t = pres_t * cond_t

    if precomputed is not None:
        tag = precomputed["tag"]
        if tag in ("pos", "soft_pos"):
            cand = torch.as_tensor(precomputed["cand"], device=box_s.device, dtype=torch.long)
            s_idx = torch.as_tensor(precomputed["row_ind"], device=box_s.device, dtype=torch.long)
            t_idx = torch.as_tensor(precomputed["col_ind"], device=box_s.device, dtype=torch.long)
            w_gate: float | torch.Tensor = precomputed["w_gate"]
            tb = box_t[cand]
            ztc = z_cond_t[cand]
        else:
            cand = None
            s_idx = None
            t_idx = None
            w_gate = 0.0
    else:
        cand = torch.nonzero(joint_t > 0.12, as_tuple=False).squeeze(-1)
        if cand.numel() > 32:
            cand = cand[torch.topk(joint_t[cand], k=32).indices]
        pres_t_val = float(pres_t.item())
        if cand.numel() > 0 and pres_t_val > 0.12:
            tb = box_t[cand]
            tc = cond_t[cand]
            ztc = z_cond_t[cand]
            with torch.no_grad():
                cost_l1 = torch.cdist(box_s, tb, p=1)
                cost_giou = -generalized_box_iou(box_s, tb)
                cost_cls = (cond_s.unsqueeze(1) - tc.unsqueeze(0)).abs()
                row_ind, col_ind = linear_sum_assignment((2.0 * cost_l1 + cost_giou + cost_cls).cpu().numpy())
            s_idx = torch.as_tensor(row_ind, device=box_s.device, dtype=torch.long)
            t_idx = torch.as_tensor(col_ind, device=box_s.device, dtype=torch.long)
            w_gate = float(joint_t[cand].max().clamp(0.10, 1.0).item())
            tag = "pos" if w_gate >= 0.30 else "soft_pos"
        elif pres_t_val < 0.12:
            tag = "neg"
            s_idx = None
            t_idx = None
            w_gate = 0.0
        else:
            tag = "ambig"
            s_idx = None
            t_idx = None
            w_gate = 0.0

    if tag in ("pos", "soft_pos") and cand is not None and s_idx is not None and t_idx is not None:
        w_pair = joint_t[cand][t_idx].clamp(0.05, 1.0)
        w_norm = w_pair / w_pair.sum().clamp(min=1e-5)

        l_l1 = ((box_s[s_idx] - tb[t_idx]).abs().sum(dim=-1) * w_norm).sum()
        giou_diag = torch.diag(generalized_box_iou(box_s[s_idx], tb[t_idx]))
        l_giou = ((1.0 - giou_diag) * w_norm).sum()

        # Branchless matched pair IoU + GPU negative suppression (zero `.any()` / `nonzero()` CUDA syncs):
        # Gate positive score KD on matched `pair_iou >= 0.25` (with graceful fallback when all pairs `< 0.25`),
        # and suppress unmatched student queries except those overlapping (`IoU > 0.5`) an unmatched soft teacher box.
        with torch.no_grad():
            bs_m, bt_m = box_s[s_idx], tb[t_idx]
            p_lt = torch.maximum(bs_m[:, :2], bt_m[:, :2])
            p_rb = torch.minimum(bs_m[:, 2:], bt_m[:, 2:])
            p_wh = (p_rb - p_lt).clamp(min=0.0)
            p_inter = p_wh[:, 0] * p_wh[:, 1]
            pa_s = (bs_m[:, 2] - bs_m[:, 0]).clamp(min=0.0) * (bs_m[:, 3] - bs_m[:, 1]).clamp(min=0.0)
            pa_t = (bt_m[:, 2] - bt_m[:, 0]).clamp(min=0.0) * (bt_m[:, 3] - bt_m[:, 1]).clamp(min=0.0)
            pair_iou = p_inter / (pa_s + pa_t - p_inter).clamp(min=1e-6)

            iou_keep = (pair_iou >= 0.25).float()
            w_pos_raw = w_pair * iou_keep
            has_valid_iou = (iou_keep.sum() > 0.5).float()
            w_pos_eff = has_valid_iou * (w_pos_raw / w_pos_raw.sum().clamp(min=1e-5)) + (1.0 - has_valid_iou) * (w_norm * 0.25)

            neg_mask = torch.ones(cond_s.shape[0], dtype=torch.bool, device=box_s.device)
            neg_mask[s_idx] = False
            in_cand = torch.zeros(joint_t.shape[0], dtype=torch.bool, device=box_s.device)
            in_cand[cand] = True
            soft_t = ((joint_t >= 0.05) | (cond_t >= 0.15)) & (~in_cand)
            inter_lt = torch.maximum(box_s[:, None, :2], box_t[None, :, :2])
            inter_rb = torch.minimum(box_s[:, None, 2:], box_t[None, :, 2:])
            inter_wh = (inter_rb - inter_lt).clamp(min=0.0)
            inter = inter_wh[..., 0] * inter_wh[..., 1]
            a1 = (box_s[:, 2] - box_s[:, 0]).clamp(min=0.0) * (box_s[:, 3] - box_s[:, 1]).clamp(min=0.0)
            a2 = (box_t[:, 2] - box_t[:, 0]).clamp(min=0.0) * (box_t[:, 3] - box_t[:, 1]).clamp(min=0.0)
            iou_mat = inter / (a1[:, None] + a2[None, :] - inter).clamp(min=1e-6)
            max_soft_iou = (iou_mat * soft_t.unsqueeze(0).float()).max(dim=1).values
            neg_mask = neg_mask & (max_soft_iou <= 0.5)

        # Per-matched-query conditional logit KD (T=1 + T=2), gated on `pair_iou >= 0.25`
        zs_m, zt_m = z_cond_s[s_idx], ztc[t_idx]
        lp_vec = 0.5 * (
            F.binary_cross_entropy_with_logits(zs_m, torch.sigmoid(zt_m), reduction="none")
            + 4.0 * F.binary_cross_entropy_with_logits(0.5 * zs_m, torch.sigmoid(0.5 * zt_m), reduction="none")
        )
        l_pos = (lp_vec * w_pos_eff).sum()

        l_neg = (((cond_s ** 2) * F.softplus(z_cond_s)) * neg_mask.float()).sum() / float(max(4, s_idx.numel()))

        t_matched = cand[t_idx]
        if hs_s.ndim == 3 and hs_t.ndim == 3:
            l_q = ((hs_s[:, s_idx] - hs_t[:, t_matched]).pow(2).mean(dim=(0, -1)) * w_norm).sum()
        else:
            l_q = ((hs_s[s_idx] - hs_t[t_matched]).pow(2).mean(dim=-1) * w_norm).sum()
        l_obj = 2.0 * l_l1 + 1.0 * l_giou + 1.5 * l_pos + 0.5 * l_neg + 0.5 * l_q
        score_out: float | torch.Tensor = joint_s[s_idx].max().detach() if return_tensor_score else float(joint_s[s_idx].max().item())
        return l_pres + w_gate * l_obj, (s_idx, t_matched, w_norm, pair_iou), score_out, tag

    if tag == "neg":
        top5_js = (cond_s.detach() * pres_s).clamp(1e-5, 1.0 - 1e-5).topk(5).values
        top5_jt = joint_t.topk(5).values.clamp(1e-5, 1.0 - 1e-5)
        l_fp = 0.6 * F.binary_cross_entropy(top5_js, top5_jt)
        score_out = joint_s.max().detach() if return_tensor_score else float(joint_s.max().item())
        return l_pres + l_fp, None, score_out, "neg"

    score_out = joint_s.max().detach() if return_tensor_score else float(joint_s.max().item())
    return l_pres, None, score_out, "ambig"


def batch_smooth_grounding_loss(
    z_pres_s: torch.Tensor,
    z_cond_s: torch.Tensor,
    bx_s: torch.Tensor,
    hs_s_top2: torch.Tensor,
    z_pres_t: torch.Tensor,
    z_cond_t: torch.Tensor,
    bx_t: torch.Tensor,
    hs_t_top2: torch.Tensor,
    aux_dec_s: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    aux_dec_t: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    aux_dec_weight: float = 0.0,
) -> tuple[
    torch.Tensor,
    dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    list[torch.Tensor],
    list[torch.Tensor],
]:
    """Batched grounding KD over all `n_tot` prompts with ONE packed D2H transfer and zero per-prompt CUDA syncs."""
    n_tot = int(z_pres_s.shape[0])
    q_dim = int(bx_s.shape[1])

    with torch.no_grad():
        pres_t_all = z_pres_t.sigmoid()
        cond_t_all = z_cond_t.sigmoid()
        joint_t_all = pres_t_all.unsqueeze(1) * cond_t_all
        cond_s_all = z_cond_s.sigmoid()
        # Single packed D2H transfer across all n_tot prompts (bx_s[0:4], bx_t[4:8], cond_s[8], cond_t[9], joint_t[10], pres_t[11])
        pack = torch.cat(
            [
                bx_s,
                bx_t,
                cond_s_all.unsqueeze(-1),
                cond_t_all.unsqueeze(-1),
                joint_t_all.unsqueeze(-1),
                pres_t_all.view(n_tot, 1, 1).expand(n_tot, q_dim, 1),
            ],
            dim=-1,
        ).detach().cpu().numpy()

    pre_list: list[dict[str, Any]] = []
    for qi in range(n_tot):
        p_q = pack[qi]
        pres_t_val = float(p_q[0, 11])
        jt = p_q[:, 10]
        cand = np.flatnonzero(jt > 0.12)
        if cand.size > 32:
            top_ord = np.argpartition(-jt[cand], 32)[:32]
            top_ord = top_ord[np.argsort(-jt[cand[top_ord]])]
            cand = cand[top_ord]
        if cand.size > 0 and pres_t_val > 0.12:
            bs_np = p_q[:, 0:4]
            tb_np = p_q[cand, 4:8]
            cs_np = p_q[:, 8]
            tc_np = p_q[cand, 9]
            cost_l1 = np.abs(bs_np[:, None, :] - tb_np[None, :, :]).sum(axis=-1)
            cost_giou = -_giou_matrix_np(bs_np, tb_np)
            cost_cls = np.abs(cs_np[:, None] - tc_np[None, :])
            row_ind, col_ind = linear_sum_assignment(2.0 * cost_l1 + cost_giou + cost_cls)
            w_gate = float(np.clip(jt[cand].max(), 0.10, 1.0))
            tag = "pos" if w_gate >= 0.30 else "soft_pos"
            pre_list.append(
                {
                    "tag": tag,
                    "cand": cand,
                    "row_ind": row_ind,
                    "col_ind": col_ind,
                    "w_gate": w_gate,
                }
            )
        elif pres_t_val < 0.12:
            pre_list.append({"tag": "neg"})
        else:
            pre_list.append({"tag": "ambig"})

    l_grd = torch.tensor(0.0, device=bx_s.device)
    match_by_q: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    pos_scores: list[torch.Tensor] = []
    neg_scores: list[torch.Tensor] = []
    for qi in range(n_tot):
        lq, m_tup, mp_t, tag = smooth_grounding_loss(
            z_pres_s[qi], z_cond_s[qi], bx_s[qi], hs_s_top2[:, qi],
            z_pres_t[qi], z_cond_t[qi], bx_t[qi], hs_t_top2[:, qi],
            precomputed=pre_list[qi],
            return_tensor_score=True,
        )
        l_grd = l_grd + lq
        if m_tup is not None:
            match_by_q[qi] = m_tup
        if tag == "pos" and isinstance(mp_t, torch.Tensor):
            pos_scores.append(mp_t)
        elif tag == "neg" and isinstance(mp_t, torch.Tensor):
            neg_scores.append(mp_t)
    l_out = l_grd / float(max(1, n_tot))
    if aux_dec_weight > 0.0 and aux_dec_s is not None and aux_dec_t is not None:
        zp_s_aux, zc_s_aux, bx_s_aux = aux_dec_s
        zp_t_aux, zc_t_aux, bx_t_aux = aux_dec_t
        n_aux = min(int(zp_s_aux.shape[0]), int(zp_t_aux.shape[0]))
        if n_aux > 0:
            l_aux = torch.tensor(0.0, device=bx_s.device)
            for li in range(n_aux):
                for qi in range(n_tot):
                    lq_aux, _, _, _ = smooth_grounding_loss(
                        zp_s_aux[li, qi], zc_s_aux[li, qi], bx_s_aux[li, qi], hs_s_top2[li, qi],
                        zp_t_aux[li, qi], zc_t_aux[li, qi], bx_t_aux[li, qi], hs_t_top2[li, qi],
                        precomputed=pre_list[qi],
                        return_tensor_score=True,
                    )
                    l_aux = l_aux + lq_aux
            l_out = l_out + float(aux_dec_weight) * (l_aux / float(max(1, n_aux * n_tot)))
    return l_out, match_by_q, pos_scores, neg_scores


def weighted_valid_mask_loss(
    logits: torch.Tensor,
    target_logits: torch.Tensor,
    target_bin: torch.Tensor,
    weights: torch.Tensor,
    nh: int,
    nw: int,
    bnd_weight: float = 0.4,
) -> torch.Tensor:
    """Per-instance `w_m`-weighted `BCE + 0.5*soft_BCE + Dice + bnd_weight*boundary_BCE` inside `[:nh, :nw]`."""
    k_n = int(logits.shape[0])
    lg = logits[:, :, :nh, :nw].float().reshape(k_n, nh * nw)
    tb = target_bin[:, :, :nh, :nw].float().reshape(k_n, nh * nw)
    ts = torch.sigmoid(target_logits[:, :, :nh, :nw].float()).reshape(k_n, nh * nw)
    w = (weights.float() / weights.float().sum().clamp(min=1e-6)).reshape(k_n)

    bce_k = (
        F.binary_cross_entropy_with_logits(lg, tb, reduction="none").mean(dim=1)
        + 0.5 * F.binary_cross_entropy_with_logits(lg, ts, reduction="none").mean(dim=1)
    )
    pr = lg.sigmoid()
    inter = (pr * tb).sum(dim=1)
    denom = pr.sum(dim=1) + tb.sum(dim=1)
    dice_k = 1.0 - (2.0 * inter + 1e-5) / (denom + 1e-5)

    lg_4d = lg.reshape(k_n, 1, nh, nw)
    tb_4d = tb.reshape(k_n, 1, nh, nw)
    dil = F.max_pool2d(tb_4d, kernel_size=3, stride=1, padding=1)
    ero = -F.max_pool2d(-tb_4d, kernel_size=3, stride=1, padding=1)
    bnd = ((dil - ero) > 0.5).float()
    bnd_cnt = bnd.flatten(1).sum(dim=1)
    px_bce = F.binary_cross_entropy_with_logits(lg_4d, tb_4d, reduction="none")
    bnd_bce_k = torch.where(
        bnd_cnt > 0.5,
        (px_bce * bnd).flatten(1).sum(dim=1) / bnd_cnt.clamp(min=1.0),
        torch.zeros_like(bnd_cnt),
    )
    return ((bce_k + dice_k + float(bnd_weight) * bnd_bce_k) * w).sum()


def iou_gated_inst_seg_loss(
    pm_s_q: torch.Tensor,
    tm_t_q: torch.Tensor,
    match_tuple: tuple[torch.Tensor, ...],
    vh_m: int,
    vw_m: int,
    iou_thr: float = 0.25,
    max_k: int = 8,
    bnd_weight: float = 0.4,
) -> torch.Tensor:
    """Branchless GPU `w_m`-weighted instance mask KD gated on `pair_iou >= 0.25` (zero GPU-to-CPU syncs)."""
    if len(match_tuple) >= 4:
        s_i, t_orig_i, w_m, pair_iou = match_tuple[:4]
    else:
        s_i, t_orig_i, w_m = match_tuple[:3]
        pair_iou = torch.ones_like(w_m)

    m_cnt = int(s_i.numel())
    k_cap = min(int(max_k), m_cnt)
    if k_cap <= 0:
        return pm_s_q.sum() * 0.0

    thr = float(iou_thr)
    w_f = w_m.float()
    iou_f = pair_iou.float()
    keep_f = (iou_f >= thr).float()
    has_keep = keep_f.sum() > 0.5

    # Single fixed-shape `topk`: `keep` pairs strictly dominate non-keep pairs (`w_max + 1 + w_f` vs `w_f * iou`),
    # while when `has_keep` is False (`all < thr`), `top_ord[0]` is `(w_f * iou_f.clamp(min=0.05)).argmax()`.
    rank_score = keep_f * (w_f.max() + 1.0 + w_f) + (1.0 - keep_f) * (w_f * iou_f.clamp(min=0.05))
    top_ord = torch.topk(rank_score, k=k_cap).indices

    w_keep = w_f[top_ord] * keep_f[top_ord]
    w_fallback = (torch.arange(k_cap, device=pm_s_q.device) == 0).float()
    w_sel = torch.where(has_keep, w_keep, w_fallback)
    scale = torch.where(
        has_keep,
        torch.ones((), device=pm_s_q.device, dtype=torch.float32),
        iou_f[top_ord[0]].clamp(min=0.05, max=thr),
    )

    s_sel = s_i[top_ord]
    t_sel = t_orig_i[top_ord]
    tm_sub = tm_t_q[t_sel].unsqueeze(1)
    sm_sub = pm_s_q[s_sel].unsqueeze(1)
    return scale * weighted_valid_mask_loss(
        sm_sub, tm_sub, (tm_sub > 0.0).float(), w_sel, vh_m, vw_m, bnd_weight=bnd_weight
    )


def run_phase_pyramid(
    args: argparse.Namespace,
    model: SAM3StudentModel,
    sam3: torch.nn.Module,
    proc,
    data_dir: Path,
    device: str,
    amp_dtype: torch.dtype,
    rank: int = 0,
    world_size: int = 1,
) -> None:
    """Phase 1: Batched valid-region Dual-Pyramid KD (`[fpn0, fpn1, fpn2]` + `[hr0, hr1, emb2]`)."""
    no_mem = sam3.inst_interactive_predictor.model.no_mem_embed.detach().view(1, 256, 1, 1)

    for p in model.parameters():
        p.requires_grad_(False)
    for mod in (model.text_encoder, model.grounding_head, model.prompt_encoder, model.mask_decoder):
        mod.eval()

    if args.only_concept_highres:
        model.trunk.eval()
        model.neck.eval()
        hr_mods = _get_seg_cal_neck_modules(model, args)
        for m in hr_mods:
            m.train()
            for p in m.parameters():
                p.requires_grad_(True)
    else:
        model.trunk.train()
        model.trunk.set_freeze_bn(bool(args.freeze_bn))
        model.neck.train()
        for p in (*model.trunk.parameters(), *model.neck.parameters()):
            p.requires_grad_(True)

    use_student_amp = _use_student_amp(args, device)
    scaler = _make_grad_scaler(device, amp_dtype, use_student_amp)
    trunk_bn_trained = (not args.only_concept_highres) and (not args.freeze_bn)

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, build_lr_lambda(warmup_steps=min(200, max(20, args.steps // 10)), total_steps=args.steps))

    bs = args.batch_size
    teacher_res = int(getattr(proc, "resolution", 1008))
    zip_path = resolve_primary_coco_zip(data_dir)
    tcache_dir = getattr(args, "teacher_cache_dir", "")
    pool = MultiZipUnlabeledPool(
        primary_zip=(zip_path if zip_path.exists() else ""),
        extra_zips=getattr(args, "extra_unlabeled_zips", ""),
        data_dir=data_dir,
    )
    if len(pool) == 0:
        raise ValueError("No valid unlabeled RGB images found in MultiZipUnlabeledPool for pyramid phase.")
    imgs = pool.select_schedule(TeacherTrunkCache(tcache_dir), seed=42)
    ds = PyramidZipDataset(
        zip_path=pool,
        imgs=imgs,
        steps=args.steps,
        batch_size=bs,
        img_size=model.img_size,
        teacher_resolution=teacher_res,
        rank=rank,
        world_size=world_size,
        teacher_cache_dir=tcache_dir,
    )
    loader = _make_dataloader(ds, batch_size=bs, num_workers=args.num_workers, device=device, collate_fn=_collate_pyramid)
    bn_cal_loader = (
        DataLoader(_BNCalibZipDataset(pool, imgs[:512], img_size=model.img_size), batch_size=max(4, min(8, bs * 2)), shuffle=False, num_workers=0)
        if trunk_bn_trained
        else None
    )
    non_block = str(device).startswith("cuda")

    if rank == 0:
        print(
            f"[Phase: pyramid] backbone={model.backbone_name} only_cfpn_hr={args.only_concept_highres} "
            f"pool={len(pool)} ({len(pool.zip_paths)} zips) student_amp={use_student_amp} cache={bool(ds.teacher_cache.enabled)} "
            f"bs={bs}x{world_size} workers={args.num_workers} steps={args.steps}...",
            flush=True,
        )
    run_loss_t = torch.tensor(0.0, device=device)
    n_acc = 0
    t_last = time.perf_counter()
    n_stepped = 0

    for step, batch in enumerate(loader, start=1):
        x_t = batch["x_s"].to(device, non_blocking=non_block)
        hw56, hw112, hw224 = batch["hw56"], batch["hw112"], batch["hw224"]

        with torch.no_grad(), _amp_ctx(device, amp_dtype):
            bb_out = forward_or_cached_teacher_batch(sam3, batch, device, non_block=non_block)
            t_cfpn = [f.float() for f in bb_out["backbone_fpn"]]
            t_sam2 = [f.float() for f in bb_out["sam2_backbone_out"]["backbone_fpn"]]
            t_emb2 = t_sam2[2] + no_mem.float()

        x_in = x_t if use_student_amp else x_t.float()
        with _student_ctx(device, amp_dtype, use_student_amp):
            if args.only_concept_highres:
                with torch.no_grad():
                    bb = model.trunk(x_in)
                    p2_mid, fpn2 = model.neck.encode_p2(bb)
                cfpn = model.neck.encode_concept(bb, p2_mid, fpn2)
                emb2, hr0, hr1 = None, None, None
            else:
                cfpn, emb2, (hr0, hr1) = model.encode_vision(x_in)

        with _fp32_ctx(device):
            if args.only_concept_highres:
                loss = (
                    valid_feature_kd_loss(cfpn[1], t_cfpn[1], hw112, pad_weight=0.10)
                    + valid_feature_kd_loss(cfpn[0], t_cfpn[0], hw224, pad_weight=0.10)
                )
            else:
                assert emb2 is not None and hr0 is not None and hr1 is not None
                loss = (
                    1.5 * valid_feature_kd_loss(cfpn[2], t_cfpn[2], hw56, pad_weight=0.25)
                    + 0.75 * valid_feature_kd_loss(cfpn[1], t_cfpn[1], hw112, pad_weight=0.10)
                    + 0.75 * valid_feature_kd_loss(cfpn[0], t_cfpn[0], hw224, pad_weight=0.10)
                    + 0.75 * valid_feature_kd_loss(emb2, t_emb2, hw56, pad_weight=0.25)
                    + 0.4 * valid_feature_kd_loss(hr1, t_sam2[1], hw112, pad_weight=0.10)
                    + 0.4 * valid_feature_kd_loss(hr0, t_sam2[0], hw224, pad_weight=0.10)
                )

        stepped, _ = _backward_and_step(loss, opt, scaler, trainable, device, world_size)
        if stepped:
            n_stepped += 1
        sched.step()
        run_loss_t = run_loss_t + loss.detach()
        n_acc += 1

        if rank == 0 and (step == 1 or step % 100 == 0 or step == args.steps):
            dt = (time.perf_counter() - t_last) / float(max(1, n_acc))
            print(
                f"[pyramid] Step {step}/{args.steps} | lr={sched.get_last_lr()[0]:.2e} | "
                f"loss={float(run_loss_t.item()) / n_acc:.4f} | stepped={n_stepped}/{step} | {dt:.2f}s/step",
                flush=True,
            )
            run_loss_t.zero_()
            n_acc = 0
            t_last = time.perf_counter()

        if args.save_every > 0 and step % args.save_every == 0 and step < args.steps:
            if trunk_bn_trained and bn_cal_loader is not None:
                recalibrate_bn_stats(model, bn_cal_loader, device, max_batches=32)
            if rank == 0:
                save_student_ckpt(model, _step_ckpt_path(args.out_ckpt, step), {"phase": "pyramid", "steps": step})

    if trunk_bn_trained and bn_cal_loader is not None:
        n_bn = recalibrate_bn_stats(model, bn_cal_loader, device, max_batches=32)
        if rank == 0 and n_bn > 0:
            print(f"[pyramid] Recalibrated BatchNorm running stats over {n_bn} exact cumulative batches", flush=True)
    if rank == 0:
        save_student_ckpt(model, args.out_ckpt, {"phase": "pyramid", "steps": args.steps})


def _configure_grounding_trainable(
    args: argparse.Namespace,
    model: SAM3StudentModel,
) -> tuple[
    torch.optim.AdamW,
    list[torch.nn.Parameter],
    list[torch.nn.Parameter],
    list[torch.Tensor],
    list[torch.nn.Parameter],
    list[torch.nn.Parameter],
    list[torch.Tensor],
]:
    """Configure Phase 2 (`grounding`) trainable parameter groups, optional `text_encoder`, `detr`, & readout tuning."""
    for p in model.parameters():
        p.requires_grad_(False)
    for mod in (model.text_encoder, model.grounding_head, model.prompt_encoder, model.mask_decoder):
        mod.eval()

    if bool(getattr(args, "only_box_geometry", False)):
        model.trunk.eval()
        model.neck.eval()
        enable_frozen_detr_act_ckpt(model.grounding_head)
        box_geo_params, box_geo_init = setup_box_geometry_tuning(model)
        opt = torch.optim.AdamW([{"params": box_geo_params, "lr": args.lr, "weight_decay": 0.0}])
        return opt, box_geo_params, box_geo_params, box_geo_init, [], [], []

    # Adapt ALL parameters of `UniversalSegmentationHead` (`PixelDecoder` + `MaskPredictor` + `cross_attend_prompt` + heads)
    seg_head = model.grounding_head.segmentation_head
    seg_head.act_ckpt = False
    seg_head.train()
    for m in seg_head.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
    seg_pix_params, seg_mp_params = [], []
    for name, p in seg_head.named_parameters():
        p.requires_grad_(True)
        if name.startswith("mask_predictor."):
            seg_mp_params.append(p)
        else:
            seg_pix_params.append(p)
    seg_params = seg_pix_params + seg_mp_params

    tune_readout = bool(getattr(args, "tune_readout", False))
    tune_detr = bool(getattr(args, "tune_detr", False))
    tune_txt = _should_tune_text_encoder(args, model)
    readout_params: list[torch.nn.Parameter] = []
    readout_init: list[torch.Tensor] = []
    detr_params: list[torch.nn.Parameter] = []
    detr_init: list[torch.Tensor] = []
    text_params: list[torch.nn.Parameter] = setup_text_encoder_tuning(model) if tune_txt else []

    freeze_trunk = bool(getattr(args, "freeze_trunk", False))
    unused_cfpn0_ids: set[int] = set()
    if int(getattr(model, "pixel_decoder_stages", 3)) == 1:
        for attr in ("cfpn0_proj", "cfpn0_lat", "cfpn0_top", "cfpn0_norm", "cfpn0_out"):
            sub_m = getattr(model.neck, attr, None)
            if isinstance(sub_m, torch.nn.Module):
                sub_m.eval()
                for p in sub_m.parameters():
                    unused_cfpn0_ids.add(id(p))
    if args.only_seg_head:
        model.trunk.eval()
        model.neck.eval()
        cfpn_hr_mods = _get_seg_cal_neck_modules(model, args)
        trunk_neck_params = []
        for m in cfpn_hr_mods:
            m.train()
            for p in m.parameters():
                if id(p) not in unused_cfpn0_ids:
                    p.requires_grad_(True)
                    trunk_neck_params.append(p)
        if tune_readout or tune_detr or text_params:
            enable_frozen_detr_act_ckpt(model.grounding_head)
        if tune_readout:
            readout_params, readout_init = setup_readout_tuning(model)
        if tune_detr:
            detr_params, detr_init = setup_detr_tuning(model, exclude_params=readout_params)
        groups = [
            {"params": trunk_neck_params, "lr": args.lr, "weight_decay": 0.01},
            {"params": seg_pix_params, "lr": args.lr, "weight_decay": 0.01},
            {"params": seg_mp_params, "lr": args.lr * 0.25, "weight_decay": 0.01},
        ]
    elif freeze_trunk:
        enable_frozen_detr_act_ckpt(model.grounding_head)
        if tune_readout:
            readout_params, readout_init = setup_readout_tuning(model)
        if tune_detr:
            detr_params, detr_init = setup_detr_tuning(model, exclude_params=readout_params)
        model.trunk.eval()
        model.neck.train()
        neck_params = []
        for p in model.neck.parameters():
            if id(p) not in unused_cfpn0_ids:
                p.requires_grad_(True)
                neck_params.append(p)
        trunk_neck_params = neck_params
        groups = [
            {"params": neck_params, "lr": args.lr, "weight_decay": 0.01},
            {"params": seg_pix_params, "lr": args.lr * 0.5, "weight_decay": 0.01},
            {"params": seg_mp_params, "lr": args.lr * 0.2, "weight_decay": 0.01},
        ]
    else:
        enable_frozen_detr_act_ckpt(model.grounding_head)
        if tune_readout:
            readout_params, readout_init = setup_readout_tuning(model)
        if tune_detr:
            detr_params, detr_init = setup_detr_tuning(model, exclude_params=readout_params)
        model.trunk.train()
        model.trunk.set_freeze_bn(bool(args.freeze_bn))
        model.neck.train()
        trunk_params = []
        for p in model.trunk.parameters():
            p.requires_grad_(True)
            trunk_params.append(p)
        neck_params = []
        for p in model.neck.parameters():
            if id(p) not in unused_cfpn0_ids:
                p.requires_grad_(True)
                neck_params.append(p)
        trunk_neck_params = trunk_params + neck_params
        groups = [
            {"params": trunk_params, "lr": args.lr * 0.4, "weight_decay": 0.01},
            {"params": neck_params, "lr": args.lr, "weight_decay": 0.01},
            {"params": seg_pix_params, "lr": args.lr * 0.5, "weight_decay": 0.01},
            {"params": seg_mp_params, "lr": args.lr * 0.2, "weight_decay": 0.01},
        ]

    if detr_params:
        detr_lr_m = float(getattr(args, "detr_lr_mult", 0.20))
        groups.append({"params": detr_params, "lr": args.lr * detr_lr_m, "weight_decay": 0.01})
    if text_params:
        groups.append({"params": text_params, "lr": args.lr * 0.25, "weight_decay": 0.01})
    if readout_params:
        groups.append({"params": readout_params, "lr": args.lr * 0.15, "weight_decay": 0.0})

    opt = torch.optim.AdamW(groups)
    all_trainable = trunk_neck_params + seg_params + detr_params + text_params + readout_params
    return opt, all_trainable, readout_params, readout_init, text_params, detr_params, detr_init


class _EncoderLayerHookCapture:
    """Zero-leak forward-hook capture for intermediate `TransformerEncoderFusion` spatial token outputs."""

    def __init__(self, layers: torch.nn.ModuleList | list[torch.nn.Module], target_indices: list[int]):
        self.outputs: dict[int, torch.Tensor] = {}
        self._active: bool = False
        self._handles: list[Any] = []
        target_set = {int(i) for i in target_indices}
        for idx, layer in enumerate(layers):
            if idx in target_set:
                self._handles.append(layer.register_forward_hook(self._make_hook(idx)))

    def _make_hook(self, idx: int):
        def _hook(_mod: torch.nn.Module, _inp: Any, out: Any) -> None:
            if self._active and idx not in self.outputs:
                tensor_out = out[0] if isinstance(out, tuple | list) else out
                if isinstance(tensor_out, torch.Tensor):
                    self.outputs[idx] = tensor_out

        return _hook

    @contextlib.contextmanager
    def capture(self):
        self.outputs.clear()
        self._active = True
        try:
            yield self.outputs
        finally:
            self._active = False

    def clear(self) -> None:
        self.outputs.clear()

    def close(self) -> None:
        self._active = False
        self.outputs.clear()
        for h in self._handles:
            h.remove()
        self._handles.clear()


def score_and_select_teacher_grounding(
    sam3: Any,
    bb_out: dict[str, Any],
    cand_ps: list[list[str]],
    encode_phrases_fn,
    m_per_img: int,
    device: str,
    pos_memory: dict[str, list[str]] | None = None,
    img_keys: list[str] | None = None,
    is_cropped: list[bool] | None = None,
    max_chunk_prompts: int = 32,
    num_student_dec_layers: int | None = None,
    teacher_enc_capture: _EncoderLayerHookCapture | None = None,
    teacher_enc_indices: list[int] | None = None,
) -> dict[str, Any]:
    """Score candidate zero-label phrases per image with `sam3` and slice down to `m_per_img` selected prompts."""
    from sam3.model.box_ops import box_cxcywh_to_xyxy
    from sam3.model.data_misc import FindStage

    b_sz = len(cand_ps)
    img_chunks: list[list[int]] = []
    cur_chunk: list[int] = []
    cur_n = 0
    cap = max(1, int(max_chunk_prompts))
    for bi in range(b_sz):
        ki = max(1, len(cand_ps[bi]))
        if cur_chunk and (cur_n + ki > cap):
            img_chunks.append(cur_chunk)
            cur_chunk = []
            cur_n = 0
        cur_chunk.append(bi)
        cur_n += ki
    if cur_chunk:
        img_chunks.append(cur_chunk)

    sel_phrases_all: list[str] = []
    sel_img_ids_all: list[int] = []
    sel_jmax_all: list[float] = []
    sel_jarg_all: list[int] = []
    slf_parts: list[torch.Tensor] = []
    slm_parts: list[torch.Tensor] = []
    has_slf = True
    z_pres_parts, z_cond_parts, bx_parts, pb_parts = [], [], [], []
    z_pres_all_parts, z_cond_all_parts, bx_all_parts = [], [], []
    dec_kd_idx: list[int] | None = None
    enc_idx_list = list(teacher_enc_indices) if teacher_enc_indices else []
    enc_aux_parts: list[list[torch.Tensor]] = [[] for _ in enc_idx_list]
    hs_parts, enc_hs_parts, pae_parts, pm_parts = [], [], [], []
    t_h, t_w = bb_out["backbone_fpn"][-1].shape[-2:]

    for chunk_b in img_chunks:
        c_phrases: list[str] = []
        c_img_ids: list[int] = []
        c_spans: list[tuple[int, int, int]] = []
        for bi in chunk_b:
            s_off = len(c_phrases)
            cp_i = cand_ps[bi]
            c_phrases.extend(cp_i)
            c_img_ids.extend([bi] * len(cp_i))
            c_spans.append((bi, s_off, len(c_phrases)))

        n_c = len(c_phrases)
        c_img_ids_t = torch.tensor(c_img_ids, dtype=torch.long, device=device)
        enc_res = encode_phrases_fn(c_phrases)
        if len(enc_res) == 4:
            tlf_c, tlm_c, slf_c, slm_c = enc_res
        else:
            tlf_c, tlm_c = enc_res
            slf_c = slm_c = None
            has_slf = False

        find_c = FindStage(
            img_ids=c_img_ids_t,
            text_ids=torch.arange(n_c, dtype=torch.long, device=device),
            input_boxes=None, input_boxes_mask=None, input_boxes_label=None,
            input_points=None, input_points_mask=None,
        )
        bb_c = {**bb_out, "language_features": tlf_c, "language_mask": tlm_c}
        pt_c, pm_c, bb_c = sam3._encode_prompt(bb_c, find_c, sam3._get_dummy_prompt(num_prompts=n_c))
        if teacher_enc_capture is not None and enc_idx_list:
            with teacher_enc_capture.capture() as t_enc_map:
                bb_c, enc_c, _ = sam3._run_encoder(bb_c, find_c, pt_c, pm_c)
        else:
            t_enc_map = None
            bb_c, enc_c, _ = sam3._run_encoder(bb_c, find_c, pt_c, pm_c)
        out_c = {"encoder_hidden_states": enc_c["encoder_hidden_states"]}
        out_c, hs_c_all = sam3._run_decoder(
            memory=enc_c["encoder_hidden_states"], pos_embed=enc_c["pos_embed"], src_mask=enc_c["padding_mask"],
            out=out_c, prompt=pt_c, prompt_mask=pm_c, encoder_out=enc_c,
        )

        z_pres_c = out_c["presence_logit_dec"].float()[:, 0]
        z_cond_c = out_c["pred_logits"].float().squeeze(-1)
        pb_c = out_c["pred_boxes"].float()
        bx_c = (out_c["pred_boxes_xyxy"].float() if "pred_boxes_xyxy" in out_c else box_cxcywh_to_xyxy(pb_c)).clamp(0.0, 1.0)

        pres_p = z_pres_c.sigmoid()
        joint_c = pres_p.unsqueeze(1) * z_cond_c.sigmoid()
        joint_max, joint_arg = joint_c.max(dim=1)
        scores_np = torch.stack([pres_p, joint_max, joint_arg.float()], dim=1).detach().cpu().numpy()

        sel_c_idx: list[int] = []
        for bi, s_off, e_off in c_spans:
            sel_rel, sel_p, strong_pos = select_prompts_from_teacher_scores(
                cand_ps[bi],
                scores_np[s_off:e_off, 0],
                scores_np[s_off:e_off, 1],
                m_select=m_per_img,
            )
            can_update_pos = (is_cropped is None) or (bi >= len(is_cropped)) or (not bool(is_cropped[bi]))
            if pos_memory is not None and img_keys is not None and strong_pos and can_update_pos:
                if len(pos_memory) >= 65536 and img_keys[bi] not in pos_memory:
                    pos_memory.pop(next(iter(pos_memory)), None)
                prev_pos = pos_memory.get(img_keys[bi], [])
                pos_memory[img_keys[bi]] = list(dict.fromkeys([*strong_pos, *prev_pos]))[:12]

            for r in sel_rel:
                abs_i = s_off + r
                sel_c_idx.append(abs_i)
                sel_jmax_all.append(float(scores_np[abs_i, 1]))
                sel_jarg_all.append(int(scores_np[abs_i, 2]))
            sel_phrases_all.extend(sel_p)
            sel_img_ids_all.extend([bi] * len(sel_p))

        idx_t = torch.tensor(sel_c_idx, dtype=torch.long, device=device)
        if has_slf and slf_c is not None and slm_c is not None:
            slf_parts.append(slf_c[:, idx_t])
            slm_parts.append(slm_c[idx_t])
        z_pres_parts.append(z_pres_c[idx_t])
        z_cond_parts.append(z_cond_c[idx_t])
        bx_parts.append(bx_c[idx_t])
        pb_parts.append(pb_c[idx_t])
        hs_parts.append(hs_c_all[:, idx_t])
        enc_hs_parts.append(enc_c["encoder_hidden_states"][:, idx_t])
        pae_parts.append(enc_c["prompt_after_enc"][:, idx_t])
        pm_parts.append(pm_c[idx_t])

        if (
            "_all_pred_logits" in out_c
            and "_all_pred_boxes_xyxy" in out_c
            and "_all_presence_logit_dec" in out_c
        ):
            l_t_tot = int(out_c["_all_pred_logits"].shape[0])
            dec_kd_idx = (
                _select_strided_layer_indices(int(num_student_dec_layers), l_t_tot)
                if num_student_dec_layers is not None
                else list(range(l_t_tot))
            )
            z_pres_all_parts.append(out_c["_all_presence_logit_dec"][dec_kd_idx][:, idx_t, 0].float())
            z_cond_all_parts.append(out_c["_all_pred_logits"][dec_kd_idx][:, idx_t, :, 0].float())
            bx_all_parts.append(out_c["_all_pred_boxes_xyxy"][dec_kd_idx][:, idx_t].float().clamp(0.0, 1.0))

        if t_enc_map is not None and teacher_enc_capture is not None:
            n_sub = len(sel_c_idx)
            for li_pos, t_lid in enumerate(enc_idx_list):
                if t_lid in t_enc_map:
                    e_seq = t_enc_map[t_lid][idx_t, : t_h * t_w]
                    enc_aux_parts[li_pos].append(e_seq.permute(0, 2, 1).reshape(n_sub, -1, t_h, t_w).detach())
            teacher_enc_capture.clear()

    def _cat(parts: list[torch.Tensor], dim: int) -> torch.Tensor:
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=dim)

    hs_t_all = _cat(hs_parts, dim=1)
    enc_hs_t = _cat(enc_hs_parts, dim=1)
    n_sel = len(sel_phrases_all)
    t_fused = enc_hs_t[: t_h * t_w].permute(1, 2, 0).reshape(n_sel, -1, t_h, t_w)

    slf_b, slm_b = (
        collate_text_cache(list(zip(slf_parts, slm_parts)))
        if (has_slf and slf_parts)
        else (None, None)
    )

    res: dict[str, Any] = {
        "flat_phrases": sel_phrases_all,
        "flat_img_ids": sel_img_ids_all,
        "joint_t_max_list": sel_jmax_all,
        "joint_t_arg_list": sel_jarg_all,
        "img_ids_t": torch.tensor(sel_img_ids_all, dtype=torch.long, device=device),
        "slf_b": slf_b,
        "slm_b": slm_b,
        "z_pres_t": _cat(z_pres_parts, dim=0),
        "z_cond_t": _cat(z_cond_parts, dim=0),
        "bx_t": _cat(bx_parts, dim=0),
        "pred_boxes_t": _cat(pb_parts, dim=0),
        "hs_t_all": hs_t_all,
        "hs_t_top2": hs_t_all[-2:].float(),
        "enc_hs_t": enc_hs_t,
        "prompt_after_enc_t": _cat(pae_parts, dim=1),
        "pm_t": _cat(pm_parts, dim=0),
        "t_fused": t_fused,
    }
    if dec_kd_idx is not None and z_pres_all_parts and z_cond_all_parts and bx_all_parts:
        res["dec_kd_idx"] = dec_kd_idx
        res["z_pres_t_all"] = _cat(z_pres_all_parts, dim=1)
        res["z_cond_t_all"] = _cat(z_cond_all_parts, dim=1)
        res["bx_t_all"] = _cat(bx_all_parts, dim=1)
    if enc_aux_parts and all(len(p) > 0 for p in enc_aux_parts):
        res["t_enc_aux"] = [_cat(p, dim=0) for p in enc_aux_parts]
    return res


def run_phase_grounding(
    args: argparse.Namespace,
    model: SAM3StudentModel,
    sam3: torch.nn.Module,
    proc,
    data_dir: Path,
    device: str,
    amp_dtype: torch.dtype,
    rank: int = 0,
    world_size: int = 1,
) -> None:
    """Phase 2: Zero-Label Open-Vocab Teacher-Scored Grounding + `text_encoder` + `F_fused` + `UniversalSegmentationHead` KD."""
    from sam3.model.box_ops import box_cxcywh_to_xyxy
    from sam3.model.data_misc import FindStage

    no_mem = sam3.inst_interactive_predictor.model.no_mem_embed.detach().view(1, 256, 1, 1)
    tokenizer = build_sam3_tokenizer(args.repos_dir)

    only_box_geo = bool(getattr(args, "only_box_geometry", False))
    freeze_trunk = bool(getattr(args, "freeze_trunk", False))
    use_student_amp = _use_student_amp(args, device)
    scaler = _make_grad_scaler(device, amp_dtype, use_student_amp)
    trunk_bn_trained = (not args.only_seg_head) and (not only_box_geo) and (not freeze_trunk) and (not args.freeze_bn)

    opt, all_trainable, readout_params, readout_init, text_params, detr_params, detr_init = _configure_grounding_trainable(args, model)
    tune_txt = bool(text_params)
    text_init = [p.detach().float().clone() for p in text_params] if tune_txt else []
    anchor_w = float(getattr(args, "readout_anchor_w", 100.0))
    text_anchor_w = float(getattr(args, "text_anchor_w", 50.0))
    detr_anchor_w = float(getattr(args, "detr_anchor_w", 30.0))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, build_lr_lambda(warmup_steps=150, total_steps=args.total_schedule_steps))

    rng = random.Random(2029)
    if args.resume_state and Path(args.resume_state).exists():
        st = torch.load(args.resume_state, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model_raw"], strict=True)
        model.trunk.set_freeze_bn(bool(args.freeze_bn))
        opt.load_state_dict(st["optimizer"])
        sched.load_state_dict(st["scheduler"])
        if "scaler" in st and scaler.is_enabled():
            scaler.load_state_dict(st["scaler"])
        if "rng_state" in st:
            rng.setstate(st["rng_state"])
        if rank == 0:
            print(f"Resumed grounding phase from {args.resume_state} at step {args.start_step}", flush=True)

    zip_path = resolve_primary_coco_zip(data_dir)
    tcache_dir = getattr(args, "teacher_cache_dir", "")
    pool = MultiZipUnlabeledPool(
        primary_zip=(zip_path if zip_path.exists() else ""),
        extra_zips=getattr(args, "extra_unlabeled_zips", ""),
        data_dir=data_dir,
    )
    if len(pool) == 0:
        raise ValueError("No valid unlabeled RGB images found in MultiZipUnlabeledPool for grounding phase.")
    imgs = pool.select_schedule(TeacherTrunkCache(tcache_dir), seed=303)
    calib_imgs = imgs[:512]
    vocab = load_zero_label_vocab(getattr(args, "vocab_file", ""))
    v_emb, phrase_to_idx = build_vocab_embeddings(vocab["all"], sam3, device=device, amp_dtype=amp_dtype)

    bs = args.batch_size
    m_per_img = args.prompts_per_image
    k_pool = max(m_per_img, int(getattr(args, "vocab_pool_size", 8)))
    crop_prob = float(getattr(args, "multiscale_crop_prob", 0.25))
    rank_items: list[tuple[Any, list[str]]] = []
    for step in range(args.start_step + 1, args.end_step + 1):
        step_items: list[tuple[Any, list[str]]] = []
        for gbi in range(bs * world_size):
            rel_p = imgs[((step - 1) * bs * world_size + gbi) % len(imgs)]
            cand_p = sample_zero_label_candidates(vocab, rng, k_pool=k_pool)
            step_items.append((rel_p, cand_p))
        rank_items.extend(step_items[rank * bs : (rank + 1) * bs])

    teacher_res = int(getattr(proc, "resolution", 1008))
    ds = GroundingZipDataset(
        zip_path=pool,
        items=rank_items,
        img_size=model.img_size,
        teacher_resolution=teacher_res,
        teacher_cache_dir=tcache_dir,
        multiscale_crop_prob=crop_prob,
        seed=303 + rank * 997,
    )
    loader = _make_dataloader(ds, batch_size=bs, num_workers=args.num_workers, device=device, collate_fn=_collate_grounding)
    bn_cal_loader = (
        DataLoader(_BNCalibZipDataset(pool, calib_imgs, img_size=model.img_size), batch_size=8, shuffle=False, num_workers=0)
        if trunk_bn_trained
        else None
    )
    non_block = str(device).startswith("cuda")

    t_txt_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    s_txt_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    pos_memory: dict[str, list[str]] = load_pos_concepts_cache(tcache_dir)
    online_rng = random.Random(4049 + rank * 10007)

    def _encode_teacher_only(phrases: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        if len(t_txt_cache) > 4096:
            t_txt_cache.clear()
        missing = [p for p in dict.fromkeys(phrases) if p not in t_txt_cache]
        if missing:
            with torch.no_grad(), _amp_ctx(device, amp_dtype):
                td = sam3.backbone.forward_text(missing, device=device)
                tlf, tlm = td["language_features"], td["language_mask"]
                for i, p in enumerate(missing):
                    t_txt_cache[p] = (tlf[:, i : i + 1].detach(), tlm[i : i + 1].detach())
        return (
            torch.cat([t_txt_cache[p][0] for p in phrases], dim=1),
            torch.cat([t_txt_cache[p][1] for p in phrases], dim=0),
        )

    def _encode_batch_phrases(phrases: list[str]):
        tlf_out, tlm_out = _encode_teacher_only(phrases)
        if tune_txt:
            return tlf_out, tlm_out
        if len(s_txt_cache) > 4096:
            s_txt_cache.clear()
        missing_s = [p for p in dict.fromkeys(phrases) if p not in s_txt_cache]
        if missing_s:
            with torch.no_grad(), _amp_ctx(device, amp_dtype):
                tok = tokenizer(missing_s, context_length=32).to(device)
                slf, slm = model.text_encoder.forward_tokens(tok)
                for i, p in enumerate(missing_s):
                    s_txt_cache[p] = (slf[:, i : i + 1].detach(), slm[i : i + 1].detach())
        slf_out, slm_out = collate_text_cache([s_txt_cache[p] for p in phrases])
        return tlf_out, tlm_out, slf_out, slm_out

    t_vis_lf, t_vis_lm = _encode_teacher_only(["visual"])
    sv_frozen_f: torch.Tensor | None = None
    sv_frozen_m: torch.Tensor | None = None
    if not tune_txt:
        with torch.no_grad(), _amp_ctx(device, amp_dtype):
            sv_frozen_f, sv_frozen_m = model.text_encoder.forward_tokens(tokenizer(["visual"], context_length=32).to(device))

    n_s_dec = int(len(model.grounding_head.transformer.decoder.layers))
    n_s_enc = int(len(model.grounding_head.transformer.encoder.layers))
    n_t_enc = int(len(sam3.transformer.encoder.layers))
    raw_aux_dec_w = float(getattr(args, "aux_dec_weight", 0.4))
    aux_dec_w = raw_aux_dec_w if (n_s_dec > 1 and raw_aux_dec_w > 0.0 and not only_box_geo) else 0.0
    raw_aux_enc_w = float(getattr(args, "aux_enc_weight", 0.3))
    aux_enc_w = raw_aux_enc_w if (n_s_enc > 1 and raw_aux_enc_w > 0.0 and not only_box_geo) else 0.0
    enc_kd_idx_aux = _select_strided_layer_indices(n_s_enc, n_t_enc)[:-1] if aux_enc_w > 0.0 else []
    s_enc_idx_aux = list(range(n_s_enc - 1)) if aux_enc_w > 0.0 else []

    if rank == 0:
        print(
            f"[Phase: grounding] zero-label vocab={len(vocab['all'])} pool_imgs={len(pool)} ({len(pool.zip_paths)} zips) "
            f"cands={k_pool}->{m_per_img} pos_mem={len(pos_memory)} crop_prob={crop_prob:.2f} "
            f"backbone={model.backbone_name} neck={getattr(model, 'neck_variant', 'dual')} "
            f"aux_dec_w={aux_dec_w:.2f} aux_enc_w={aux_enc_w:.2f} "
            f"tune_txt={tune_txt} tune_readout={bool(readout_params)} tune_detr={bool(detr_params)} "
            f"student_amp={use_student_amp} cache={bool(ds.teacher_cache.enabled)} "
            f"bs={bs}x{world_size}x{m_per_img} prompts workers={args.num_workers} | steps {args.start_step + 1}..{args.end_step}...",
            flush=True,
        )
    run_loss_t = torch.tensor(0.0, device=device)
    n_acc = 0
    t_last = time.perf_counter()
    pos_ps_t: list[torch.Tensor] = []
    neg_ps_t: list[torch.Tensor] = []

    t_enc_cap = _EncoderLayerHookCapture(sam3.transformer.encoder.layers, enc_kd_idx_aux)
    s_enc_cap = _EncoderLayerHookCapture(model.grounding_head.transformer.encoder.layers, s_enc_idx_aux)
    if aux_dec_w > 0.0:
        sam3._capture_aux_layers = True
        sam3.transformer.decoder._capture_aux_layers = True
        model.grounding_head._capture_aux_layers = True
        model.grounding_head.transformer.decoder._capture_aux_layers = True

    try:
        for step, batch in enumerate(loader, start=args.start_step + 1):
            x_t = batch["x_s"].to(device, non_blocking=non_block)
            hw56, hw112, hw224 = batch["hw56"], batch["hw112"], batch["hw224"]
            is_cropped = batch.get("is_cropped", [False] * len(hw56))
            step_off = (step - args.start_step - 1) * bs
            step_img_keys = [pool.teacher_cache_key(rank_items[step_off + bi][0]) for bi in range(len(hw56))]
            cand_ps = resolve_step_candidates(
                batch["cand_ps"], step_img_keys, pos_memory, vocab, online_rng,
                m_per_img=m_per_img, vocab_pool_size=k_pool,
                v_emb=v_emb, phrase_to_idx=phrase_to_idx, is_cropped=is_cropped,
            )

            # Vectorized teacher forward + zero-label candidate scoring & selection
            with torch.no_grad(), _amp_ctx(device, amp_dtype):
                bb_out = forward_or_cached_teacher_batch(sam3, batch, device, non_block=non_block)
                t_cfpn = bb_out["backbone_fpn"]
                t_sam2 = bb_out["sam2_backbone_out"]["backbone_fpn"]
                t_emb2 = t_sam2[2] + no_mem.to(t_sam2[2].dtype)

                sel_t = score_and_select_teacher_grounding(
                    sam3=sam3,
                    bb_out=bb_out,
                    cand_ps=cand_ps,
                    encode_phrases_fn=_encode_batch_phrases,
                    m_per_img=m_per_img,
                    device=device,
                    pos_memory=pos_memory,
                    img_keys=step_img_keys,
                    is_cropped=is_cropped,
                    num_student_dec_layers=(n_s_dec if aux_dec_w > 0.0 else None),
                    teacher_enc_capture=(t_enc_cap if aux_enc_w > 0.0 else None),
                    teacher_enc_indices=(enc_kd_idx_aux if aux_enc_w > 0.0 else None),
                )
                flat_phrases = sel_t["flat_phrases"]
                flat_img_ids = sel_t["flat_img_ids"]
                jmax_list = sel_t["joint_t_max_list"]
                jarg_list = sel_t["joint_t_arg_list"]
                n_tot = len(flat_phrases)
                img_ids_t = sel_t["img_ids_t"]
                slf_b, slm_b = sel_t["slf_b"], sel_t["slm_b"]
                z_pres_t, z_cond_t, bx_t = sel_t["z_pres_t"], sel_t["z_cond_t"], sel_t["bx_t"]
                hs_t_all, hs_t_top2 = sel_t["hs_t_all"], sel_t["hs_t_top2"]
                t_fused = sel_t["t_fused"]

                pos_q_cands = [qi for qi, jm in enumerate(jmax_list) if jm > 0.12]
                if len(pos_q_cands) > 8:
                    pos_q_cands.sort(key=lambda qi: jmax_list[qi], reverse=True)
                    pos_q_cands = pos_q_cands[:8]
                pos_q_list = pos_q_cands
                pos_q_idx = torch.tensor(pos_q_list, dtype=torch.long, device=device)

                g_sz = model.grid_size
                is_1stage_pix = int(getattr(model, "pixel_decoder_stages", 3)) == 1
                m_sz = (2 if is_1stage_pix else 4) * g_sz
                t_seg_masks, t_sem_masks, t_inst_emb = None, None, None
                if pos_q_list:
                    seg_t = forward_seg_with_embeds(
                        sam3.segmentation_head,
                        backbone_feats=t_cfpn,
                        obj_queries=hs_t_all[:, pos_q_idx],
                        image_ids=img_ids_t[pos_q_idx],
                        encoder_hidden_states=sel_t["enc_hs_t"][:, pos_q_idx],
                        prompt=sel_t["prompt_after_enc_t"][:, pos_q_idx],
                        prompt_mask=sel_t["pm_t"][pos_q_idx],
                    )
                    t_seg_masks = F.interpolate(seg_t["pred_masks"].float(), size=(m_sz, m_sz), mode="bilinear", align_corners=False)
                    t_sem_masks = F.interpolate(seg_t["semantic_seg"].float(), size=(m_sz, m_sz), mode="bilinear", align_corners=False)
                    t_inst_emb = F.interpolate(seg_t["instance_embeds"].float(), size=(m_sz, m_sz), mode="bilinear", align_corners=False)

                # 1-box visual exemplar on image 0 (or up to 4 batch images under `--only_box_geometry`)
                ex_items: list[tuple[int, torch.Tensor, tuple[torch.Tensor, ...]]] = []
                ex_seed = None
                ex_target = None
                t_ex_seg_masks, t_ex_sem_masks, t_ex_inst_emb = None, None, None
                if only_box_geo or (args.exemplar_every > 0 and (step % args.exemplar_every == 0)):
                    if only_box_geo:
                        seen_bi: set[int] = set()
                        cand_hits = sorted(
                            [qi for qi in range(n_tot) if jmax_list[qi] > 0.35],
                            key=lambda qi: jmax_list[qi],
                            reverse=True,
                        )
                        sel_ex_qs: list[int] = []
                        for qi in cand_hits:
                            bi_q = flat_img_ids[qi]
                            if bi_q not in seen_bi:
                                seen_bi.add(bi_q)
                                sel_ex_qs.append(qi)
                            if len(sel_ex_qs) >= 4:
                                break
                    else:
                        im0_hits = [qi for qi in range(n_tot) if flat_img_ids[qi] == 0 and jmax_list[qi] > 0.40]
                        sel_ex_qs = im0_hits[:1]

                    for q0 in sel_ex_qs:
                        bi_q = flat_img_ids[q0]
                        top_k0 = jarg_list[q0]
                        cxcy = sel_t["pred_boxes_t"][q0, top_k0].float().clone()
                        cxcy[0] = (cxcy[0] + rng.uniform(-0.02, 0.02)).clamp(0.02, 0.98)
                        cxcy[1] = (cxcy[1] + rng.uniform(-0.02, 0.02)).clamp(0.02, 0.98)
                        cxcy[2] = (cxcy[2] * rng.uniform(0.95, 1.05)).clamp(0.02, 1.0)
                        cxcy[3] = (cxcy[3] * rng.uniform(0.95, 1.05)).clamp(0.02, 1.0)
                        seed_q = cxcy.view(1, 1, 4)
                        find_e = FindStage(
                            img_ids=torch.tensor([bi_q], dtype=torch.long, device=device),
                            text_ids=torch.zeros(1, dtype=torch.long, device=device),
                            input_boxes=None, input_boxes_mask=None, input_boxes_label=None,
                            input_points=None, input_points_mask=None,
                        )
                        bb_e = {**bb_out, "language_features": t_vis_lf, "language_mask": t_vis_lm}
                        geo_e = sam3._get_dummy_prompt(num_prompts=1)
                        geo_e.append_boxes(seed_q, torch.ones((1, 1), dtype=torch.long, device=device))
                        pe_t, pme_t, bb_e = sam3._encode_prompt(bb_e, find_e, geo_e)
                        bb_e, ence_t, _ = sam3._run_encoder(bb_e, find_e, pe_t, pme_t)
                        oe_t, hse_t = sam3._run_decoder(
                            memory=ence_t["encoder_hidden_states"], pos_embed=ence_t["pos_embed"], src_mask=ence_t["padding_mask"],
                            out={"encoder_hidden_states": ence_t["encoder_hidden_states"]}, prompt=pe_t, prompt_mask=pme_t, encoder_out=ence_t,
                        )
                        num_o2o_t = int(sam3.transformer.decoder.num_queries)
                        hse_o2o = hse_t[:, :, :num_o2o_t]
                        ex_z_pres_t = oe_t["presence_logit_dec"].float()[0, 0]
                        ex_z_cond_t = oe_t["pred_logits"].float()[0, :num_o2o_t, 0]
                        ex_bx_t = (
                            oe_t["pred_boxes_xyxy"][0, :num_o2o_t].float()
                            if "pred_boxes_xyxy" in oe_t
                            else box_cxcywh_to_xyxy(oe_t["pred_boxes"][0, :num_o2o_t].float())
                        ).clamp(0.0, 1.0)
                        dec_ex_idx = _select_strided_layer_indices(int(model.num_dec_layers), int(hse_o2o.shape[0]))
                        tgt_q = (ex_z_pres_t, ex_z_cond_t, ex_bx_t, hse_o2o[dec_ex_idx, 0].float())
                        ex_items.append((bi_q, seed_q, tgt_q))
                        if not only_box_geo and ex_seed is None:
                            ex_seed, ex_target = seed_q, tgt_q
                            seg_ex_t = forward_seg_with_embeds(
                                sam3.segmentation_head,
                                backbone_feats=[f[:1] for f in t_cfpn],
                                obj_queries=hse_o2o,
                                image_ids=torch.zeros(1, dtype=torch.long, device=device),
                                encoder_hidden_states=ence_t["encoder_hidden_states"],
                                prompt=ence_t["prompt_after_enc"],
                                prompt_mask=pme_t,
                            )
                            t_ex_seg_masks = F.interpolate(seg_ex_t["pred_masks"].float(), size=(m_sz, m_sz), mode="bilinear", align_corners=False)
                            t_ex_sem_masks = F.interpolate(seg_ex_t["semantic_seg"].float(), size=(m_sz, m_sz), mode="bilinear", align_corners=False)
                            t_ex_inst_emb = F.interpolate(seg_ex_t["instance_embeds"].float(), size=(m_sz, m_sz), mode="bilinear", align_corners=False)

            if tcache_dir and step % 100 == 0:
                _sync_and_save_pos_concepts(tcache_dir, pos_memory, rank=rank, world_size=world_size)

            skip_local_backward = False
            if only_box_geo:
                local_has_pos = 1 if len(ex_items) > 0 else 0
                if world_size > 1 and dist.is_available() and dist.is_initialized():
                    any_pos = torch.tensor([local_has_pos], dtype=torch.int32, device=device)
                    dist.all_reduce(any_pos, op=dist.ReduceOp.SUM)
                    if int(any_pos.item()) == 0:
                        sched.step()
                        continue
                    skip_local_backward = local_has_pos == 0
                elif local_has_pos == 0:
                    sched.step()
                    continue
            elif args.only_seg_head and not readout_params and not detr_params and not tune_txt:
                local_has_pos = 1 if (len(pos_q_list) > 0 or t_ex_seg_masks is not None) else 0
                if world_size > 1 and dist.is_available() and dist.is_initialized():
                    any_pos = torch.tensor([local_has_pos], dtype=torch.int32, device=device)
                    dist.all_reduce(any_pos, op=dist.ReduceOp.SUM)
                    if int(any_pos.item()) == 0:
                        sched.step()
                        continue
                    skip_local_backward = local_has_pos == 0
                elif local_has_pos == 0:
                    sched.step()
                    continue

            # Student forward under AMP (when enabled) + loss math strictly in FP32
            loss = torch.tensor(0.0, device=device)
            if not skip_local_backward and only_box_geo:
                x_in = x_t if use_student_amp else x_t.float()
                assert sv_frozen_f is not None and sv_frozen_m is not None
                sv_in = sv_frozen_f if use_student_amp else sv_frozen_f.float()
                with torch.no_grad(), _student_ctx(device, amp_dtype, use_student_amp):
                    bb_s = model.trunk(x_in)
                    _, fpn2_s = model.neck.encode_p2(bb_s)
                ex_losses: list[torch.Tensor] = []
                for bi_q, seed_q, tgt_q in ex_items:
                    with _student_ctx(device, amp_dtype, use_student_amp):
                        oe_s, _ = model.forward_grounding(
                            [fpn2_s[bi_q : bi_q + 1]], sv_in, sv_frozen_m,
                            valid_hw56=[hw56[bi_q]],
                            boxes_cxcywh=seed_q.float(),
                            box_labels=torch.ones((1, 1), dtype=torch.long, device=device),
                        )
                    with _fp32_ctx(device):
                        eb_s = (oe_s["pred_boxes_xyxy"][0].float() if "pred_boxes_xyxy" in oe_s else box_cxcywh_to_xyxy(oe_s["pred_boxes"][0].float())).clamp(0.0, 1.0)
                        l_e, _, p_e, _ = smooth_grounding_loss(
                            oe_s["presence_logit_dec"].float()[0, 0], oe_s["pred_logits"].float()[0, :, 0], eb_s, oe_s["_hs_all"][:, 0].float(),
                            *tgt_q,
                            return_tensor_score=True,
                        )
                        ex_losses.append(l_e)
                        if p_e is not None:
                            pos_ps_t.append(p_e)
                with _fp32_ctx(device):
                    l_anc = compute_readout_anchor_loss(readout_params, readout_init, anchor_w) if readout_params else torch.tensor(0.0, device=device)
                    loss = torch.stack(ex_losses).mean() + l_anc
            elif not skip_local_backward:
                x_in = x_t if use_student_amp else x_t.float()
                l_txt = torch.tensor(0.0, device=device)
                if tune_txt:
                    uniq_phrases = list(dict.fromkeys([*flat_phrases, "visual"]))
                    u_lf_t, u_lm_t = _encode_teacher_only(uniq_phrases)
                    u_tok = tokenizer(uniq_phrases, context_length=32).to(device)
                    with _student_ctx(device, amp_dtype, use_student_amp):
                        u_lf_s, u_lm_s = model.text_encoder.forward_tokens(u_tok)
                    with _fp32_ctx(device):
                        l_txt = compute_text_align_loss(u_lf_s, u_lm_s, u_lf_t, u_lm_t)
                    u_map = {p: i for i, p in enumerate(uniq_phrases)}
                    g_idx = torch.tensor([u_map[p] for p in flat_phrases], dtype=torch.long, device=device)
                    vis_i = u_map["visual"]
                    slf_live = u_lf_s[:, g_idx]
                    slm_b = u_lm_s[g_idx]
                    sv_live = u_lf_s[:, vis_i : vis_i + 1]
                    sv_m = u_lm_s[vis_i : vis_i + 1]
                    slf_in = slf_live if use_student_amp else slf_live.float()
                    sv_in = sv_live if use_student_amp else sv_live.float()
                else:
                    assert slf_b is not None and slm_b is not None and sv_frozen_f is not None and sv_frozen_m is not None
                    slf_in = slf_b if use_student_amp else slf_b.float()
                    sv_in = sv_frozen_f if use_student_amp else sv_frozen_f.float()
                    sv_m = sv_frozen_m

                need_grd_grad = (not args.only_seg_head) or bool(readout_params) or bool(detr_params) or tune_txt
                grd_ctx = contextlib.nullcontext() if need_grd_grad else torch.no_grad()
                s_cap_ctx = s_enc_cap.capture() if (aux_enc_w > 0.0 and need_grd_grad) else contextlib.nullcontext()

                if args.only_seg_head:
                    with torch.no_grad(), _student_ctx(device, amp_dtype, use_student_amp):
                        bb_s = model.trunk(x_in)
                        p2_mid_s, fpn2_s = model.neck.encode_p2(bb_s)
                    with s_cap_ctx, grd_ctx, _student_ctx(device, amp_dtype, use_student_amp):
                        out_s, _ = model.forward_grounding([fpn2_s], slf_in, slm_b, valid_hw56=hw56, img_ids=img_ids_t)
                    with grd_ctx, _student_ctx(device, amp_dtype, use_student_amp):
                        oe_s = None
                        if ex_seed is not None and ex_target is not None:
                            oe_s, _ = model.forward_grounding(
                                [fpn2_s[:1]], sv_in, sv_m,
                                valid_hw56=hw56[:1],
                                boxes_cxcywh=ex_seed.float(),
                                box_labels=torch.ones((1, 1), dtype=torch.long, device=device),
                            )
                    with _student_ctx(device, amp_dtype, use_student_amp):
                        cfpn_s = model.neck.encode_concept(bb_s, p2_mid_s, fpn2_s, need_p0=(not is_1stage_pix))
                    emb2_s, hr0_s, hr1_s = None, None, None
                else:
                    if freeze_trunk:
                        with torch.no_grad(), _student_ctx(device, amp_dtype, use_student_amp):
                            bb_s = model.trunk(x_in)
                        with _student_ctx(device, amp_dtype, use_student_amp):
                            if is_1stage_pix:
                                p2_mid_s, fpn2_s = model.neck.encode_p2(bb_s)
                                shr_s = model.neck.encode_shared_highres(bb_s, p2_mid_s, need_p0=True) if model.neck.shares_highres else None
                                cfpn_s = model.neck.encode_concept(bb_s, p2_mid_s, fpn2_s, shared_hr=shr_s, need_p0=False)
                                emb2_s, (hr0_s, hr1_s) = model.neck.encode_interactive(bb_s, p2_mid_s, fpn2_s, shared_hr=shr_s)
                            else:
                                cfpn_s, emb2_s, (hr0_s, hr1_s) = model.neck(bb_s)
                    else:
                        with _student_ctx(device, amp_dtype, use_student_amp):
                            if is_1stage_pix:
                                bb_s = model.trunk(x_in)
                                p2_mid_s, fpn2_s = model.neck.encode_p2(bb_s)
                                shr_s = model.neck.encode_shared_highres(bb_s, p2_mid_s, need_p0=True) if model.neck.shares_highres else None
                                cfpn_s = model.neck.encode_concept(bb_s, p2_mid_s, fpn2_s, shared_hr=shr_s, need_p0=False)
                                emb2_s, (hr0_s, hr1_s) = model.neck.encode_interactive(bb_s, p2_mid_s, fpn2_s, shared_hr=shr_s)
                            else:
                                cfpn_s, emb2_s, (hr0_s, hr1_s) = model.encode_vision(x_in)
                    with s_cap_ctx, _student_ctx(device, amp_dtype, use_student_amp):
                        out_s, _ = model.forward_grounding(cfpn_s, slf_in, slm_b, valid_hw56=hw56, img_ids=img_ids_t)
                    with _student_ctx(device, amp_dtype, use_student_amp):
                        oe_s = None
                        if ex_seed is not None and ex_target is not None:
                            oe_s, _ = model.forward_grounding(
                                [f[:1] for f in cfpn_s], sv_in, sv_m,
                                valid_hw56=hw56[:1],
                                boxes_cxcywh=ex_seed.float(),
                                box_labels=torch.ones((1, 1), dtype=torch.long, device=device),
                            )

                ex_match_tup = None
                with grd_ctx, _fp32_ctx(device):
                    z_pres_s = out_s["presence_logit_dec"].float()[:, 0]
                    z_cond_s = out_s["pred_logits"].float().squeeze(-1)
                    bx_s = (out_s["pred_boxes_xyxy"].float() if "pred_boxes_xyxy" in out_s else box_cxcywh_to_xyxy(out_s["pred_boxes"].float())).clamp(0.0, 1.0)
                    hs_s_kd = out_s["_hs_all"].float()
                    dec_kd_idx = _select_strided_layer_indices(int(hs_s_kd.shape[0]), int(hs_t_all.shape[0]))
                    hs_t_kd = hs_t_all[dec_kd_idx].float()

                    aux_dec_s_tup: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
                    aux_dec_t_tup: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
                    if (
                        aux_dec_w > 0.0
                        and need_grd_grad
                        and int(hs_s_kd.shape[0]) > 1
                        and "_all_presence_logit_dec" in out_s
                        and "_all_pred_logits" in out_s
                        and "_all_pred_boxes_xyxy" in out_s
                        and "z_pres_t_all" in sel_t
                        and "z_cond_t_all" in sel_t
                        and "bx_t_all" in sel_t
                    ):
                        aux_dec_s_tup = (
                            out_s["_all_presence_logit_dec"][:-1, :, 0].float(),
                            out_s["_all_pred_logits"][:-1, :, :, 0].float(),
                            out_s["_all_pred_boxes_xyxy"][:-1].float().clamp(0.0, 1.0),
                        )
                        aux_dec_t_tup = (
                            sel_t["z_pres_t_all"][:-1],
                            sel_t["z_cond_t_all"][:-1],
                            sel_t["bx_t_all"][:-1],
                        )

                    l_grd_raw, match_by_q, p_sc, n_sc = batch_smooth_grounding_loss(
                        z_pres_s, z_cond_s, bx_s, hs_s_kd,
                        z_pres_t, z_cond_t, bx_t, hs_t_kd,
                        aux_dec_s=aux_dec_s_tup,
                        aux_dec_t=aux_dec_t_tup,
                        aux_dec_weight=aux_dec_w,
                    )
                    # Within-image compositional presence margin loss (`D2`): contrast present vs absent modifiers on same image
                    same_im = img_ids_t.unsqueeze(1) == img_ids_t.unsqueeze(0)
                    pt_prob = z_pres_t.sigmoid()
                    margin_mask = same_im & ((pt_prob.unsqueeze(1) - pt_prob.unsqueeze(0)) > 0.35)
                    cnt_m = margin_mask.float().sum()
                    dz_t = (z_pres_t.unsqueeze(1) - z_pres_t.unsqueeze(0)).clamp(max=8.0)
                    dz_s = z_pres_s.unsqueeze(1) - z_pres_s.unsqueeze(0)
                    l_pm = torch.where(
                        cnt_m > 0.5,
                        (F.softplus(dz_t - dz_s) * margin_mask.float()).sum() / cnt_m.clamp(min=1.0),
                        torch.zeros_like(cnt_m),
                    )
                    l_grd_raw = l_grd_raw + 0.30 * l_pm
                    pos_ps_t.extend(p_sc)
                    neg_ps_t.extend(n_sc)
                    l_ex_raw = torch.tensor(0.0, device=device)
                    if oe_s is not None and ex_target is not None:
                        eb_s = (oe_s["pred_boxes_xyxy"][0].float() if "pred_boxes_xyxy" in oe_s else box_cxcywh_to_xyxy(oe_s["pred_boxes"][0].float())).clamp(0.0, 1.0)
                        l_ex_raw, ex_match_tup, _, _ = smooth_grounding_loss(
                            oe_s["presence_logit_dec"].float()[0, 0], oe_s["pred_logits"].float()[0, :, 0], eb_s, oe_s["_hs_all"][:, 0].float(),
                            *ex_target,
                            return_tensor_score=True,
                        )
                l_grd = l_grd_raw if need_grd_grad else torch.tensor(0.0, device=device)
                l_ex = l_ex_raw if need_grd_grad else torch.tensor(0.0, device=device)

                with _fp32_ctx(device):
                    val_hw_flat = [hw56[i] for i in flat_img_ids]
                    l_aux_enc = torch.tensor(0.0, device=device)
                    t_enc_aux_list = sel_t.get("t_enc_aux")
                    if aux_enc_w > 0.0 and need_grd_grad and t_enc_aux_list and len(s_enc_cap.outputs) == len(t_enc_aux_list):
                        enc_loss_sum = torch.tensor(0.0, device=device)
                        n_enc_sup = 0
                        for si, t_map_i in enumerate(t_enc_aux_list):
                            s_seq_i = s_enc_cap.outputs.get(si)
                            if s_seq_i is not None and s_seq_i.requires_grad:
                                s_map_i = s_seq_i[:, : g_sz * g_sz].permute(0, 2, 1).reshape(n_tot, 256, g_sz, g_sz)
                                enc_loss_sum = enc_loss_sum + valid_feature_kd_loss(s_map_i, t_map_i, val_hw_flat, pad_weight=0.25)
                                n_enc_sup += 1
                        if n_enc_sup > 0:
                            l_aux_enc = enc_loss_sum / float(n_enc_sup)
                    s_enc_cap.clear()

                    if args.only_seg_head:
                        l_feat = (
                            0.5 * valid_feature_kd_loss(cfpn_s[-2], t_cfpn[1], hw112, raw_weight=1.0, pad_weight=0.10)
                            if is_1stage_pix
                            else 0.5 * (
                                valid_feature_kd_loss(cfpn_s[1], t_cfpn[1], hw112, raw_weight=1.0, pad_weight=0.10)
                                + valid_feature_kd_loss(cfpn_s[0], t_cfpn[0], hw224, raw_weight=1.0, pad_weight=0.10)
                            )
                        )
                        l_fus = torch.tensor(0.0, device=device)
                    else:
                        assert emb2_s is not None and hr0_s is not None and hr1_s is not None
                        l_cfpn0 = (
                            0.0
                            if is_1stage_pix
                            else 0.4 * valid_feature_kd_loss(cfpn_s[0], t_cfpn[0], hw224, raw_weight=1.0, pad_weight=0.10)
                        )
                        l_feat = (
                            valid_feature_kd_loss(cfpn_s[-1], t_cfpn[2], hw56, pad_weight=0.25)
                            + 0.4 * valid_feature_kd_loss(cfpn_s[-2], t_cfpn[1], hw112, raw_weight=1.0, pad_weight=0.10)
                            + l_cfpn0
                            + 0.3 * valid_feature_kd_loss(emb2_s, t_emb2, hw56, pad_weight=0.25)
                            + 0.15 * valid_feature_kd_loss(hr1_s, t_sam2[1], hw112, pad_weight=0.10)
                            + 0.15 * valid_feature_kd_loss(hr0_s, t_sam2[0], hw224, pad_weight=0.10)
                        )
                        s_fused = out_s["encoder_hidden_states"][: g_sz * g_sz].permute(1, 2, 0).reshape(n_tot, 256, g_sz, g_sz)
                        l_fus = valid_feature_kd_loss(s_fused, t_fused, val_hw_flat, pad_weight=0.25)

                l_seg_sum = torch.tensor(0.0, device=device)
                l_pix_sum = torch.tensor(0.0, device=device)
                n_seg = 0
                n_pix = 0
                hw_seg = hw112 if is_1stage_pix else hw224
                bnd_w = 0.8 if is_1stage_pix else 0.4
                if pos_q_list and t_seg_masks is not None and t_sem_masks is not None and t_inst_emb is not None:
                    enc_s = out_s["_enc_out"]
                    seg_bb_s = [cfpn_s[-2], cfpn_s[-1].detach()] if is_1stage_pix else [cfpn_s[0], cfpn_s[1], cfpn_s[2].detach()]
                    # Detach 56x56 DETR memory & queries from pixel loss so fpn2 stays purely aligned to semantic grounding!
                    with _student_ctx(device, amp_dtype, use_student_amp):
                        seg_s = forward_seg_with_embeds(
                            model.grounding_head.segmentation_head,
                            backbone_feats=seg_bb_s,
                            obj_queries=out_s["_hs_all"][:, pos_q_idx].detach(),
                            image_ids=enc_s["img_ids"][pos_q_idx],
                            encoder_hidden_states=enc_s["encoder_hidden_states"][:, pos_q_idx].detach(),
                            prompt=enc_s["prompt_after_enc"][:, pos_q_idx].detach(),
                            prompt_mask=enc_s["prompt_mask"][pos_q_idx],
                        )
                    with _fp32_ctx(device):
                        k_txt = len(pos_q_list)
                        l_pix_txt = valid_raw_embed_loss(
                            seg_s["instance_embeds"].float(),
                            t_inst_emb,
                            [hw_seg[flat_img_ids[qi]] for qi in pos_q_list],
                        )
                        l_pix_sum = l_pix_sum + float(k_txt) * l_pix_txt
                        n_pix += k_txt
                        pm_s_all = seg_s["pred_masks"].float()
                        sm_s_all = seg_s["semantic_seg"].float()
                        for li, qi in enumerate(pos_q_list):
                            vh_m, vw_m = hw_seg[flat_img_ids[qi]]
                            sm_l = valid_mask_loss(sm_s_all[li : li + 1], t_sem_masks[li : li + 1], (t_sem_masks[li : li + 1] > 0.0).float(), vh_m, vw_m)
                            if qi in match_by_q:
                                inst_l = iou_gated_inst_seg_loss(
                                    pm_s_all[li], t_seg_masks[li], match_by_q[qi], vh_m, vw_m, bnd_weight=bnd_w
                                )
                                l_seg_sum = l_seg_sum + inst_l + 0.35 * sm_l
                            else:
                                l_seg_sum = l_seg_sum + 0.35 * sm_l
                            n_seg += 1

                # Also supervise `UniversalSegmentationHead` (`l_seg` + `l_pix`) on the visual exemplar branch (`oe_s`)
                if oe_s is not None and ex_match_tup is not None and t_ex_seg_masks is not None and t_ex_sem_masks is not None and t_ex_inst_emb is not None:
                    enc_ex_s = oe_s["_enc_out"]
                    seg_ex_bb = [cfpn_s[-2][:1], cfpn_s[-1][:1].detach()] if is_1stage_pix else [cfpn_s[0][:1], cfpn_s[1][:1], cfpn_s[2][:1].detach()]
                    with _student_ctx(device, amp_dtype, use_student_amp):
                        seg_ex_s = forward_seg_with_embeds(
                            model.grounding_head.segmentation_head,
                            backbone_feats=seg_ex_bb,
                            obj_queries=oe_s["_hs_all"].detach(),
                            image_ids=enc_ex_s["img_ids"],
                            encoder_hidden_states=enc_ex_s["encoder_hidden_states"].detach(),
                            prompt=enc_ex_s["prompt_after_enc"].detach(),
                            prompt_mask=enc_ex_s["prompt_mask"],
                        )
                    with _fp32_ctx(device):
                        vh_e, vw_e = hw_seg[0]
                        l_pix_ex = valid_raw_embed_loss(seg_ex_s["instance_embeds"].float(), t_ex_inst_emb, [(vh_e, vw_e)])
                        l_pix_sum = l_pix_sum + l_pix_ex
                        n_pix += 1
                        sm_ex_l = valid_mask_loss(seg_ex_s["semantic_seg"].float(), t_ex_sem_masks, (t_ex_sem_masks > 0.0).float(), vh_e, vw_e)
                        inst_ex_l = iou_gated_inst_seg_loss(
                            seg_ex_s["pred_masks"].float()[0], t_ex_seg_masks[0], ex_match_tup, vh_e, vw_e, bnd_weight=bnd_w
                        )
                        l_seg_sum = l_seg_sum + inst_ex_l + 0.35 * sm_ex_l
                        n_seg += 1

                l_pix = l_pix_sum / float(n_pix) if n_pix > 0 else torch.tensor(0.0, device=device)
                l_seg = l_seg_sum / float(n_seg) if n_seg > 0 else torch.tensor(0.0, device=device)

                with _fp32_ctx(device):
                    l_anc = compute_readout_anchor_loss(readout_params, readout_init, anchor_w) if readout_params else torch.tensor(0.0, device=device)
                    l_txt_anc = compute_readout_anchor_loss(text_params, text_init, text_anchor_w) if (text_params and text_anchor_w > 0.0) else torch.tensor(0.0, device=device)
                    l_detr_anc = compute_readout_anchor_loss(detr_params, detr_init, detr_anchor_w) if (detr_params and detr_anchor_w > 0.0) else torch.tensor(0.0, device=device)
                    if args.only_seg_head:
                        loss = l_feat + l_grd + aux_enc_w * l_aux_enc + 1.5 * l_pix + 1.5 * l_seg + 0.5 * l_ex + l_txt + l_anc + l_txt_anc + l_detr_anc
                    else:
                        loss = 0.55 * l_feat + l_grd + args.fusion_kd_weight * l_fus + aux_enc_w * l_aux_enc + 1.0 * l_pix + 1.25 * l_seg + 0.5 * l_ex + l_txt + l_anc + l_txt_anc + l_detr_anc

            _backward_and_step(loss, opt, scaler, all_trainable, device, world_size, skip_backward=skip_local_backward)
            sched.step()
            run_loss_t = run_loss_t + loss.detach()
            n_acc += 1

            if rank == 0 and (step == args.start_step + 1 or step % 150 == 0 or step == args.end_step):
                dt = (time.perf_counter() - t_last) / float(max(1, n_acc))
                pp = float(torch.stack(pos_ps_t).mean().item()) if pos_ps_t else 0.0
                np_ = float(torch.stack(neg_ps_t).mean().item()) if neg_ps_t else 0.0
                print(
                    f"[grounding] Step {step}/{args.end_step} | lr={sched.get_last_lr()[0]:.2e} | "
                    f"loss={float(run_loss_t.item()) / n_acc:.4f} | pos_p={pp:.3f} neg_p={np_:.3f} | {dt:.2f}s/step",
                    flush=True,
                )
                run_loss_t.zero_()
                n_acc = 0
                t_last = time.perf_counter()
                pos_ps_t.clear()
                neg_ps_t.clear()
            elif rank != 0 and (step % 150 == 0):
                # Prevent unbounded tensor list growth on non-zero ranks
                pos_ps_t.clear()
                neg_ps_t.clear()

            if args.save_every > 0 and step % args.save_every == 0 and step < args.end_step:
                if trunk_bn_trained and bn_cal_loader is not None:
                    recalibrate_bn_stats(model, bn_cal_loader, device, max_batches=32)
                model._visual_text_cache = None
                if rank == 0:
                    save_student_ckpt(model, _step_ckpt_path(args.out_ckpt, step), {"phase": "grounding", "step": step})

        if tcache_dir:
            _sync_and_save_pos_concepts(tcache_dir, pos_memory, rank=rank, world_size=world_size)

        if trunk_bn_trained and bn_cal_loader is not None:
            n_bn = recalibrate_bn_stats(model, bn_cal_loader, device, max_batches=32)
            if rank == 0 and n_bn > 0:
                print(f"[grounding] Recalibrated BatchNorm running stats over {n_bn} exact cumulative batches", flush=True)

        model._visual_text_cache = None
        if rank == 0:
            if args.save_state:
                sp = Path(args.save_state)
                sp.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "model_raw": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "optimizer": opt.state_dict(),
                        "scheduler": sched.state_dict(),
                        "scaler": scaler.state_dict(),
                        "rng_state": rng.getstate(),
                        "step": args.end_step,
                    },
                    sp,
                )
            save_student_ckpt(model, args.out_ckpt, {"phase": "grounding", "step": args.end_step})
    finally:
        t_enc_cap.close()
        s_enc_cap.close()
        sam3._capture_aux_layers = False
        sam3.transformer.decoder._capture_aux_layers = False
        model.grounding_head._capture_aux_layers = False
        model.grounding_head.transformer.decoder._capture_aux_layers = False


def run_phase_text_align(
    args: argparse.Namespace,
    model: SAM3StudentModel,
    sam3: torch.nn.Module,
    device: str,
    amp_dtype: torch.dtype,
    rank: int = 0,
    world_size: int = 1,
) -> None:
    """Phase 4 (`text_align`): Ultra-fast `<15s` standalone `model.text_encoder` KD on open-vocab + `'visual'` (zero sidecars)."""
    tokenizer = build_sam3_tokenizer(args.repos_dir)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    text_params = setup_text_encoder_tuning(model)

    use_student_amp = _use_student_amp(args, device)
    scaler = _make_grad_scaler(device, amp_dtype, use_student_amp)
    steps = max(1, int(getattr(args, "steps", 300)))
    lr = float(getattr(args, "lr", 2.0e-4))
    bs_txt = max(4, int(getattr(args, "batch_size", 64)))

    opt = torch.optim.AdamW(text_params, lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, build_lr_lambda(warmup_steps=min(30, max(5, steps // 10)), total_steps=steps))

    vocab = load_zero_label_vocab(getattr(args, "vocab_file", ""))
    all_phrases = [p for p in vocab["all"] if p != "visual"]
    rng = random.Random(2031 + rank * 9973)
    t_txt_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_teacher_text(phrases: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        missing = [p for p in dict.fromkeys(phrases) if p not in t_txt_cache]
        if missing:
            with torch.no_grad(), _amp_ctx(device, amp_dtype):
                td = sam3.backbone.forward_text(missing, device=device)
                tlf, tlm = td["language_features"], td["language_mask"]
                for i, p in enumerate(missing):
                    t_txt_cache[p] = (tlf[:, i : i + 1].detach(), tlm[i : i + 1].detach())
        return (
            torch.cat([t_txt_cache[p][0] for p in phrases], dim=1),
            torch.cat([t_txt_cache[p][1] for p in phrases], dim=0),
        )

    if rank == 0:
        print(
            f"[Phase: text_align] Distilling text_encoder ({model.text_layers}L, rank={model.text_rank}) "
            f"over vocab={len(all_phrases)} + 'visual' | bs={bs_txt}x{world_size} lr={lr:.2e} steps={steps}...",
            flush=True,
        )
    run_loss_t = torch.tensor(0.0, device=device)
    n_acc = 0
    t_last = time.perf_counter()

    for step in range(1, steps + 1):
        sampled = rng.sample(all_phrases, k=min(bs_txt, len(all_phrases))) if all_phrases else []
        step_phrases = [*sampled, "visual"]
        lf_t, lm_t = _get_teacher_text(step_phrases)
        tok = tokenizer(step_phrases, context_length=32).to(device)
        with _student_ctx(device, amp_dtype, use_student_amp):
            lf_s, lm_s = model.text_encoder.forward_tokens(tok)
        with _fp32_ctx(device):
            l_batch = compute_text_align_loss(lf_s, lm_s, lf_t, lm_t)
            l_vis = compute_text_align_loss(lf_s[:, -1:], lm_s[-1:], lf_t[:, -1:], lm_t[-1:])
            loss = l_batch + 0.5 * l_vis

        _backward_and_step(loss, opt, scaler, text_params, device, world_size)
        sched.step()
        run_loss_t = run_loss_t + loss.detach()
        n_acc += 1

        if rank == 0 and (step == 1 or step % 50 == 0 or step == steps):
            dt = (time.perf_counter() - t_last) / float(max(1, n_acc))
            print(
                f"[text_align] Step {step}/{steps} | lr={sched.get_last_lr()[0]:.2e} | "
                f"loss={float(run_loss_t.item()) / n_acc:.4f} | {dt * 1000.0:.1f}ms/step",
                flush=True,
            )
            run_loss_t.zero_()
            n_acc = 0
            t_last = time.perf_counter()

    model.eval()
    model._clear_runtime_caches()
    if rank == 0 and getattr(args, "out_ckpt", ""):
        save_student_ckpt(model, args.out_ckpt, {"phase": "text_align", "steps": steps})


def sample_teacher_interactive_proposals(
    sam3: Any,
    stt: dict[str, Any],
    nh: int,
    nw: int,
    nh224: int,
    nw224: int,
    m_sz: int,
    rng: random.Random,
    device: str,
    max_proposals: int = 3,
    grid_side: int = 4,
    iou_thr: float = 0.85,
    min_area_224: int = 4,
    dedup_iou_thr: float = 0.55,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Generate deduplicated `(tgt_bin, box_896)` proposals purely from SAM 3 teacher on a jittered point grid."""
    g = max(1, int(grid_side))
    pts_xy: list[list[float]] = []
    for gy in range(g):
        for gx in range(g):
            ux = (gx + rng.uniform(0.20, 0.80)) / float(g)
            uy = (gy + rng.uniform(0.20, 0.80)) / float(g)
            px = float(np.clip(ux * nw, 2.0, max(2.0, float(nw) - 2.0)))
            py = float(np.clip(uy * nh, 2.0, max(2.0, float(nh) - 2.0)))
            pts_xy.append([px, py])

    pts_b = np.asarray(pts_xy, dtype=np.float32)[:, None, :]
    lbl_b = np.ones((len(pts_xy), 1), dtype=np.int32)
    try:
        tm_np, ti_np, _ = sam3.predict_inst(
            stt,
            point_coords=pts_b,
            point_labels=lbl_b,
            multimask_output=True,
            return_logits=True,
        )
        if tm_np.ndim == 3:
            tm_np = tm_np[None, ...]
            ti_np = ti_np[None, ...]
    except (TypeError, ValueError, AssertionError, RuntimeError):
        tm_list, ti_list = [], []
        for p_idx in range(len(pts_xy)):
            m1, i1, _ = sam3.predict_inst(
                stt,
                point_coords=pts_b[p_idx],
                point_labels=lbl_b[p_idx],
                multimask_output=True,
                return_logits=True,
            )
            tm_list.append(m1)
            ti_list.append(i1)
        tm_np = np.stack(tm_list, axis=0)
        ti_np = np.stack(ti_list, axis=0)

    p_cnt, c_cnt, h_m, w_m = tm_np.shape
    tm_224 = F.interpolate(
        torch.as_tensor(tm_np, dtype=torch.float32, device=device).reshape(p_cnt * c_cnt, 1, h_m, w_m),
        size=(m_sz, m_sz),
        mode="bilinear",
        align_corners=False,
    ).reshape(p_cnt, c_cnt, m_sz, m_sz)

    tbin_all = (tm_224 > 0.0).float()
    if nh224 < m_sz:
        tbin_all[:, :, nh224:, :] = 0.0
    if nw224 < m_sz:
        tbin_all[:, :, :, nw224:] = 0.0

    tbin_valid_np = (tbin_all[:, :, :nh224, :nw224] > 0.5).detach().cpu().numpy()
    areas = tbin_valid_np.reshape(p_cnt, c_cnt, -1).sum(axis=-1)
    max_valid_area = 0.94 * float(nh224 * nw224)
    min_a = max(1, int(min_area_224))

    cands: list[tuple[float, int, int]] = []
    for pi in range(p_cnt):
        for ci in range(c_cnt):
            sc = float(ti_np[pi, ci])
            ar = float(areas[pi, ci])
            if sc > float(iou_thr) and ar >= float(min_a) and ar <= max_valid_area:
                cands.append((sc + rng.uniform(0.0, 0.015), pi, ci))
    cands.sort(key=lambda x: x[0], reverse=True)

    rollouts: list[tuple[torch.Tensor, torch.Tensor]] = []
    kept_valid: list[np.ndarray] = []
    for _, pi, ci in cands:
        if len(rollouts) >= int(max_proposals):
            break
        mv_np = tbin_valid_np[pi, ci]
        is_dup = False
        for prev_np in kept_valid:
            inter = int(np.count_nonzero(mv_np & prev_np))
            union = max(1, int(np.count_nonzero(mv_np | prev_np)))
            if (float(inter) / float(union)) >= float(dedup_iou_thr):
                is_dup = True
                break
        if is_dup:
            continue
        ys_np, xs_np = np.nonzero(mv_np)
        if ys_np.size < min_a:
            continue
        b896 = torch.tensor(
            [
                float(xs_np.min()) * 4.0,
                float(ys_np.min()) * 4.0,
                min(float(nw), float(xs_np.max() + 1) * 4.0),
                min(float(nh), float(ys_np.max() + 1) * 4.0),
            ],
            device=device,
            dtype=torch.float32,
        )
        kept_valid.append(mv_np)
        rollouts.append((tbin_all[pi, ci], b896))
    return rollouts


class InteractiveZipDataset(Dataset):
    """Multi-worker CPU prefetch dataset for Phase 3 (`interactive`) over `MultiZipUnlabeledPool` + cached `xs[-1]`."""

    def __init__(
        self,
        schedule_items: list[tuple[int | str, str, str, bool]],
        img_size: int = 896,
        teacher_resolution: int = 1008,
        teacher_cache_dir: str | Path = "",
        multiscale_crop_prob: float = 0.25,
        seed: int = 42,
        rank: int = 0,
        pool: MultiZipUnlabeledPool | None = None,
    ):
        self.schedule_items = schedule_items  # (zip_idx_or_path, member, cache_id, use_hq)
        self.img_size = int(img_size)
        self.teacher_resolution = int(teacher_resolution)
        self.teacher_cache = TeacherTrunkCache(teacher_cache_dir)
        self.multiscale_crop_prob = max(0.0, min(1.0, float(multiscale_crop_prob)))
        self.seed = int(seed)
        self.rank = int(rank)
        self.pool = pool
        self._readers: dict[tuple[int, str], LazyZipReader] = {}

    def __getstate__(self) -> dict[str, Any]:
        st = dict(self.__dict__)
        st["_readers"] = {}
        return st

    def __len__(self) -> int:
        return len(self.schedule_items)

    def __getitem__(self, idx: int):
        zp, member, cache_id, use_hq = self.schedule_items[idx]
        if self.pool is not None and isinstance(zp, int):
            rgb = self.pool.read_rgb((zp, member))
        else:
            zp_s = str(zp)
            rk = (os.getpid(), zp_s)
            reader = self._readers.get(rk)
            if reader is None:
                reader = LazyZipReader(zp_s)
                self._readers[rk] = reader
            rgb = reader.read_rgb(member)
        base_seed = (self.seed * 1000003) + int(idx) * 9176 + 17
        coin_rng = random.Random(base_seed)
        is_cropped = (self.multiscale_crop_prob > 0.0) and (coin_rng.random() < self.multiscale_crop_prob)
        if is_cropped:
            crop_rng = random.Random(base_seed + self.rank * 7919)
            rgb = apply_multiscale_crop(rgb, crop_rng, scale_range=(0.55, 0.85))
            xs_cached = None
        else:
            xs_cached = self.teacher_cache.get(cache_id)
        x_s, (nh, nw), _ = preprocess_letterbox(rgb, img_size=self.img_size)
        if xs_cached is None:
            lb_rgb, _, _ = letterbox_rgb(rgb, img_size=self.img_size)
            x_teach: torch.Tensor | None = preprocess_teacher_letterbox(lb_rgb, resolution=self.teacher_resolution)
        else:
            x_teach = None
        return x_s, x_teach, xs_cached, (nh, nw), bool(use_hq), bool(is_cropped)


def _collate_interactive(batch: list[tuple[Any, ...]]) -> dict[str, Any]:
    cols = list(zip(*batch))
    x_s, x_teach, xs_cached, lb_hw, use_hq = cols[:5]
    is_cropped = [bool(c) for c in cols[5]] if len(cols) >= 6 else [False] * len(x_s)
    out: dict[str, Any] = {
        "x_s": torch.stack(x_s, dim=0),
        "xs_cached": list(xs_cached),
        "x_teach_opt": list(x_teach),
        "lb_hw": list(lb_hw),
        "use_hq": list(use_hq),
        "is_cropped": is_cropped,
    }
    if all(t is not None for t in x_teach):
        out["x_teach"] = torch.stack(x_teach, dim=0)
    return out


def _predict_teacher_inst_batched(
    sam3: Any,
    stt: dict[str, Any],
    r_cnt: int,
    **kwargs: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run `sam3.predict_inst` across all `r_cnt` proposals on one image, normalizing `R=1` shapes to `(R, C, ...)`."""
    tm_np, ti_np, tl_np = sam3.predict_inst(stt, **kwargs)
    if tm_np.ndim == 3:
        tm_np = tm_np[None, ...]
    if ti_np.ndim == 1:
        ti_np = ti_np[None, ...]
    if tl_np.ndim == 3:
        tl_np = tl_np[None, ...]
    assert int(tm_np.shape[0]) == r_cnt, f"Expected batch {r_cnt} from predict_inst, got {tm_np.shape}"
    return tm_np, ti_np, tl_np


def run_batched_interactive_rollouts(
    model: SAM3StudentModel,
    sam3: Any,
    stt: dict[str, Any],
    emb2: torch.Tensor,
    hr_feats: list[torch.Tensor],
    rollouts: list[tuple[torch.Tensor, torch.Tensor]],
    nh224: int,
    nw224: int,
    m_sz: int,
    rng: random.Random,
    device: str,
    amp_dtype: torch.dtype = torch.float16,
    use_student_amp: bool = False,
    proposal_seeds: list[int] | None = None,
    min_area_224: int = 4,
    num_rollout_clicks: int = 4,
    unlabeled_pool: MultiZipUnlabeledPool | None = None,
) -> tuple[torch.Tensor, int]:
    """Batch all `R` valid proposals (`R=1..max_proposals`) into `5` batched passes (`1-click`, `2-click`, `3-click`, `box`x2)."""
    min_a = max(1, int(min_area_224))
    valid_props: list[tuple[torch.Tensor, torch.Tensor, np.ndarray, random.Random]] = []
    for idx_r, (tgt_bin, tgt_box_896) in enumerate(rollouts):
        p_seed = proposal_seeds[idx_r] if (proposal_seeds is not None and idx_r < len(proposal_seeds)) else rng.randrange(1 << 30)
        tgt_np = (tgt_bin[:nh224, :nw224] > 0.5).cpu().numpy()
        if int(tgt_np.sum()) >= min_a:
            valid_props.append((tgt_bin, tgt_box_896, tgt_np, random.Random(p_seed)))

    r_cnt = len(valid_props)
    if r_cnt == 0:
        return torch.tensor(0.0, device=device), 0

    tgt_bins = torch.stack([p[0] for p in valid_props], dim=0)
    tgt_boxes = torch.stack([p[1] for p in valid_props], dim=0)
    prop_rngs = [p[3] for p in valid_props]

    pts_lists: list[list[list[float]]] = []
    lbl_lists: list[list[int]] = []
    fallbacks: list[tuple[float, float]] = []
    clicked_sets: list[set[tuple[int, int]]] = []
    for _, _, tgt_np, p_rng in valid_props:
        _, ix1, iy1 = _sample_dt_peak(tgt_np, p_rng, top_frac=0.65)
        px1, py1 = float(ix1) * 4.0 + 2.0, float(iy1) * 4.0 + 2.0
        pts_lists.append([[px1, py1]])
        lbl_lists.append([1])
        fallbacks.append((px1, py1))
        clicked_sets.append({(iy1, ix1)})

    r_idx = torch.arange(r_cnt, device=device)
    pts1_np = np.asarray(pts_lists, dtype=np.float32)
    lbl1_np = np.asarray(lbl_lists, dtype=np.int32)

    # Pass 1/5: Batched 1-click (`multimask_output=True`, `(R, 3, m_sz, m_sz)`)
    with torch.no_grad(), _amp_ctx(device, amp_dtype):
        tm1_np, ti1_np, tl1_np = _predict_teacher_inst_batched(
            sam3, stt, r_cnt, point_coords=pts1_np, point_labels=lbl1_np, multimask_output=True, return_logits=True
        )
        c1 = int(tm1_np.shape[1])
        tm1_224 = F.interpolate(
            torch.from_numpy(tm1_np).float().to(device).reshape(r_cnt * c1, 1, tm1_np.shape[-2], tm1_np.shape[-1]),
            size=(m_sz, m_sz),
            mode="bilinear",
            align_corners=False,
        ).reshape(r_cnt, c1, m_sz, m_sz)
        ti1_t = torch.from_numpy(ti1_np).float().to(device)
        slot_ious = compute_actual_iou(tm1_224, tgt_bins.unsqueeze(1).expand_as(tm1_224), nh224, nw224)
        t_best1 = slot_ious.argmax(dim=1)
        t_best1_np = t_best1.cpu().numpy()
        t_lowres = tl1_np[np.arange(r_cnt), t_best1_np][:, None, :, :]
        best_tm1_bin = (tm1_224[r_idx, t_best1] > 0.0).float()
        tgt_err = torch.where((slot_ious[r_idx, t_best1] >= 0.45).view(r_cnt, 1, 1), tgt_bins, best_tm1_bin)

    pts1_t = torch.from_numpy(pts1_np).to(device=device, dtype=torch.float32)
    lbl1_t = torch.from_numpy(lbl1_np).to(device=device, dtype=torch.int64)
    with _student_ctx(device, amp_dtype, use_student_amp):
        sm1, si1 = model.decode_interactive(emb2, hr_feats, points=(pts1_t, lbl1_t), multimask_output=True)
    with _fp32_ctx(device):
        t1_bin = (tm1_224 > 0.0).float()
        s1_iou = compute_actual_iou(sm1, t1_bin, nh224, nw224)
        loss_int = (
            valid_mask_loss(sm1, tm1_224, t1_bin, nh224, nw224)
            + 0.5 * F.mse_loss(si1.float(), 0.5 * s1_iou + 0.5 * ti1_t)
            + 0.25 * multimask_iou_kl_loss(si1, s1_iou, ti1_t, temp=0.15)
        )

    s_best1 = si1.detach().argmax(dim=1)
    cur_s_logits = sm1[r_idx, s_best1].unsqueeze(1).detach().clamp(-32.0, 32.0)
    tgt_err_np = (tgt_err[:, :nh224, :nw224] > 0.5).cpu().numpy()

    # Passes 2..K: Batched 2..num_rollout_clicks DT corrective rollouts (`multimask_output=False`)
    n_clicks = max(2, int(num_rollout_clicks))
    for _ in range(2, n_clicks + 1):
        prd_np_all = (cur_s_logits[:, 0, :nh224, :nw224] > 0.0).cpu().numpy()
        for r in range(r_cnt):
            px_c, py_c, lbl_c = _sample_error_click_arrays(
                tgt_err_np[r], prd_np_all[r], nh224, nw224, prop_rngs[r], fallbacks[r], clicked_yx=clicked_sets[r]
            )
            pts_lists[r].append([px_c, py_c])
            lbl_lists[r].append(lbl_c)

        ptsc_np = np.asarray(pts_lists, dtype=np.float32)
        lblc_np = np.asarray(lbl_lists, dtype=np.int32)
        with torch.no_grad(), _amp_ctx(device, amp_dtype):
            tmc_np, tic_np, tlc_np = _predict_teacher_inst_batched(
                sam3,
                stt,
                r_cnt,
                point_coords=ptsc_np,
                point_labels=lblc_np,
                mask_input=t_lowres,
                multimask_output=False,
                return_logits=True,
            )
            tmc_224 = F.interpolate(torch.from_numpy(tmc_np).float().to(device), size=(m_sz, m_sz), mode="bilinear", align_corners=False)
            tic_t = torch.from_numpy(tic_np).float().to(device)
            t_lowres = tlc_np

        ptsc_t = torch.from_numpy(ptsc_np).to(device=device, dtype=torch.float32)
        lblc_t = torch.from_numpy(lblc_np).to(device=device, dtype=torch.int64)
        with _student_ctx(device, amp_dtype, use_student_amp):
            smc, sic = model.decode_interactive(
                emb2, hr_feats, points=(ptsc_t, lblc_t), mask_input=cur_s_logits, multimask_output=False
            )
        with _fp32_ctx(device):
            tc_bin = (tmc_224 > 0.0).float()
            sc_iou = compute_actual_iou(smc, tc_bin, nh224, nw224)
            prev_v = (cur_s_logits[:, 0, :nh224, :nw224] > 0.0).float()
            tc_v = tc_bin[:, 0, :nh224, :nw224]
            err_f = (prev_v != tc_v).float()
            err_cnt = err_f.flatten(1).sum(dim=1)
            px_err_bce = F.binary_cross_entropy_with_logits(smc[:, 0, :nh224, :nw224].float(), tc_v, reduction="none")
            err_bce = torch.where(
                err_cnt > 0.5,
                (px_err_bce * err_f).flatten(1).sum(dim=1) / err_cnt.clamp(min=1.0),
                torch.zeros_like(err_cnt),
            ).mean()
            loss_int = loss_int + 0.90 * (
                valid_mask_loss(smc, tmc_224, tc_bin, nh224, nw224)
                + 0.50 * err_bce
                + 0.35 * valid_dice_only(smc, tc_bin, nh224, nw224)
                + 0.25 * F.mse_loss(sic.float(), 0.5 * sc_iou + 0.5 * tic_t)
            )
        cur_s_logits = smc.detach().clamp(-32.0, 32.0)

    # Box passes: tight + SAM-style ±8% jittered single-mask (`slot 0`, full 1.0 weight) + tight multimask (`slots 1..3`, 0.35 aux)
    boxes_np = tgt_boxes.detach().cpu().numpy().astype(np.float32)
    max_x, max_y = float(nw224) * 4.0, float(nh224) * 4.0
    jit_list = []
    for r_i in range(r_cnt):
        x1, y1, x2, y2 = [float(v) for v in boxes_np[r_i]]
        bw, bh = max(4.0, x2 - x1), max(4.0, y2 - y1)
        jx = min(18.0, 0.08 * bw)
        jy = min(18.0, 0.08 * bh)
        pr = prop_rngs[r_i]
        nx1 = max(0.0, min(max_x - 4.0, x1 + pr.uniform(-jx, jx)))
        ny1 = max(0.0, min(max_y - 4.0, y1 + pr.uniform(-jy, jy)))
        nx2 = max(nx1 + 4.0, min(max_x, x2 + pr.uniform(-jx, jx)))
        ny2 = max(ny1 + 4.0, min(max_y, y2 + pr.uniform(-jy, jy)))
        jit_list.append([nx1, ny1, nx2, ny2])
    jit_boxes_np = np.asarray(jit_list, dtype=np.float32)
    jit_boxes = torch.from_numpy(jit_boxes_np).to(device=device, dtype=torch.float32)

    with torch.no_grad(), _amp_ctx(device, amp_dtype):
        tb0_np, ti0_np, _ = _predict_teacher_inst_batched(sam3, stt, r_cnt, box=boxes_np, multimask_output=False, return_logits=True)
        tbj_np, tij_np, _ = _predict_teacher_inst_batched(sam3, stt, r_cnt, box=jit_boxes_np, multimask_output=False, return_logits=True)
        tb3_np, ti3_np, _ = _predict_teacher_inst_batched(sam3, stt, r_cnt, box=boxes_np, multimask_output=True, return_logits=True)
        tb0_cat = np.concatenate([tb0_np, tbj_np], axis=1)
        tbm0 = F.interpolate(
            torch.from_numpy(tb0_cat).float().to(device).reshape(r_cnt * 2, 1, tb0_cat.shape[-2], tb0_cat.shape[-1]),
            size=(m_sz, m_sz),
            mode="bilinear",
            align_corners=False,
        ).reshape(r_cnt, 2, m_sz, m_sz)
        tbi0 = torch.from_numpy(np.concatenate([ti0_np, tij_np], axis=1)).float().to(device)
        tbm3 = F.interpolate(
            torch.from_numpy(tb3_np).float().to(device).reshape(r_cnt * tb3_np.shape[1], 1, tb3_np.shape[-2], tb3_np.shape[-1]),
            size=(m_sz, m_sz),
            mode="bilinear",
            align_corners=False,
        ).reshape(r_cnt, tb3_np.shape[1], m_sz, m_sz)
        tbi3 = torch.from_numpy(ti3_np).float().to(device)

    with _student_ctx(device, amp_dtype, use_student_amp):
        sb0_t, si0_t = model.decode_interactive(emb2, hr_feats, boxes=tgt_boxes, multimask_output=False)
        sb0_j, si0_j = model.decode_interactive(emb2, hr_feats, boxes=jit_boxes, multimask_output=False)
        sb3, si3 = model.decode_interactive(emb2, hr_feats, boxes=tgt_boxes, multimask_output=True)
    with _fp32_ctx(device):
        sbm0 = torch.cat([sb0_t, sb0_j], dim=1)
        sbi0 = torch.cat([si0_t, si0_j], dim=1)
        tb0_bin = (tbm0 > 0.0).float()
        sb0_iou = compute_actual_iou(sbm0, tb0_bin, nh224, nw224)
        tb3_bin = (tbm3 > 0.0).float()
        sb3_iou = compute_actual_iou(sb3, tb3_bin, nh224, nw224)
        loss_int = loss_int + 1.00 * (
            valid_mask_loss(sbm0, tbm0, tb0_bin, nh224, nw224)
            + 0.35 * valid_dice_only(sbm0, tb0_bin, nh224, nw224)
            + 0.25 * F.mse_loss(sbi0.float(), 0.5 * sb0_iou + 0.5 * tbi0)
        ) + 0.35 * (
            valid_mask_loss(sb3, tbm3, tb3_bin, nh224, nw224)
            + 0.25 * F.mse_loss(si3.float(), 0.5 * sb3_iou + 0.5 * tbi3)
            + 0.25 * multimask_iou_kl_loss(si3, sb3_iou, tbi3, temp=0.15)
        )
    return loss_int, r_cnt


def run_phase_interactive(
    args: argparse.Namespace,
    model: SAM3StudentModel,
    sam3: torch.nn.Module,
    proc,
    data_dir: Path,
    device: str,
    amp_dtype: torch.dtype,
    rank: int = 0,
    world_size: int = 1,
) -> None:
    """Phase 3: Batched `R`-Proposal Pure Interactive `MaskDecoder` KD (`0.00%` grounding drift, teacher-only supervision)."""
    no_mem = sam3.inst_interactive_predictor.model.no_mem_embed.detach().view(1, 256, 1, 1)

    for m in (model.trunk, model.neck, model.grounding_head, model.text_encoder):
        m.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    int_mods = _get_interactive_modules(model)
    trainable = []
    for m in int_mods:
        m.train()
        for p in m.parameters():
            p.requires_grad_(True)
            trainable.append(p)

    use_student_amp = _use_student_amp(args, device)
    scaler = _make_grad_scaler(device, amp_dtype, use_student_amp)
    tcache_dir = getattr(args, "teacher_cache_dir", "")
    teacher_cache = TeacherTrunkCache(tcache_dir)
    non_block = str(device).startswith("cuda")

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, build_lr_lambda(warmup_steps=200, total_steps=args.steps))
    rng = random.Random(2030 + rank * 100003)

    coco_zip = resolve_primary_coco_zip(data_dir)
    default_hq_specs: list[tuple[Path, str]] = []
    for cand_zp, cand_pref in (
        (data_dir / "datasets" / "DIS5K.zip", "DIS5K/DIS-TR/im/"),
        (data_dir / "DIS5K.zip", "DIS5K/DIS-TR/im/"),
        (data_dir / "datasets" / "thin_object_detection.zip", "ThinObject5K/images_train/"),
        (data_dir / "thin_object_detection.zip", "ThinObject5K/images_train/"),
    ):
        if cand_zp.exists():
            default_hq_specs.append((cand_zp, cand_pref))
    extra_specs = [*default_hq_specs, *parse_extra_unlabeled_zips(getattr(args, "extra_unlabeled_zips", ""), data_dir=data_dir)]
    pool = MultiZipUnlabeledPool(
        primary_zip=(coco_zip if coco_zip.exists() else ""),
        extra_zips=extra_specs,
        data_dir=data_dir,
    )
    if len(pool) == 0:
        raise ValueError("No valid unlabeled RGB images found in MultiZipUnlabeledPool for interactive phase.")

    has_primary_coco = coco_zip.exists() and len(pool.zip_paths) > 0 and Path(pool.zip_paths[0]).resolve() == coco_zip.resolve()
    primary_refs: list[tuple[int, str]] = []
    extra_groups: list[list[tuple[int, str]]] = []
    for z_idx, members in enumerate(pool.members_by_zip):
        shuf_z = [(z_idx, m) for m in members]
        random.Random(42 + z_idx * 57).shuffle(shuf_z)
        if teacher_cache.enabled:
            min_c = 128 if (has_primary_coco and z_idx == 0) else 64
            cached_z = [r for r in shuf_z if teacher_cache.has(pool.cache_id(r))]
            if cached_z and (len(cached_z) >= min_c or len(cached_z) == len(shuf_z)):
                sel_z = cached_z
            elif cached_z:
                cset = set(cached_z)
                sel_z = cached_z + [r for r in shuf_z if r not in cset]
            else:
                sel_z = shuf_z
        else:
            sel_z = shuf_z
        if world_size > 1 and len(sel_z) >= world_size:
            sel_z = sel_z[rank::world_size]
        if has_primary_coco and z_idx == 0:
            primary_refs = sel_z
        elif sel_z:
            extra_groups.append(sel_z)

    n_extra_total = sum(len(g) for g in extra_groups)
    n_sched = max(args.steps * 3, args.steps + 64)
    schedule_items: list[tuple[int | str, str, str, bool]] = []
    im_cur = 0
    hq_curs = [0] * len(extra_groups)
    hq_group = 0
    for si in range(n_sched):
        use_hq_i = bool(extra_groups) and (not primary_refs or si % 3 == 2)
        if use_hq_i:
            g = extra_groups[hq_group % len(extra_groups)]
            z_idx, img_m = g[hq_curs[hq_group % len(extra_groups)] % len(g)]
            hq_curs[hq_group % len(extra_groups)] += 1
            hq_group += 1
            schedule_items.append((z_idx, img_m, pool.cache_id((z_idx, img_m)), True))
        else:
            z_idx, rel_p = primary_refs[im_cur % len(primary_refs)]
            im_cur += 1
            schedule_items.append((z_idx, rel_p, pool.cache_id((z_idx, rel_p)), False))

    teacher_res = int(getattr(proc, "resolution", 1008))
    crop_prob = float(getattr(args, "multiscale_crop_prob", 0.25))
    int_ds = InteractiveZipDataset(
        schedule_items=schedule_items,
        img_size=model.img_size,
        teacher_resolution=teacher_res,
        teacher_cache_dir=tcache_dir,
        multiscale_crop_prob=crop_prob,
        seed=2030,
        rank=rank,
        pool=pool,
    )
    loader = _make_dataloader(int_ds, batch_size=1, num_workers=args.num_workers, device=device, collate_fn=_collate_interactive)

    prop_grid_side = int(getattr(args, "proposal_grid_side", 4))
    prop_iou_thr = float(getattr(args, "proposal_iou_thr", 0.85))
    prop_min_area = max(1, int(getattr(args, "proposal_min_area_224", 4)))
    max_props = max(1, int(getattr(args, "max_proposals", 3)))

    if rank == 0:
        print(
            f"[Phase: interactive] Zero-Label Batched MaskDecoder KD ({args.steps} steps, max_proposals={max_props}, "
            f"world_size={world_size}, workers={args.num_workers}, student_amp={use_student_amp}, cache={bool(teacher_cache.enabled)}, "
            f"crop_prob={crop_prob:.2f}, grid={prop_grid_side}x{prop_grid_side} min_area={prop_min_area} iou>{prop_iou_thr:.2f}, "
            f"pool={len(pool)} [{len(pool.zip_paths)} zips, extra_imgs={n_extra_total}])...",
            flush=True,
        )
    run_loss_t = torch.tensor(0.0, device=device)
    n_acc = 0
    t_last = time.perf_counter()
    updates = 0
    batch_iter = iter(loader)

    while updates < args.steps:
        try:
            batch = next(batch_iter)
        except StopIteration:
            batch_iter = iter(loader)
            batch = next(batch_iter)

        m_sz = 4 * model.grid_size
        nh, nw = batch["lb_hw"][0]
        x_s = batch["x_s"].to(device, non_blocking=non_block)
        nh56, nw56 = max(2, round(nh / 16.0)), max(2, round(nw / 16.0))
        nh112, nw112 = max(2, round(nh / 8.0)), max(2, round(nw / 8.0))
        nh224, nw224 = max(2, round(nh / 4.0)), max(2, round(nw / 4.0))

        with torch.no_grad():
            with _amp_ctx(device, amp_dtype):
                bb_out_int = forward_or_cached_teacher_batch(sam3, batch, device, non_block=non_block)
                stt = {
                    "original_height": int(model.img_size),
                    "original_width": int(model.img_size),
                    "backbone_out": bb_out_int,
                }
                t_sam2 = [f.float() for f in stt["backbone_out"]["sam2_backbone_out"]["backbone_fpn"]]
                t_emb2_ref = t_sam2[2] + no_mem.float()
                rollouts = sample_teacher_interactive_proposals(
                    sam3=sam3,
                    stt=stt,
                    nh=nh,
                    nw=nw,
                    nh224=nh224,
                    nw224=nw224,
                    m_sz=m_sz,
                    rng=rng,
                    device=device,
                    max_proposals=max_props,
                    grid_side=prop_grid_side,
                    iou_thr=prop_iou_thr,
                    min_area_224=prop_min_area,
                )

            local_has_prop = 1 if rollouts else 0
            skip_local_backward = False
            if world_size > 1 and dist.is_available() and dist.is_initialized():
                any_prop = torch.tensor([local_has_prop], dtype=torch.int32, device=device)
                dist.all_reduce(any_prop, op=dist.ReduceOp.SUM)
                if int(any_prop.item()) == 0:
                    continue
                skip_local_backward = local_has_prop == 0
            elif local_has_prop == 0:
                continue

            if not skip_local_backward:
                with _student_ctx(device, amp_dtype, use_student_amp):
                    bb = model.trunk(x_s if use_student_amp else x_s.float())
                    p2_mid, fpn2 = model.neck.encode_p2(bb)

        loss = torch.tensor(0.0, device=device)
        if not skip_local_backward:
            with _student_ctx(device, amp_dtype, use_student_amp):
                emb2, hr_feats = model.neck.encode_interactive(bb, p2_mid, fpn2)
            hr0, hr1 = hr_feats
            with _fp32_ctx(device):
                loss = 0.25 * (
                    valid_feature_kd_loss(emb2, t_emb2_ref, [(nh56, nw56)], pad_weight=0.25)
                    + 0.5 * valid_feature_kd_loss(hr1, t_sam2[1], [(nh112, nw112)], pad_weight=0.10)
                    + 0.5 * valid_feature_kd_loss(hr0, t_sam2[0], [(nh224, nw224)], pad_weight=0.10)
                )

            loss_int, n_r = run_batched_interactive_rollouts(
                model=model,
                sam3=sam3,
                stt=stt,
                emb2=emb2,
                hr_feats=hr_feats,
                rollouts=rollouts,
                nh224=nh224,
                nw224=nw224,
                m_sz=m_sz,
                rng=rng,
                device=device,
                amp_dtype=amp_dtype,
                use_student_amp=use_student_amp,
                min_area_224=prop_min_area,
                num_rollout_clicks=int(getattr(args, "num_rollout_clicks", 4)),
                unlabeled_pool=pool,
            )
            if n_r > 0:
                with _fp32_ctx(device):
                    loss = loss + loss_int

        _backward_and_step(loss, opt, scaler, trainable, device, world_size, skip_backward=skip_local_backward)
        sched.step()
        run_loss_t = run_loss_t + loss.detach()
        n_acc += 1
        updates += 1

        if rank == 0 and (updates == 1 or updates % 200 == 0 or updates == args.steps):
            dt = (time.perf_counter() - t_last) / float(max(1, n_acc))
            print(
                f"[interactive] Update {updates}/{args.steps} | lr={sched.get_last_lr()[0]:.2e} | "
                f"loss={float(run_loss_t.item()) / n_acc:.4f} | {dt:.2f}s/step",
                flush=True,
            )
            run_loss_t.zero_()
            n_acc = 0
            t_last = time.perf_counter()

        if rank == 0 and args.save_every > 0 and updates % args.save_every == 0 and updates < args.steps:
            save_student_ckpt(model, _step_ckpt_path(args.out_ckpt, updates), {"phase": "interactive", "steps": updates})

    if rank == 0:
        save_student_ckpt(model, args.out_ckpt, {"phase": "interactive", "steps": args.steps})


def build_arg_parser() -> argparse.ArgumentParser:
    default_workers = 4 if (os.name == "posix" and os.uname().sysname == "Linux" and torch.cuda.is_available()) else 0
    default_student_amp = torch.cuda.is_available()
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", type=str, default="", choices=("", "pyramid", "grounding", "interactive", "text_align"))
    parser.add_argument("--backbone", type=str, default="efficientvit_l1", choices=("efficientvit_l1", "convnext_base_w"))
    parser.add_argument("--neck_variant", type=str, default="dual", choices=("dual", "shared_lite", "shared_global", "dual_global"))
    parser.add_argument("--img_size", type=int, default=896)
    parser.add_argument("--num_enc_layers", type=int, default=6, help="DETR encoder layer count when building from scratch (default 6; 3, 4, or 5 for compact/turbo variants)")
    parser.add_argument("--num_dec_layers", type=int, default=6, help="DETR decoder layer count when building from scratch (default 6; 3 or 4 for compact/turbo variants)")
    parser.add_argument("--pixel_decoder_stages", type=int, default=0, help="PixelDecoder upsampling stages when building from scratch (0=auto default, 1=112x112 turbo, 2/3=224x224)")
    parser.add_argument("--data_dir", type=str, default=AUTO_DATA_DIR)
    parser.add_argument("--repos_dir", type=str, default=AUTO_REPOS_DIR)
    parser.add_argument("--init_ckpt", type=str, default="", help="Student checkpoint from previous phase")
    parser.add_argument("--warmstart_v2_ckpt", type=str, default="", help="Optional v2 checkpoint to warm-start EfficientViT-L1 + shared neck")
    parser.add_argument("--warmstart_student_ckpt", type=str, default="", help="Optional SAM3StudentModel ckpt (e.g. DualPyramidNeck) to warm-start SharedLite/SharedGlobal")
    parser.add_argument("--text_ckpt", type=str, default=os.path.join(AUTO_DATA_DIR, "checkpoints/v2/text_12l_svd192_v2.pt"))
    parser.add_argument("--out_ckpt", type=str, default="")
    parser.add_argument("--resume_state", type=str, default="")
    parser.add_argument("--save_state", type=str, default="")
    parser.add_argument("--save_every", type=int, default=0, help="Save intermediate <out_stem>_step<k>.pt every N steps (0=disabled)")
    parser.add_argument("--num_workers", type=int, default=default_workers, help="DataLoader CPU prefetch workers (default 4 on Linux/CUDA, 0 fallback)")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--start_step", type=int, default=0)
    parser.add_argument("--end_step", type=int, default=3000)
    parser.add_argument("--total_schedule_steps", type=int, default=3000)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--prompts_per_image", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--fusion_kd_weight", type=float, default=0.35)
    parser.add_argument("--aux_dec_weight", type=float, default=0.4, help="Strided intermediate DETR decoder box+logit+presence KD weight in grounding phase (default 0.4 when num_dec_layers > 1, 0.0 to disable)")
    parser.add_argument("--aux_enc_weight", type=float, default=0.3, help="Strided intermediate TransformerEncoderFusion spatial token KD weight in grounding phase (default 0.3, 0.0 to disable)")
    parser.add_argument("--extra_unlabeled_zips", type=str, default="", help="Comma-separated 'zip_path[:prefix_filter],...' unlabeled RGB archives (eval splits & GT masks strictly blocked)")
    parser.add_argument("--exemplar_every", type=int, default=2)
    parser.add_argument("--multiscale_crop_prob", type=float, default=0.25, help="Probability of random multi-scale crop (scale in [0.55, 0.85]) in grounding and interactive phases")
    parser.add_argument("--only_concept_highres", action="store_true")
    parser.add_argument("--only_seg_head", action="store_true")
    parser.add_argument("--only_box_geometry", action="store_true", help="Train ONLY box/point ROI geometry_encoder layers (0.000% text & interactive drift)")
    parser.add_argument("--freeze_trunk", action="store_true", help="Freeze vision trunk completely in grounding phase (0 BN/LiteMLA drift; trains GroupNorm neck + seg + text/readout)")
    parser.add_argument("--text_anchor_w", type=float, default=50.0, help="L2 anchor weight on tuned text_encoder params in grounding phase")
    parser.add_argument("--enable_padding_mask", action="store_true")
    parser.add_argument("--freeze_bn", action="store_true", help="Freeze BatchNorm2d running stats in vision trunk during training")
    parser.add_argument("--dynamic_multimask_stability", action="store_true", help="Enable MaskDecoder dynamic_multimask_via_stability (default False everywhere)")
    parser.add_argument("--teacher_cache_dir", type=str, default="", help="Directory of precomputed FP16 SAM 3 xs[-1] (1024, 72, 72) shards/files")
    parser.add_argument("--build_teacher_cache", action="store_true", help="Precompute FP16 SAM 3 xs[-1] shards into --teacher_cache_dir across 1..N GPUs and exit")
    parser.add_argument("--include_hqseg_cache", dest="include_hqseg_cache", action="store_true", default=True, help="Also precompute unlabeled HQSeg train RGBs in --build_teacher_cache (default True)")
    parser.add_argument("--no_include_hqseg_cache", dest="include_hqseg_cache", action="store_false", help="Skip HQSeg train RGBs in --build_teacher_cache")
    parser.add_argument("--cache_max_images", type=int, default=0, help="Max images to precompute in --build_teacher_cache (0 = all)")
    parser.add_argument("--cache_shard_size", type=int, default=128, help="Images per uncompressed zip shard in --build_teacher_cache")
    parser.add_argument("--student_amp", dest="student_amp", action="store_true", default=default_student_amp, help="Enable AMP + GradScaler on student forward (default True on CUDA)")
    parser.add_argument("--no_student_amp", dest="student_amp", action="store_false", help="Disable AMP on student forward (run student in FP32)")
    parser.add_argument("--tune_text_encoder", dest="tune_text_encoder", action="store_true", default=None, help="Distill model.text_encoder end-to-end on batch phrases + 'visual' at 0.25x lr (default True when text_layers < 12)")
    parser.add_argument("--no_tune_text_encoder", dest="tune_text_encoder", action="store_false", help="Keep model.text_encoder frozen during grounding")
    parser.add_argument("--tune_readout", action="store_true", help="Unfreeze DETR presence_token* + dot_prod_scoring at 0.15x lr with L2 anchor")
    parser.add_argument("--readout_anchor_w", type=float, default=100.0, help="L2 anchor weight on tuned DETR readout params: w * mean((theta - theta_init)**2)")
    parser.add_argument("--tune_detr", action="store_true", help="Unfreeze DETR encoder/decoder layers (with act_ckpt + L2 anchor) for pruned/co-adapted grounding")
    parser.add_argument("--detr_anchor_w", type=float, default=30.0, help="L2 anchor weight on tuned DETR transformer params")
    parser.add_argument("--detr_lr_mult", type=float, default=0.20, help="LR multiplier on tuned DETR transformer params relative to --lr")
    parser.add_argument("--vocab_file", type=str, default="", help="Optional standalone .txt or .json concept phrase list (default: flat built-in zero-label vocabulary)")
    parser.add_argument("--vocab_pool_size", type=int, default=8, help="Candidate phrases scored per unlabeled image by SAM 3 teacher before selecting --prompts_per_image prompts")
    parser.add_argument("--proposal_grid_side", type=int, default=4, help="Grid side (GxG points) for automatic SAM 3 teacher proposals in --phase interactive (default 4)")
    parser.add_argument("--proposal_iou_thr", type=float, default=0.85, help="Minimum SAM 3 teacher predicted IoU (> thr) for automatic interactive proposals")
    parser.add_argument("--proposal_min_area_224", type=int, default=4, help="Minimum mask area on the 1/4-res (224/256) grid for automatic interactive proposals (default 4)")
    parser.add_argument("--max_proposals", type=int, default=3, help="Max batched proposals per image in --phase interactive (default 3)")
    parser.add_argument("--num_rollout_clicks", type=int, default=4, help="Number of stateful corrective clicks per proposal in --phase interactive (default 4)")
    return parser


def _resolve_cli_overrides(args: argparse.Namespace, argv: list[str] | None = None) -> set[str]:
    """Apply phase-specific CLI defaults/aliases and return explicitly passed `--flag` names."""
    raw_argv = sys.argv[1:] if argv is None else argv
    argv_flags = {a.split("=", 1)[0] for a in raw_argv if a.startswith("--")}
    if args.phase == "text_align":
        if "--steps" not in argv_flags:
            args.steps = 300
        if "--lr" not in argv_flags:
            args.lr = 2.0e-4
        if "--batch_size" not in argv_flags:
            args.batch_size = 64
    elif args.phase == "grounding":
        if "--steps" in argv_flags and "--end_step" not in argv_flags:
            args.end_step = int(args.start_step) + int(args.steps)
            if "--total_schedule_steps" not in argv_flags:
                args.total_schedule_steps = int(args.end_step)
    return argv_flags


def _resolve_init_padding_mask(
    ck_init: Mapping[str, Any],
    args: argparse.Namespace,
    argv_flags: set[str],
) -> bool:
    """Preserve `ck_init['use_padding_mask']` unless `--enable_padding_mask` was explicitly passed on CLI."""
    if "--enable_padding_mask" in argv_flags:
        return bool(args.enable_padding_mask)
    return bool(ck_init.get("use_padding_mask", False))


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    if args.build_teacher_cache:
        if not args.teacher_cache_dir:
            parser.error("--build_teacher_cache requires --teacher_cache_dir")
    else:
        if not args.phase:
            parser.error("the following arguments are required: --phase")
        if not args.out_ckpt:
            parser.error("the following arguments are required: --out_ckpt")

    argv_flags = _resolve_cli_overrides(args)

    os.environ["HF_HUB_OFFLINE"] = "1"
    data_dir = Path(args.data_dir)
    os.environ["HF_HOME"] = str(data_dir / "checkpoints" / "openclip_cache")
    ensure_repo_paths(args.repos_dir)

    rank, _local_rank, world_size, device = init_distributed()
    amp_dtype = torch.bfloat16 if (str(device).startswith("cuda") and cuda_supports_hw_bf16()) else torch.float16

    try:
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        need_full_heads = not bool(args.build_teacher_cache or args.phase == "text_align")
        sam3 = build_sam3_image_model(
            checkpoint_path=str(data_dir / "checkpoints" / "sam3.pt"),
            load_from_HF=False,
            device=device,
            eval_mode=True,
            enable_segmentation=need_full_heads,
            enable_inst_interactivity=need_full_heads,
        ).to(device)
        reset_leaked_cuda_autocast()
        prepare_frozen_sam3_teacher(sam3)
        proc = Sam3Processor(sam3, device=device, confidence_threshold=0.35) if args.phase != "text_align" else None

        if args.build_teacher_cache:
            build_teacher_cache(args, sam3, proc, data_dir, device, amp_dtype, rank=rank, world_size=world_size)
            return

        if args.init_ckpt and Path(args.init_ckpt).exists():
            model, ck_init = load_student_model(args.init_ckpt, repos_dir=args.repos_dir, device=device, eval_mode=False)
            model.use_padding_mask = _resolve_init_padding_mask(ck_init, args, argv_flags)
            dms = bool(ck_init.get("dynamic_multimask_stability", getattr(model, "dynamic_multimask_stability", False)))
            model.dynamic_multimask_stability = dms
            model.mask_decoder.dynamic_multimask_via_stability = dms
            if bool(ck_init.get("warmstarted_shared_stem", False)):
                model._locked_shared_stem = True  # type: ignore[attr-defined]
        else:
            t_rank, t_layers, t_loops = _infer_text_ckpt_arch(args.text_ckpt, fallback_student_ckpt=args.warmstart_student_ckpt)
            model = SAM3StudentModel(
                backbone_name=args.backbone,
                img_size=args.img_size,
                neck_variant=args.neck_variant,
                num_enc_layers=int(args.num_enc_layers),
                num_dec_layers=int(args.num_dec_layers),
                text_rank=t_rank,
                text_layers=t_layers,
                text_loops=t_loops,
                use_padding_mask=bool(args.enable_padding_mask),
                pixel_decoder_stages=(None if int(args.pixel_decoder_stages) <= 0 else int(args.pixel_decoder_stages)),
                repos_dir=args.repos_dir,
            )
            copy_sam3_pretrained_heads(model, sam3, args.text_ckpt, args=args)
            if args.warmstart_student_ckpt:
                warmstart_from_student_ckpt(model, args.warmstart_student_ckpt)
            else:
                init_vision_trunk(model, data_dir, warmstart_v2_ckpt=args.warmstart_v2_ckpt)
            model = model.to(device)

        if args.dynamic_multimask_stability:
            model.dynamic_multimask_stability = True
            model.mask_decoder.dynamic_multimask_via_stability = True

        broadcast_model_state(model, world_size)

        if args.phase == "pyramid":
            run_phase_pyramid(args, model, sam3, proc, data_dir, device, amp_dtype, rank=rank, world_size=world_size)
        elif args.phase == "grounding":
            run_phase_grounding(args, model, sam3, proc, data_dir, device, amp_dtype, rank=rank, world_size=world_size)
        elif args.phase == "text_align":
            run_phase_text_align(args, model, sam3, device, amp_dtype, rank=rank, world_size=world_size)
        else:
            run_phase_interactive(args, model, sam3, proc, data_dir, device, amp_dtype, rank=rank, world_size=world_size)
    finally:
        if world_size > 1 and dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
