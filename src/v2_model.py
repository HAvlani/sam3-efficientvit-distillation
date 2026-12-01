"""Unified v2 Architecture (`896²` Letterbox, Native `[224², 112², 56²]` Pyramid,
Compact `4E/3D` DETR, `12L` SVD-192 Text Tower, and Query-Conditioned Single `MaskDecoder`).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms import functional as TF

from models_wrapper import ensure_repo_paths
from predictor import StandaloneCompactTextEncoder, _patch_sam3_device_portability
from unified_student import DEFAULT_REPOS_DIR, ResConvGN, build_sam3_interactive_heads, reset_leaked_cuda_autocast

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def letterbox_rgb(
    rgb: np.ndarray,
    img_size: int = 896,
) -> tuple[np.ndarray, tuple[int, int], tuple[int, int]]:
    """Resize aspect-preservingly so `max(h, w) == img_size` and zero-pad bottom/right to `(img_size, img_size)`."""
    from PIL import Image

    h, w = rgb.shape[:2]
    scale = float(img_size) / float(max(h, w))
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    resized = np.asarray(Image.fromarray(rgb).resize((nw, nh), Image.BILINEAR), dtype=np.uint8)
    canvas = np.zeros((img_size, img_size, 3), dtype=np.uint8)
    canvas[:nh, :nw] = resized
    return canvas, (nh, nw), (h, w)


def preprocess_letterbox(
    rgb: np.ndarray,
    img_size: int = 896,
) -> tuple[torch.Tensor, tuple[int, int], tuple[int, int]]:
    """Resize aspect-preservingly so `max(h, w) == img_size`, pad bottom/right to `(img_size, img_size)`."""
    h, w = rgb.shape[:2]
    scale = float(img_size) / float(max(h, w))
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    t = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0)
    t = F.interpolate(t.unsqueeze(0), size=(nh, nw), mode="bilinear", align_corners=False).squeeze(0)
    t = TF.normalize(t, IMAGENET_MEAN, IMAGENET_STD)
    pad_b, pad_r = img_size - nh, img_size - nw
    if pad_b > 0 or pad_r > 0:
        t = F.pad(t, (0, pad_r, 0, pad_b), value=0.0)
    return t, (nh, nw), (h, w)


class NativeSharedFPNNeck(nn.Module):
    """
    Native-stride GroupNorm FPN for `EfficientViT-L1` at `896²` (`[224², 112², 56²]`):
      - `fpn2` (`56×56`, 256-d): shared directly by `4E/3D` DETR and `MaskDecoder` (via 1×1 `int_proj`).
      - `hr1` (`112×112`, 64-d) and `hr0` (`224×224`, 32-d): high-res skip features for `MaskDecoder`.
    """

    def __init__(
        self,
        in_channels: tuple[int, int, int, int, int] = (32, 64, 128, 256, 512),
        mid_dim: int = 384,
        d_model: int = 256,
    ):
        super().__init__()
        c0, c1, c2, c3, c4 = in_channels
        self.lat_s2 = nn.Sequential(nn.Conv2d(c2, mid_dim, 1, bias=False), nn.GroupNorm(24, mid_dim))
        self.lat_s3 = nn.Sequential(nn.Conv2d(c3, mid_dim, 1, bias=False), nn.GroupNorm(24, mid_dim))
        self.lat_s4 = nn.Sequential(nn.Conv2d(c4, mid_dim, 1, bias=False), nn.GroupNorm(24, mid_dim))
        self.fuse_p2 = nn.Sequential(
            ResConvGN(mid_dim, num_groups=24, dilation=1),
            ResConvGN(mid_dim, num_groups=24, dilation=1),
            ResConvGN(mid_dim, num_groups=24, dilation=2),
            ResConvGN(mid_dim, num_groups=24, dilation=1),
        )
        self.norm_p2 = nn.GroupNorm(24, mid_dim)
        self.out_p2 = nn.Conv2d(mid_dim, d_model, kernel_size=1, bias=True)

        # Single lightweight 1x1 adapter from `fpn2` into `MaskDecoder` space (replaces 3-conv `sam_emb2`)
        self.int_proj = nn.Conv2d(d_model, d_model, kernel_size=1, bias=True)

        self.lat_s1 = nn.Conv2d(c2, d_model, 1, bias=False)
        self.top_p1 = nn.Conv2d(mid_dim, d_model, 1, bias=False)
        self.norm_p1 = nn.GroupNorm(16, d_model)
        self.hr1 = nn.Sequential(
            nn.Conv2d(d_model, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(16, 64),
            nn.GELU(),
            nn.Conv2d(64, 64, kernel_size=1, bias=True),
        )

        self.lat_s0 = nn.Conv2d(c1, 128, 1, bias=False)
        self.top_p0 = nn.Conv2d(d_model, 128, 1, bias=False)
        self.norm_p0 = nn.GroupNorm(16, 128)
        self.hr0 = nn.Sequential(
            nn.Conv2d(128, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 32, kernel_size=1, bias=True),
        )

    def forward(self, bb: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        s1, s2, s3, s4 = bb["stage1"], bb["stage2"], bb["stage3"], bb["stage4"]
        h3, w3 = s3.shape[-2:]
        p2_in = (
            F.interpolate(self.lat_s2(s2), size=(h3, w3), mode="bilinear", align_corners=False)
            + self.lat_s3(s3)
            + F.interpolate(self.lat_s4(s4), size=(h3, w3), mode="bilinear", align_corners=False)
        )
        p2_mid = self.fuse_p2(p2_in)
        fpn2 = self.out_p2(self.norm_p2(p2_mid))
        emb2 = self.int_proj(fpn2)

        h2, w2 = s2.shape[-2:]
        p1_mid = F.gelu(
            self.norm_p1(self.lat_s1(s2) + F.interpolate(self.top_p1(p2_mid), size=(h2, w2), mode="bilinear", align_corners=False))
        )
        hr1 = self.hr1(p1_mid)

        h1, w1 = s1.shape[-2:]
        p0_mid = F.gelu(
            self.norm_p0(self.lat_s0(s1) + F.interpolate(self.top_p0(p1_mid), size=(h1, w1), mode="bilinear", align_corners=False))
        )
        hr0 = self.hr0(p0_mid)
        return fpn2, emb2, [hr0, hr1]


def build_compact_detr_head(
    num_enc_layers: int = 4,
    num_dec_layers: int = 3,
    repos_dir: str = DEFAULT_REPOS_DIR,
) -> nn.Module:
    """Build compact `4E/3D` SAM 3 DETR + `geometry_encoder` (no `segmentation_head` or `mask_encoder`)."""
    ensure_repo_paths(repos_dir)
    _patch_sam3_device_portability()
    from sam3.model.decoder import TransformerDecoder, TransformerDecoderLayer
    from sam3.model.encoder import TransformerEncoderFusion, TransformerEncoderLayer
    from sam3.model.model_misc import MultiheadAttention, TransformerWrapper
    from sam3.model.sam3_image import Sam3Image
    from sam3.model_builder import _create_dot_product_scoring, _create_geometry_encoder, _create_position_encoding

    pos_enc = _create_position_encoding(precompute_resolution=None)

    class _DummyVision(nn.Module):
        def __init__(self, pe: nn.Module):
            super().__init__()
            self.position_encoding = pe

    class _DummyVL(nn.Module):
        def __init__(self, pe: nn.Module):
            super().__init__()
            self.vision_backbone = _DummyVision(pe)

    enc_layer = TransformerEncoderLayer(
        activation="relu",
        d_model=256,
        dim_feedforward=2048,
        dropout=0.1,
        pos_enc_at_attn=True,
        pos_enc_at_cross_attn_keys=False,
        pos_enc_at_cross_attn_queries=False,
        pre_norm=True,
        self_attention=MultiheadAttention(num_heads=8, dropout=0.1, embed_dim=256, batch_first=True, use_fa3=False),
        cross_attention=MultiheadAttention(num_heads=8, dropout=0.1, embed_dim=256, batch_first=True, use_fa3=False),
    )
    encoder = TransformerEncoderFusion(
        layer=enc_layer,
        num_layers=num_enc_layers,
        d_model=256,
        num_feature_levels=1,
        frozen=False,
        use_act_checkpoint=True,
        add_pooled_text_to_img_feat=False,
        pool_text_with_mask=True,
    )
    dec_layer = TransformerDecoderLayer(
        activation="relu",
        d_model=256,
        dim_feedforward=2048,
        dropout=0.1,
        cross_attention=MultiheadAttention(num_heads=8, dropout=0.1, embed_dim=256, use_fa3=False),
        n_heads=8,
        use_text_cross_attention=True,
    )
    decoder = TransformerDecoder(
        layer=dec_layer,
        num_layers=num_dec_layers,
        num_queries=200,
        return_intermediate=True,
        box_refine=True,
        num_o2m_queries=0,
        dac=True,
        boxRPB="log",
        d_model=256,
        frozen=False,
        interaction_layer=None,
        dac_use_selfatt_ln=True,
        resolution=None,
        stride=None,
        use_act_checkpoint=True,
        presence_token=True,
    )
    transformer = TransformerWrapper(encoder=encoder, decoder=decoder, d_model=256)
    geo_enc = _create_geometry_encoder()
    if getattr(geo_enc, "mask_encoder", None) is not None:
        geo_enc.mask_encoder = None
    dot_scorer = _create_dot_product_scoring()

    return Sam3Image(
        backbone=_DummyVL(pos_enc),
        transformer=transformer,
        input_geometry_encoder=geo_enc,
        segmentation_head=None,
        num_feature_levels=1,
        o2m_mask_predict=True,
        dot_prod_scoring=dot_scorer,
        use_instance_query=False,
        multimask_output=True,
        inst_interactive_predictor=None,
    )


class UnifiedV2Model(nn.Module):
    """
    Unified v2 (`896²` letterbox, native `[224², 112², 56²]`):
      - `image_encoder`: `EfficientViT-L1` (`38.04M`)
      - `neck`: `NativeSharedFPNNeck` (`~11.2M`)
      - `grounding_head`: `4E/3D` DETR (`~15.5M`) + `geometry_encoder` (`6.54M`)
      - `text_encoder`: `12L` SVD-192 (`47.96M`)
      - `prompt_encoder` + `mask_decoder`: (`4.22M`, `(56, 56)` / `(896, 896)`)
      - `query_to_mask_proj`: `256 -> 256` linear token bridging DETR query `hs[-1]` into `MaskDecoder`
    """

    def __init__(
        self,
        evit_model: nn.Module,
        img_size: int = 896,
        num_enc_layers: int = 6,
        num_dec_layers: int = 6,
        text_rank: int = 192,
        text_layers: int = 12,
        repos_dir: str = DEFAULT_REPOS_DIR,
    ):
        super().__init__()
        self.img_size = img_size
        self.grid_size = img_size // 16  # 56 for 896
        self.image_encoder = evit_model.image_encoder
        self.neck = NativeSharedFPNNeck()
        self.grounding_head = build_compact_detr_head(
            num_enc_layers=num_enc_layers, num_dec_layers=num_dec_layers, repos_dir=repos_dir
        )
        self.text_encoder = StandaloneCompactTextEncoder(rank=text_rank, num_layers=text_layers, num_loops=1)
        self.prompt_encoder, self.mask_decoder = build_sam3_interactive_heads(repos_dir=repos_dir)
        # Align PromptEncoder to exact native `(grid_size, grid_size)` and `(img_size, img_size)`
        self.prompt_encoder.image_embedding_size = (self.grid_size, self.grid_size)
        self.prompt_encoder.input_image_size = (img_size, img_size)
        self.query_to_mask_proj = nn.Linear(256, 256)
        # Zero-initialized gated dense fusion residual for concept/stuff decoding (`F_mask = emb2 + gamma * W_f(F_fused)`)
        self.fusion_to_mask = nn.Conv2d(256, 256, kernel_size=1, bias=True)
        self.fusion_gate = nn.Parameter(torch.zeros(1, 256, 1, 1))

    def encode_vision(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        bb = self.image_encoder.backbone(x)
        return self.neck(bb)

    def decode_masks(
        self,
        emb2: torch.Tensor,
        hr_feats: list[torch.Tensor],
        points: tuple[torch.Tensor, torch.Tensor] | None = None,
        boxes: torch.Tensor | None = None,
        mask_input: torch.Tensor | None = None,
        extra_sparse_tokens: torch.Tensor | None = None,
        fused_feats: torch.Tensor | None = None,
        multimask_output: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode interactive or query+fusion-conditioned concept prompts through the single `MaskDecoder`."""
        img_emb = emb2
        if fused_feats is not None:
            img_emb = emb2 + self.fusion_gate.to(emb2.dtype) * self.fusion_to_mask(fused_feats.to(emb2.dtype))
        sparse, dense = self.prompt_encoder(points=points, boxes=boxes, masks=mask_input)
        if extra_sparse_tokens is not None:
            sparse = torch.cat([sparse, extra_sparse_tokens.to(sparse.dtype)], dim=1)
        pe = self.prompt_encoder.get_dense_pe().to(device=img_emb.device, dtype=img_emb.dtype)
        low_res_masks, iou_preds, _, _ = self.mask_decoder(
            image_embeddings=img_emb,
            image_pe=pe,
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=multimask_output,
            repeat_image=(sparse.shape[0] > 1),
            high_res_features=hr_feats,
        )
        return low_res_masks, iou_preds

    def extract_fused_map(self, out: dict[str, Any], prompt_idx: int = 0) -> torch.Tensor:
        """Reshape `encoder_hidden_states` `(HW, N, 256)` for one prompt into `(1, 256, grid, grid)`."""
        enc = out["encoder_hidden_states"][:, prompt_idx : prompt_idx + 1]  # (HW, 1, 256)
        return enc.permute(1, 2, 0).reshape(1, 256, self.grid_size, self.grid_size)

    def forward_grounding(
        self,
        fpn2: torch.Tensor,
        lf: torch.Tensor,
        lm: torch.Tensor,
        boxes_cxcywh: torch.Tensor | None = None,
        box_labels: torch.Tensor | None = None,
    ) -> tuple[dict[str, Any], torch.Tensor]:
        from sam3.model.data_misc import FindStage

        n = lf.shape[1]
        dev = fpn2.device
        gh = self.grounding_head
        pos2 = [gh.backbone.vision_backbone.position_encoding(fpn2).to(fpn2.dtype)]
        bb_in = {
            "vision_features": fpn2,
            "vision_pos_enc": pos2,
            "backbone_fpn": [fpn2],
            "language_features": lf,
            "language_mask": lm,
        }
        find_in = FindStage(
            img_ids=torch.zeros(n, dtype=torch.long, device=dev),
            text_ids=torch.arange(n, dtype=torch.long, device=dev),
            input_boxes=None, input_boxes_mask=None, input_boxes_label=None,
            input_points=None, input_points_mask=None,
        )
        geo = gh._get_dummy_prompt(num_prompts=n)
        if boxes_cxcywh is not None and boxes_cxcywh.numel() > 0:
            geo.append_boxes(boxes_cxcywh, box_labels)
        prompt, prompt_mask, bb_in = gh._encode_prompt(bb_in, find_in, geo)
        bb_in, enc_out, _ = gh._run_encoder(bb_in, find_in, prompt, prompt_mask)
        out: dict[str, Any] = {"encoder_hidden_states": enc_out["encoder_hidden_states"]}
        out, hs = gh._run_decoder(
            memory=enc_out["encoder_hidden_states"],
            pos_embed=enc_out["pos_embed"],
            src_mask=enc_out["padding_mask"],
            out=out,
            prompt=prompt,
            prompt_mask=prompt_mask,
            encoder_out=enc_out,
        )
        return out, hs[-1]


class UnifiedV2Predictor:
    """Self-contained 5-mode predictor for `UnifiedV2Model` (`896²` letterbox, `56×56` native grid) on CUDA / MPS / CPU."""

    RELEASE_URL = "https://github.com/HAvlani/sam3-efficientvit-distillation/releases/download/v2.0/v2_unified_896_bf16.pt"

    def __init__(self, model: UnifiedV2Model, tokenizer: Any, device: str):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self._amp_dtype = (
            torch.bfloat16
            if (device == "cuda" and torch.cuda.is_bf16_supported())
            else (torch.float16 if device == "cuda" else torch.float32)
        )
        self._state: dict[str, Any] = {}

    @staticmethod
    def default_device() -> str:
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    @classmethod
    def from_pretrained(
        cls,
        ckpt_path: str | Path = "checkpoints/v2/v2_unified_896_bf16.pt",
        repos_dir: str | Path = DEFAULT_REPOS_DIR,
        device: str | None = None,
    ) -> "UnifiedV2Predictor":
        device = device or cls.default_device()
        ensure_repo_paths(repos_dir)
        from efficientvit.sam_model_zoo import create_efficientvit_sam_model
        from sam3.model.tokenizer_ve import SimpleTokenizer

        ckpt_file = Path(ckpt_path)
        if not ckpt_file.exists():
            ckpt_file.parent.mkdir(parents=True, exist_ok=True)
            print(f"Downloading v2 checkpoint from {cls.RELEASE_URL} -> {ckpt_file} ...")
            torch.hub.download_url_to_file(cls.RELEASE_URL, str(ckpt_file))

        ck = torch.load(str(ckpt_file), map_location="cpu", weights_only=False)
        evit = create_efficientvit_sam_model("efficientvit-sam-l1", pretrained=False)
        model = UnifiedV2Model(
            evit,
            img_size=int(ck.get("img_size", 896)),
            num_enc_layers=int(ck.get("num_enc_layers", 6)),
            num_dec_layers=int(ck.get("num_dec_layers", 6)),
            text_rank=192,
            text_layers=12,
            repos_dir=str(repos_dir),
        )
        reset_leaked_cuda_autocast()
        model.load_state_dict(ck["state_dict"], strict=True)
        model = model.to(device).eval()
        import sam3 as _sam3_pkg

        bpe_path = Path(_sam3_pkg.__file__).resolve().parent / "assets" / "bpe_simple_vocab_16e6.txt.gz"
        return cls(model=model, tokenizer=SimpleTokenizer(bpe_path=str(bpe_path)), device=device)

    def _encode_tokens(self, phrases: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        toks = []
        for p in phrases:
            ids = self.tokenizer.encode(p.lower().strip())
            sot = self.tokenizer.encoder["<start_of_text>"]
            eot = self.tokenizer.encoder["<end_of_text>"]
            seq = [sot] + ids[:30] + [eot]
            seq = seq + [0] * (32 - len(seq))
            toks.append(seq)
        tok_t = torch.tensor(toks, dtype=torch.long, device=self.device)
        return self.model.text_encoder.forward_tokens(tok_t)

    def _unpad_masks(self, logits_224: torch.Tensor) -> np.ndarray:
        nh, nw = self._state["lb_hw"]
        oh, ow = self._state["orig_hw"]
        nh224, nw224 = max(1, round(nh / 4.0)), max(1, round(nw / 4.0))
        up = F.interpolate(logits_224[:, :nh224, :nw224].unsqueeze(1).float(), size=(oh, ow), mode="bilinear", align_corners=False).squeeze(1)
        return (up > 0.0).cpu().numpy()

    def _boxes_to_orig(self, bx_norm: torch.Tensor) -> np.ndarray:
        nh, nw = self._state["lb_hw"]
        oh, ow = self._state["orig_hw"]
        s = float(self.model.img_size)
        b = bx_norm.float().cpu().numpy().copy()
        b[:, [0, 2]] = np.clip(b[:, [0, 2]] * (s / max(1, nw)) * ow, 0.0, ow)
        b[:, [1, 3]] = np.clip(b[:, [1, 3]] * (s / max(1, nh)) * oh, 0.0, oh)
        return b

    @torch.inference_mode()
    def set_image(self, rgb: np.ndarray) -> None:
        x, lb_hw, orig_hw = preprocess_letterbox(rgb, img_size=self.model.img_size)
        x = x.unsqueeze(0).to(self.device)
        with torch.autocast(device_type=self.device, dtype=self._amp_dtype, enabled=(self.device == "cuda")):
            fpn2, emb2, hr_feats = self.model.encode_vision(x)
        self._state = {"fpn2": fpn2, "emb2": emb2, "hr_feats": hr_feats, "lb_hw": lb_hw, "orig_hw": orig_hw}

    @torch.inference_mode()
    def predict_points(
        self,
        point_coords: np.ndarray,
        point_labels: np.ndarray,
        mask_input: torch.Tensor | None = None,
        multimask_output: bool = True,
    ) -> tuple[np.ndarray, float, torch.Tensor]:
        nh, nw = self._state["lb_hw"]
        oh, ow = self._state["orig_hw"]
        pts = np.asarray(point_coords, dtype=np.float32).copy()
        pts[:, 0] *= float(nw) / max(1, ow)
        pts[:, 1] *= float(nh) / max(1, oh)
        pt_t = torch.from_numpy(pts).unsqueeze(0).to(self.device)
        lb_t = torch.as_tensor(point_labels, dtype=torch.int64, device=self.device).unsqueeze(0)
        m, iou = self.model.decode_masks(
            self._state["emb2"], self._state["hr_feats"],
            points=(pt_t, lb_t), mask_input=mask_input, multimask_output=multimask_output,
        )
        best = int(iou[0].argmax().item()) if multimask_output else 0
        return self._unpad_masks(m[0, best : best + 1])[0], float(iou[0, best].item()), m[:, best : best + 1]

    @torch.inference_mode()
    def predict_box(self, box_xyxy: np.ndarray) -> tuple[np.ndarray, float]:
        nh, nw = self._state["lb_hw"]
        oh, ow = self._state["orig_hw"]
        b = np.asarray(box_xyxy, dtype=np.float32).copy()
        b[[0, 2]] *= float(nw) / max(1, ow)
        b[[1, 3]] *= float(nh) / max(1, oh)
        m, iou = self.model.decode_masks(
            self._state["emb2"], self._state["hr_feats"],
            boxes=torch.from_numpy(b).unsqueeze(0).to(self.device), multimask_output=False,
        )
        return self._unpad_masks(m[0])[0], float(iou[0, 0].item())

    def _decode_grounding(self, out: dict[str, Any], hs: torch.Tensor, threshold: float, max_inst: int = 25) -> list[dict[str, Any]]:
        from sam3.model.box_ops import box_cxcywh_to_xyxy

        pres = out["presence_logit_dec"].float().sigmoid()
        probs = (out["pred_logits"].float().sigmoid() * pres.unsqueeze(1)).squeeze(-1)
        boxes_n = (out["pred_boxes_xyxy"].float() if "pred_boxes_xyxy" in out else box_cxcywh_to_xyxy(out["pred_boxes"].float())).clamp(0.0, 1.0)
        results = []
        for bi in range(probs.shape[0]):
            keep = probs[bi] > threshold
            if not keep.any():
                results.append({"masks": np.zeros((0, *self._state["orig_hw"]), dtype=bool), "boxes": np.zeros((0, 4)), "scores": np.zeros((0,))})
                continue
            k_idx = torch.nonzero(keep, as_tuple=False).squeeze(-1)
            if len(k_idx) > max_inst:
                k_idx = k_idx[torch.topk(probs[bi, k_idx], max_inst).indices]
            q_tok = self.model.query_to_mask_proj(hs[bi, k_idx]).unsqueeze(1)
            f_map = self.model.extract_fused_map(out, prompt_idx=bi)
            pred_m, _ = self.model.decode_masks(
                self._state["emb2"], self._state["hr_feats"],
                boxes=boxes_n[bi, k_idx] * float(self.model.img_size),
                extra_sparse_tokens=q_tok, fused_feats=f_map, multimask_output=False,
            )
            results.append({
                "masks": self._unpad_masks(pred_m[:, 0]),
                "boxes": self._boxes_to_orig(boxes_n[bi, k_idx]),
                "scores": probs[bi, k_idx].cpu().numpy(),
            })
        return results

    @torch.inference_mode()
    def predict_text(self, phrases: list[str], threshold: float = 0.35) -> dict[str, dict[str, Any]]:
        lf, lm = self._encode_tokens(phrases)
        out, hs = self.model.forward_grounding(self._state["fpn2"], lf, lm)
        res = self._decode_grounding(out, hs, threshold=threshold)
        return dict(zip(phrases, res))

    @torch.inference_mode()
    def predict_exemplar(self, seed_box_xyxy: np.ndarray, threshold: float = 0.35) -> dict[str, Any]:
        nh, nw = self._state["lb_hw"]
        oh, ow = self._state["orig_hw"]
        s = float(self.model.img_size)
        x1, y1, x2, y2 = [float(v) for v in seed_box_xyxy]
        x1n, x2n = (x1 * nw / max(1, ow)) / s, (x2 * nw / max(1, ow)) / s
        y1n, y2n = (y1 * nh / max(1, oh)) / s, (y2 * nh / max(1, oh)) / s
        box_c = torch.tensor([[[0.5 * (x1n + x2n), 0.5 * (y1n + y2n), max(1e-3, x2n - x1n), max(1e-3, y2n - y1n)]]], device=self.device)
        lf, lm = self._encode_tokens(["visual"])
        out, hs = self.model.forward_grounding(
            self._state["fpn2"], lf, lm, boxes_cxcywh=box_c, box_labels=torch.ones((1, 1), dtype=torch.bool, device=self.device),
        )
        return self._decode_grounding(out, hs, threshold=threshold)[0]

    @torch.inference_mode()
    def predict_click_find_all(self, click_xy: tuple[float, float], threshold: float = 0.35) -> dict[str, Any]:
        seed_mask, _, _ = self.predict_points(np.array([click_xy], dtype=np.float32), np.array([1], dtype=np.int64), multimask_output=True)
        ys, xs = np.where(seed_mask)
        if len(ys) == 0:
            return {"masks": np.zeros((0, *self._state["orig_hw"]), dtype=bool), "boxes": np.zeros((0, 4)), "scores": np.zeros((0,))}
        seed_box = np.array([float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)], dtype=np.float32)
        return self.predict_exemplar(seed_box, threshold=threshold)
