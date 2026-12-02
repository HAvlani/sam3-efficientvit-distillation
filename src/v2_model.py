"""EfficientViT-SAM3 Unified Architecture (`896²` Letterbox, Native `[224², 112², 56²]` Pyramid,
Frozen SAM 3 `6E/6D` DETR + `SequenceGeometryEncoder`, `12L` SVD-192 Text Tower, and
Query+Spatial-Conditioned Single `MaskDecoder`).

Single source of truth for:
  - Auto-resolved workspace `AUTO_DATA_DIR` / `AUTO_REPOS_DIR` across macOS, SuperCloud, and ORCD,
  - Standalone `build_sam3_tokenizer` (no `sam3.pt` checkpoint required),
  - Canonical aspect-preserving `896²` letterbox preprocessing & unpadding (`letterbox_rgb`,
    `preprocess_letterbox`, `unpad_mask_logits`, `boxes_lb_to_orig_xyxy`),
  - `NativeSharedFPNNeck` with explicit `encode_fpn2` / `encode_interactive` split and stride-2 `448² -> 224²`
    `s0_edge` boundary skip (zero-initialized for backward compatibility),
  - `EfficientViTSAM3Model` (`UnifiedV2Model` alias) with built-in SAM 3 `autocast` leak reset,
    SAM 3 `concat_points` box encoding (`not_a_point_embed` preserved), train/eval-consistent `MaskDecoder`
    (`dynamic_multimask_via_stability = False`), nonlinear `query_mask_mlp` residual, and instance-specific
    `query_spatial_gate` (`q_k · F_fused`) for crowded/overlapping instances,
  - `load_efficientvit_sam3` (`load_v2_model` alias) & `EfficientViTSAM3Predictor` (`UnifiedV2Predictor` alias).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms import functional as TF

from models_wrapper import ensure_repo_paths
from predictor import StandaloneCompactTextEncoder, _patch_sam3_device_portability
from unified_student import DEFAULT_DATA_DIR, DEFAULT_REPOS_DIR, ResConvGN, build_sam3_interactive_heads, reset_leaked_cuda_autocast

_ROOT_DIR = Path(__file__).resolve().parent.parent
AUTO_REPOS_DIR = str(_ROOT_DIR / "repos") if (_ROOT_DIR / "repos").exists() else DEFAULT_REPOS_DIR
AUTO_DATA_DIR = str(_ROOT_DIR) if (_ROOT_DIR / "datasets").exists() else DEFAULT_DATA_DIR

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_sam3_tokenizer(repos_dir: str | Path = AUTO_REPOS_DIR) -> Any:
    """Build SAM 3's exact BPE `SimpleTokenizer` directly from `sam3/assets` without loading `sam3.pt`."""
    ensure_repo_paths(str(repos_dir))
    import sam3 as _sam3_pkg
    from sam3.model.tokenizer_ve import SimpleTokenizer

    bpe_path = Path(_sam3_pkg.__file__).resolve().parent / "assets" / "bpe_simple_vocab_16e6.txt.gz"
    return SimpleTokenizer(bpe_path=str(bpe_path))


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
    """Resize aspect-preservingly so `max(h, w) == img_size`, ImageNet-normalize, and zero-pad bottom/right."""
    h, w = rgb.shape[:2]
    scale = float(img_size) / float(max(h, w))
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    if not rgb.flags.writeable:
        rgb = np.ascontiguousarray(rgb)
    t = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0)
    t = F.interpolate(t.unsqueeze(0), size=(nh, nw), mode="bilinear", align_corners=False).squeeze(0)
    t = TF.normalize(t, IMAGENET_MEAN, IMAGENET_STD)
    pad_b, pad_r = img_size - nh, img_size - nw
    if pad_b > 0 or pad_r > 0:
        t = F.pad(t, (0, pad_r, 0, pad_b), value=0.0)
    return t, (nh, nw), (h, w)


def unpad_mask_logits(
    logits_224: torch.Tensor,
    nh: int,
    nw: int,
    orig_h: int,
    orig_w: int,
    img_size: int = 896,
    max_chunk: int = 16,
) -> np.ndarray:
    """Official SAM/EfficientViT-SAM two-step mask unpadding (`224 -> img_size -> [:nh, :nw] -> (orig_h, orig_w)`)."""
    n = logits_224.shape[0]
    if n == 0:
        return np.zeros((0, orig_h, orig_w), dtype=bool)
    parts = []
    for s in range(0, n, max_chunk):
        c = logits_224[s : min(n, s + max_chunk)].unsqueeze(1).float()
        up_pad = F.interpolate(c, size=(img_size, img_size), mode="bilinear", align_corners=False)
        cropped = up_pad[:, :, : max(1, nh), : max(1, nw)]
        orig = F.interpolate(cropped, size=(orig_h, orig_w), mode="bilinear", align_corners=False).squeeze(1)
        parts.append((orig > 0.0).cpu().numpy())
    return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)


def boxes_lb_to_orig_xyxy(
    bx_norm: torch.Tensor,
    nh: int,
    nw: int,
    orig_h: int,
    orig_w: int,
    img_size: int = 896,
) -> np.ndarray:
    """Convert `[0, 1]` letterbox-normalized `xyxy` boxes `(N, 4)` to original image pixel `[x1, y1, x2, y2]`."""
    sx = float(img_size) / max(1, nw)
    sy = float(img_size) / max(1, nh)
    b = bx_norm.float().cpu().numpy().copy()
    b[:, [0, 2]] = np.clip(b[:, [0, 2]] * sx * orig_w, 0.0, orig_w)
    b[:, [1, 3]] = np.clip(b[:, [1, 3]] * sy * orig_h, 0.0, orig_h)
    return b


def unpack_grounding_outputs(
    out: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract `(pres_prob (N,), cond_prob (N, Q), joint_prob (N, Q), boxes_xyxy_norm (N, Q, 4))` in float32."""
    from sam3.model.box_ops import box_cxcywh_to_xyxy

    pres = out["presence_logit_dec"].float().sigmoid().squeeze(-1)
    cond = out["pred_logits"].float().sigmoid().squeeze(-1)
    joint = cond * pres.unsqueeze(1)
    boxes = (
        out["pred_boxes_xyxy"].float()
        if "pred_boxes_xyxy" in out
        else box_cxcywh_to_xyxy(out["pred_boxes"].float())
    ).clamp(0.0, 1.0)
    return pres, cond, joint, boxes


class NativeSharedFPNNeck(nn.Module):
    """
    Native-stride GroupNorm FPN for `EfficientViT-L1` at `896²` (`[224², 112², 56²]`):
      - `encode_fpn2(bb)` -> `(p2_mid, fpn2)`: shared `56×56` 256-d representation feeding frozen SAM 3 DETR.
      - `encode_interactive(bb, p2_mid, fpn2)` -> `(emb2, [hr0, hr1])`: interactive & high-res skip features
        for `MaskDecoder`, including a zero-init stride-2 `s0_edge` skip from `stage0` (`448×448 -> 224×224`).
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
        self.s0_edge = nn.Conv2d(c0, 32, kernel_size=3, stride=2, padding=1, bias=True)
        nn.init.zeros_(self.s0_edge.weight)
        nn.init.zeros_(self.s0_edge.bias)

    def encode_fpn2(self, bb: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        s2, s3, s4 = bb["stage2"], bb["stage3"], bb["stage4"]
        h3, w3 = s3.shape[-2:]
        p2_in = (
            F.interpolate(self.lat_s2(s2), size=(h3, w3), mode="bilinear", align_corners=False)
            + self.lat_s3(s3)
            + F.interpolate(self.lat_s4(s4), size=(h3, w3), mode="bilinear", align_corners=False)
        )
        p2_mid = self.fuse_p2(p2_in)
        fpn2 = self.out_p2(self.norm_p2(p2_mid))
        return p2_mid, fpn2

    def encode_interactive(
        self,
        bb: dict[str, torch.Tensor],
        p2_mid: torch.Tensor,
        fpn2: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        s1, s2 = bb["stage1"], bb["stage2"]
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
        if "stage0" in bb:
            hr0 = hr0 + self.s0_edge(bb["stage0"])
        return emb2, [hr0, hr1]

    def forward(self, bb: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        p2_mid, fpn2 = self.encode_fpn2(bb)
        emb2, hr_feats = self.encode_interactive(bb, p2_mid, fpn2)
        return fpn2, emb2, hr_feats


def build_compact_detr_head(
    num_enc_layers: int = 6,
    num_dec_layers: int = 6,
    repos_dir: str = AUTO_REPOS_DIR,
) -> nn.Module:
    """Build SAM 3 `6E/6D` DETR + `geometry_encoder` (no heavy `segmentation_head` or `mask_encoder`)."""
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


class EfficientViTSAM3Model(nn.Module):
    """
    Unified EfficientViT-SAM3 (`896²` letterbox, native `[224², 112², 56²]`):
      - `image_encoder`: `EfficientViT-L1`
      - `neck`: `NativeSharedFPNNeck` (with zero-init `448² -> 224²` `s0_edge` boundary skip)
      - `grounding_head`: `6E/6D` SAM 3 DETR + `SequenceGeometryEncoder`
      - `text_encoder`: `12L` SVD-192 with baked-in `"visual"` / `""` control tokens
      - `prompt_encoder` + `mask_decoder`: single unified 4-slot decoder (`dynamic_multimask_via_stability = False`
        and SAM 3 `concat_points` box encoding for 100% teacher/train/eval alignment)
      - `query_to_mask_proj` + zero-init nonlinear `query_mask_mlp` + instance-specific `query_spatial_gate`
    """

    def __init__(
        self,
        evit_model: nn.Module,
        img_size: int = 896,
        num_enc_layers: int = 6,
        num_dec_layers: int = 6,
        text_rank: int = 192,
        text_layers: int = 12,
        repos_dir: str = AUTO_REPOS_DIR,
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
        reset_leaked_cuda_autocast()

        self.prompt_encoder.image_embedding_size = (self.grid_size, self.grid_size)
        self.prompt_encoder.input_image_size = (img_size, img_size)
        self.prompt_encoder.mask_input_size = (4 * self.grid_size, 4 * self.grid_size)
        self.mask_decoder.dynamic_multimask_via_stability = False
        self.sam3_box_prompt_encoding = True

        self.query_to_mask_proj = nn.Linear(256, 256)
        self.query_mask_mlp = nn.Sequential(
            nn.LayerNorm(256),
            nn.Linear(256, 256),
            nn.GELU(),
            nn.Linear(256, 256),
        )
        nn.init.zeros_(self.query_mask_mlp[-1].weight)
        nn.init.zeros_(self.query_mask_mlp[-1].bias)

        self.fusion_to_mask = nn.Conv2d(256, 256, kernel_size=1, bias=True)
        self.fusion_gate = nn.Parameter(torch.zeros(1, 256, 1, 1))
        self.query_spatial_proj = nn.Linear(256, 256)
        self.query_spatial_gate = nn.Parameter(torch.zeros(1, 256, 1, 1))

    def project_queries(self, queries: torch.Tensor) -> torch.Tensor:
        """Map DETR decoder queries `(K, 256)` into SAM sparse prompt tokens `(K, 1, 256)`."""
        q = self.query_to_mask_proj(queries) + self.query_mask_mlp(queries)
        return q.unsqueeze(1)

    def encode_vision(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        bb = self.image_encoder.backbone(x)
        return self.neck(bb)

    def _decode_masks_chunk(
        self,
        emb2: torch.Tensor,
        hr_feats: list[torch.Tensor],
        points: tuple[torch.Tensor, torch.Tensor] | None = None,
        boxes: torch.Tensor | None = None,
        mask_input: torch.Tensor | None = None,
        extra_sparse_tokens: torch.Tensor | None = None,
        raw_queries: torch.Tensor | None = None,
        fused_feats: torch.Tensor | None = None,
        multimask_output: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        img_emb = emb2
        fused_proj = None
        if fused_feats is not None:
            fused_proj = self.fusion_to_mask(fused_feats.to(emb2.dtype))
            img_emb = emb2 + self.fusion_gate.to(emb2.dtype) * fused_proj

        # Match SAM 3 (`sam1_task_predictor.py` L389-408): encode boxes as `points` with labels `[2, 3]`
        # so `PromptEncoder` preserves `not_a_point_embed` and supports combined box+click prompts.
        if boxes is not None and self.sam3_box_prompt_encoding:
            box_coords = boxes.reshape(-1, 2, 2)
            box_labels = torch.tensor([[2, 3]], dtype=torch.int64, device=boxes.device).expand(boxes.shape[0], -1)
            points = (
                (torch.cat([box_coords, points[0]], dim=1), torch.cat([box_labels, points[1].long()], dim=1))
                if points is not None
                else (box_coords, box_labels)
            )
            boxes = None

        sparse, dense = self.prompt_encoder(points=points, boxes=boxes, masks=mask_input)
        if raw_queries is not None and extra_sparse_tokens is None:
            extra_sparse_tokens = self.project_queries(raw_queries)
        if extra_sparse_tokens is not None:
            sparse = torch.cat([sparse, extra_sparse_tokens.to(sparse.dtype)], dim=1)

        if fused_feats is not None and fused_proj is not None and raw_queries is not None:
            q_sp = self.query_spatial_proj(raw_queries).to(emb2.dtype)
            f_raw = fused_feats.to(emb2.dtype)
            attn = torch.einsum("kc,bchw->khw", q_sp, f_raw).unsqueeze(1) * (1.0 / math.sqrt(256.0))
            inst_mod = self.query_spatial_gate.to(emb2.dtype) * torch.sigmoid(attn) * fused_proj
            dense = dense + inst_mod.to(dense.dtype)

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

    def decode_masks(
        self,
        emb2: torch.Tensor,
        hr_feats: list[torch.Tensor],
        points: tuple[torch.Tensor, torch.Tensor] | None = None,
        boxes: torch.Tensor | None = None,
        mask_input: torch.Tensor | None = None,
        extra_sparse_tokens: torch.Tensor | None = None,
        raw_queries: torch.Tensor | None = None,
        fused_feats: torch.Tensor | None = None,
        multimask_output: bool = True,
        max_chunk: int = 32,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode interactive or query+fusion-conditioned concept prompts (chunked at eval for bounded memory)."""
        n_inst = boxes.shape[0] if boxes is not None else (points[0].shape[0] if points is not None else 1)
        if (not self.training) and n_inst > max_chunk and points is None and mask_input is None:
            m_parts, i_parts = [], []
            for s in range(0, n_inst, max_chunk):
                e = min(n_inst, s + max_chunk)
                m_c, i_c = self._decode_masks_chunk(
                    emb2, hr_feats,
                    boxes=boxes[s:e] if boxes is not None else None,
                    extra_sparse_tokens=extra_sparse_tokens[s:e] if extra_sparse_tokens is not None else None,
                    raw_queries=raw_queries[s:e] if raw_queries is not None else None,
                    fused_feats=fused_feats,
                    multimask_output=multimask_output,
                )
                m_parts.append(m_c)
                i_parts.append(i_c)
            return torch.cat(m_parts, dim=0), torch.cat(i_parts, dim=0)

        return self._decode_masks_chunk(
            emb2, hr_feats,
            points=points, boxes=boxes, mask_input=mask_input,
            extra_sparse_tokens=extra_sparse_tokens, raw_queries=raw_queries,
            fused_feats=fused_feats, multimask_output=multimask_output,
        )

    def extract_fused_map(self, out: dict[str, Any], prompt_idx: int = 0) -> torch.Tensor:
        """Reshape `encoder_hidden_states` `(HW, N, 256)` for one prompt into `(1, 256, grid, grid)`."""
        enc = out["encoder_hidden_states"][: self.grid_size * self.grid_size, prompt_idx : prompt_idx + 1]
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
            lbl = box_labels.long() if box_labels is not None else torch.ones(boxes_cxcywh.shape[:2], dtype=torch.long, device=dev)
            geo.append_boxes(boxes_cxcywh, lbl)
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


# Backward-compatible class alias
UnifiedV2Model = EfficientViTSAM3Model

OPTIONAL_ADAPTER_KEYS = (
    "neck.s0_edge.",
    "query_mask_mlp.",
    "query_spatial_proj.",
    "query_spatial_gate",
)


def load_efficientvit_sam3(
    ckpt_path: str | Path,
    repos_dir: str | Path = AUTO_REPOS_DIR,
    device: str = "cpu",
    eval_mode: bool = True,
    state_dict_override: dict[str, torch.Tensor] | None = None,
) -> tuple[EfficientViTSAM3Model, dict[str, Any]]:
    """Canonical loader for EfficientViT-SAM3 checkpoints with strict unexpected-key validation."""
    ensure_repo_paths(str(repos_dir))
    _patch_sam3_device_portability()
    from efficientvit.sam_model_zoo import create_efficientvit_sam_model

    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = state_dict_override if state_dict_override is not None else ck["state_dict"]
    evit = create_efficientvit_sam_model("efficientvit-sam-l1", pretrained=False)
    model = EfficientViTSAM3Model(
        evit,
        img_size=int(ck.get("img_size", 896)),
        num_enc_layers=int(ck.get("num_enc_layers", 6)),
        num_dec_layers=int(ck.get("num_dec_layers", 6)),
        text_rank=192,
        text_layers=12,
        repos_dir=str(repos_dir),
    )
    # Preserve exact box-prompt & stability-fallback settings when evaluating legacy v2.0 / Stage-2B checkpoints
    if "sam3_box_prompt_encoding" in ck and state_dict_override is None:
        has_new_decoder = bool(ck["sam3_box_prompt_encoding"])
    else:
        qsg = sd.get("query_spatial_gate")
        has_new_decoder = bool(qsg is not None and float(qsg.float().abs().max().item()) > 0.0)
    model.sam3_box_prompt_encoding = has_new_decoder
    model.mask_decoder.dynamic_multimask_via_stability = not has_new_decoder
    missing, unexpected = model.load_state_dict(sd, strict=False)
    bad_missing = [k for k in missing if not k.startswith(OPTIONAL_ADAPTER_KEYS)]
    if bad_missing or unexpected:
        raise RuntimeError(f"Checkpoint mismatch! bad_missing={bad_missing[:5]}, unexpected={unexpected[:5]}")
    model = model.to(device)
    if eval_mode:
        model.eval()
    return model, ck


load_v2_model = load_efficientvit_sam3


class EfficientViTSAM3Predictor:
    """5-mode research predictor for `EfficientViTSAM3Model` (`896²` letterbox, `56×56` grid) on CUDA / MPS / CPU."""

    def __init__(self, model: EfficientViTSAM3Model, tokenizer: Any, device: str):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self._amp_dtype = (
            torch.bfloat16
            if (device == "cuda" and torch.cuda.is_bf16_supported())
            else (torch.float16 if device == "cuda" else torch.float32)
        )
        self._state: dict[str, Any] = {}
        self._text_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    def _autocast(self):
        return torch.autocast(device_type=self.device, dtype=self._amp_dtype, enabled=(self.device == "cuda"))

    def clear_text_cache(self) -> None:
        self._text_cache.clear()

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
        ckpt_path: str | Path = "checkpoints/efficientvit_sam3.pt",
        repos_dir: str | Path = AUTO_REPOS_DIR,
        device: str | None = None,
    ) -> "EfficientViTSAM3Predictor":
        device = device or cls.default_device()
        ckpt_file = Path(ckpt_path)
        if not ckpt_file.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_file}")
        model, _ = load_efficientvit_sam3(ckpt_file, repos_dir=repos_dir, device=device, eval_mode=True)
        return cls(model=model, tokenizer=build_sam3_tokenizer(repos_dir), device=device)

    def _encode_tokens(self, phrases: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        normed = [p.strip() for p in phrases]
        missing = [p for p in dict.fromkeys(normed) if p not in self._text_cache]
        if missing:
            if len(self._text_cache) > 2048:
                self._text_cache.clear()
            tok_t = self.tokenizer(missing, context_length=32).to(self.device)
            with self._autocast():
                lf_m, lm_m = self.model.text_encoder.forward_tokens(tok_t)
            for i, p in enumerate(missing):
                self._text_cache[p] = (lf_m[:, i : i + 1], lm_m[i : i + 1])
        return (
            torch.cat([self._text_cache[p][0] for p in normed], dim=1),
            torch.cat([self._text_cache[p][1] for p in normed], dim=0),
        )

    def _unpad_masks(self, logits_224: torch.Tensor) -> np.ndarray:
        nh, nw = self._state["lb_hw"]
        oh, ow = self._state["orig_hw"]
        return unpad_mask_logits(logits_224, nh, nw, oh, ow, img_size=self.model.img_size)

    def _boxes_to_orig(self, bx_norm: torch.Tensor) -> np.ndarray:
        nh, nw = self._state["lb_hw"]
        oh, ow = self._state["orig_hw"]
        return boxes_lb_to_orig_xyxy(bx_norm, nh, nw, oh, ow, img_size=self.model.img_size)

    @torch.inference_mode()
    def set_image(self, rgb: np.ndarray) -> None:
        x, lb_hw, orig_hw = preprocess_letterbox(rgb, img_size=self.model.img_size)
        x = x.unsqueeze(0).to(self.device)
        with self._autocast():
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
        with self._autocast():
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
        with self._autocast():
            m, iou = self.model.decode_masks(
                self._state["emb2"], self._state["hr_feats"],
                boxes=torch.from_numpy(b).unsqueeze(0).to(self.device), multimask_output=False,
            )
        return self._unpad_masks(m[0])[0], float(iou[0, 0].item())

    def _decode_grounding(
        self,
        out: dict[str, Any],
        hs: torch.Tensor,
        threshold: float,
        max_inst: int = 50,
        nms_iou: float | None = None,
    ) -> list[dict[str, Any]]:
        import torchvision

        pres, _, probs, boxes_n = unpack_grounding_outputs(out)
        results = []
        oh, ow = self._state["orig_hw"]
        for bi in range(probs.shape[0]):
            keep = probs[bi] > threshold
            if not keep.any():
                results.append({
                    "present": False,
                    "presence_score": float(pres[bi].item()),
                    "masks": np.zeros((0, oh, ow), dtype=bool),
                    "union_mask": np.zeros((oh, ow), dtype=bool),
                    "boxes": np.zeros((0, 4), dtype=np.float32),
                    "scores": np.zeros((0,), dtype=np.float32),
                })
                continue
            k_idx = torch.nonzero(keep, as_tuple=False).squeeze(-1)
            if nms_iou is not None and len(k_idx) > 1:
                kept_local = torchvision.ops.nms(boxes_n[bi, k_idx], probs[bi, k_idx], float(nms_iou))
                k_idx = k_idx[kept_local]
            if len(k_idx) > max_inst:
                k_idx = k_idx[torch.topk(probs[bi, k_idx], max_inst).indices]
            f_map = self.model.extract_fused_map(out, prompt_idx=bi)
            with self._autocast():
                pred_m, _ = self.model.decode_masks(
                    self._state["emb2"], self._state["hr_feats"],
                    boxes=boxes_n[bi, k_idx] * float(self.model.img_size),
                    raw_queries=hs[bi, k_idx],
                    fused_feats=f_map,
                    multimask_output=False,
                )
            masks_np = self._unpad_masks(pred_m[:, 0])
            results.append({
                "present": True,
                "presence_score": float(pres[bi].item()),
                "masks": masks_np,
                "union_mask": masks_np.any(axis=0),
                "boxes": self._boxes_to_orig(boxes_n[bi, k_idx]),
                "scores": probs[bi, k_idx].cpu().numpy(),
            })
        return results

    @torch.inference_mode()
    def predict_text(self, phrases: list[str], threshold: float = 0.35, nms_iou: float | None = None) -> dict[str, dict[str, Any]]:
        lf, lm = self._encode_tokens(phrases)
        with self._autocast():
            out, hs = self.model.forward_grounding(self._state["fpn2"], lf, lm)
        res = self._decode_grounding(out, hs, threshold=threshold, nms_iou=nms_iou)
        return dict(zip(phrases, res))

    @torch.inference_mode()
    def predict_exemplar(self, seed_box_xyxy: np.ndarray, threshold: float = 0.35, nms_iou: float | None = None) -> dict[str, Any]:
        nh, nw = self._state["lb_hw"]
        oh, ow = self._state["orig_hw"]
        s = float(self.model.img_size)
        x1, y1, x2, y2 = [float(v) for v in seed_box_xyxy]
        x1n, x2n = (x1 * nw / max(1, ow)) / s, (x2 * nw / max(1, ow)) / s
        y1n, y2n = (y1 * nh / max(1, oh)) / s, (y2 * nh / max(1, oh)) / s
        box_c = torch.tensor([[[0.5 * (x1n + x2n), 0.5 * (y1n + y2n), max(1e-3, x2n - x1n), max(1e-3, y2n - y1n)]]], device=self.device)
        lf, lm = self._encode_tokens(["visual"])
        with self._autocast():
            out, hs = self.model.forward_grounding(
                self._state["fpn2"], lf, lm, boxes_cxcywh=box_c, box_labels=torch.ones((1, 1), dtype=torch.long, device=self.device),
            )
        return self._decode_grounding(out, hs, threshold=threshold, nms_iou=nms_iou)[0]

    @torch.inference_mode()
    def predict_click_find_all(
        self,
        click_xy: tuple[float, float] | np.ndarray,
        point_labels: np.ndarray | None = None,
        threshold: float = 0.35,
        nms_iou: float | None = None,
    ) -> dict[str, Any]:
        pts = np.asarray(click_xy, dtype=np.float32).reshape(-1, 2)
        lbls = np.ones((len(pts),), dtype=np.int64) if point_labels is None else np.asarray(point_labels, dtype=np.int64).reshape(-1)
        seed_mask, seed_iou, _ = self.predict_points(pts, lbls, multimask_output=(len(pts) == 1))
        oh, ow = self._state["orig_hw"]
        ys, xs = np.where(seed_mask)
        if len(xs) >= 4:
            seed_box = np.array([float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)], dtype=np.float32)
        else:
            x0, y0 = float(pts[0, 0]), float(pts[0, 1])
            seed_box = np.array([max(0.0, x0 - 8.0), max(0.0, y0 - 8.0), min(float(ow), x0 + 8.0), min(float(oh), y0 + 8.0)], dtype=np.float32)
        ex_out = self.predict_exemplar(seed_box, threshold=threshold, nms_iou=nms_iou)
        ex_out["seed_mask"] = seed_mask
        ex_out["seed_box"] = seed_box
        ex_out["seed_iou_pred"] = float(seed_iou)
        ex_out["union_mask"] = np.logical_or(ex_out["union_mask"], seed_mask)
        if len(ex_out["masks"]) == 0 and seed_mask.any():
            ex_out["masks"] = seed_mask[None, :, :]
            ex_out["boxes"] = seed_box[None, :]
            ex_out["scores"] = np.array([float(seed_iou)], dtype=np.float32)
        return ex_out


UnifiedV2Predictor = EfficientViTSAM3Predictor
