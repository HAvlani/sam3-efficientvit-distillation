"""Label-free distillation loss functions for EfficientViT-SAM3 (Stages 1, 2, and 3)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


def valid_feature_kd_loss(s_feat: torch.Tensor, t_feat: torch.Tensor, nh_frac: float, nw_frac: float, pad_weight: float = 0.25) -> torch.Tensor:
    """Eq. (2): LN-MSE + (1 - cos) + 0.5*MSE + 0.5*grad_L1 with valid-region + padded-border weighting."""
    s, t = s_feat.float(), t_feat.float().detach()
    if t.shape[-2:] != s.shape[-2:]:
        t = F.interpolate(t, size=s.shape[-2:], mode="bilinear", align_corners=False)
    h, w = s.shape[-2:]
    nh, nw = max(1, min(h, int(round(nh_frac * h)))), max(1, min(w, int(round(nw_frac * w))))
    mask = torch.full((1, 1, h, w), float(pad_weight), device=s.device)
    mask[:, :, :nh, :nw] = 1.0
    denom = mask.sum().clamp(min=1.0)
    s_ln = F.layer_norm(s.permute(0, 2, 3, 1), (s.shape[1],)).permute(0, 3, 1, 2)
    t_ln = F.layer_norm(t.permute(0, 2, 3, 1), (t.shape[1],)).permute(0, 3, 1, 2)
    ln_mse = (((s_ln - t_ln) ** 2).mean(1, keepdim=True) * mask).sum() / denom
    cos_l = ((1.0 - F.cosine_similarity(s, t, dim=1, eps=1e-6)).unsqueeze(1) * mask).sum() / denom
    raw_mse = (((s - t) ** 2).mean(1, keepdim=True) * mask).sum() / denom
    sv, tv = s[:, :, :nh, :nw], t[:, :, :nh, :nw]
    grad_l1 = (
        0.5 * (((sv[..., 1:] - sv[..., :-1]) - (tv[..., 1:] - tv[..., :-1])).abs().mean()
               + ((sv[:, :, 1:, :] - sv[:, :, :-1, :]) - (tv[:, :, 1:, :] - tv[:, :, :-1, :])).abs().mean())
        if (nh > 1 and nw > 1) else s.new_zeros(())
    )
    return ln_mse + cos_l + 0.5 * raw_mse + 0.5 * grad_l1


def compute_text_align_loss(lf_s: torch.Tensor, lm_s: torch.Tensor, lf_t: torch.Tensor) -> torch.Tensor:
    """Eq. (1): Token-wise (1 - cos) + LN-MSE over non-padded tokens."""
    seq = min(int(lf_s.shape[0]), int(lf_t.shape[0]), int(lm_s.shape[1]))
    s, t, w = lf_s[:seq].float().transpose(0, 1), lf_t[:seq].float().detach().transpose(0, 1), (~lm_s[:, :seq]).float()
    n = w.sum().clamp(min=1.0)
    mse = (((F.layer_norm(s, (s.shape[-1],)) - F.layer_norm(t, (t.shape[-1],))) ** 2).mean(-1) * w).sum() / n
    return ((1.0 - F.cosine_similarity(s, t, dim=-1, eps=1e-8)) * w).sum() / n + mse


def logit_kd_bce(z_s: torch.Tensor, z_t: torch.Tensor) -> torch.Tensor:
    """Temperature-1 and temperature-2 soft binary cross-entropy distillation."""
    return 0.5 * (F.binary_cross_entropy_with_logits(z_s, torch.sigmoid(z_t)) + 4.0 * F.binary_cross_entropy_with_logits(0.5 * z_s, torch.sigmoid(0.5 * z_t)))


def valid_mask_loss(logits: torch.Tensor, tgt_logits: torch.Tensor, tgt_bin: torch.Tensor, nh: int, nw: int) -> torch.Tensor:
    """BCE + 0.5*soft_BCE + Dice + 0.4*boundary_BCE inside valid region [:nh, :nw]."""
    lg, tb, ts = logits[..., :nh, :nw].float(), tgt_bin[..., :nh, :nw].float(), torch.sigmoid(tgt_logits[..., :nh, :nw].float())
    bce = F.binary_cross_entropy_with_logits(lg, tb, reduction="none").flatten(-2).mean(-1) + 0.5 * F.binary_cross_entropy_with_logits(lg, ts, reduction="none").flatten(-2).mean(-1)
    pr, tg = lg.sigmoid().flatten(-2), tb.flatten(-2)
    dice = 1.0 - (2.0 * (pr * tg).sum(-1) + 1e-5) / (pr.sum(-1) + tg.sum(-1) + 1e-5)
    lg4, tb4 = lg.reshape(max(1, int(dice.numel())), 1, nh, nw), tb.reshape(max(1, int(dice.numel())), 1, nh, nw)
    bnd = ((F.max_pool2d(tb4, 3, 1, 1) + F.max_pool2d(-tb4, 3, 1, 1)) > 0.5).float()
    cnt = bnd.flatten(1).sum(1)
    bnd_bce = torch.where(cnt > 0.5, (F.binary_cross_entropy_with_logits(lg4, tb4, reduction="none") * bnd).flatten(1).sum(1) / cnt.clamp(min=1.0), torch.zeros_like(cnt)).reshape(dice.shape)
    return (bce + dice + 0.4 * bnd_bce).mean()


def _cxcywh_to_xyxy(b: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = b.unbind(-1)
    return torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1)


def _giou_pairwise_np(b1: np.ndarray, b2: np.ndarray) -> np.ndarray:
    inter = np.clip(np.minimum(b1[:, None, 2:], b2[None, :, 2:]) - np.maximum(b1[:, None, :2], b2[None, :, :2]), 0.0, None).prod(-1)
    union = np.maximum(np.clip(b1[:, 2:] - b1[:, :2], 0.0, None).prod(-1)[:, None] + np.clip(b2[:, 2:] - b2[:, :2], 0.0, None).prod(-1)[None, :] - inter, 1e-6)
    c_area = np.maximum(np.clip(np.maximum(b1[:, None, 2:], b2[None, :, 2:]) - np.minimum(b1[:, None, :2], b2[None, :, :2]), 0.0, None).prod(-1), 1e-6)
    return inter / union - (c_area - union) / c_area


def _giou_diag_torch(b1_xyxy: torch.Tensor, b2_xyxy: torch.Tensor) -> torch.Tensor:
    """Differentiable element-wise Generalized IoU for matched xyxy box pairs."""
    inter = (torch.minimum(b1_xyxy[:, 2:], b2_xyxy[:, 2:]) - torch.maximum(b1_xyxy[:, :2], b2_xyxy[:, :2])).clamp(min=0.0).prod(-1)
    a1 = (b1_xyxy[:, 2:] - b1_xyxy[:, :2]).clamp(min=0.0).prod(-1)
    a2 = (b2_xyxy[:, 2:] - b2_xyxy[:, :2]).clamp(min=0.0).prod(-1)
    union = (a1 + a2 - inter).clamp(min=1e-6)
    c_area = (torch.maximum(b1_xyxy[:, 2:], b2_xyxy[:, 2:]) - torch.minimum(b1_xyxy[:, :2], b2_xyxy[:, :2])).clamp(min=0.0).prod(-1).clamp(min=1e-6)
    return inter / union - (c_area - union) / c_area


def _presence_1d(t: torch.Tensor) -> torch.Tensor:
    """Normalize presence logits from `(B, 1)`, `(L, B, 1)`, or `(B,)` to `(B,)`."""
    x = t.float()
    if x.ndim == 3:
        x = x[-1]
    return x.squeeze(-1).reshape(-1)


def grounding_kd_loss(s_out: dict[str, torch.Tensor], t_out: dict[str, torch.Tensor], aux_dec_w: float = 0.4) -> tuple[torch.Tensor, list[tuple[np.ndarray, np.ndarray]]]:
    """Eq. (3): Presence + Hungarian box/cls KD (differentiable GIoU) + intermediate decoder supervision."""
    s_pres, t_pres = _presence_1d(s_out["presence_logit_dec"]), _presence_1d(t_out["presence_logit_dec"]).detach()
    loss_pres = logit_kd_bce(s_pres, t_pres)
    pos_m, neg_m = t_pres > 0.0, t_pres < -0.5
    if pos_m.any() and neg_m.any():
        loss_pres = loss_pres + 0.25 * F.softplus(1.5 - (s_pres[pos_m].unsqueeze(1) - s_pres[neg_m].unsqueeze(0))).mean()

    sb_all, tb_all = s_out["pred_boxes"].float(), t_out["pred_boxes"].float().detach()
    sl_all, tl_all = s_out["pred_logits"].float().squeeze(-1), t_out["pred_logits"].float().detach().squeeze(-1)
    loss_box, loss_cls, matches, n_m = s_pres.new_zeros(()), s_pres.new_zeros(()), [], 0
    for b in range(sb_all.shape[0]):
        keep = torch.nonzero(torch.sigmoid(tl_all[b]) * torch.sigmoid(t_pres[b]) > 0.25, as_tuple=False).squeeze(-1)
        if keep.numel() == 0:
            matches.append((np.empty(0, np.int64), np.empty(0, np.int64)))
            continue
        sb_np, tb_np = sb_all[b].detach().cpu().numpy(), tb_all[b, keep].cpu().numpy()
        cost = 5.0 * np.abs(sb_np[:, None, :] - tb_np[None, :, :]).sum(-1) - 2.0 * _giou_pairwise_np(
            _cxcywh_to_xyxy(sb_all[b]).detach().cpu().numpy(), _cxcywh_to_xyxy(tb_all[b, keep]).cpu().numpy()
        )
        ri, ci = linear_sum_assignment(cost)
        ti = keep.cpu().numpy()[ci]
        matches.append((ri, ti))
        n_m += 1
        sb_m, tb_m = sb_all[b, ri], tb_all[b, ti]
        giou_d = _giou_diag_torch(_cxcywh_to_xyxy(sb_m), _cxcywh_to_xyxy(tb_m))
        loss_box = loss_box + 5.0 * F.l1_loss(sb_m, tb_m) + 2.0 * (1.0 - giou_d).mean()
        loss_cls = loss_cls + logit_kd_bce(sl_all[b, ri], tl_all[b, ti])

    denom = float(max(1, n_m))
    total = loss_pres + (loss_box + loss_cls) / denom
    if aux_dec_w > 0.0 and "aux_outputs" in s_out and "aux_outputs" in t_out:
        n_aux = min(len(s_out["aux_outputs"]), len(t_out["aux_outputs"]))
        aux_l = s_pres.new_zeros(())
        for sa, ta in zip(s_out["aux_outputs"][:n_aux], t_out["aux_outputs"][:n_aux]):
            if "presence_logit_dec" in sa and "presence_logit_dec" in ta:
                aux_l = aux_l + logit_kd_bce(_presence_1d(sa["presence_logit_dec"]), _presence_1d(ta["presence_logit_dec"]).detach())
            for b, (ri, ti) in enumerate(matches):
                if len(ri) > 0:
                    sb_a, tb_a = sa["pred_boxes"][b, ri].float(), ta["pred_boxes"][b, ti].float().detach()
                    aux_l = aux_l + (2.0 * F.l1_loss(sb_a, tb_a) + (1.0 - _giou_diag_torch(_cxcywh_to_xyxy(sb_a), _cxcywh_to_xyxy(tb_a))).mean() + logit_kd_bce(sa["pred_logits"][b, ri].float().squeeze(-1), ta["pred_logits"][b, ti].float().detach().squeeze(-1))) / denom
        if n_aux > 0:
            total = total + float(aux_dec_w) * (aux_l / n_aux)
    return total, matches


def concept_mask_kd_loss(s_masks: torch.Tensor, t_masks: torch.Tensor, matches: list[tuple[np.ndarray, np.ndarray]], nh: int, nw: int) -> torch.Tensor:
    """Supervise Hungarian-matched parallel concept mask logits against resized teacher masks."""
    losses = []
    for b, (ri, ti) in enumerate(matches):
        if len(ri) == 0:
            continue
        sm = s_masks[b, ri].float()
        tm = F.interpolate(t_masks[b, ti].float().detach().unsqueeze(1), size=sm.shape[-2:], mode="bilinear", align_corners=False).squeeze(1)
        losses.append(valid_mask_loss(sm, tm, (tm > 0.0).float(), nh, nw))
    return torch.stack(losses).mean() if losses else s_masks.new_zeros(())
