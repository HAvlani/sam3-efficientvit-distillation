"""Label-free distillation loss functions for EfficientViT-SAM3 (Stages 1, 2, and 3)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


def valid_feature_kd_loss(
    s_feat: torch.Tensor, t_feat: torch.Tensor, nh_frac: float, nw_frac: float, pad_weight: float = 0.25
) -> torch.Tensor:
    """Eq. (2): LN-MSE + (1 - cos) + 0.5*MSE + 0.5*grad_L1 with valid-region + padded-border weighting."""
    s = s_feat.float()
    t = t_feat.float().detach()
    if t.shape[-2:] != s.shape[-2:]:
        t = F.interpolate(t, size=s.shape[-2:], mode="bilinear", align_corners=False)
    h, w = s.shape[-2:]
    nh = max(1, min(h, int(round(nh_frac * h))))
    nw = max(1, min(w, int(round(nw_frac * w))))

    mask = torch.full((1, 1, h, w), float(pad_weight), device=s.device, dtype=torch.float32)
    mask[:, :, :nh, :nw] = 1.0
    denom = mask.sum().clamp(min=1.0)

    s_ln = F.layer_norm(s.permute(0, 2, 3, 1), (s.shape[1],)).permute(0, 3, 1, 2)
    t_ln = F.layer_norm(t.permute(0, 2, 3, 1), (t.shape[1],)).permute(0, 3, 1, 2)
    ln_mse = (((s_ln - t_ln) ** 2).mean(dim=1, keepdim=True) * mask).sum() / denom
    cos_l = ((1.0 - F.cosine_similarity(s, t, dim=1, eps=1e-6)).unsqueeze(1) * mask).sum() / denom
    raw_mse = (((s - t) ** 2).mean(dim=1, keepdim=True) * mask).sum() / denom

    sv, tv = s[:, :, :nh, :nw], t[:, :, :nh, :nw]
    gx = (sv[:, :, :, 1:] - sv[:, :, :, :-1]) - (tv[:, :, :, 1:] - tv[:, :, :, :-1])
    gy = (sv[:, :, 1:, :] - sv[:, :, :-1, :]) - (tv[:, :, 1:, :] - tv[:, :, :-1, :])
    grad_l1 = 0.5 * (gx.abs().mean() + gy.abs().mean()) if (nh > 1 and nw > 1) else s.new_zeros(())
    return ln_mse + cos_l + 0.5 * raw_mse + 0.5 * grad_l1


def compute_text_align_loss(lf_s: torch.Tensor, lm_s: torch.Tensor, lf_t: torch.Tensor) -> torch.Tensor:
    """Eq. (1): Token-wise (1 - cos) + LN-MSE over non-padded tokens."""
    seq = min(int(lf_s.shape[0]), int(lf_t.shape[0]), int(lm_s.shape[1]))
    s = lf_s[:seq].float().transpose(0, 1)
    t = lf_t[:seq].float().detach().transpose(0, 1)
    w = (~lm_s[:, :seq]).float()
    n_tok = w.sum().clamp(min=1.0)
    s_ln = F.layer_norm(s, (s.shape[-1],))
    t_ln = F.layer_norm(t, (t.shape[-1],))
    mse = (((s_ln - t_ln) ** 2).mean(dim=-1) * w).sum() / n_tok
    cos = ((1.0 - F.cosine_similarity(s, t, dim=-1, eps=1e-8)) * w).sum() / n_tok
    return cos + mse


def logit_kd_bce(z_s: torch.Tensor, z_t: torch.Tensor) -> torch.Tensor:
    """Temperature-smoothed presence/logit KD (T=1 and T=2)."""
    l1 = F.binary_cross_entropy_with_logits(z_s, torch.sigmoid(z_t))
    l2 = 4.0 * F.binary_cross_entropy_with_logits(0.5 * z_s, torch.sigmoid(0.5 * z_t))
    return 0.5 * (l1 + l2)


def valid_mask_loss(logits: torch.Tensor, tgt_logits: torch.Tensor, tgt_bin: torch.Tensor, nh: int, nw: int) -> torch.Tensor:
    """BCE + 0.5*soft_BCE + Dice + 0.4*boundary_BCE inside valid region [:nh, :nw]."""
    lg = logits[..., :nh, :nw].float()
    tb = tgt_bin[..., :nh, :nw].float()
    ts = torch.sigmoid(tgt_logits[..., :nh, :nw].float())

    bce = (
        F.binary_cross_entropy_with_logits(lg, tb, reduction="none").flatten(-2).mean(-1)
        + 0.5 * F.binary_cross_entropy_with_logits(lg, ts, reduction="none").flatten(-2).mean(-1)
    )
    pr, tg = lg.sigmoid().flatten(-2), tb.flatten(-2)
    dice = 1.0 - (2.0 * (pr * tg).sum(-1) + 1e-5) / (pr.sum(-1) + tg.sum(-1) + 1e-5)

    n_slots = max(1, int(dice.numel()))
    lg4, tb4 = lg.reshape(n_slots, 1, nh, nw), tb.reshape(n_slots, 1, nh, nw)
    bnd = ((F.max_pool2d(tb4, 3, 1, 1) + F.max_pool2d(-tb4, 3, 1, 1)) > 0.5).float()
    cnt = bnd.flatten(1).sum(1)
    px = F.binary_cross_entropy_with_logits(lg4, tb4, reduction="none")
    bnd_bce = torch.where(cnt > 0.5, (px * bnd).flatten(1).sum(1) / cnt.clamp(min=1.0), torch.zeros_like(cnt)).reshape(dice.shape)
    return (bce + dice + 0.4 * bnd_bce).mean()


def _giou_matrix_np(b1: np.ndarray, b2: np.ndarray) -> np.ndarray:
    lt = np.maximum(b1[:, None, :2], b2[None, :, :2])
    rb = np.minimum(b1[:, None, 2:], b2[None, :, 2:])
    inter = np.clip(rb - lt, 0.0, None).prod(axis=-1)
    a1 = np.clip(b1[:, 2:] - b1[:, :2], 0.0, None).prod(axis=-1)
    a2 = np.clip(b2[:, 2:] - b2[:, :2], 0.0, None).prod(axis=-1)
    union = np.maximum(a1[:, None] + a2[None, :] - inter, 1e-6)
    clt = np.minimum(b1[:, None, :2], b2[None, :, :2])
    crb = np.maximum(b1[:, None, 2:], b2[None, :, 2:])
    c_area = np.maximum(np.clip(crb - clt, 0.0, None).prod(axis=-1), 1e-6)
    return inter / union - (c_area - union) / c_area


def _cxcywh_to_xyxy(b: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = b.unbind(-1)
    return torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1)


def grounding_kd_loss(
    s_out: dict[str, torch.Tensor],
    t_out: dict[str, torch.Tensor],
    aux_dec_w: float = 0.4,
) -> tuple[torch.Tensor, list[tuple[np.ndarray, np.ndarray]]]:
    """Eq. (3): Presence + Hungarian box/cls/query KD + zero-extra-FLOP intermediate decoder supervision."""
    s_pres = s_out["presence_logit_dec"][-1].float().squeeze(-1)
    t_pres = t_out["presence_logit_dec"][-1].float().detach().squeeze(-1)
    loss_pres = logit_kd_bce(s_pres, t_pres)

    # Within-image positive vs. negative presence margin
    pos_m, neg_m = t_pres > 0.0, t_pres < -0.5
    if pos_m.any() and neg_m.any():
        diff = s_pres[pos_m].unsqueeze(1) - s_pres[neg_m].unsqueeze(0)
        loss_pres = loss_pres + 0.25 * F.softplus(1.5 - diff).mean()

    s_boxes_all = s_out["pred_boxes"].float()
    t_boxes_all = t_out["pred_boxes"].float().detach()
    s_logits_all = s_out["pred_logits"].float().squeeze(-1)
    t_logits_all = t_out["pred_logits"].float().detach().squeeze(-1)
    bsz = s_boxes_all.shape[0]

    loss_box = s_pres.new_zeros(())
    loss_cls = s_pres.new_zeros(())
    matches: list[tuple[np.ndarray, np.ndarray]] = []
    n_matched_imgs = 0

    for b in range(bsz):
        t_prob = torch.sigmoid(t_logits_all[b]) * torch.sigmoid(t_pres[b])
        keep = torch.nonzero(t_prob > 0.25, as_tuple=False).squeeze(-1)
        if keep.numel() == 0:
            matches.append((np.empty(0, np.int64), np.empty(0, np.int64)))
            continue
        sb_xy = _cxcywh_to_xyxy(s_boxes_all[b]).detach().cpu().numpy()
        tb_xy = _cxcywh_to_xyxy(t_boxes_all[b, keep]).detach().cpu().numpy()
        l1_c = np.abs(s_boxes_all[b].detach().cpu().numpy()[:, None, :] - t_boxes_all[b, keep].cpu().numpy()[None, :, :]).sum(-1)
        cost = 5.0 * l1_c - 2.0 * _giou_matrix_np(sb_xy, tb_xy)
        ri, ci = linear_sum_assignment(cost)
        ti = keep.cpu().numpy()[ci]
        matches.append((ri, ti))
        n_matched_imgs += 1

        sb_m = s_boxes_all[b, ri]
        tb_m = t_boxes_all[b, ti]
        giou_diag = np.diag(_giou_matrix_np(_cxcywh_to_xyxy(sb_m).detach().cpu().numpy(), _cxcywh_to_xyxy(tb_m).cpu().numpy()))
        loss_box = loss_box + 5.0 * F.l1_loss(sb_m, tb_m) + 2.0 * (1.0 - torch.as_tensor(giou_diag, device=sb_m.device, dtype=torch.float32).mean())
        loss_cls = loss_cls + logit_kd_bce(s_logits_all[b, ri], t_logits_all[b, ti])

    denom = float(max(1, n_matched_imgs))
    total = loss_pres + (loss_box + loss_cls) / denom

    # Intermediate decoder layer supervision reusing final Hungarian matching (zero extra CPU matching)
    if aux_dec_w > 0.0 and "aux_outputs" in s_out and "aux_outputs" in t_out:
        n_aux = min(len(s_out["aux_outputs"]), len(t_out["aux_outputs"]))
        aux_l = s_pres.new_zeros(())
        for l_idx in range(n_aux):
            sa, ta = s_out["aux_outputs"][l_idx], t_out["aux_outputs"][l_idx]
            if "presence_logit_dec" in sa and "presence_logit_dec" in ta:
                aux_l = aux_l + logit_kd_bce(sa["presence_logit_dec"].float().squeeze(-1), ta["presence_logit_dec"].float().detach().squeeze(-1))
            for b, (ri, ti) in enumerate(matches):
                if len(ri) > 0:
                    aux_l = aux_l + (2.0 * F.l1_loss(sa["pred_boxes"][b, ri].float(), ta["pred_boxes"][b, ti].float().detach())
                                     + logit_kd_bce(sa["pred_logits"][b, ri].float().squeeze(-1), ta["pred_logits"][b, ti].float().detach().squeeze(-1))) / denom
        if n_aux > 0:
            total = total + float(aux_dec_w) * (aux_l / float(n_aux))
    return total, matches

