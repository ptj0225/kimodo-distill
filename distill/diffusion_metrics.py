"""Reusable motion quality metrics for Kimodo-SOMA diffusion distillation."""

from __future__ import annotations

import numpy as np
import torch


@torch.no_grad()
def compute_motion_metrics(
    pred_norm: torch.Tensor,
    ref_norm: torch.Tensor,
    motion_rep,
    fps: float = 30.0,
) -> dict[str, float]:
    """Compute motion-space & 3D kinematic metrics between pred and reference (same seed).

    Args:
        pred_norm: (B, T, 369) normalized motion_rep tensor on GPU/CPU
        ref_norm:  (B, T, 369) normalized motion_rep reference tensor
        motion_rep: KimodoMotionRep instance
    """
    device = pred_norm.device
    pred_f = pred_norm.float()
    ref_f = ref_norm.float()

    # 1. Normalized rep MSE (root vs body)
    root_mse = ((pred_f[..., :5] - ref_f[..., :5]) ** 2).mean().item()
    body_mse = ((pred_f[..., 5:] - ref_f[..., 5:]) ** 2).mean().item()

    # 2. Inverse to 3D joints (SOMASkeleton30 — fast, exact kinematics)
    out_p = motion_rep.inverse(pred_f, is_normalized=True, return_numpy=False)
    out_r = motion_rep.inverse(ref_f, is_normalized=True, return_numpy=False)

    jp = out_p["posed_joints"]       # (B, T, 30, 3)
    jr = out_r["posed_joints"]       # (B, T, 30, 3)
    rp = out_p["root_positions"]     # (B, T, 3)
    rr = out_r["root_positions"]     # (B, T, 3)
    fc_p = out_p["foot_contacts"]    # (B, T, 4) bool (or 6)
    fc_r = out_r["foot_contacts"]

    # MPJPE (world space) & PA/Root-relative MPJPE
    mpjpe = torch.linalg.norm(jp - jr, dim=-1).mean().item()
    mpjpe_rel = torch.linalg.norm((jp - rp[:, :, None, :]) - (jr - rr[:, :, None, :]), dim=-1).mean().item()
    root_err = torch.linalg.norm(rp - rr, dim=-1).mean().item()

    # Foot skating: horizontal (XZ) speed of foot joints during predicted foot contact
    # SOMASkeleton30 foot_joint_idx has 4 indices matching foot_contacts (left/right foot+toe)
    sk = motion_rep.skeleton
    foot_idx = sk.foot_joint_idx
    if isinstance(foot_idx, torch.Tensor):
        foot_idx = foot_idx.to(device)
    else:
        foot_idx = torch.tensor(foot_idx, device=device, dtype=torch.long)

    # Match length if fc has 4 channels and foot_idx has 4
    n_fc = min(fc_p.shape[-1], len(foot_idx))
    foot_pos_p = jp[:, :, foot_idx[:n_fc], :]  # (B, T, F, 3)
    foot_vel_xz_p = torch.linalg.norm(foot_pos_p[:, 1:, :, [0, 2]] - foot_pos_p[:, :-1, :, [0, 2]], dim=-1) * fps
    contact_mask_p = (fc_p[:, 1:, :n_fc].bool() & fc_p[:, :-1, :n_fc].bool())
    foot_skate_p = (foot_vel_xz_p[contact_mask_p].mean().item() if contact_mask_p.any() else 0.0)

    foot_pos_r = jr[:, :, foot_idx[:n_fc], :]
    foot_vel_xz_r = torch.linalg.norm(foot_pos_r[:, 1:, :, [0, 2]] - foot_pos_r[:, :-1, :, [0, 2]], dim=-1) * fps
    contact_mask_r = (fc_r[:, 1:, :n_fc].bool() & fc_r[:, :-1, :n_fc].bool())
    foot_skate_r = (foot_vel_xz_r[contact_mask_r].mean().item() if contact_mask_r.any() else 0.0)

    # Foot contact agreement
    fc_acc = (fc_p.bool() == fc_r.bool()).float().mean().item()

    # Jerk (3rd finite difference of 3D joint positions, m/s^3) -> measures jitter/smoothness
    dt = 1.0 / fps
    vel_p = (jp[:, 1:] - jp[:, :-1]) / dt
    acc_p = (vel_p[:, 1:] - vel_p[:, :-1]) / dt
    jerk_p = torch.linalg.norm((acc_p[:, 1:] - acc_p[:, :-1]) / dt, dim=-1).mean().item()

    vel_r = (jr[:, 1:] - jr[:, :-1]) / dt
    acc_r = (vel_r[:, 1:] - vel_r[:, :-1]) / dt
    jerk_r = torch.linalg.norm((acc_r[:, 1:] - acc_r[:, :-1]) / dt, dim=-1).mean().item()

    return {
        "root_mse": root_mse,
        "body_mse": body_mse,
        "mpjpe_m": mpjpe,
        "mpjpe_rel_m": mpjpe_rel,
        "root_err_m": root_err,
        "foot_skate_mps": foot_skate_p,
        "ref_foot_skate_mps": foot_skate_r,
        "foot_contact_acc": fc_acc,
        "jerk_mps3": jerk_p,
        "ref_jerk_mps3": jerk_r,
    }


@torch.no_grad()
def ddim_sample_batch(
    denoiser_fn,
    diffusion,
    sampler,
    x_init: torch.Tensor,
    pad_mask: torch.Tensor,
    text_feat: torch.Tensor,
    text_pad_mask: torch.Tensor,
    first_heading_angle: torch.Tensor,
    num_steps: int,
    cfg_weight: float | tuple[float, float] = 2.0,
    cfg_type: str = "regular",
    motion_mask: torch.Tensor | None = None,
    observed_motion: torch.Tensor | None = None,
    use_bf16: bool = True,
    record_step_indices: set[int] | None = None,
) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
    """Fast batched deterministic DDIM sampling matching Kimodo._generate exactly."""
    device = x_init.device
    B = x_init.shape[0]
    use_timesteps, map_tensor = diffusion.space_timesteps(num_steps)
    diffusion.calc_diffusion_vars(use_timesteps)

    x = x_init.clone()
    recorded: dict[int, torch.Tensor] = {}

    for i in range(num_steps - 1, -1, -1):
        if record_step_indices is not None and i in record_step_indices:
            recorded[i] = x.clone()
        t_idx = torch.full((B,), i, device=device, dtype=torch.long)
        t_map = map_tensor[t_idx]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            pred_x0 = denoiser_fn(
                cfg_weight,
                x,
                pad_mask,
                text_feat,
                text_pad_mask,
                t_map,
                first_heading_angle=first_heading_angle,
                motion_mask=motion_mask,
                observed_motion=observed_motion,
                cfg_type=cfg_type,
            )
        x = sampler(use_timesteps, x, pred_x0.float(), t_idx)
    return x, recorded
