"""Train Qwen3-Embedding-0.6B Student on 2048-d Kimodo-SOMA exact subspace (EN + KO).

Loss = w_mse * NormalizedProjMSE(root + body)
     + w_cos * CenteredCosine(root + body)
     + w_rel * RelationalKL(Soft InfoNCE on centered 2048-d)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler
from torch.utils.tensorboard import SummaryWriter

from student_model import SOMAStudentModel, prepare_qwen3_tokenizer, tokenize_for_qwen3

PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parent.parent))
DATA_DIR = Path(os.environ.get("DATA_DIR", str(PROJECT_ROOT / "data")))
CACHE_DIR = os.environ.get("STUDENT_CACHE_DIR", str(PROJECT_ROOT / "cache/models"))
RUNS_DIR = Path(os.environ.get("RUNS_DIR", str(PROJECT_ROOT / "runs")))


def maybe_augment_text(text: str, lang: str, prob: float = 0.20) -> str:
    """Light punctuation/casing jitter so student handles unsanitized user prompts cleanly."""
    if random.random() >= prob:
        return text
    t = text
    if t.endswith(".") and random.random() < 0.7:
        t = t[:-1]
    if lang == "en" and len(t) > 1 and random.random() < 0.5:
        t = t[0].lower() + t[1:]
    return t


class MotionDistillDataset(Dataset):
    """Returns (text, target_idx, lang) tuples pointing to shared 2048-d Teacher memmap."""

    def __init__(self, samples: list[tuple[str, int, str]], targets_mm: np.ndarray, augment: bool = False):
        self.samples = samples
        self.targets_mm = targets_mm
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        text, tidx, lang = self.samples[i]
        if self.augment:
            text = maybe_augment_text(text, lang)
        z = np.array(self.targets_mm[tidx], dtype=np.float32)
        return text, z, lang


class DynamicTokenBatchSampler(Sampler[list[int]]):
    """Groups similar-length prompts within shuffled mega-batches and packs up to max_tokens.

    Eliminates 4-5x pad-token waste while preserving random EN/KO mixing and shuffled batch order.
    """

    def __init__(
        self,
        lengths: list[int],
        max_tokens: int = 3840,
        max_batch_size: int = 160,
        min_batch_size: int = 24,
        mega_batch_size: int = 8192,
        seed: int = 42,
    ):
        self.lengths = lengths
        self.max_tokens = max_tokens
        self.max_batch_size = max_batch_size
        self.min_batch_size = min_batch_size
        self.mega_batch_size = mega_batch_size
        self.seed = seed
        self.epoch = 0
        self._cached_batches = self._build_batches(seed)

    def _build_batches(self, seed: int) -> list[list[int]]:
        rng = random.Random(seed)
        idxs = list(range(len(self.lengths)))
        rng.shuffle(idxs)
        batches: list[list[int]] = []
        for m_start in range(0, len(idxs), self.mega_batch_size):
            mega = idxs[m_start : m_start + self.mega_batch_size]
            mega.sort(key=lambda i: self.lengths[i])
            cur: list[int] = []
            cur_max = 0
            for idx in mega:
                L = self.lengths[idx]
                new_max = max(cur_max, L)
                if cur and (len(cur) >= self.max_batch_size or (len(cur) + 1) * new_max > self.max_tokens):
                    if len(cur) >= self.min_batch_size:
                        batches.append(cur)
                    cur = [idx]
                    cur_max = L
                else:
                    cur.append(idx)
                    cur_max = new_max
            if len(cur) >= self.min_batch_size:
                batches.append(cur)
        rng.shuffle(batches)
        return batches

    def set_epoch(self, epoch: int):
        self.epoch = epoch
        self._cached_batches = self._build_batches(self.seed + epoch * 1009)

    def __iter__(self):
        return iter(self._cached_batches)

    def __len__(self) -> int:
        return len(self._cached_batches)


def build_collate_fn(tokenizer, max_length: int):
    def collate(batch):
        texts = [b[0] for b in batch]
        zs = torch.from_numpy(np.stack([b[1] for b in batch], axis=0))
        langs = [b[2] for b in batch]
        enc = tokenize_for_qwen3(tokenizer, texts, max_length=max_length)
        return enc["input_ids"], enc["attention_mask"], zs, langs

    return collate


def compute_distill_loss(
    dz_s: torch.Tensor,
    dz_t: torch.Tensor,
    var_root_scalar: float,
    var_body_scalar: float,
    w_mse: float = 1.0,
    w_cos: float = 0.5,
    w_rel: float = 0.1,
    tau: float = 0.07,
) -> tuple[torch.Tensor, dict[str, float]]:
    dz_s_r, dz_s_b = dz_s[:, :1024], dz_s[:, 1024:]
    dz_t_r, dz_t_b = dz_t[:, :1024], dz_t[:, 1024:]

    mse_r = F.mse_loss(dz_s_r, dz_t_r) / var_root_scalar
    mse_b = F.mse_loss(dz_s_b, dz_t_b) / var_body_scalar
    loss_mse = 0.5 * (mse_r + mse_b)

    cos_r = F.cosine_similarity(dz_s_r, dz_t_r, dim=-1).mean()
    cos_b = F.cosine_similarity(dz_s_b, dz_t_b, dim=-1).mean()
    loss_cos = 0.5 * ((1.0 - cos_r) + (1.0 - cos_b))

    # Relational KL (Soft InfoNCE): naturally aligns EN & KO sharing same teacher vector!
    u_s = F.normalize(dz_s, dim=-1)
    u_t = F.normalize(dz_t, dim=-1)
    logits_tt = (u_t @ u_t.T) / tau
    logits_st = (u_s @ u_t.T) / tau
    logits_ss = (u_s @ u_s.T) / tau
    p_t = F.softmax(logits_tt, dim=-1)
    kl_st = F.kl_div(F.log_softmax(logits_st, dim=-1), p_t, reduction="batchmean")
    kl_ss = F.kl_div(F.log_softmax(logits_ss, dim=-1), p_t, reduction="batchmean")
    loss_rel = 0.5 * (kl_st + kl_ss)

    total = w_mse * loss_mse + w_cos * loss_cos + w_rel * loss_rel
    stats = {
        "loss": float(total.detach().item()),
        "mse": float(loss_mse.detach().item()),
        "mse_r": float(mse_r.detach().item()),
        "mse_b": float(mse_b.detach().item()),
        "cos_r": float(cos_r.detach().item()),
        "cos_b": float(cos_b.detach().item()),
        "rel_kl": float(loss_rel.detach().item()),
    }
    return total, stats


@torch.inference_mode()
def evaluate(model, loader, mean_z_gpu, var_root_scalar, var_body_scalar, device):
    model.eval()
    buckets = {"en": [], "ko": []}
    for input_ids, attention_mask, z_t, langs in loader:
        input_ids = input_ids.to(device, non_blocking=True)
        attention_mask = attention_mask.to(device, non_blocking=True)
        z_t = z_t.to(device, non_blocking=True)
        dz_t = z_t - mean_z_gpu.unsqueeze(0)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            dz_s = model.forward_delta(input_ids, attention_mask)
        dz_s = dz_s.float()
        z_s = mean_z_gpu.unsqueeze(0) + dz_s

        cos_r = F.cosine_similarity(dz_s[:, :1024], dz_t[:, :1024], dim=-1)
        cos_b = F.cosine_similarity(dz_s[:, 1024:], dz_t[:, 1024:], dim=-1)
        full_cos_r = F.cosine_similarity(z_s[:, :1024], z_t[:, :1024], dim=-1)
        full_cos_b = F.cosine_similarity(z_s[:, 1024:], z_t[:, 1024:], dim=-1)
        rel_l2_r = (z_s[:, :1024] - z_t[:, :1024]).norm(dim=-1) / z_t[:, :1024].norm(dim=-1).clamp(min=1e-6)
        rel_l2_b = (z_s[:, 1024:] - z_t[:, 1024:]).norm(dim=-1) / z_t[:, 1024:].norm(dim=-1).clamp(min=1e-6)
        nmse_r = ((dz_s[:, :1024] - dz_t[:, :1024]) ** 2).mean(dim=-1) / var_root_scalar
        nmse_b = ((dz_s[:, 1024:] - dz_t[:, 1024:]) ** 2).mean(dim=-1) / var_body_scalar

        for i, lang in enumerate(langs):
            buckets[lang].append(
                (
                    cos_r[i].item(),
                    cos_b[i].item(),
                    full_cos_r[i].item(),
                    full_cos_b[i].item(),
                    rel_l2_r[i].item(),
                    rel_l2_b[i].item(),
                    nmse_r[i].item(),
                    nmse_b[i].item(),
                )
            )

    res = {}
    for lang, rows in buckets.items():
        if not rows:
            continue
        arr = np.asarray(rows, dtype=np.float64)
        m = arr.mean(axis=0)
        res[lang] = {
            "n": len(rows),
            "centered_cos_r": float(m[0]),
            "centered_cos_b": float(m[1]),
            "full_cos_r": float(m[2]),
            "full_cos_b": float(m[3]),
            "rel_l2_r": float(m[4]),
            "rel_l2_b": float(m[5]),
            "nmse_r": float(m[6]),
            "nmse_b": float(m[7]),
        }
    model.train()
    return res


def make_splits(sources: list[str], val_frac: float = 0.02, seed: int = 42):
    rng = random.Random(seed)
    by_src: dict[str, list[int]] = {}
    for idx, src in enumerate(sources):
        by_src.setdefault(src, []).append(idx)
    train_idxs, val_idxs = [], []
    for src in sorted(by_src):
        idxs = by_src[src]
        rng.shuffle(idxs)
        n_val = max(1, int(len(idxs) * val_frac))
        val_idxs.extend(idxs[:n_val])
        train_idxs.extend(idxs[n_val:])
    return train_idxs, val_idxs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backbone", default="Qwen/Qwen3-Embedding-0.6B")
    p.add_argument("--run_name", default="qwen3_06b_soma_enko")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch_size", type=int, default=160)
    p.add_argument("--max_tokens", type=int, default=3840)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--lr_backbone", type=float, default=6e-5)
    p.add_argument("--lr_head", type=float, default=6e-4)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--w_mse", type=float, default=1.0)
    p.add_argument("--w_cos", type=float, default=0.5)
    p.add_argument("--w_rel", type=float, default=0.1)
    p.add_argument("--tau", type=float, default=0.07)
    p.add_argument("--val_frac", type=float, default=0.02)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--en_only", action="store_true")
    p.add_argument("--grad_ckpt", action="store_true")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--split_mask_npz", type=str, default=None, help="Optional clean_split_mask.npz with train_ids/val_ids (0% benchmark leakage)")
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    run_dir = RUNS_DIR / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "train_args.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    stats = torch.load(DATA_DIR / "processed/teacher_soma_stats.pt", map_location="cpu", weights_only=True)
    proj = torch.load(DATA_DIR / "processed/soma_proj.pt", map_location="cpu", weights_only=True)
    targets_mm = np.load(DATA_DIR / "processed/teacher_soma_2048_fp16.npy", mmap_mode="r")

    mean_z = stats["mean_z"].float()
    std_z = stats["std_z"].float()
    var_root_scalar = float((std_z[:1024] ** 2).mean().item())
    var_body_scalar = float((std_z[1024:] ** 2).mean().item())
    print(f"Teacher stats loaded | var_root_scalar={var_root_scalar:.4f}, var_body_scalar={var_body_scalar:.4f}", flush=True)

    en_ko_path = DATA_DIR / "processed/prompts_en_ko.parquet"
    en_path = DATA_DIR / "processed/prompts_en_motion.parquet"
    if not args.en_only and en_ko_path.exists():
        tbl = pq.read_table(en_ko_path)
        texts_en = tbl["text_en"].to_pylist()
        texts_ko = tbl["text_ko"].to_pylist()
        ko_ok = tbl["ko_ok"].to_pylist()
        sources = tbl["source"].to_pylist()
        use_ko = True
    else:
        tbl = pq.read_table(en_path)
        texts_en = tbl["text_en"].to_pylist()
        texts_ko = None
        ko_ok = None
        sources = tbl["source"].to_pylist()
        use_ko = False

    if args.split_mask_npz:
        sm = np.load(args.split_mask_npz)
        train_idxs = sm["train_ids"].astype(int).tolist()
        val_idxs = sm["val_ids"].astype(int).tolist()
        # Recompute mean_z / std_z strictly on clean train_ids (zero test_content leakage in stats!)
        z_tr = np.array(targets_mm[train_idxs], dtype=np.float32)
        mean_z = torch.from_numpy(z_tr.mean(axis=0))
        std_z = torch.from_numpy(z_tr.std(axis=0))
        var_root_scalar = float((std_z[:1024] ** 2).mean().item())
        var_body_scalar = float((std_z[1024:] ** 2).mean().item())
        print(
            f"Loaded clean split mask: {args.split_mask_npz} | train_ids={len(train_idxs):,}, val_ids={len(val_idxs):,} "
            f"| clean var_root={var_root_scalar:.4f}, var_body={var_body_scalar:.4f}",
            flush=True,
        )
    else:
        train_idxs, val_idxs = make_splits(sources, val_frac=args.val_frac, seed=args.seed)
    train_samples, val_samples = [], []
    for idx in train_idxs:
        train_samples.append((texts_en[idx], idx, "en"))
        if use_ko and ko_ok[idx]:
            train_samples.append((texts_ko[idx], idx, "ko"))
    for idx in val_idxs:
        val_samples.append((texts_en[idx], idx, "en"))
        if use_ko and ko_ok[idx]:
            val_samples.append((texts_ko[idx], idx, "ko"))

    print(
        f"Dataset ready (use_ko={use_ko}): train={len(train_samples):,d} samples, val={len(val_samples):,d} samples",
        flush=True,
    )

    tokenizer = prepare_qwen3_tokenizer(args.backbone, cache_dir=CACHE_DIR)
    collate_fn = build_collate_fn(tokenizer, args.max_length)
    train_ds = MotionDistillDataset(train_samples, targets_mm, augment=True)
    val_ds = MotionDistillDataset(val_samples, targets_mm, augment=False)

    # Precompute exact token lengths once (~3s) for dynamic length-grouped batching
    t_len0 = time.time()
    train_lengths = []
    for s0 in range(0, len(train_samples), 8192):
        chunk_txt = [x[0] for x in train_samples[s0 : s0 + 8192]]
        lens = [
            min(args.max_length, len(ids) + 1)
            for ids in tokenizer(chunk_txt, add_special_tokens=True, padding=False, truncation=True, max_length=args.max_length)["input_ids"]
        ]
        train_lengths.extend(lens)
    train_sampler = DynamicTokenBatchSampler(
        train_lengths,
        max_tokens=args.max_tokens,
        max_batch_size=args.batch_size,
        min_batch_size=24,
        seed=args.seed,
    )
    print(
        f"Length-grouped sampler ready in {time.time()-t_len0:.1f}s | "
        f"{len(train_sampler):,d} batches/epoch (avg bs={len(train_samples)/max(len(train_sampler),1):.1f}, "
        f"median len={int(np.median(train_lengths))})",
        flush=True,
    )

    train_loader = DataLoader(
        train_ds,
        batch_sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=128,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    device = "cuda"
    # Keep master weights in FP32 for crisp AdamW updates; forward runs under bf16 autocast
    model = SOMAStudentModel(
        backbone_name=args.backbone,
        cache_dir=CACHE_DIR,
        mean_z=mean_z,
        dtype=torch.float32,
    ).to(device)
    if args.grad_ckpt:
        model.backbone.gradient_checkpointing_enable()
        print("Enabled backbone gradient checkpointing", flush=True)
    model.mean_z = model.mean_z.float().to(device)
    mean_z_gpu = model.mean_z

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Student model loaded: {args.backbone} | total params = {n_params/1e6:.1f}M", flush=True)

    optimizer = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": args.lr_backbone, "weight_decay": args.weight_decay},
            {"params": model.head.parameters(), "lr": args.lr_head, "weight_decay": args.weight_decay},
        ],
        betas=(0.9, 0.95),
    )

    total_steps = (len(train_loader) // args.grad_accum) * args.epochs
    warmup_steps = max(50, int(total_steps * 0.03))

    def lr_lambda(step: int):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    writer = SummaryWriter(log_dir=str(run_dir / "tb"))

    # Save tokenizer right away so run_dir is self-contained
    tokenizer.save_pretrained(run_dir)

    best_score = float("inf")
    global_step = 0
    t_train0 = time.time()

    for epoch in range(1, args.epochs + 1):
        train_sampler.set_epoch(epoch)
        model.train()
        ep_t0 = time.time()
        seen_samples = 0
        running = {"loss": 0.0, "mse": 0.0, "cos_r": 0.0, "cos_b": 0.0, "rel_kl": 0.0}
        n_log = 0
        optimizer.zero_grad(set_to_none=True)

        for step_idx, (input_ids, attention_mask, z_t, _langs) in enumerate(train_loader, 1):
            seen_samples += input_ids.shape[0]
            input_ids = input_ids.to(device, non_blocking=True)
            attention_mask = attention_mask.to(device, non_blocking=True)
            z_t = z_t.to(device, non_blocking=True)
            dz_t = z_t - mean_z_gpu.unsqueeze(0)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                dz_s = model.forward_delta(input_ids, attention_mask)
            loss, st = compute_distill_loss(
                dz_s.float(),
                dz_t,
                var_root_scalar=var_root_scalar,
                var_body_scalar=var_body_scalar,
                w_mse=args.w_mse,
                w_cos=args.w_cos,
                w_rel=args.w_rel,
                tau=args.tau,
            )
            (loss / args.grad_accum).backward()

            if step_idx % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                for k in running:
                    running[k] += st[k]
                n_log += 1

                if global_step % 100 == 0:
                    avg = {k: v / max(n_log, 1) for k, v in running.items()}
                    lr_now = scheduler.get_last_lr()[0]
                    for k, v in avg.items():
                        writer.add_scalar(f"train/{k}", v, global_step)
                    writer.add_scalar("train/lr_backbone", lr_now, global_step)
                    dt_ep = time.time() - ep_t0
                    sps = seen_samples / max(dt_ep, 1e-6)
                    print(
                        f"Ep {epoch}/{args.epochs} | step {global_step:5d}/{total_steps} | "
                        f"loss={avg['loss']:.4f} mse={avg['mse']:.4f} cos_r={avg['cos_r']:.4f} "
                        f"cos_b={avg['cos_b']:.4f} rel={avg['rel_kl']:.4f} | lr={lr_now:.2e} | {sps:.0f} samp/s",
                        flush=True,
                    )
                    running = {k: 0.0 for k in running}
                    n_log = 0

        val_res = evaluate(model, val_loader, mean_z_gpu, var_root_scalar, var_body_scalar, device)
        ep_min = (time.time() - ep_t0) / 60.0
        print(f"\n=== Epoch {epoch} Val ({ep_min:.1f} min) ===", flush=True)
        val_nmse_list = []
        for lang, m in val_res.items():
            val_nmse_list.append(0.5 * (m["nmse_r"] + m["nmse_b"]))
            print(
                f"  [{lang.upper()} n={m['n']:,d}] "
                f"centered_cos=(R:{m['centered_cos_r']:.4f}, B:{m['centered_cos_b']:.4f}) | "
                f"full_cos=(R:{m['full_cos_r']:.4f}, B:{m['full_cos_b']:.4f}) | "
                f"rel_l2=(R:{m['rel_l2_r']:.4f}, B:{m['rel_l2_b']:.4f}) | "
                f"nmse=(R:{m['nmse_r']:.4f}, B:{m['nmse_b']:.4f})",
                flush=True,
            )
            for mk, mv in m.items():
                if mk != "n":
                    writer.add_scalar(f"val_{lang}/{mk}", mv, epoch)

        score = float(np.mean(val_nmse_list))
        if score < best_score:
            best_score = score
            # Save backbone in bf16 (compact ~1.2GB) and head/buffers in fp32
            state_to_save = {
                k: (v.detach().to(torch.bfloat16).cpu() if k.startswith("backbone.") else v.detach().float().cpu())
                for k, v in model.state_dict().items()
            }
            ckpt_payload = {
                "backbone_name": args.backbone,
                "out_dim": 2048,
                "mlp_hidden": 2048,
                "mean_z": mean_z.cpu(),
                "W_pinv": proj["W_pinv"].cpu(),
                "state_dict": state_to_save,
                "val_metrics": val_res,
                "epoch": epoch,
                "best_val_nmse": best_score,
            }
            torch.save(ckpt_payload, run_dir / "student_soma.pt")
            with open(run_dir / "best_val_metrics.json", "w") as f:
                json.dump({"epoch": epoch, "best_val_nmse": best_score, "val": val_res}, f, indent=2)
            print(f"  -> Saved NEW BEST checkpoint (val_nmse={best_score:.4f}) -> {run_dir / 'student_soma.pt'}\n", flush=True)

    writer.close()
    print(f"TRAINING COMPLETE in {(time.time() - t_train0)/60:.1f} min! Best val_nmse={best_score:.4f}", flush=True)


if __name__ == "__main__":
    main()
