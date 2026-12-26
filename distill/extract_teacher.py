"""Extract exact 2048-d Kimodo-SOMA projected Teacher embeddings via zero-padding length bucketing.

Key guarantees:
1. Merges both MNTP and supervised PEFT adapters into LlamaBiModel for pure bf16 matmul speed.
2. Groups prompts by EXACT token length so padding=0 -> mathematically identical to batch_size=1.
3. Runs an upfront verification check against Kimodo's batch_size=1 encode() before processing 143k prompts.
4. Projects y (4096-d) -> z = [W_root @ y; W_body @ y] (2048-d) and stores compact fp16 + stats.
"""

import glob
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from safetensors import safe_open

from kimodo.model import LLM2VecEncoder

DATA_DIR = Path(os.environ.get("DATA_DIR", str(Path(__file__).resolve().parent.parent / "data")))
PROMPTS_PATH = DATA_DIR / "processed/prompts_en_motion.parquet"
PROJ_PATH = DATA_DIR / "processed/soma_proj.pt"
OUT_EMB_PATH = DATA_DIR / "processed/teacher_soma_2048_fp16.npy"
OUT_STATS_PATH = DATA_DIR / "processed/teacher_soma_stats.pt"

SOMA_GLOB = str(Path.home() / ".cache/huggingface/hub/models--nvidia--Kimodo-SOMA-RP-v1.2/snapshots/*/model.safetensors")


def load_or_save_soma_proj():
    paths = sorted(glob.glob(SOMA_GLOB))
    assert paths, f"Kimodo-SOMA-RP-v1.2 checkpoint not found at {SOMA_GLOB}"
    ckpt = paths[-1]
    with safe_open(ckpt, framework="pt", device="cpu") as f:
        W_root = f.get_tensor("root_model.embed_text.weight").float()  # (1024, 4096)
        b_root = f.get_tensor("root_model.embed_text.bias").float()
        W_body = f.get_tensor("body_model.embed_text.weight").float()  # (1024, 4096)
        b_body = f.get_tensor("body_model.embed_text.bias").float()

    W_stack = torch.cat([W_root, W_body], dim=0)  # (2048, 4096)
    W_pinv = torch.linalg.pinv(W_stack)  # (4096, 2048)

    # Verify exact round-trip: W_stack @ W_pinv == I_2048
    err = (W_stack @ W_pinv - torch.eye(2048)).abs().max().item()
    print(f"SOMA W_stack {tuple(W_stack.shape)} | pinv round-trip max err = {err:.2e}", flush=True)
    assert err < 1e-4, f"Unexpected pinv error: {err}"

    torch.save(
        {
            "W_root": W_root,
            "b_root": b_root,
            "W_body": W_body,
            "b_body": b_body,
            "W_stack": W_stack,
            "W_pinv": W_pinv,
            "ckpt_path": ckpt,
        },
        PROJ_PATH,
    )
    print(f"Saved SOMA projection matrices -> {PROJ_PATH}", flush=True)
    return W_stack


def encode_exact_length_batch(l2v, token_id_list: list[list[int]], embed_len: int, device: str) -> torch.Tensor:
    """Forward a batch of identical-length token_id sequences (ZERO padding!) with exact LLM2Vec pooling."""
    input_ids = torch.tensor(token_id_list, dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    with torch.inference_mode():
        reps = l2v.model(input_ids=input_ids, attention_mask=attention_mask)
        # Match LLM2Vec.get_pooling(skip_instruction=True, pooling_mode="mean"):
        # average ONLY over the trailing `embed_len` tokens (excluding BOS + Llama-3 user header).
        hidden = reps.last_hidden_state  # (B, L, 4096)
        pooled = hidden[:, -embed_len:, :].mean(dim=1)  # (B, 4096)
    return pooled


def main():
    t0 = time.time()
    W_stack = load_or_save_soma_proj()
    W_stack_gpu = W_stack.to(device="cuda", dtype=torch.float32)  # (2048, 4096)

    tbl = pq.read_table(PROMPTS_PATH)
    texts = tbl["text_en"].to_pylist()
    n_total = len(texts)
    print(f"Loaded {n_total:,d} unique English prompts from {PROMPTS_PATH}", flush=True)

    print("Loading LLM2VecEncoder (Llama-3-8B + MNTP + supervised)...", flush=True)
    enc = LLM2VecEncoder(
        base_model_name_or_path="McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp",
        peft_model_name_or_path="McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised",
        dtype="bfloat16",
        llm_dim=4096,
        device="cuda",
    )
    l2v = enc.model
    # Merge supervised adapter too for faster pure-matmul inference
    l2v.model = l2v.model.merge_and_unload()
    l2v.eval()
    tok = l2v.tokenizer
    max_len = l2v.max_length
    print(f"Teacher ready in {time.time() - t0:.1f}s | max_length={max_len}", flush=True)

    # 1. Tokenize all prompts identically to LLM2Vec.encode() + prepare_for_tokenization() + tokenize()
    print("Tokenizing & bucketing by exact (full_len, embed_len)...", flush=True)
    t_tok = time.time()
    # Match l2v._convert_to_str("", text) + prepare_for_tokenization():
    # full string = "<|start_header_id|>user<|end_header_id|>\n\n" + t.strip() + "<|eot_id|>"
    # suffix (embedded portion after !@#$%^&*()) = t.strip() + "<|eot_id|>"
    prepared_full = [l2v.prepare_for_tokenization(t) for t in texts]
    prepared_suffix = [t.strip() + "<|eot_id|>" for t in texts]

    buckets: dict[tuple[int, int], list[tuple[int, list[int]]]] = defaultdict(list)
    chunk = 8192
    for start in range(0, n_total, chunk):
        batch_full = tok(
            prepared_full[start : start + chunk],
            add_special_tokens=True,
            truncation=True,
            max_length=max_len,
            padding=False,
        )["input_ids"]
        batch_suf = tok(
            prepared_suffix[start : start + chunk],
            add_special_tokens=False,
            truncation=True,
            max_length=max_len,
            padding=False,
        )["input_ids"]
        for offset, (ids, suf_ids) in enumerate(zip(batch_full, batch_suf)):
            emb_len = min(len(suf_ids), len(ids))
            buckets[(len(ids), emb_len)].append((start + offset, ids))
    print(
        f"Tokenized {n_total:,d} prompts into {len(buckets)} exact (len, emb_len) buckets in {time.time() - t_tok:.1f}s "
        f"(min_len={min(k[0] for k in buckets)}, max_len={max(k[0] for k in buckets)})",
        flush=True,
    )

    # 2. Upfront verification: compare our zero-padding batch path vs official l2v.encode(batch_size=1)
    ver_key = max(buckets.keys(), key=lambda k: len(buckets[k]))
    ver_items = buckets[ver_key][:16]
    ver_texts = [texts[idx] for idx, _ in ver_items]
    ver_ids = [ids for _, ids in ver_items]
    with torch.inference_mode():
        ref_y = l2v.encode(ver_texts, batch_size=1, show_progress_bar=False, device="cuda").float().to("cuda")
        fast_y = encode_exact_length_batch(l2v, ver_ids, ver_key[1], "cuda").float()
    cos_min = F.cosine_similarity(ref_y, fast_y, dim=-1).min().item()
    rel_max = ((ref_y - fast_y).norm(dim=-1) / ref_y.norm(dim=-1)).max().item()
    print(
        f"VERIFICATION (bucket key={ver_key}, B=16 vs official bs=1): min_cos={cos_min:.6f}, max_rel_l2={rel_max:.6f}",
        flush=True,
    )
    assert cos_min > 0.9995 and rel_max < 0.01, f"Verification FAILED: cos={cos_min}, rel_l2={rel_max}"

    # 3. Extract all 2048-d projected targets into a memory-mapped float16 array
    out_mm = np.lib.format.open_memmap(OUT_EMB_PATH, mode="w+", dtype=np.float16, shape=(n_total, 2048))

    # Accumulate float64 sum & sum_sq for exact mean / std stats
    sum_z = torch.zeros(2048, dtype=torch.float64)
    sum_z2 = torch.zeros(2048, dtype=torch.float64)

    t_ext = time.time()
    done = 0
    last_log = t_ext

    # Adaptive batch size by token length to stay comfortably within 31.9 GB VRAM
    for key in sorted(buckets.keys()):
        seq_len, emb_len = key
        items = buckets[key]
        if seq_len <= 48:
            bs = 128
        elif seq_len <= 96:
            bs = 64
        elif seq_len <= 192:
            bs = 32
        else:
            bs = 16

        for i in range(0, len(items), bs):
            sub = items[i : i + bs]
            idxs = [x[0] for x in sub]
            ids_batch = [x[1] for x in sub]

            y = encode_exact_length_batch(l2v, ids_batch, emb_len, "cuda").float()  # (B, 4096)
            z = y @ W_stack_gpu.T  # (B, 2048) exact SOMA projection

            z_cpu = z.cpu()
            sum_z += z_cpu.double().sum(dim=0)
            sum_z2 += (z_cpu.double() ** 2).sum(dim=0)
            out_mm[idxs] = z_cpu.to(torch.float16).numpy()

            done += len(sub)
            now = time.time()
            if now - last_log >= 20.0 or done == n_total:
                elapsed = now - t_ext
                rate = done / max(elapsed, 1e-6)
                eta = (n_total - done) / max(rate, 1e-6)
                print(
                    f"  [{done:7,d}/{n_total:,d}] ({100*done/n_total:5.1f}%) | "
                    f"{rate:5.1f} prompts/s | elapsed={elapsed/60:.1f}m | ETA={eta/60:.1f}m | cur_len={seq_len}",
                    flush=True,
                )
                last_log = now

    out_mm.flush()
    del out_mm

    mean_z = (sum_z / n_total).float()
    var_z = (sum_z2 / n_total - (sum_z / n_total) ** 2).clamp(min=1e-12)
    std_z = var_z.sqrt().float()

    torch.save(
        {
            "n_total": n_total,
            "mean_z": mean_z,
            "std_z": std_z,
            "mean_root": mean_z[:1024],
            "mean_body": mean_z[1024:],
            "std_root": std_z[:1024],
            "std_body": std_z[1024:],
            "ver_min_cos": cos_min,
            "ver_max_rel_l2": rel_max,
        },
        OUT_STATS_PATH,
    )
    print(
        f"\nDONE! Extracted {n_total:,d} x 2048 fp16 targets in {(time.time() - t_ext)/60:.1f} min.\n"
        f"  mean_root norm={mean_z[:1024].norm():.2f}, mean_body norm={mean_z[1024:].norm():.2f}\n"
        f"  avg per-dim std: root={std_z[:1024].mean():.3f}, body={std_z[1024:].mean():.3f}\n"
        f"  saved: {OUT_EMB_PATH} ({OUT_EMB_PATH.stat().st_size/1e6:.1f} MB) & {OUT_STATS_PATH}",
        flush=True,
    )


if __name__ == "__main__":
    main()
