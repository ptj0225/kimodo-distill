"""Fast offline EN->KO translation of 143k motion prompts via vLLM + tencent/Hy-MT3-7B.

Run with your vLLM Python environment: python distill/translate_ko_vllm.py
Features:
- Uses the already-cached tencent/Hy-MT3-7B in cache/models (no re-download).
- Chunked resume-safe execution (saves every chunk_size prompts to JSONL).
- Dynamic max_tokens per prompt so long Motion-X++ descriptions never truncate.
- Built-in EN/KO quality audit (Hangul presence, left/right directional consistency, length ratio).
"""

import json
import os
import re
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parent.parent))
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = PROJECT_ROOT / "cache/models"
IN_PATH = DATA_DIR / "processed/prompts_en_motion.parquet"
CKPT_JSONL = DATA_DIR / "processed/ko_translations_ckpt.jsonl"
OUT_PARQUET = DATA_DIR / "processed/prompts_en_ko.parquet"

MODEL_ID = "tencent/Hy-MT3-7B"
CHUNK_SIZE = 10000

PROMPT_TMPL = (
    "Translate the following text into Korean. "
    "Note that you should only output the translated result without any additional explanation:\n\n{text}"
)

HANGUL_RE = re.compile(r"[가-힣]")
LEFT_EN_RE = re.compile(r"\bleft\b", re.IGNORECASE)
RIGHT_EN_RE = re.compile(r"\bright\b", re.IGNORECASE)


def resolve_local_model_dir() -> str:
    snaps = sorted((CACHE_DIR / "models--tencent--Hy-MT3-7B" / "snapshots").glob("*"))
    if snaps:
        return str(snaps[-1])
    return MODEL_ID


def check_quality(en: str, ko: str) -> tuple[bool, str]:
    if not ko or len(ko.strip()) < 2:
        return False, "empty"
    hangul_cnt = len(HANGUL_RE.findall(ko))
    if hangul_cnt < 2 or hangul_cnt / max(len(ko), 1) < 0.25:
        return False, "low_hangul"
    # Check severe left/right mismatch (only when EN has exclusively left or exclusively right)
    has_l_en = bool(LEFT_EN_RE.search(en))
    has_r_en = bool(RIGHT_EN_RE.search(en))
    has_l_ko = ("왼" in ko) or ("좌" in ko)
    has_r_ko = ("오른" in ko) or ("우측" in ko) or ("우회전" in ko) or ("좌우" in ko)
    if has_l_en and not has_r_en and has_r_ko and not has_l_ko:
        return False, "left_right_flip"
    if has_r_en and not has_l_en and has_l_ko and not has_r_ko:
        return False, "right_left_flip"
    if len(ko) > max(400, len(en) * 4):
        return False, "too_long"
    return True, "ok"


def main():
    tbl = pq.read_table(IN_PATH)
    texts_en = tbl["text_en"].to_pylist()
    sources = tbl["source"].to_pylist()
    n_total = len(texts_en)
    print(f"Loaded {n_total:,d} English prompts from {IN_PATH}", flush=True)

    # Load resume checkpoint if present
    done_map: dict[int, str] = {}
    if CKPT_JSONL.exists():
        with open(CKPT_JSONL, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                done_map[int(obj["idx"])] = obj["text_ko"]
        print(f"Resumed {len(done_map):,d} existing translations from {CKPT_JSONL}", flush=True)

    todo_idxs = [i for i in range(n_total) if i not in done_map]
    print(f"Remaining to translate: {len(todo_idxs):,d}", flush=True)

    if todo_idxs:
        model_path = resolve_local_model_dir()
        print(f"Initializing vLLM with {model_path}...", flush=True)
        t0 = time.time()
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        llm = LLM(
            model=model_path,
            dtype="bfloat16",
            max_model_len=1024,
            gpu_memory_utilization=0.90,
            max_num_seqs=512,
            enforce_eager=True,
            trust_remote_code=False,
        )
        print(f"vLLM ready in {time.time() - t0:.1f}s", flush=True)

        # Sort remaining indices by English length for maximal batching efficiency
        todo_idxs.sort(key=lambda i: len(texts_en[i]))

        t_start = time.time()
        translated_now = 0

        with open(CKPT_JSONL, "a", encoding="utf-8") as fout:
            for c_start in range(0, len(todo_idxs), CHUNK_SIZE):
                chunk_idxs = todo_idxs[c_start : c_start + CHUNK_SIZE]
                prompts = []
                max_len_char = 0
                for idx in chunk_idxs:
                    en = texts_en[idx]
                    max_len_char = max(max_len_char, len(en))
                    msgs = [{"role": "user", "content": PROMPT_TMPL.format(text=en)}]
                    prompts.append(
                        tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                    )

                # Dynamic max_tokens based on longest English prompt in this length-sorted chunk
                max_tok = min(400, max(96, int(max_len_char * 0.9) + 48))
                params = SamplingParams(
                    temperature=0.0,
                    max_tokens=max_tok,
                    repetition_penalty=1.05,
                )

                tc0 = time.time()
                outputs = llm.generate(prompts, params, use_tqdm=True)
                dt_c = time.time() - tc0

                for idx, out in zip(chunk_idxs, outputs):
                    ko = out.outputs[0].text.strip()
                    # Clean accidental wrapping quotes/newlines
                    ko = " ".join(ko.split())
                    done_map[idx] = ko
                    fout.write(json.dumps({"idx": idx, "text_ko": ko}, ensure_ascii=False) + "\n")
                fout.flush()

                translated_now += len(chunk_idxs)
                total_dt = time.time() - t_start
                rate = translated_now / max(total_dt, 1e-6)
                rem = len(todo_idxs) - translated_now
                print(
                    f"Chunk done: +{len(chunk_idxs):,d} in {dt_c:.1f}s ({len(chunk_idxs)/dt_c:.1f}/s) | "
                    f"total={len(done_map):,d}/{n_total:,d} | avg={rate:.1f}/s | ETA={rem/max(rate,1e-6)/60:.1f}m",
                    flush=True,
                )

    # Assemble final parquet with quality flags
    texts_ko = [done_map[i] for i in range(n_total)]
    ko_ok = []
    ko_reason = []
    bad_counts: dict[str, int] = {}
    for en, ko in zip(texts_en, texts_ko):
        ok, reason = check_quality(en, ko)
        ko_ok.append(ok)
        ko_reason.append(reason)
        if not ok:
            bad_counts[reason] = bad_counts.get(reason, 0) + 1

    out_tbl = pa.table(
        {
            "idx": pa.array(list(range(n_total)), type=pa.int32()),
            "text_en": texts_en,
            "text_ko": texts_ko,
            "source": sources,
            "ko_ok": ko_ok,
            "ko_reason": ko_reason,
        }
    )
    pq.write_table(out_tbl, OUT_PARQUET)
    n_ok = sum(ko_ok)
    print(
        f"\nALL DONE! Saved {n_total:,d} EN-KO pairs -> {OUT_PARQUET}\n"
        f"  Quality pass: {n_ok:,d}/{n_total:,d} ({100*n_ok/n_total:.2f}%) | flags={bad_counts}",
        flush=True,
    )


if __name__ == "__main__":
    main()
