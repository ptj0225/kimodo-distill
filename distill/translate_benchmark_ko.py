"""Translate all unique English prompts in official Kimodo content/text2motion benchmark (2,623 cases)
into Korean using cached tencent/Hy-MT3-7B via vLLM.

Run with your vLLM Python environment: python distill/translate_benchmark_ko.py
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parent.parent))
BENCH_ROOT = PROJECT_ROOT / "benchmark_data/testsuite_built/content/text2motion"
CACHE_DIR = PROJECT_ROOT / "cache/models"
OUT_JSON = PROJECT_ROOT / "benchmark_data/content_t2m_en2ko.json"
MODEL_ID = "tencent/Hy-MT3-7B"

PROMPT_TMPL = (
    "Translate the following text into Korean. "
    "Note that you should only output the translated result without any additional explanation:\n\n{text}"
)


def main() -> None:
    os.environ["HF_HOME"] = str(CACHE_DIR)
    os.environ["HF_HUB_CACHE"] = str(CACHE_DIR)
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

    metas = sorted(BENCH_ROOT.rglob("meta.json"))
    unique_texts = sorted({json.loads(m.read_text(encoding="utf-8"))["text"] for m in metas})
    print(f"Found {len(metas):,} cases, {len(unique_texts):,} unique EN prompts.", flush=True)

    t0 = time.perf_counter()
    snaps = sorted((CACHE_DIR / "models--tencent--Hy-MT3-7B" / "snapshots").glob("*"))
    model_path = str(snaps[-1]) if snaps else MODEL_ID
    print(f"Using local Hy-MT3-7B snapshot: {model_path}", flush=True)
    tok = AutoTokenizer.from_pretrained(model_path)
    llm = LLM(
        model=model_path,
        dtype="bfloat16",
        gpu_memory_utilization=0.85,
        max_model_len=1024,
        max_num_seqs=512,
        enforce_eager=True,
        trust_remote_code=False,
    )

    formatted = []
    for txt in unique_texts:
        msgs = [{"role": "user", "content": PROMPT_TMPL.format(text=txt)}]
        formatted.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

    params = SamplingParams(temperature=0.0, max_tokens=256)
    outs = llm.generate(formatted, params)

    en2ko: dict[str, str] = {}
    hangul_re = re.compile(r"[가-힣]")
    no_hangul = 0
    for en, o in zip(unique_texts, outs):
        ko = o.outputs[0].text.strip()
        if not hangul_re.search(ko):
            no_hangul += 1
        en2ko[en] = ko

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(en2ko, ensure_ascii=False, indent=2), encoding="utf-8")
    el = time.perf_counter() - t0
    print(f"Translated {len(en2ko):,} prompts in {el:.1f}s (no_hangul={no_hangul}) -> {OUT_JSON}", flush=True)
    print("\n--- Sample EN -> KO translations ---", flush=True)
    for k in unique_texts[:5]:
        print(f"  EN: {k}\n  KO: {en2ko[k]}\n", flush=True)


if __name__ == "__main__":
    main()
