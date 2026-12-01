"""Local AR-Score judge for SGMRI-VQA (user ~20:1x KST 11/08: "SGMRI 평가할땐 GPT 대신 Qwen3.8-27B로 로컬에서 일단 채점해봐"): the judge
prompts scripts/eval/score_sgmri.py --collect recorded from the benchmark's own _compute_gpt_score, answered by Qwen/Qwen3.8-27B (revision 37561816,
/tmp/ext_vlm/Qwen3.8-27B) with the request that code sends GPT-4o: one user message, temperature 0, at most 20 new tokens; thinking off
(chat_template_kwargs enable_thinking False) so that the reply is the three numbers, as GPT-4o's. Runs in the vLLM venv:

    PATH=/tmp/cube_vllm/bin:/usr/local/cuda-13.0/bin:$PATH CUDA_HOME=/usr/local/cuda-13.0 CUDA_VISIBLE_DEVICES=0 \\
        /tmp/cube_vllm/bin/python scripts/eval/sgmri_judge_vllm.py --prompts <in.jsonl> --out <replies.jsonl> [--shard i --num-shards n]

In: {"key": sha1 of the prompt, "prompt": text} per line; out: {"key", "text"} per line (resumable: keys already in --out are skipped).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

MODEL = "/tmp/ext_vlm/Qwen3.8-27B"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    a = ap.parse_args()
    rows = [json.loads(line) for line in open(a.prompts)][a.shard::a.num_shards]
    out = Path(a.out)
    done = {json.loads(line)["key"] for line in open(out)} if out.exists() else set()
    rows = [r for r in rows if r["key"] not in done]
    print(f"[judge] shard {a.shard}: {len(rows)} prompts to answer ({len(done)} done)", flush=True)
    if not rows:
        return 0
    from vllm import LLM, SamplingParams
    # eager (no CUDA graphs): the graph-memory profile asked for 52 GiB more on a GPU shared with training (20:19 KST test); replies are
    # 20 tokens, so graphs buy little here
    llm = LLM(model=MODEL, dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=a.gpu_mem, enable_prefix_caching=True,
              limit_mm_per_prompt={"image": 0, "video": 0}, enforce_eager=True, max_num_seqs=64)
    sp = SamplingParams(temperature=0.0, max_tokens=20)
    msgs = [[{"role": "user", "content": r["prompt"]}] for r in rows]
    res = llm.chat(msgs, sp, chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
    with open(out, "a") as f:
        for r, o in zip(rows, res):
            f.write(json.dumps({"key": r["key"], "text": o.outputs[0].text}) + "\n")
    print(f"[judge] shard {a.shard}: wrote {len(rows)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
