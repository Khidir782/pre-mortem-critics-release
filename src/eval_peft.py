"""
Pre-Mortem Critics: PyTorch/PEFT LoRA Evaluator (CUDA / SageMaker)
Reuses SYSTEM_PROMPT and build_user_prompt from eval_baseline.py
and scores predictions with score_rollout from verifier.py.
"""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from eval_baseline import SYSTEM_PROMPT, build_user_prompt
from verifier import parse_critic_output, score_rollout


def load_jsonl(path: str, limit: int = 0) -> List[Dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
                if limit and len(rows) >= limit:
                    break
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="meta-llama/Llama-3.2-3B-Instruct")
    parser.add_argument("--adapter-dir", required=True)
    parser.add_argument("--eval-data", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading {args.model_id} + {args.adapter_dir} on {device}...")

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        device_map="auto" if device == "cuda" else None,
    )
    model = PeftModel.from_pretrained(base, args.adapter_dir)
    model.eval()

    samples = load_jsonl(args.eval_data, args.limit)
    print(f"Evaluating {len(samples)} samples from {args.eval_data}...")

    parsed_count = 0
    tp = fp = fn = tn = 0
    defect_total = 0
    loc_em_count = 0
    total_ms = 0.0
    results = []

    for i, sample in enumerate(samples, 1):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(sample)},
        ]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        t0 = time.perf_counter()
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        total_ms += dt_ms

        gen_ids = out_ids[0][inputs["input_ids"].shape[1]:]
        text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

        ok, pred = parse_critic_output(text)
        gt = sample["label"]
        sr = score_rollout(text, gt)

        is_defect = (gt.get("verdict") == "DEFECT")
        if is_defect:
            defect_total += 1

        if ok and pred is not None:
            parsed_count += 1
            pred_defect = (pred.get("verdict") == "DEFECT")
            if is_defect and pred_defect:
                tp += 1
            elif not is_defect and pred_defect:
                fp += 1
            elif is_defect and not pred_defect:
                fn += 1
            else:
                tn += 1
        else:
            if is_defect:
                fn += 1
            else:
                tn += 1

        # Localization exact match check (handles bool/float/dict return)
        if isinstance(sr, dict):
            loc_hit = bool(sr.get("loc_em", sr.get("loc_match", False)))
        elif hasattr(sr, "loc_em"):
            loc_hit = bool(sr.loc_em)
        else:
            loc_hit = False
        if is_defect and loc_hit:
            loc_em_count += 1

        results.append({
            "idx": i,
            "parsed": ok,
            "pred": pred,
            "gt_verdict": gt.get("verdict"),
            "latency_ms": round(dt_ms, 1),
            "raw_output": text,
        })

        if i % 50 == 0 or i == len(samples):
            print(f"  [{i}/{len(samples)}] parsed={parsed_count}/{i} ({100*parsed_count/i:.1f}%) | avg_ms={total_ms/i:.1f}")

    n = len(samples)
    parse_rate = 100.0 * parsed_count / n if n else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    clean_total = fp + tn
    fpr = 100.0 * fp / clean_total if clean_total else 0.0
    loc_em = 100.0 * loc_em_count / defect_total if defect_total else 0.0
    avg_ms = total_ms / n if n else 0.0

    print("\n=== Evaluation Summary ===")
    print(f"Data:          {args.eval_data} (n={n})")
    print(f"Adapter:       {args.adapter_dir}")
    print(f"Parse Rate:    {parse_rate:.2f}% ({parsed_count}/{n})")
    print(f"Detection F1:  {f1:.4f} (P={precision:.4f}, R={recall:.4f}, TP={tp}, FP={fp}, FN={fn}, TN={tn})")
    print(f"Loc. EM:       {loc_em:.2f}% ({loc_em_count}/{defect_total})")
    print(f"Clean FPR:     {fpr:.2f}% ({fp}/{clean_total})")
    print(f"Avg Latency:   {avg_ms:.1f} ms/sample")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({
                "metrics": {
                    "parse_rate": parse_rate,
                    "f1": f1,
                    "precision": precision,
                    "recall": recall,
                    "loc_em": loc_em,
                    "clean_fpr": fpr,
                    "avg_latency_ms": avg_ms,
                },
                "results": results,
            }, f, indent=2)
        print(f"Saved detailed results -> {args.out}")


if __name__ == "__main__":
    main()
