"""
Pre-Mortem Critics: Zero-Shot Baseline Evaluator (M3 MacBook Air)
Supports both Apple MLX (mlx-lm) and local Ollama backends.
Scores predictions with src/verifier.py and reports Table 2 metrics:
  - Parse Rate (%)
  - Detection F1
  - Localization Exact Match (%)
  - Clean False-Positive Rate (%)
  - Average Latency (ms / sample)
"""

import argparse
import json
import time
import urllib.request
from pathlib import Path
from typing import Dict, List

from verifier import score_rollout


SYSTEM_PROMPT = """You are a Pre-Mortem Critic. Given a JSON specification and a candidate JSON payload, predict whether the payload contains a silent semantic defect BEFORE execution.

Fault taxonomy:
- SchemaDrift: wrong JSON type (e.g. stringified number/bool) or swapped key type
- BoundaryTrap: off-by-one, zero/negative, or out-of-range numeric value
- ConstraintDrop: missing required field or violated cross-field rule
- NONE: payload satisfies all rules

You MUST respond with EXACTLY:
<analysis>1 short sentence check (no numbered list, no markdown)</analysis>
{"verdict": "VALID" or "DEFECT", "fault_type": "NONE" or "SchemaDrift" or "BoundaryTrap" or "ConstraintDrop", "location": "$.field_name" or null}
Consistency rule: if fault_type is not "NONE", "verdict" MUST be "DEFECT". If "verdict" is "VALID", "fault_type" MUST be "NONE" and "location" MUST be null.
"""


def build_user_prompt(sample: Dict) -> str:
    return (
        f"Specification:\n{sample['spec_description']}\n\n"
        f"Candidate payload:\n{json.dumps(sample['payload'], indent=2)}\n\n"
        "Respond with <analysis>...</analysis> followed by the JSON verdict."
    )


def generate_ollama(model: str, user_prompt: str, url: str = "http://localhost:11434/api/chat") -> str:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": 256},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["message"]["content"]


def load_mlx(model_id: str):
    from mlx_lm import load
    return load(model_id)


def generate_mlx(model, tokenizer, user_prompt: str, max_tokens: int = 256) -> str:
    from mlx_lm import generate
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, verbose=False)


def evaluate(
    data_path: Path,
    backend: str,
    model_name: str,
    limit: int,
    out_path: Path,
) -> None:
    samples: List[Dict] = []
    with data_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                samples.append(json.loads(line))
    if limit > 0:
        samples = samples[:limit]

    mlx_model = mlx_tok = None
    if backend == "mlx":
        print(f"Loading MLX model: {model_name} ...")
        mlx_model, mlx_tok = load_mlx(model_name)

    tp = fp = fn = tn = 0
    parse_ok = loc_ok = 0
    n_clean = n_defect = 0
    latencies_ms: List[float] = []
    records = []

    print(f"Evaluating {len(samples)} samples from {data_path} using {backend}:{model_name} ...")
    for i, s in enumerate(samples, 1):
        prompt = build_user_prompt(s)
        t0 = time.perf_counter()
        if backend == "ollama":
            output = generate_ollama(model_name, prompt)
        else:
            output = generate_mlx(mlx_model, mlx_tok, prompt)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        reward, fp_cost, info = score_rollout(output, s["label"])
        is_defect = (s["label"]["verdict"] == "DEFECT")
        if is_defect:
            n_defect += 1
        else:
            n_clean += 1

        if info["parse_ok"]:
            parse_ok += 1
        if info["loc_ok"] and is_defect:
            loc_ok += 1

        # Detection confusion matrix
        if is_defect:
            if info["ver_ok"]:
                tp += 1
            else:
                fn += 1
        else:
            if fp_cost > 0:
                fp += 1
            else:
                tn += 1

        records.append({
            "sample_id": s["sample_id"],
            "label": s["label"],
            "reward": reward,
            "fp_cost": fp_cost,
            "info": info,
            "latency_ms": round(dt_ms, 2),
            "raw_output": output,
        })

        if i % 10 == 0 or i == len(samples):
            print(f"  [{i}/{len(samples)}] parse={parse_ok/i:.1%} | avg_lat={sum(latencies_ms)/len(latencies_ms):.1f} ms")

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    loc_em = loc_ok / n_defect if n_defect > 0 else 0.0
    clean_fpr = fp / n_clean if n_clean > 0 else 0.0
    avg_lat = sum(latencies_ms) / len(latencies_ms) if latencies_ms else 0.0

    summary = {
        "data_path": str(data_path),
        "backend": backend,
        "model": model_name,
        "n_samples": len(samples),
        "parse_rate": round(parse_ok / len(samples), 4),
        "detection_f1": round(f1, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "loc_em_defect": round(loc_em, 4),
        "clean_fpr": round(clean_fpr, 4),
        "avg_latency_ms": round(avg_lat, 2),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump({"summary": summary, "records": records}, f, indent=2)

    print("\n=== Baseline Summary (Table 2 Metrics) ===")
    print(f"  Parse Rate:   {summary['parse_rate']:.1%}")
    print(f"  Detection F1: {summary['detection_f1']:.1%}  (P={precision:.1%}, R={recall:.1%})")
    print(f"  Loc. EM (%):  {summary['loc_em_defect']:.1%}")
    print(f"  Clean FPR:    {summary['clean_fpr']:.1%}  (target <= 5.0%)")
    print(f"  Avg Latency:  {summary['avg_latency_ms']:.1f} ms")
    print(f"Saved -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/synth_val_300.jsonl"))
    parser.add_argument("--backend", choices=["mlx", "ollama"], default="mlx")
    parser.add_argument("--model", type=str, default="mlx-community/Llama-3.2-3B-Instruct-4bit")
    parser.add_argument("--limit", type=int, default=50, help="0 = full file")
    parser.add_argument("--out", type=Path, default=Path("results/baseline_3b_val50.json"))
    args = parser.parse_args()
    evaluate(args.data, args.backend, args.model, args.limit, args.out)


if __name__ == "__main__":
    main()
