"""
Pre-Mortem Critics: Stage 1 Cold-Start SFT Dataset Builder
Generates concise, verified <think>...</think> + JSON verdict traces
from data/synth_train_3000.jsonl (N=300, rho=0.30) and data/synth_val_300.jsonl (N=100).
Every target output is verified with src/verifier.py to achieve R=1.00.
"""

import json
import random
from pathlib import Path
from typing import Dict, List

from eval_baseline import SYSTEM_PROMPT, build_user_prompt
from verifier import score_rollout


def build_trace(sample: Dict) -> str:
    label = sample["label"]
    verdict = label["verdict"]
    fault_type = label["fault_type"]
    location = label["location"]
    spec = sample["spec_name"]

    if verdict == "VALID":
        thought = (
            f"Checked {spec} fields: all required keys are present, JSON types match "
            "the schema, numeric values are within allowed bounds, and cross-field rules hold."
        )
    elif fault_type == "SchemaDrift":
        key = location[2:] if location and location.startswith("$.") else str(location)
        val = sample["payload"].get(key)
        thought = (
            f"Inspecting {spec} field '{key}': value is {json.dumps(val)} "
            f"(type {type(val).__name__}), which violates the expected JSON schema type."
        )
    elif fault_type == "BoundaryTrap":
        key = location[2:] if location and location.startswith("$.") else str(location)
        val = sample["payload"].get(key)
        thought = (
            f"Inspecting {spec} field '{key}': value {json.dumps(val)} falls outside "
            "the valid numeric boundary defined by the specification."
        )
    elif fault_type == "ConstraintDrop":
        key = location[2:] if location and location.startswith("$.") else str(location)
        if key not in sample["payload"]:
            thought = (
                f"Checking required fields for {spec}: '{key}' is missing from the payload, "
                "violating schema completeness."
            )
        else:
            val = sample["payload"].get(key)
            thought = (
                f"Checking cross-field constraints for {spec}: '{key}'={json.dumps(val)} "
                "conflicts with another field's required invariant."
            )
    else:
        thought = f"Detected {fault_type} at {location} in {spec}."

    verdict_json = json.dumps({
        "verdict": verdict,
        "fault_type": fault_type,
        "location": location,
    })
    return f"<think>{thought}</think>\n{verdict_json}"


def build_stratified_sft(
    src_path: Path,
    out_path: Path,
    n_total: int,
    clean_ratio: float = 0.30,
    seed: int = 42,
) -> None:
    rng = random.Random(seed)
    by_type: Dict[str, List[Dict]] = {
        "NONE": [],
        "SchemaDrift": [],
        "BoundaryTrap": [],
        "ConstraintDrop": [],
    }
    with src_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                s = json.loads(line)
                by_type[s["label"]["fault_type"]].append(s)

    for bucket in by_type.values():
        rng.shuffle(bucket)

    n_clean = round(n_total * clean_ratio)
    n_per_defect = (n_total - n_clean) // 3

    selected = (
        by_type["NONE"][:n_clean]
        + by_type["SchemaDrift"][:n_per_defect]
        + by_type["BoundaryTrap"][:n_per_defect]
        + by_type["ConstraintDrop"][:n_per_defect]
    )
    rng.shuffle(selected)

    records = []
    for s in selected:
        assistant_text = build_trace(s)
        reward, fp_cost, info = score_rollout(assistant_text, s["label"])
        assert reward == 1.0 and fp_cost == 0.0, f"Trace failed verifier on {s['sample_id']}: {info}"

        records.append({
            "sample_id": s["sample_id"],
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(s)},
                {"role": "assistant", "content": assistant_text},
            ],
        })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    print(f"Saved {len(records)} verified SFT examples (all R=1.00) -> {out_path}")


def main() -> None:
    build_stratified_sft(
        src_path=Path("data/synth_train_3000_v2.jsonl"),
        out_path=Path("data/sft_coldstart_300.jsonl"),
        n_total=300,
        clean_ratio=0.30,
        seed=42,
    )
    build_stratified_sft(
        src_path=Path("data/synth_val_300.jsonl"),
        out_path=Path("data/sft_valid_100.jsonl"),
        n_total=99,  # 30 valid + 23*3 defects
        clean_ratio=0.30,
        seed=101,
    )


if __name__ == "__main__":
    main()
