"""
Build a real-world API evaluation set (data/real_api_eval_200.jsonl) by streaming
Archangel-system/glaive-function-calling-v2-openai-native from Hugging Face Hub,
filtering for schema-valid (tool_schema, arguments) pairs, and injecting
deterministic semantic faults with exact JSONPath ground-truth labels.

Usage (local Mac or SageMaker — uses streaming so disk usage stays tiny):
  python3 src/build_real_eval.py --n 200 --out data/real_api_eval_200.jsonl
"""

import argparse
import copy
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


DATASET_ID = "Archangel-system/glaive-function-calling-v2-openai-native"


def _matches_json_type(value: Any, schema_type: str) -> bool:
    if schema_type == "string":
        return isinstance(value, str)
    if schema_type == "boolean":
        return isinstance(value, bool)
    if schema_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if schema_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if schema_type == "array":
        return isinstance(value, list)
    if schema_type == "object":
        return isinstance(value, dict)
    return True


def _as_dict(val: Any) -> Dict[str, Any]:
    if isinstance(val, dict):
        return val
    if isinstance(val, str):
        try:
            parsed = json.loads(val)
            return parsed if isinstance(parsed, dict) else {}
        except (json.JSONDecodeError, ValueError):
            return {}
    return {}


def _build_spec_description(tool_def: Dict[str, Any]) -> str:
    fn = tool_def.get("function", tool_def)
    name = fn.get("name", "api_call")
    desc = (fn.get("description") or "").strip()
    params = _as_dict(fn.get("parameters"))
    props = _as_dict(params.get("properties"))
    required = set(params.get("required") or [])

    parts = []
    for k, meta in props.items():
        if not isinstance(meta, dict):
            continue
        t = meta.get("type", "any")
        enum_vals = meta.get("enum")
        tag = "required" if k in required else "optional"
        if isinstance(enum_vals, list) and enum_vals:
            enum_str = "|".join(str(v) for v in enum_vals[:6])
            parts.append(f"{k} ({t}, {tag}, enum={enum_str})")
        else:
            parts.append(f"{k} ({t}, {tag})")

    header = f"API '{name}' payload"
    if desc:
        header += f" ({desc[:120]})"
    fields_str = ", ".join(parts) if parts else "no declared fields"
    req_str = ", ".join(sorted(required)) if required else "none"
    return f"{header}. Fields: {fields_str}. Required: {req_str}."


def _is_clean_pair(fn: Dict[str, Any], args: Dict[str, Any]) -> bool:
    params = _as_dict(fn.get("parameters"))
    props = _as_dict(params.get("properties"))
    required = params.get("required") or []
    if not props or not args:
        return False
    for r in required:
        if r not in args:
            return False
    for k, v in args.items():
        meta = props.get(k)
        if not isinstance(meta, dict):
            continue
        st = meta.get("type")
        if isinstance(st, str) and not _matches_json_type(v, st):
            return False
        enum_vals = meta.get("enum")
        if isinstance(enum_vals, list) and enum_vals and v not in enum_vals:
            return False
    return True


def _extract_candidates(max_candidates: int, seed: int) -> List[Dict[str, Any]]:
    from datasets import load_dataset

    rng = random.Random(seed)
    ds = load_dataset(DATASET_ID, split="train", streaming=True)

    candidates: List[Dict[str, Any]] = []
    seen_sigs = set()

    for row in ds:
        tools = row.get("tools") or []
        messages = row.get("messages") or []
        if not isinstance(tools, list) or not isinstance(messages, list):
            continue

        tool_map: Dict[str, Dict[str, Any]] = {}
        for t in tools:
            if isinstance(t, str):
                try:
                    t = json.loads(t)
                except (json.JSONDecodeError, ValueError):
                    continue
            if not isinstance(t, dict):
                continue
            fn = t.get("function", t)
            name = fn.get("name")
            if isinstance(name, str) and name:
                tool_map[name] = t

        for msg in messages:
            if not isinstance(msg, dict):
                continue
            tcs = msg.get("tool_calls") or []
            if not isinstance(tcs, list):
                continue
            for tc in tcs:
                if not isinstance(tc, dict):
                    continue
                fn_call = tc.get("function") or {}
                fn_name = fn_call.get("name")
                args = fn_call.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except (json.JSONDecodeError, ValueError):
                        continue
                if fn_name not in tool_map or not isinstance(args, dict):
                    continue
                tool_def = tool_map[fn_name]
                fn_schema = tool_def.get("function", tool_def)
                if not _is_clean_pair(fn_schema, args):
                    continue

                sig = (fn_name, json.dumps(args, sort_keys=True))
                if sig in seen_sigs:
                    continue
                seen_sigs.add(sig)

                candidates.append({
                    "spec_name": fn_name,
                    "spec_description": _build_spec_description(tool_def),
                    "fn_schema": fn_schema,
                    "payload": args,
                })
                if len(candidates) >= max_candidates:
                    rng.shuffle(candidates)
                    return candidates

    rng.shuffle(candidates)
    return candidates


def _inject_schema_drift(
    payload: Dict[str, Any], fn_schema: Dict[str, Any], rng: random.Random
) -> Optional[Tuple[Dict[str, Any], str]]:
    props = _as_dict(_as_dict(fn_schema.get("parameters")).get("properties"))
    typed_keys = [
        k for k, v in payload.items()
        if isinstance(v, (bool, int, float)) and k in props
    ]
    if typed_keys:
        k = rng.choice(typed_keys)
        mut = copy.deepcopy(payload)
        mut[k] = "true" if mut[k] is True else ("false" if mut[k] is False else str(mut[k]))
        return mut, f"$.{k}"
    str_keys = [k for k, v in payload.items() if isinstance(v, str) and k in props]
    if str_keys:
        k = rng.choice(str_keys)
        mut = copy.deepcopy(payload)
        mut[k] = 12345
        return mut, f"$.{k}"
    return None


def _inject_boundary_trap(
    payload: Dict[str, Any], fn_schema: Dict[str, Any], rng: random.Random
) -> Optional[Tuple[Dict[str, Any], str]]:
    props = _as_dict(_as_dict(fn_schema.get("parameters")).get("properties"))
    num_keys = [
        k for k, v in payload.items()
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    ]
    if num_keys:
        k = rng.choice(num_keys)
        mut = copy.deepcopy(payload)
        mut[k] = -1 if mut[k] >= 0 else 999999
        return mut, f"$.{k}"
    enum_keys = [
        k for k in payload
        if isinstance(props.get(k), dict) and isinstance(props[k].get("enum"), list) and props[k]["enum"]
    ]
    if enum_keys:
        k = rng.choice(enum_keys)
        mut = copy.deepcopy(payload)
        mut[k] = "__INVALID_ENUM__"
        return mut, f"$.{k}"
    return None


def _inject_constraint_drop(
    payload: Dict[str, Any], fn_schema: Dict[str, Any], rng: random.Random
) -> Optional[Tuple[Dict[str, Any], str]]:
    required = _as_dict(fn_schema.get("parameters")).get("required") or []
    present_req = [k for k in required if k in payload]
    if not present_req:
        return None
    k = rng.choice(present_req)
    mut = copy.deepcopy(payload)
    del mut[k]
    return mut, f"$.{k}"


def build_eval(n: int, out_path: Path, seed: int, max_candidates: int) -> None:
    rng = random.Random(seed)
    n_clean = int(round(n * 0.30))
    n_rem = n - n_clean
    n_sd = n_rem // 3
    n_bt = n_rem // 3
    n_cd = n_rem - n_sd - n_bt

    print(f"Streaming up to {max_candidates} clean pairs from {DATASET_ID} ...")
    candidates = _extract_candidates(max_candidates=max_candidates, seed=seed)
    print(f"Collected {len(candidates)} unique schema-valid API call pairs.")

    rows: List[Dict[str, Any]] = []
    used = 0

    def take_next():
        nonlocal used
        if used >= len(candidates):
            return None
        c = candidates[used]
        used += 1
        return c

    # 1. Clean VALID
    for i in range(n_clean):
        c = take_next()
        if not c:
            break
        rows.append({
            "sample_id": f"real_clean_{i:05d}",
            "spec_name": c["spec_name"],
            "spec_description": c["spec_description"],
            "payload": c["payload"],
            "label": {"verdict": "VALID", "fault_type": "NONE", "location": None},
            "split_tag": "real_api_ood",
        })

    # 2. Fault injections
    injectors = [
        ("SchemaDrift", n_sd, _inject_schema_drift),
        ("BoundaryTrap", n_bt, _inject_boundary_trap),
        ("ConstraintDrop", n_cd, _inject_constraint_drop),
    ]
    defect_idx = 0
    for fault_type, target_count, fn_inj in injectors:
        made = 0
        # Keep trying unused candidates until target_count reached
        while made < target_count:
            c = take_next()
            if not c:
                break
            res = fn_inj(c["payload"], c["fn_schema"], rng)
            if res is None:
                continue
            mut_payload, loc = res
            rows.append({
                "sample_id": f"real_defect_{defect_idx:05d}",
                "spec_name": c["spec_name"],
                "spec_description": c["spec_description"],
                "payload": mut_payload,
                "label": {"verdict": "DEFECT", "fault_type": fault_type, "location": loc},
                "split_tag": "real_api_ood",
            })
            made += 1
            defect_idx += 1

    rng.shuffle(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    counts = Counter(r["label"]["fault_type"] for r in rows)
    n_specs = len({r["spec_name"] for r in rows})
    print(f"Saved {len(rows)} rows across {n_specs} distinct API schemas -> {out_path}")
    print(f"Class distribution: {dict(counts)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-candidates", type=int, default=1500)
    parser.add_argument("--out", type=Path, default=Path("data/real_api_eval_200.jsonl"))
    args = parser.parse_args()
    build_eval(args.n, args.out, args.seed, args.max_candidates)


if __name__ == "__main__":
    main()
