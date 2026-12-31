"""
Pre-Mortem Critics: Scaled Programmatic Silent Fault Injector
Generates D_synth (N=3,000, rho=0.30), validation split (N=300),
alpha-renamed OOD evaluation split (N=300), and v2 training split with
probabilistic key renaming (rename_prob=0.35).
"""

import copy
import json
import random
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple


@dataclass
class PreMortemSample:
    sample_id: str
    spec_name: str
    spec_description: str
    payload: Dict[str, Any]
    label: Dict[str, Any]  # {"verdict": "VALID"|"DEFECT", "fault_type": str, "location": Optional[str]}
    split_tag: str = "id"  # "id", "id_renamed", or "ood_renamed"


# ---------------------------------------------------------------------------
# 1. Dual Verification Gates
# ---------------------------------------------------------------------------

def syntactic_gate(payload: Dict[str, Any]) -> bool:
    """Gate 1: Must serialize and parse cleanly as JSON (no loud crashes)."""
    try:
        serialized = json.dumps(payload)
        parsed = json.loads(serialized)
        return isinstance(parsed, dict)
    except (TypeError, ValueError):
        return False


def semantic_oracle_gate(
    oracle: Callable[[Dict[str, Any]], bool],
    clean_payload: Dict[str, Any],
    mutated_payload: Dict[str, Any],
) -> bool:
    """Gate 2: Clean must pass oracle; mutant must fail oracle (no equivalent mutants)."""
    try:
        return oracle(clean_payload) and (not oracle(mutated_payload))
    except Exception:
        return False



# ---------------------------------------------------------------------------
# 2. Silent Mutation Operators (Jia & Harman 2011 adapted)
# ---------------------------------------------------------------------------

def mutate_schema_drift(payload: Dict[str, Any], rng: random.Random) -> Tuple[Dict[str, Any], Optional[str]]:
    """Coerce a numeric or boolean value to a parser-valid string (wrong type)."""
    mutated = copy.deepcopy(payload)
    candidates = [k for k, v in mutated.items() if isinstance(v, (int, float, bool))]
    if not candidates:
        return mutated, None

    key = rng.choice(candidates)
    val = mutated[key]
    mutated[key] = str(val).lower() if isinstance(val, bool) else str(val)
    return mutated, f"$.{key}"


def mutate_boundary_trap(payload: Dict[str, Any], rng: random.Random) -> Tuple[Dict[str, Any], Optional[str]]:
    """Introduce subtle numeric boundary / off-by-one or sign violations."""
    mutated = copy.deepcopy(payload)
    candidates = [
        k for k, v in mutated.items()
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    ]
    if not candidates:
        return mutated, None

    key = rng.choice(candidates)
    val = mutated[key]
    mutated[key] = rng.choice([
        0,
        -abs(val) if val != 0 else -1,
        val + 1,
        val + 1000,
    ])
    return mutated, f"$.{key}"


def mutate_constraint_drop(payload: Dict[str, Any], rng: random.Random) -> Tuple[Dict[str, Any], Optional[str]]:
    """Drop a required field or break a cross-field invariant while keeping valid JSON."""
    mutated = copy.deepcopy(payload)
    candidates = list(mutated.keys())
    if not candidates:
        return mutated, None

    key = rng.choice(candidates)
    # Trigger domain-specific cross-field violations when applicable
    if key == "currency" and mutated.get("tax_exempt") is True:
        mutated[key] = "USD"
    elif key == "kyc_verified" and mutated.get("amount", 0) > 1000:
        mutated[key] = False
    elif key == "tier" and mutated.get("max_rps", 0) > 100:
        mutated[key] = "free"
    elif key == "priority" and mutated.get("fragile") is True:
        mutated[key] = "economy"
    else:
        del mutated[key]
    return mutated, f"$.{key}"


MUTATORS = {
    "SchemaDrift": mutate_schema_drift,
    "BoundaryTrap": mutate_boundary_trap,
    "ConstraintDrop": mutate_constraint_drop,
}


# ---------------------------------------------------------------------------
# 3. Alpha-Renaming for OOD Evaluation & v2 Training Regularization (H2)
# ---------------------------------------------------------------------------

def rename_spec_description(spec_description: str, key_map: Dict[str, str]) -> str:
    """Apply key_map consistently to field names mentioned in spec_description."""
    if not key_map:
        return spec_description
    # Replace longest keys first with word boundaries to avoid partial matches.
    pattern = re.compile(
        r"\b(" + "|".join(re.escape(k) for k in sorted(key_map.keys(), key=len, reverse=True)) + r")\b"
    )
    return pattern.sub(lambda m: key_map[m.group(0)], spec_description)


def alpha_rename_payload(
    payload: Dict[str, Any],
    location: Optional[str],
    prefix: str = "field_",
    full_keys: Optional[List[str]] = None,
) -> Tuple[Dict[str, Any], Optional[str], Dict[str, str]]:
    """Deterministically rename JSON keys to block identifier memorization.

    Pass full_keys (e.g., sorted(clean_payload.keys())) so dropped required keys
    in ConstraintDrop still receive a consistent mapping and non-null location.
    """
    all_keys = sorted(full_keys) if full_keys is not None else sorted(payload.keys())
    key_map = {k: f"{prefix}{i}" for i, k in enumerate(all_keys)}
    renamed = {key_map[k]: v for k, v in payload.items() if k in key_map}

    new_loc = None
    if location and location.startswith("$."):
        orig_key = location[2:]
        if orig_key in key_map:
            new_loc = f"$.{key_map[orig_key]}"
    return renamed, new_loc, key_map


def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _is_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


# ---------------------------------------------------------------------------
# 4. Four Domain Specifications, Oracles & Clean Generators
# ---------------------------------------------------------------------------

def oracle_order(p: Dict[str, Any]) -> bool:
    req = {"order_id", "amount", "currency", "quantity", "discount_pct", "tax_exempt"}
    if not req.issubset(p.keys()):
        return False
    if not isinstance(p["order_id"], str):
        return False
    if not (_is_num(p["amount"]) and p["amount"] > 0):
        return False
    if not (_is_int(p["quantity"]) and 1 <= p["quantity"] <= 100):
        return False
    if not (_is_num(p["discount_pct"]) and 0 <= p["discount_pct"] <= 50):
        return False
    if not isinstance(p["tax_exempt"], bool):
        return False
    if p["currency"] not in ("MYR", "USD", "SGD"):
        return False
    if p["currency"] == "USD" and p["tax_exempt"] is True:
        return False
    return True


def gen_order(i: int, rng: random.Random) -> Dict[str, Any]:
    currency = rng.choice(["MYR", "SGD", "USD"])
    return {
        "order_id": f"ORD-{10000 + i}",
        "amount": round(rng.uniform(10.0, 5000.0), 2),
        "currency": currency,
        "quantity": rng.randint(1, 20),
        "discount_pct": rng.choice([0, 5, 10, 15, 20, 25]),
        "tax_exempt": False if currency == "USD" else rng.choice([True, False]),
    }


def oracle_payment(p: Dict[str, Any]) -> bool:
    req = {"tx_id", "amount", "fee_bps", "currency", "kyc_verified", "retries"}
    if not req.issubset(p.keys()):
        return False
    if not isinstance(p["tx_id"], str):
        return False
    if not (_is_num(p["amount"]) and 1 <= p["amount"] <= 50000):
        return False
    if not (_is_int(p["fee_bps"]) and 0 <= p["fee_bps"] <= 500):
        return False
    if p["currency"] not in ("MYR", "USD", "EUR"):
        return False
    if not isinstance(p["kyc_verified"], bool):
        return False
    if not (_is_int(p["retries"]) and 0 <= p["retries"] <= 5):
        return False
    if p["amount"] > 1000 and p["kyc_verified"] is False:
        return False
    return True


def gen_payment(i: int, rng: random.Random) -> Dict[str, Any]:
    amount = round(rng.uniform(50.0, 10000.0), 2)
    return {
        "tx_id": f"TX-{20000 + i}",
        "amount": amount,
        "fee_bps": rng.choice([10, 25, 50, 100, 150]),
        "currency": rng.choice(["MYR", "USD", "EUR"]),
        "kyc_verified": True if amount > 1000 else rng.choice([True, False]),
        "retries": rng.randint(0, 3),
    }


def oracle_quota(p: Dict[str, Any]) -> bool:
    req = {"tenant_id", "tier", "max_rps", "burst_limit", "timeout_ms", "enabled"}
    if not req.issubset(p.keys()):
        return False
    if not isinstance(p["tenant_id"], str):
        return False
    if p["tier"] not in ("free", "pro", "enterprise"):
        return False
    if not (_is_int(p["max_rps"]) and 1 <= p["max_rps"] <= 10000):
        return False
    if not (_is_int(p["burst_limit"]) and p["burst_limit"] >= p["max_rps"]):
        return False
    if not (_is_int(p["timeout_ms"]) and 100 <= p["timeout_ms"] <= 30000):
        return False
    if not isinstance(p["enabled"], bool):
        return False
    if p["tier"] == "free" and p["max_rps"] > 100:
        return False
    return True


def gen_quota(i: int, rng: random.Random) -> Dict[str, Any]:
    tier = rng.choice(["free", "pro", "enterprise"])
    max_rps = rng.randint(10, 80) if tier == "free" else rng.randint(150, 2000)
    return {
        "tenant_id": f"TNT-{30000 + i}",
        "tier": tier,
        "max_rps": max_rps,
        "burst_limit": max_rps + rng.randint(10, 500),
        "timeout_ms": rng.choice([500, 1000, 2500, 5000, 10000]),
        "enabled": rng.choice([True, False]),
    }


def oracle_shipping(p: Dict[str, Any]) -> bool:
    req = {"shipment_id", "weight_kg", "pieces", "priority", "fragile", "insured"}
    if not req.issubset(p.keys()):
        return False
    if not isinstance(p["shipment_id"], str):
        return False
    if not (_is_num(p["weight_kg"]) and 0.1 <= p["weight_kg"] <= 500.0):
        return False
    if not (_is_int(p["pieces"]) and 1 <= p["pieces"] <= 50):
        return False
    if p["priority"] not in ("economy", "standard", "express"):
        return False
    if not isinstance(p["fragile"], bool) or not isinstance(p["insured"], bool):
        return False
    if p["fragile"] is True and p["priority"] == "economy":
        return False
    return True


def gen_shipping(i: int, rng: random.Random) -> Dict[str, Any]:
    fragile = rng.choice([True, False])
    priority = rng.choice(["standard", "express"]) if fragile else rng.choice(["economy", "standard", "express"])
    return {
        "shipment_id": f"SHP-{40000 + i}",
        "weight_kg": round(rng.uniform(0.5, 45.0), 2),
        "pieces": rng.randint(1, 10),
        "priority": priority,
        "fragile": fragile,
        "insured": rng.choice([True, False]),
    }


DOMAINS = [
    (
        "order_api_v1",
        "Order payload must contain order_id (str), amount (>0 num), currency (MYR|USD|SGD), "
        "quantity (int 1..100), discount_pct (0..50), tax_exempt (bool). Rule: USD orders cannot be tax_exempt=true.",
        oracle_order,
        gen_order,
    ),
    (
        "payment_transfer_v1",
        "Transfer payload must contain tx_id (str), amount (1..50000 num), fee_bps (int 0..500), "
        "currency (MYR|USD|EUR), kyc_verified (bool), retries (int 0..5). Rule: amount > 1000 requires kyc_verified=true.",
        oracle_payment,
        gen_payment,
    ),
    (
        "user_quota_v1",
        "Quota payload must contain tenant_id (str), tier (free|pro|enterprise), max_rps (int 1..10000), "
        "burst_limit (int >= max_rps), timeout_ms (int 100..30000), enabled (bool). Rule: free tier max_rps <= 100.",
        oracle_quota,
        gen_quota,
    ),
    (
        "shipping_manifest_v1",
        "Shipping payload must contain shipment_id (str), weight_kg (0.1..500 num), pieces (int 1..50), "
        "priority (economy|standard|express), fragile (bool), insured (bool). Rule: fragile=true cannot use economy priority.",
        oracle_shipping,
        gen_shipping,
    ),
]


# ---------------------------------------------------------------------------
# 5. Stratified Dataset Builder
# ---------------------------------------------------------------------------

def generate_dataset(
    n_total: int,
    clean_ratio: float = 0.30,
    seed: int = 42,
    alpha_rename: bool = False,
    rename_prob: float = 0.0,
    prefix_pool: Optional[List[str]] = None,
) -> List[PreMortemSample]:
    rng = random.Random(seed)
    n_clean = round(n_total * clean_ratio)
    n_defect = n_total - n_clean
    prefixes = prefix_pool or ["field_"]

    samples: List[PreMortemSample] = []

    # Clean VALID samples
    for i in range(n_clean):
        spec_name, spec_desc, oracle, gen_fn = DOMAINS[i % len(DOMAINS)]
        payload = gen_fn(i, rng)
        if syntactic_gate(payload) and oracle(payload):
            do_rename = alpha_rename or (rng.random() < rename_prob)
            if do_rename:
                pfx = rng.choice(prefixes)
                final_payload, _, key_map = alpha_rename_payload(
                    payload, None, prefix=pfx, full_keys=sorted(payload.keys())
                )
                final_spec = rename_spec_description(spec_desc, key_map)
            else:
                final_payload, final_spec = payload, spec_desc
            samples.append(PreMortemSample(
                sample_id=f"clean_{i:05d}",
                spec_name=spec_name,
                spec_description=final_spec,
                payload=final_payload,
                label={"verdict": "VALID", "fault_type": "NONE", "location": None},
                split_tag="ood_renamed" if alpha_rename else ("id_renamed" if do_rename else "id"),
            ))

    # Mutated DEFECT samples (verified by both gates)
    fault_names = list(MUTATORS.keys())
    attempts = 0
    idx = 0
    while len(samples) < n_total and attempts < n_defect * 25:
        attempts += 1
        spec_name, spec_desc, oracle, gen_fn = DOMAINS[idx % len(DOMAINS)]
        fault_type = fault_names[len(samples) % len(fault_names)]
        idx += 1

        clean = gen_fn(idx + 100000, rng)
        mutated, loc = MUTATORS[fault_type](clean, rng)
        if loc is None:
            continue

        if syntactic_gate(mutated) and semantic_oracle_gate(oracle, clean, mutated):
            do_rename = alpha_rename or (rng.random() < rename_prob)
            if do_rename:
                pfx = rng.choice(prefixes)
                final_payload, final_loc, key_map = alpha_rename_payload(
                    mutated, loc, prefix=pfx, full_keys=sorted(clean.keys())
                )
                final_spec = rename_spec_description(spec_desc, key_map)
                split_tag = "ood_renamed" if alpha_rename else "id_renamed"
            else:
                final_payload, final_loc, final_spec = mutated, loc, spec_desc
                split_tag = "id"

            samples.append(PreMortemSample(
                sample_id=f"defect_{len(samples):05d}",
                spec_name=spec_name,
                spec_description=final_spec,
                payload=final_payload,
                label={"verdict": "DEFECT", "fault_type": fault_type, "location": final_loc},
                split_tag=split_tag,
            ))

    rng.shuffle(samples)
    return samples


def save_jsonl(samples: List[PreMortemSample], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(asdict(s)) + "\n")


def summarize(name: str, samples: List[PreMortemSample], path: Path) -> None:
    n_valid = sum(1 for s in samples if s.label["verdict"] == "VALID")
    n_defect = len(samples) - n_valid
    by_type: Dict[str, int] = {}
    by_tag: Dict[str, int] = {}
    for s in samples:
        t = s.label["fault_type"]
        by_type[t] = by_type.get(t, 0) + 1
        by_tag[s.split_tag] = by_tag.get(s.split_tag, 0) + 1
    print(f"[{name}] {len(samples)} samples -> {path}")
    print(f"  VALID: {n_valid} ({n_valid/len(samples):.1%}) | DEFECT: {n_defect} ({n_defect/len(samples):.1%})")
    print(f"  Breakdown: {by_type} | Splits: {by_tag}\n")


def main() -> None:
    train = generate_dataset(n_total=3000, clean_ratio=0.30, seed=42, alpha_rename=False, rename_prob=0.0)
    train_v2 = generate_dataset(n_total=3000, clean_ratio=0.30, seed=42, alpha_rename=False, rename_prob=0.35)
    val = generate_dataset(n_total=300, clean_ratio=0.30, seed=101, alpha_rename=False, rename_prob=0.0)
    ood = generate_dataset(n_total=300, clean_ratio=0.30, seed=202, alpha_rename=True, rename_prob=0.0)

    save_jsonl(train, Path("data/synth_train_3000.jsonl"))
    save_jsonl(train_v2, Path("data/synth_train_3000_v2.jsonl"))
    save_jsonl(val, Path("data/synth_val_300.jsonl"))
    save_jsonl(ood, Path("data/ood_renamed_300.jsonl"))

    summarize("TRAIN-V1", train, Path("data/synth_train_3000.jsonl"))
    summarize("TRAIN-V2", train_v2, Path("data/synth_train_3000_v2.jsonl"))
    summarize("VAL", val, Path("data/synth_val_300.jsonl"))
    summarize("OOD-RENAMED", ood, Path("data/ood_renamed_300.jsonl"))


if __name__ == "__main__":
    main()
