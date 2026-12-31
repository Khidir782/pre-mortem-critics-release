"""
Pre-Mortem Critics: Deterministic Verifier & Constrained GRPO Scorer (v2)
Implements Equations (1)-(3) and (5) from paper/main.tex:
  - Strict <think>...</think> + JSON verdict parsing
  - Normalized JSONPath matching (norm_loc) to prevent $. prefix reward loss
  - Gated task reward R(y_i, y*)
  - Binary false-positive cost C^FP(y_i, y*)
  - Decoupled group-wise advantage standardization (Constrained GRPO)
  - Dual Lagrange multiplier update with optional lam_max cap for Clean FPR <= tau
"""
import json
import math
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple


THINK_PATTERN = re.compile(r"<(?:think|analysis)>(.*?)</(?:think|analysis)>", re.DOTALL)
VALID_VERDICTS = {"VALID", "DEFECT"}
VALID_FAULT_TYPES = {"NONE", "SchemaDrift", "BoundaryTrap", "ConstraintDrop"}


@dataclass
class RewardWeights:
    w_fmt: float = 0.15
    w_ver: float = 0.30
    w_type: float = 0.25
    w_loc: float = 0.30


def norm_loc(loc: Optional[object]) -> Optional[str]:
    """Normalize JSONPath location so 'max_rps' and '$.max_rps' match identically."""
    if loc is None or not isinstance(loc, str):
        return None
    s = loc.strip().lower()
    if not s:
        return None
    if s.startswith("$."):
        return s
    return f"$.{s.lstrip('$').lstrip('.')}"


def collect_payload_paths(payload: Any, prefix: str = "$") -> set:
    """Recursively collect normalized JSONPath keys present in a JSON payload."""
    paths = set()
    if isinstance(payload, Mapping):
        for k, v in payload.items():
            key_path = f"{prefix}.{str(k).strip().lower()}"
            paths.add(key_path)
            paths.update(collect_payload_paths(v, key_path))
    elif isinstance(payload, list):
        for idx, item in enumerate(payload):
            idx_path = f"{prefix}[{idx}]"
            paths.add(idx_path)
            paths.update(collect_payload_paths(item, idx_path))
    return paths


def key_exists_in_payload(norm_path: Optional[str], payload: Optional[Mapping[str, Any]]) -> bool:
    """Return True if the normalized JSONPath exists anywhere in payload."""
    if not norm_path or payload is None:
        return False
    all_paths = collect_payload_paths(payload)
    if norm_path in all_paths:
        return True
    leaf = norm_path.lstrip("$.").split(".")[-1]
    return any(p.endswith(f".{leaf}") for p in all_paths)


def parse_critic_output(text: str) -> Tuple[bool, Optional[Dict[str, object]]]:
    """
    Requires:
      1. A reasoning block: <think>...</think>, <analysis>...</analysis>, or
         tokenizer-stripped 'analysis ...' / 'think ...' prefix before JSON
      2. A valid JSON object following the block with keys: verdict, fault_type, location
    """
    after_think: Optional[str] = None
    match = THINK_PATTERN.search(text)
    if match and match.group(1).strip():
        after_think = text[match.end():].strip()
    else:
        # Fallback for models/tokenizers (e.g. Llama-3.2-3B) that emit
        # literal 'analysis ...' or 'analysis ... analysis' without angle brackets
        stripped = text.strip()
        if re.match(r"^(?:analysis|think)\b", stripped, re.IGNORECASE):
            brace_idx = stripped.find("{")
            if brace_idx > 0:
                after_think = stripped[brace_idx:].strip()

    if after_think is None:
        return False, None

    # Strip optional markdown code fences if a model emits them
    after_think = re.sub(r"^```(?:json)?\s*", "", after_think)
    after_think = re.sub(r"\s*```$", "", after_think).strip()

    try:
        parsed = json.loads(after_think)
    except (json.JSONDecodeError, ValueError):
        return False, None

    if not isinstance(parsed, dict):
        return False, None

    required_keys = {"verdict", "fault_type", "location"}
    if not required_keys.issubset(parsed.keys()):
        return False, None

    if parsed["verdict"] not in VALID_VERDICTS:
        return False, None
    if parsed["fault_type"] not in VALID_FAULT_TYPES:
        return False, None
    if parsed["verdict"] == "VALID" and parsed["location"] is not None:
        return False, None

    return True, parsed

def score_rollout(
    output_text: str,
    ground_truth: Mapping[str, Any],
    weights: RewardWeights = RewardWeights(),
    payload: Optional[Mapping[str, Any]] = None,
    hallucination_penalty: float = 0.15,
) -> Tuple[float, float, Dict[str, bool]]:
    """
    Computes:
      R(y_i, y*)    -- Eq. (1): Gated localization task reward in [0, 1]
      C^FP(y_i, y*) -- Eq. (2): Binary false-positive cost in {0.0, 1.0}
    """
    ok, pred = parse_critic_output(output_text)
    if not ok or pred is None:
        return 0.0, 0.0, {
            "parse_ok": False,
            "ver_ok": False,
            "type_ok": False,
            "loc_ok": False,
            "loc_ok_strict": False,
            "hallucinated_key": False,
        }

    v_star = ground_truth["verdict"]
    t_star = ground_truth["fault_type"]
    l_star = ground_truth["location"]

    v_hat = pred["verdict"]
    t_hat = pred["fault_type"]
    l_hat = pred["location"]

    ver_ok = (v_hat == v_star)
    type_ok = ver_ok and (t_hat == t_star)
    loc_ok_strict = type_ok and (l_hat == l_star)
    norm_hat = norm_loc(l_hat)
    loc_ok = type_ok and (norm_hat == norm_loc(l_star))

    hallucinated_key = False
    # ConstraintDrop can legitimately report a deleted/missing required field;
    # only penalize absent keys for in-payload faults (SchemaDrift, BoundaryTrap).
    if (
        payload is not None
        and v_hat == "DEFECT"
        and t_hat != "ConstraintDrop"
        and norm_hat is not None
    ):
        hallucinated_key = not key_exists_in_payload(norm_hat, payload)

    reward = (
        weights.w_fmt
        + (weights.w_ver if ver_ok else 0.0)
        + (weights.w_type if type_ok else 0.0)
        + (weights.w_loc if loc_ok else 0.0)
    )
    if hallucinated_key and hallucination_penalty > 0.0:
        reward = max(0.0, reward - hallucination_penalty)

    fp_cost = 1.0 if (v_hat == "DEFECT" and v_star == "VALID") else 0.0

    info = {
        "parse_ok": True,
        "ver_ok": ver_ok,
        "type_ok": type_ok,
        "loc_ok": loc_ok,
        "loc_ok_strict": loc_ok_strict,
        "hallucinated_key": hallucinated_key,
    }
    return reward, fp_cost, info


def _standardize(values: List[float], eps: float = 1e-6) -> List[float]:
    n = len(values)
    if n == 0:
        return []
    mean = sum(values) / n
    var = sum((x - mean) ** 2 for x in values) / n
    std = math.sqrt(var)
    if std < eps:
        return [0.0 for _ in values]
    return [(x - mean) / (std + eps) for x in values]


def compute_decoupled_advantages(
    rewards: List[float],
    fp_costs: List[float],
    lam: float,
    eps: float = 1e-6,
) -> Tuple[List[float], List[float], List[float]]:
    """
    Eq. (3): Separate standardization of task rewards and false-positive costs
    before Lagrangian scalarization (Constrained GRPO).
    """
    a_r = _standardize(rewards, eps=eps)
    a_fp = _standardize(fp_costs, eps=eps)
    a_lag = [r - lam * c for r, c in zip(a_r, a_fp)]
    return a_r, a_fp, a_lag


def compute_scalarized_advantages(
    rewards: List[float],
    fp_costs: List[float],
    lam: float,
    eps: float = 1e-6,
) -> List[float]:
    """Baseline ablation: combine R_i - lam * C^FP_i before standardization."""
    combined = [r - lam * c for r, c in zip(rewards, fp_costs)]
    return _standardize(combined, eps=eps)


def update_dual_lambda(
    lam: float,
    batch_fpr: float,
    tau: float = 0.05,
    eta: float = 0.2,
    lam_max: float = 4.0,
) -> float:
    """Eq. (5): Projected gradient ascent dual update for Clean FPR <= tau."""
    return min(lam_max, max(0.0, lam + eta * (batch_fpr - tau)))


def _self_test() -> None:
    gt_defect = {"verdict": "DEFECT", "fault_type": "ConstraintDrop", "location": "$.currency"}
    gt_clean = {"verdict": "VALID", "fault_type": "NONE", "location": None}

    rollouts_defect = [
        '<think>currency field is missing.</think>\n{"verdict":"DEFECT","fault_type":"ConstraintDrop","location":"$.currency"}',
        '<think>currency field is missing.</think>\n{"verdict":"DEFECT","fault_type":"ConstraintDrop","location":"currency"}',
        '<think>currency is wrong type.</think>\n{"verdict":"DEFECT","fault_type":"SchemaDrift","location":"$.currency"}',
        'unformatted garbage',
    ]

    for i, r in enumerate(rollouts_defect):
        rew, fp, info = score_rollout(r, gt_defect)
        print(f"Defect rollout {i}: R={rew:.2f} | C^FP={fp:.1f} | {info}")

    sample_payload = {"order": {"id": "ord_1", "amount": 42.0, "currency": None}}
    assert norm_loc("max_rps") == norm_loc("$.max_rps") == "$.max_rps"
    assert norm_loc(None) is None
    assert key_exists_in_payload("$.order.currency", sample_payload)
    assert key_exists_in_payload("$.currency", sample_payload)
    assert not key_exists_in_payload("$.tax_exempt", sample_payload)
    gt_schema = {"verdict": "DEFECT", "fault_type": "SchemaDrift", "location": "$.currency"}
    halluc_out = '<think>Maybe tax_exempt is wrong.</think>\n{"verdict":"DEFECT","fault_type":"SchemaDrift","location":"$.tax_exempt"}'
    rew_h, _, info_h = score_rollout(halluc_out, gt_schema, payload=sample_payload)
    assert info_h["hallucinated_key"] is True
    assert abs(rew_h - 0.55) < 1e-6, f"Expected 0.55, got {rew_h}"
    missing_cd = '<think>currency field was deleted.</think>\n{"verdict":"DEFECT","fault_type":"ConstraintDrop","location":"$.deleted_req"}'
    _, _, info_cd = score_rollout(missing_cd, gt_defect, payload={"order_id": "1"})
    assert info_cd["hallucinated_key"] is False
    a_scal = compute_scalarized_advantages([1.0, 0.45, 0.15, 0.15], [0.0, 1.0, 1.0, 0.0], lam=0.5)
    assert len(a_scal) == 4
    print("\nnorm_loc, key_exists_in_payload, hallucinated_key & scalarized assertions passed.")

    clean_fp_out = '<think>Maybe amount is too high.</think>\n{"verdict":"DEFECT","fault_type":"BoundaryTrap","location":"$.amount"}'
    rew_c, fp_c, info_c = score_rollout(clean_fp_out, gt_clean)
    print(f"Clean false-alarm check: R={rew_c:.2f} | C^FP={fp_c:.1f} | {info_c}")

    a_r, a_fp, a_lag = compute_decoupled_advantages([1.0, 0.45, 0.15, 0.15], [0.0, 1.0, 1.0, 0.0], lam=0.5)
    print(f"\nDecoupled A^R:   {[round(x, 3) for x in a_r]}")
    print(f"Decoupled A^FP:  {[round(x, 3) for x in a_fp]}")
    print(f"Combined A^lag:  {[round(x, 3) for x in a_lag]}")

    lam_new = update_dual_lambda(lam=0.5, batch_fpr=0.12, tau=0.05, eta=0.2)
    print(f"Dual lambda update (FPR=12% > 5%): 0.500 -> {lam_new:.3f}")


if __name__ == "__main__":
    _self_test()
