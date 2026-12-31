"""
Pre-Mortem Critics: Stage 2 (Scaf-GRPO) + Stage 3 (Constrained GRPO) — v2
Upgrades over v1:
  - Uses normalized JSONPath rewards via src/verifier.py (norm_loc)
  - Trains on data/synth_train_3000_v2.jsonl (35% on-the-fly key renaming)
  - True frozen-reference KL anchor via PEFT model.disable_adapter()
  - 600 steps default with lam_max=4.0 dual cap
  - Logs batch empirical FPR (fpr=) and mean KL (kl=) for paper curves
"""

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

from eval_baseline import SYSTEM_PROMPT, build_user_prompt
from verifier import (
    compute_decoupled_advantages,
    compute_scalarized_advantages,
    score_rollout,
    update_dual_lambda,
)


def load_jsonl(path: Path) -> List[Dict]:
    items = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
    return items


def format_prompt(tokenizer, sample: Dict, hint: str = "") -> str:
    user_text = build_user_prompt(sample)
    if hint:
        user_text = f"{user_text}\n\n[Hint: {hint}]"
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_text},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def compute_token_logprobs(
    model,
    input_ids: torch.Tensor,
    prompt_len: int,
) -> torch.Tensor:
    """Returns per-token log-probabilities for the generated completion portion only."""
    outputs = model(input_ids=input_ids)
    logits = outputs.logits[:, prompt_len - 1 : -1, :]
    target_ids = input_ids[:, prompt_len:]
    log_probs = F.log_softmax(logits, dim=-1)
    token_log_probs = log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
    return token_log_probs


@torch.no_grad()
def sample_group_rollouts(
    model,
    tokenizer,
    sample: Dict,
    group_size: int,
    max_new_tokens: int,
    temperature: float,
    device: str,
    hint: str = "",
) -> Tuple[List[str], List[torch.Tensor], int]:
    prompt = format_prompt(tokenizer, sample, hint=hint)
    encoded = tokenizer(prompt, return_tensors="pt").to(device)
    prompt_len = encoded["input_ids"].shape[1]

    gen_ids = model.generate(
        **encoded,
        do_sample=True,
        temperature=temperature,
        top_p=0.95,
        max_new_tokens=max_new_tokens,
        num_return_sequences=group_size,
        pad_token_id=tokenizer.eos_token_id,
    )

    texts = []
    seqs = []
    for i in range(group_size):
        seq = gen_ids[i : i + 1]
        comp_ids = seq[0, prompt_len:]
        texts.append(tokenizer.decode(comp_ids, skip_special_tokens=True))
        seqs.append(seq)
    return texts, seqs, prompt_len


def train(args) -> None:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model_cls = (
        AutoModelForImageTextToText
        if "gemma-4" in args.model_id.lower()
        else AutoModelForCausalLM
    )
    base_model = model_cls.from_pretrained(
        args.model_id,
        torch_dtype=dtype,
        attn_implementation="sdpa" if device == "cuda" else None,
        device_map="auto" if device == "cuda" else None,
    )

    if "gemma-4" in args.model_id.lower():
        # Gemma 4 wraps multimodal attention projections in Gemma4ClippableLinear,
        # which PEFT cannot target directly; restrict LoRA to text nn.Linear layers.
        attn_names = {"q_proj", "k_proj", "v_proj", "o_proj"}
        target_modules = [
            name
            for name, mod in base_model.named_modules()
            if isinstance(mod, torch.nn.Linear)
            and name.rsplit(".", 1)[-1] in attn_names
            and "vision" not in name
            and "audio" not in name
        ]
        if not target_modules:
            target_modules = [
                name
                for name, mod in base_model.named_modules()
                if isinstance(mod, torch.nn.Linear)
                and name.endswith((".q_proj.linear", ".k_proj.linear", ".v_proj.linear", ".o_proj.linear"))
                and "vision" not in name
                and "audio" not in name
            ]
        print(f"Gemma 4 LoRA targets: {len(target_modules)} linear layers")
    else:
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=target_modules,
        lora_dropout=0.05,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    train_data = load_jsonl(args.train_data)
    random.shuffle(train_data)

    lam = args.init_lambda
    batch_fp_hits = 0
    batch_clean_total = 0
    last_fpr = 0.0
    running_rewards: List[float] = []
    running_loc: List[float] = []
    running_kl: List[float] = []

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    for step in range(1, args.max_steps + 1):
        sample = train_data[(step - 1) % len(train_data)]

        # Stage 2: Scaf-GRPO rollout sampling
        model.eval()
        texts, seqs, prompt_len = sample_group_rollouts(
            model, tokenizer, sample, args.group_size,
            args.max_new_tokens, args.temperature, device, hint=""
        )
        payload = sample.get("payload") if args.use_payload_check else None
        scored = [
            score_rollout(
                t,
                sample["label"],
                payload=payload,
                hallucination_penalty=args.hallucination_penalty,
            )
            for t in texts
        ]
        rewards = [s[0] for s in scored]
        fp_costs = [s[1] for s in scored]
        infos = [s[2] for s in scored]

        # On-demand scaffolding if all rollouts fail (zero-gradient stall)
        used_scaffold = False
        if (
            not args.no_scaffold
            and max(rewards) == 0.0
            and sample["label"]["verdict"] == "DEFECT"
        ):
            hint = f"Check for a {sample['label']['fault_type']} defect."
            texts, seqs, prompt_len = sample_group_rollouts(
                model, tokenizer, sample, args.group_size,
                args.max_new_tokens, args.temperature, device, hint=hint
            )
            scored = [
                score_rollout(
                    t,
                    sample["label"],
                    payload=payload,
                    hallucination_penalty=args.hallucination_penalty,
                )
                for t in texts
            ]
            rewards = [s[0] for s in scored]
            fp_costs = [s[1] for s in scored]
            infos = [s[2] for s in scored]
            used_scaffold = True

        # Stage 3: Decoupled advantages (Constrained GRPO Eq. 3) or scalarized ablation
        if args.scalarize:
            adv_lag = compute_scalarized_advantages(rewards, fp_costs, lam=lam)
        else:
            _, _, adv_lag = compute_decoupled_advantages(rewards, fp_costs, lam=lam)

        # Track clean FPR for projected gradient ascent dual update (Eq. 5)
        if sample["label"]["verdict"] == "VALID":
            batch_clean_total += len(fp_costs)
            batch_fp_hits += sum(1 for c in fp_costs if c > 0)

        running_rewards.append(sum(rewards) / len(rewards))
        running_loc.append(sum(1 for info in infos if info["loc_ok"]) / len(infos))

        # Policy update with clipped surrogate + frozen-reference KL penalty (Eq. 4)
        model.train()
        optimizer.zero_grad()
        total_loss = torch.tensor(0.0, device=device)
        step_kls: List[float] = []

        for seq, adv in zip(seqs, adv_lag):
            if abs(adv) < 1e-6:
                continue
            logp = compute_token_logprobs(model, seq, prompt_len)
            with torch.no_grad(), model.disable_adapter():
                ref_logp = compute_token_logprobs(model, seq, prompt_len)

            ratio = torch.exp(logp - ref_logp)
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv
            pg_loss = -torch.min(surr1, surr2).mean()
            kl = (torch.exp(ref_logp - logp) - (ref_logp - logp) - 1.0).mean()
            step_loss = (pg_loss + args.kl_beta * kl) / args.group_size
            step_loss.backward()
            total_loss = total_loss + step_loss.detach()
            step_kls.append(kl.detach().item())

        running_kl.append(sum(step_kls) / len(step_kls) if step_kls else 0.0)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        # Dual lambda update every dual_interval steps
        if step % args.dual_interval == 0 and batch_clean_total > 0:
            last_fpr = batch_fp_hits / batch_clean_total
            lam = update_dual_lambda(
                lam,
                last_fpr,
                tau=args.target_fpr,
                eta=args.dual_eta,
                lam_max=args.lam_max,
            )
            batch_fp_hits = 0
            batch_clean_total = 0

        if step % args.log_every == 0 or step == 1:
            avg_r = sum(running_rewards[-args.log_every:]) / min(len(running_rewards), args.log_every)
            avg_loc = sum(running_loc[-args.log_every:]) / min(len(running_loc), args.log_every)
            avg_kl = sum(running_kl[-args.log_every:]) / min(len(running_kl), args.log_every)
            print(
                f"step {step:4d}/{args.max_steps} | loss={total_loss.item():+.4f} "
                f"| R={avg_r:.3f} | loc_em={avg_loc:.1%} | fpr={last_fpr:.1%} "
                f"| lam={lam:.3f} | kl={avg_kl:.4f} | scaf={used_scaffold}"
            )

        if step % args.save_every == 0:
            ckpt = Path(args.out_dir) / f"step_{step}"
            model.save_pretrained(ckpt)
            print(f"Saved checkpoint -> {ckpt}")

    final_dir = Path(args.out_dir) / "final"
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"Training complete. Saved final LoRA adapter -> {final_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", type=str, default="meta-llama/Llama-3.2-3B-Instruct")
    parser.add_argument("--train-data", type=Path, default=Path("data/synth_train_3000_v2.jsonl"))
    parser.add_argument("--out-dir", type=str, default="outputs/grpo_critic_3b_v2")
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--kl-beta", type=float, default=0.02)
    parser.add_argument("--init-lambda", type=float, default=0.5)
    parser.add_argument("--target-fpr", type=float, default=0.05)
    parser.add_argument("--dual-eta", type=float, default=0.2)
    parser.add_argument("--lam-max", type=float, default=4.0)
    parser.add_argument("--dual-interval", type=int, default=10)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--no-scaffold", action="store_true", help="Ablation: disable on-demand scaffolding")
    parser.add_argument("--scalarize", action="store_true", help="Ablation: standardize R - lam*C^FP once")
    parser.add_argument("--use-payload-check", action="store_true", help="Penalize hallucinated JSON keys not in payload")
    parser.add_argument("--hallucination-penalty", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
