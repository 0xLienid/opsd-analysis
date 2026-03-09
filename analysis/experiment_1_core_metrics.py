import math
import argparse
import torch
from typing import List, Tuple, Optional
from transformers import AutoModelForCausalLM, AutoTokenizer

from livecodebench import LiveCodeBenchDataset, livecodebench_rollout, get_environment_feedback, compute_reward
from utils import bin_into_ventiles, get_metrics, get_standard_completion_logits_completion_ids_and_mask


def aggregate_ventiles(
    ventile_lists: List[List[float]],
) -> Tuple[List[float], List[float]]:
    n = len(ventile_lists)
    if n == 0:
        return [float("nan")] * 20, [float("nan")] * 20

    means = [sum(d[i] for d in ventile_lists) / n for i in range(20)]
    stderrs = []
    for i in range(20):
        vals = [d[i] for d in ventile_lists]
        var = sum((v - means[i]) ** 2 for v in vals) / \
            (n - 1) if n > 1 else 0.0
        stderrs.append(math.sqrt(var / n) if n > 0 else 0.0)

    return means, stderrs


def print_comparison_table(
    title: str,
    values: List[float],
    count: int,
    stderrs: Optional[List[float]] = None,
):
    print(f"\n{title} (n={count})")
    if stderrs is None:
        if len(values) == 0:
            print("No values available.")
            return

        mean = sum(values) / len(values)
        var = sum((v - mean) ** 2 for v in values) / \
            (len(values) - 1) if len(values) > 1 else 0.0
        stderr = math.sqrt(var / len(values))

        print(f"{'Mean':<10} {'StdErr':<10}")
        print("-" * 22)
        print(f"{mean:<10.4f} {stderr:<10.4f}")

        return

    if len(values) != len(stderrs):
        raise ValueError(
            f"values/stderrs length mismatch: {len(values)} vs {len(stderrs)}")

    print(f"{'Ventile':<10} {'Mean±StdErr':<18}")
    print("-" * 30)
    for d, (mean, stderr) in enumerate(zip(values, stderrs)):
        pct = f"{d * 5}-{(d + 1) * 5}%"
        print(f"{pct:<10} {mean:>7.4f}±{stderr:<8.4f}")


def run_experiment(
    model_name: str = "Qwen/Qwen3-1.7B",
    num_problems: int = 10,
    num_rollouts: int = 4,
    temperature: float = 1.0,
    max_new_tokens: int = 8192,
    top_k: int = 20,
    output_dir: str = "analysis/results",
):
    print("Loading model and tokenizer...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model = model.cuda()
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(
        model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Loading dataset...")
    dataset = LiveCodeBenchDataset(subset_size=num_problems)
    print(f"Loaded {len(dataset)} problems\n")

    problem_results: List[Dict[str, Any]] = []
    for prob_idx in range(len(dataset)):
        example = dataset[prob_idx]
        title = example.get("question_title", f"Problem {prob_idx}")
        question = example.get("question_content", example.get("question", ""))
        print(f"Problem {prob_idx} ({title})...")

        print(f"  Generating {num_rollouts} rollouts...")
        rollouts = livecodebench_rollout(
            model, tokenizer, example,
            num_rollouts=num_rollouts,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
        )

        feedbacks = []
        rewards = []
        for rollout in rollouts:
            fb = get_environment_feedback(
                prompt=rollout.prompt, completion=rollout.completion,
                example=example,
            )
            feedbacks.append(fb)
            rewards.append(compute_reward(fb))

        student_user_messages = [
            f"Answer the following question, please keep your reasoning concise, and put your code in a ```python{{code}}``` block:\n\n{question}"] * num_rollouts
        student_assistant_messages = [
            rollout.completion for rollout in rollouts]

        teacher_user_messages = [
            f"## Question\n{question}\n\n## Previous Attempt\n{rollout.completion}\n\n## Feedback (from environment) for the previous attempt\n{fb.feedback_text}\nCorrectly solve the original question." for rollout, fb in zip(rollouts, feedbacks)]
        teacher_assistant_messages = [
            rollout.completion for rollout in rollouts]

        student_logits, student_completion_ids, student_mask = get_standard_completion_logits_completion_ids_and_mask(
            model, tokenizer, student_user_messages, student_assistant_messages,
        )
        teacher_logits, _, teacher_mask = get_standard_completion_logits_completion_ids_and_mask(
            model, tokenizer, teacher_user_messages, teacher_assistant_messages,
        )

        metrics = get_metrics(
            student_logits, teacher_logits, student_completion_ids, student_mask
        )

        problem_results.extend([{
            "problem_idx": prob_idx,
            "rollout_idx": r_idx,
            "correct": rewards[r_idx] == 1.0,
            "kl_ventiles": metrics["kl_ventiles"][r_idx],
            "disagreement_ventiles": metrics["disagreement_ventiles"][r_idx],
            "student_entropy_ventiles": metrics["student_entropy_ventiles"][r_idx],
            "teacher_entropy_ventiles": metrics["teacher_entropy_ventiles"][r_idx],
            "seq_len": metrics["seq_len"][r_idx],
        } for r_idx in range(num_rollouts)])

    strata = {
        "all": problem_results,
        "incorrect": [r for r in problem_results if not r["correct"]],
        "correct": [r for r in problem_results if r["correct"]],
    }

    summary: Dict[str, Any] = {}
    print("=" * 70)
    for stratum_name, records in strata.items():
        if not records:
            summary[stratum_name] = {"count": 0}
            continue

        kl_means, kl_stderrs = aggregate_ventiles(
            [r["kl_ventiles"] for r in records])
        disagreement_means, disagreement_stderrs = aggregate_ventiles(
            [r["disagreement_ventiles"] for r in records])
        student_entropy_means, student_entropy_stderrs = aggregate_ventiles(
            [r["student_entropy_ventiles"] for r in records])
        teacher_entropy_means, teacher_entropy_stderrs = aggregate_ventiles(
            [r["teacher_entropy_ventiles"] for r in records])
        seq_lens = [r["seq_len"] for r in records]

        summary[stratum_name] = {
            "count": len(records),
            "kl_means": kl_means,
            "kl_stderrs": kl_stderrs,
            "disagreement_means": disagreement_means,
            "disagreement_stderrs": disagreement_stderrs,
            "student_entropy_means": student_entropy_means,
            "student_entropy_stderrs": student_entropy_stderrs,
            "teacher_entropy_means": teacher_entropy_means,
            "teacher_entropy_stderrs": teacher_entropy_stderrs,
            "seq_lens": seq_lens,
        }

        print_comparison_table(
            f"KL — {stratum_name}",
            kl_means, len(records), kl_stderrs,
        )
        print_comparison_table(
            f"Disagreement Rate — {stratum_name}",
            disagreement_means, len(records), disagreement_stderrs,
        )
        print_comparison_table(
            f"Student Entropy — {stratum_name}",
            student_entropy_means, len(records), student_entropy_stderrs,
        )
        print_comparison_table(
            f"Teacher Entropy — {stratum_name}",
            teacher_entropy_means, len(records), teacher_entropy_stderrs,
        )
        print_comparison_table(
            f"Sequence Length — {stratum_name}",
            seq_lens, len(records),
        )

    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Experiment 1: Core Metrics by Ventile"
    )
    parser.add_argument("--model-name", type=str, default="Qwen/Qwen3-1.7B")
    parser.add_argument("--num-problems", type=int, default=15)
    parser.add_argument("--num-rollouts", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-new-tokens", type=int, default=8192)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--output-dir", type=str, default="analysis/results")
    args = parser.parse_args()

    run_experiment(
        model_name=args.model_name,
        num_problems=args.num_problems,
        num_rollouts=args.num_rollouts,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
        top_k=args.top_k,
        output_dir=args.output_dir,
    )
