import torch
import torch.nn.functional as F
from typing import List, Tuple, Dict, Any
from transformers import AutoModelForCausalLM, AutoTokenizer


def _pad_seq_dim(x: torch.Tensor, target_len: int, pad_value: float = 0.0) -> torch.Tensor:
    pad_t = target_len - x.shape[1]

    if pad_t <= 0:
        return x

    if x.dim() == 3:
        return F.pad(x, (0, 0, 0, pad_t), value=pad_value)

    if x.dim() == 2:
        return F.pad(x, (0, pad_t), value=pad_value)

    raise ValueError(f"Unsupported dimension: {x.dim()}")


def bin_into_ventiles(values: torch.Tensor, mask: torch.Tensor) -> List[float]:
    B, T = values.shape
    device = values.device
    dtype = values.dtype

    n = mask.sum(dim=1).to(torch.long)
    n_safe = n.clamp_min(1)

    pos = torch.arange(T, device=device, dtype=dtype)
    valid = pos < n_safe.unsqueeze(1)

    bins = ((pos * 20) // n_safe.unsqueeze(1)).clamp_max(19).to(torch.int64)

    sums = torch.zeros((B, 20), device=device, dtype=torch.float32)
    counts = torch.zeros((B, 20), device=device, dtype=dtype)

    sums.scatter_add_(1, bins, values * valid.to(dtype))
    counts.scatter_add_(1, bins, valid.to(dtype))

    means = sums / counts.clamp_min(1)
    means[counts == 0] = float("nan")

    return means.detach().cpu().numpy().tolist()


def get_standard_completion_logits_completion_ids_and_mask(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    user_messages: List[str],
    assistant_messages: List[str]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    full_messages = [
        [
            {"role": "user", "content": user_message},
            {"role": "assistant", "content": assistant_message},
        ] for user_message, assistant_message in zip(user_messages, assistant_messages)
    ]
    prompt_lengths = [len(tokenizer(
        tokenizer.apply_chat_template(
            [{"role": "user", "content": user_message}],
            tokenize=False, add_generation_prompt=True,
        )
    ).input_ids) for user_message in user_messages]

    full_encodings = tokenizer.apply_chat_template(
        full_messages, tokenize=True, return_tensors="pt", padding=True, return_in_dict=True
    )
    completion_lengths = full_encodings["attention_mask"].sum(
        dim=-1) - torch.tensor(prompt_lengths)

    full_encodings = {k: v.to(model.device) for k, v in full_encodings.items()}
    with torch.no_grad():
        outputs = model(**full_encodings)

    max_completion_length = completion_lengths.max().item()
    logits = torch.zeros(
        (outputs.logits.shape[0], max_completion_length, outputs.logits.shape[-1]), device=model.device)
    completion_ids = torch.zeros(
        (outputs.logits.shape[0], max_completion_length), dtype=torch.int64, device=model.device)
    assistant_mask = torch.zeros(
        (outputs.logits.shape[0], max_completion_length), dtype=torch.bool, device=model.device)

    for i in range(len(user_messages)):
        end_idx = prompt_lengths[i] + completion_lengths[i] - 1
        logits[i, :completion_lengths[i], :] = outputs.logits[i,
                                                              prompt_lengths[i]-1:end_idx, :]
        completion_ids[i, :completion_lengths[i]] = full_encodings["input_ids"][i,
                                                                                prompt_lengths[i]:end_idx+1].to(torch.int64)
        assistant_mask[i, :completion_lengths[i]] = full_encodings["attention_mask"][i,
                                                                                     prompt_lengths[i]-1:end_idx]

    return logits, completion_ids, assistant_mask


def get_metrics(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    comp_ids: torch.Tensor,
    mask: torch.Tensor,
    k: int = 20,
    disagreement_threshold: float = -1.0
) -> Dict[str, Any]:
    """
    Compute metrics for a given student logits, teacher logits, and completion token IDs. We then accumulate these metrics 
    over ventiles

    We are calculating the following metrics:
    - KL(student || teacher) over the student's top-k tokens per position, averaged per ventile
    - Disagreement rate, i.e. the fraction of tokens where the teacher assigns lower probability than the student to the actual completion token, averaged per ventile
    - Student entropy, i.e. the entropy of the student's logits per position, averaged per ventile
    - Teacher entropy, i.e. the entropy of the teacher's logits per position, averaged per ventile
    """
    target_len = max(
        student_logits.shape[1], teacher_logits.shape[1], comp_ids.shape[1], mask.shape[1])
    student_logits = _pad_seq_dim(student_logits, target_len)
    teacher_logits = _pad_seq_dim(teacher_logits, target_len)
    comp_ids = _pad_seq_dim(comp_ids, target_len)
    mask = _pad_seq_dim(mask, target_len, pad_value=False)

    student_top_k_logits, student_top_k_indices = torch.topk(
        student_logits, k, dim=-1)
    teacher_logits_at_top_k_indices = torch.gather(
        teacher_logits, -1, student_top_k_indices)

    s_probs = F.softmax(student_top_k_logits, dim=-1)
    s_log_probs = F.log_softmax(student_top_k_logits, dim=-1)
    t_log_probs = F.log_softmax(teacher_logits_at_top_k_indices, dim=-1)

    per_token_kl = (s_probs * (s_log_probs - t_log_probs)).sum(dim=-1)

    s_log_probs = F.log_softmax(student_logits, dim=-1)
    t_log_probs = F.log_softmax(teacher_logits, dim=-1)
    token_ids = comp_ids.to(torch.int64)
    t_selected_log_probs = torch.gather(
        t_log_probs, -1, token_ids.unsqueeze(-1))
    s_selected_log_probs = torch.gather(
        s_log_probs, -1, token_ids.unsqueeze(-1))
    logp_diff = (t_selected_log_probs - s_selected_log_probs).squeeze(-1)
    disagreement = (logp_diff < disagreement_threshold).float()

    student_entropy = -(F.softmax(student_top_k_logits, dim=-1)
                        * F.log_softmax(student_top_k_logits, dim=-1)).sum(dim=-1)
    teacher_entropy = -(F.softmax(teacher_logits_at_top_k_indices, dim=-1)
                        * F.log_softmax(teacher_logits_at_top_k_indices, dim=-1)).sum(dim=-1)

    per_token_kl = per_token_kl * mask
    disagreement = disagreement * mask
    student_entropy = student_entropy * mask
    teacher_entropy = teacher_entropy * mask

    return {
        "kl_ventiles": bin_into_ventiles(per_token_kl.detach().cpu(), mask.detach().cpu()),
        "disagreement_ventiles": bin_into_ventiles(disagreement.detach().cpu(), mask.detach().cpu()),
        "student_entropy_ventiles": bin_into_ventiles(student_entropy.detach().cpu(), mask.detach().cpu()),
        "teacher_entropy_ventiles": bin_into_ventiles(teacher_entropy.detach().cpu(), mask.detach().cpu()),
        "seq_len": mask.sum(dim=-1).to(torch.int64),
    }


def compute_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    mask: torch.Tensor,
    k: int = 20
) -> torch.Tensor:
    student_top_k_logits, student_top_k_indices = torch.topk(
        student_logits, k, dim=-1)
    teacher_logits_at_top_k_indices = torch.gather(
        teacher_logits, -1, student_top_k_indices)

    s_probs = F.softmax(student_top_k_logits, dim=-1)
    s_log_probs = F.log_softmax(student_top_k_logits, dim=-1)
    t_log_probs = F.log_softmax(teacher_logits_at_top_k_indices, dim=-1)
    return (s_probs * (s_log_probs - t_log_probs)).sum(dim=-1) * mask
