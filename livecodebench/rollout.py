import torch
from typing import Dict, Any, List
from dataclasses import dataclass
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class RolloutResult:
    prompt: str
    completion: str
    prompt_ids: torch.Tensor
    completion_ids: torch.Tensor


def livecodebench_rollout(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    example: Dict[str, Any],
    num_rollouts: int = 1,
    temperature: float = 1.0,
    max_new_tokens: int = 2048,
) -> List[RolloutResult]:
    question = example.get("question_content", example.get("question", ""))

    messages = [{"role": "user", "content": f"Answer the following question, please keep your reasoning concise, and put your code in a ```python{{code}}``` block:\n\n{question}"}]
    prompt = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=False,
    )

    original_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=4096,
        padding=False,
    ).to(model.device)

    prompt_ids = inputs.input_ids.clone()
    prompt_len = inputs.input_ids.shape[1]

    do_sample = temperature > 0

    with torch.no_grad():
        generation_kwargs = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
            "do_sample": do_sample,
            "num_return_sequences": num_rollouts,
        }

        if do_sample:
            generation_kwargs["temperature"] = temperature
            generation_kwargs["top_p"] = 0.95

        outputs = model.generate(**inputs, **generation_kwargs)

    pad_token_id = tokenizer.pad_token_id
    results = []
    for i in range(num_rollouts):
        completion_ids = outputs[i, prompt_len:]

        if pad_token_id is not None:
            pad_mask = completion_ids == pad_token_id
            if pad_mask.any():
                first_pad = pad_mask.nonzero(as_tuple=True)[0][0].item()
                completion_ids = completion_ids[:first_pad]

        completion = tokenizer.decode(completion_ids, skip_special_tokens=True)

        results.append(RolloutResult(
            prompt=question,
            completion=completion,
            prompt_ids=prompt_ids[0],
            completion_ids=completion_ids,
        ))

    tokenizer.padding_side = original_padding_side
    return results
