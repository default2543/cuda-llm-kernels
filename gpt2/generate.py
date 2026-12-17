"""Greedy decoding for gpt2/model.py, with or without the KV cache."""

import time

import torch


@torch.inference_mode()
def generate(model, tokenizer, prompt: str, n_tokens: int, use_cache: bool,
             step_ms: list | None = None) -> list[int]:
    """Greedily generate n_tokens after prompt. Returns the new token ids only.

    use_cache=False reruns the whole sequence at every step.
    use_cache=True runs the prompt once, then feeds one token per step.

    Pass a list as step_ms to get one latency per new token appended to it.
    With the cache, the first entry is the prompt prefill. There is no
    end-of-text stop, so the output is always n_tokens long.
    """
    device = next(model.parameters()).device
    ids = torch.tensor([tokenizer.encode(prompt)], device=device)
    prompt_len = ids.shape[1]
    assert prompt_len > 0, "prompt is empty"
    assert prompt_len + n_tokens <= model.config.n_positions, "sequence too long"

    def sync():
        if step_ms is not None and device.type == "cuda":
            torch.cuda.synchronize()

    caches = None
    step_input, start_pos = ids, 0
    new_ids = []
    for _ in range(n_tokens):
        sync()
        t0 = time.perf_counter()

        if use_cache:
            logits, caches = model(step_input, kv_caches=caches, start_pos=start_pos)
        else:
            logits, _ = model(ids)
        next_id = logits[:, -1].argmax(dim=-1, keepdim=True)  # (1, 1)
        new_ids.append(next_id.item())

        sync()
        if step_ms is not None:
            step_ms.append((time.perf_counter() - t0) * 1e3)

        start_pos += step_input.shape[1]
        step_input = next_id
        if not use_cache:
            ids = torch.cat([ids, next_id], dim=1)

    return new_ids
