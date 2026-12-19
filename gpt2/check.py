"""Check gpt2/model.py against Hugging Face. Run from the repo root:

    python gpt2/check.py

Downloads the GPT-2 weights on first use. Runs on the GPU if there is one.
Exits with status 1 if any check fails.
"""

import os

# Must be set before huggingface_hub (pulled in by transformers below) is
# first imported anywhere in the process: HF's xet download backend has a
# bug where refreshing its connection info 404s on some repos/files, so
# disable it up front and fall back to the regular HTTP download path.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import sys
import traceback
from pathlib import Path

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpt2.generate import generate  # noqa: E402
from gpt2.model import GPT2  # noqa: E402

PROMPT = "The history of computing began"
N_TOKENS = 40
TOL = 1e-3


@torch.inference_mode()
def check_logits(model, hf, tokenizer, device):
    ids = torch.tensor([tokenizer.encode(PROMPT)], device=device)
    ours, _ = model(ids)
    ref = hf(ids).logits
    assert ours.shape == ref.shape, f"logits shape {tuple(ours.shape)} vs HF {tuple(ref.shape)}"
    diff = (ours - ref).abs().max().item()
    print(f"      max abs diff: {diff:.3e}  (limit {TOL:.0e})")
    assert diff < TOL, "logits differ from HF"


@torch.inference_mode()
def check_greedy(model, hf, tokenizer, device):
    ids = torch.tensor([tokenizer.encode(PROMPT)], device=device)
    out = hf.generate(
        ids,
        attention_mask=torch.ones_like(ids),
        max_new_tokens=N_TOKENS,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    runs = {"HF generate": out[0, ids.shape[1]:].tolist()}
    runs["no cache"] = generate(model, tokenizer, PROMPT, N_TOKENS, use_cache=False)
    runs["KV cache"] = generate(model, tokenizer, PROMPT, N_TOKENS, use_cache=True)

    for name, new_ids in runs.items():
        print(f"      {name:<12} {tokenizer.decode(new_ids)!r}")

    ref = runs["HF generate"]
    for name, new_ids in runs.items():
        if new_ids != ref:
            first = next((i for i, (a, b) in enumerate(zip(new_ids, ref)) if a != b),
                         min(len(new_ids), len(ref)))
            raise AssertionError(f"{name} differs from HF, first at new token {first}")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    hf = GPT2LMHeadModel.from_pretrained("gpt2").to(device).eval()
    hf.generation_config.eos_token_id = None  # ours never stops early, so HF must not
    model = GPT2.from_hf(hf).to(device)

    failed = 0
    for title, check in [
        ("logits match HF", check_logits),
        (f"greedy {N_TOKENS} tokens: no cache == KV cache == HF", check_greedy),
    ]:
        print(f"\ncheck: {title}")
        try:
            check(model, hf, tokenizer, device)
        except NotImplementedError as e:
            failed += 1
            print(f"FAIL  {title}: not implemented yet ({e})")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {title}: {e}")
        except Exception:
            failed += 1
            traceback.print_exc()
            print(f"FAIL  {title}: crashed, see the traceback above")
        else:
            print(f"PASS  {title}")

    print(f"\n{'ALL CHECKS PASS' if not failed else f'{failed} CHECK(S) FAILED'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
