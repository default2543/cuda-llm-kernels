"""GPT-2 decode speed with and without the KV cache. Run from the repo root:

    python bench/bench_gpt2.py

Run gpt2/check.py first: speed numbers only count if the output is correct.
Writes bench/gpt2_latency.csv and bench/gpt2_latency.png.
"""

import csv
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from transformers import GPT2Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpt2.generate import generate  # noqa: E402
from gpt2.model import GPT2  # noqa: E402

PROMPT_TOKENS = 32
N_TOKENS = 256
CSV_PATH = Path(__file__).with_name("gpt2_latency.csv")
PNG_PATH = Path(__file__).with_name("gpt2_latency.png")

TEXT = (
    "The history of computing began long before the first electronic machines. "
    "People used tables, gears and punched cards to do arithmetic, and each new "
    "tool made it possible to ask larger questions than before."
)


def tokens_per_sec(model, tokenizer, prompt, use_cache):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    generate(model, tokenizer, prompt, N_TOKENS, use_cache=use_cache)
    torch.cuda.synchronize()
    return N_TOKENS / (time.perf_counter() - t0)


def main():
    if not torch.cuda.is_available():
        sys.exit("bench_gpt2.py needs a GPU (on Colab: Runtime -> Change runtime type -> T4 GPU)")
    gpu = torch.cuda.get_device_name(0)

    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    prompt = tokenizer.decode(tokenizer.encode(TEXT)[:PROMPT_TOKENS])
    prompt_len = len(tokenizer.encode(prompt))
    model = GPT2.from_hf("gpt2").to("cuda")
    print(f"prompt: {prompt_len} tokens, generating {N_TOKENS}, batch 1, on {gpu}")

    speed, latency = {}, {}
    for use_cache, name in [(False, "no cache"), (True, "KV cache")]:
        generate(model, tokenizer, prompt, N_TOKENS, use_cache=use_cache)  # warm-up
        speed[name] = tokens_per_sec(model, tokenizer, prompt, use_cache)
        latency[name] = []
        generate(model, tokenizer, prompt, N_TOKENS, use_cache=use_cache,
                 step_ms=latency[name])
        print(f"{name:<9} {speed[name]:8.1f} tok/s")

    positions = [prompt_len + i for i in range(N_TOKENS)]
    with CSV_PATH.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "position", "no_cache_ms", "kv_cache_ms"])
        for i, pos in enumerate(positions):
            writer.writerow([i, pos, f"{latency['no cache'][i]:.4f}",
                             f"{latency['KV cache'][i]:.4f}"])

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, values in latency.items():
        ax.plot(positions, values, label=name, linewidth=1.5)
    ax.set_xlabel("token position")
    ax.set_ylabel("latency per token (ms)")
    ax.set_ylim(bottom=0)
    # The first KV-cache step is the prompt prefill, not a one-token decode.
    ax.set_title(f"GPT-2 small, batch 1, {gpu}")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PNG_PATH, dpi=150)

    print(f"wrote {CSV_PATH} and {PNG_PATH}")
    cached, uncached = speed["KV cache"], speed["no cache"]
    print(f"KV cache speedup: {cached / uncached:.1f}x "
          f"({cached:.1f} tok/s vs {uncached:.1f} tok/s) on {gpu}")


if __name__ == "__main__":
    main()
