"""Download and tokenize an instruction-tuning dataset for gpt2/train_sft.py.
Run from the repo root, after a gpt2/train.py checkpoint exists:

    python gpt2/prepare_sft_data.py
    python gpt2/prepare_sft_data.py --max-len 1024   # match a bigger --block_size

Downloads Stanford Alpaca's ~52K instruction/response pairs, formats each
with Alpaca's own prompt template, tokenizes with tiktoken's GPT-2 encoding,
and writes <out>/sft_train.pt and <out>/sft_val.pt: each a list of
{"ids": LongTensor, "prompt_len": int} examples (see
gpt2/train_sft.py:get_sft_batch for how prompt_len is used). Needs `datasets`
and `tiktoken` (see requirements.txt).
"""

import os

# Must be set before huggingface_hub (pulled in by datasets below) is first
# imported anywhere in the process: HF's xet download backend has a bug
# where refreshing its connection info 404s on some repos/files, so disable
# it up front and fall back to the regular HTTP download path.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import argparse
import sys
from pathlib import Path

import tiktoken
import torch
from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpt2.prepare_data import eot_token  # noqa: E402

ALPACA_PROMPT_WITH_INPUT = (
    "Below is an instruction that describes a task, paired with an input "
    "that provides further context. Write a response that appropriately "
    "completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:\n"
)
ALPACA_PROMPT_NO_INPUT = (
    "Below is an instruction that describes a task. Write a response that "
    "appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n### Response:\n"
)


def build_prompt(example):
    template = ALPACA_PROMPT_WITH_INPUT if example["input"] else ALPACA_PROMPT_NO_INPUT
    return template.format(instruction=example["instruction"], input=example["input"])


# ------------------------------------------------- TODO: tokenize one example

def make_example(example, enc, eot, max_len):
    """Build one training example from an Alpaca {instruction, input, output}
    row. Return (ids: list[int], prompt_len: int), or None to skip this row.

    TODO: tokenize build_prompt(example) and example["output"] separately
      with enc.encode_ordinary -- the split between the two matters, since
      gpt2/train_sft.py's get_sft_batch masks the loss on everything before
      prompt_len. Append `eot` to the response tokens, so the model has
      something to learn to produce when it should stop generating. ids is
      the prompt tokens followed by the response tokens (with its eot);
      prompt_len is how many of those came from the prompt.

      Return None if len(ids) > max_len (too long to train on as one
      example) or the response is empty (nothing to learn from).

      Why mask the prompt out of the loss at all, instead of training on
      predicting every one of its tokens too, the same way pretraining
      predicts every token in a document?
    """
    raise NotImplementedError("make_example")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max-len", type=int, default=512,
                         help="examples longer than this (prompt + response) are dropped "
                              "(default matches train.py's default --block_size)")
    parser.add_argument("--val-frac", type=float, default=0.02)
    parser.add_argument("--out", default="data", help="output directory (default: data)")
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    print("loading tatsu-lab/alpaca ...")
    ds = load_dataset("tatsu-lab/alpaca", split="train")

    enc = tiktoken.get_encoding("gpt2")
    eot = eot_token(enc)

    examples = []
    dropped = 0
    for row in ds:
        built = make_example(row, enc, eot, args.max_len)
        if built is None:
            dropped += 1
            continue
        ids, prompt_len = built
        examples.append({"ids": torch.tensor(ids, dtype=torch.long), "prompt_len": prompt_len})
    print(f"kept {len(examples):,} examples, dropped {dropped:,} (too long or empty response)")

    g = torch.Generator().manual_seed(args.seed)
    perm = torch.randperm(len(examples), generator=g).tolist()
    n_val = max(1, int(len(examples) * args.val_frac))
    val_examples = [examples[i] for i in perm[:n_val]]
    train_examples = [examples[i] for i in perm[n_val:]]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, data in [("sft_train", train_examples), ("sft_val", val_examples)]:
        path = out_dir / f"{name}.pt"
        torch.save(data, path)
        print(f"wrote {path}: {len(data):,} examples")


if __name__ == "__main__":
    main()
