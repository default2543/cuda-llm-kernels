"""Download and tokenize a dataset for training gpt2/model.py from scratch.

Run from the repo root:

    python gpt2/prepare_data.py                                  # TinyStories, ~300M train tokens
    python gpt2/prepare_data.py --dataset fineweb-edu --tokens 300_000_000

Streams the dataset (no full download to disk first), tokenizes with
tiktoken's GPT-2 encoding, and writes <out>/train.bin and <out>/val.bin:
flat uint16 token ids, readable with numpy.memmap (see gpt2/train.py). Needs
`datasets` and `tiktoken` (see requirements.txt).
"""

import os

# Must be set before huggingface_hub (pulled in by datasets below) is first
# imported anywhere in the process: HF's xet download backend has a bug
# where refreshing its connection info 404s on some repos/files, so disable
# it up front and fall back to the regular HTTP download path.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import argparse
from pathlib import Path

import numpy as np
import tiktoken
from datasets import load_dataset

# name -> (HF dataset id, HF config name or None)
DATASETS = {
    "tinystories": ("roneneldan/TinyStories", None),
    "fineweb-edu": ("HuggingFaceFW/fineweb-edu", "sample-10BT"),
}

PROGRESS_EVERY = 10_000_000  # print once per this many tokens tokenized


def eot_token(enc):
    (token,) = enc.encode("<|endoftext|>", allowed_special={"<|endoftext|>"})
    return token


def tokenize_split(example_iter, enc, eot, max_tokens, desc):
    """Pull examples from example_iter until max_tokens tokens are collected
    (or the dataset runs out). Appends one EOT token after each example, so
    the model can learn where documents end. Returns a uint16 array.
    """
    chunks = []
    total = 0
    next_print = PROGRESS_EVERY
    for example in example_iter:
        ids = enc.encode_ordinary(example["text"])
        ids.append(eot)
        chunks.append(np.array(ids, dtype=np.uint16))
        total += len(ids)
        if total >= next_print:
            print(f"  {desc}: {total:,} tokens so far")
            next_print += PROGRESS_EVERY
        if total >= max_tokens:
            break
    if not chunks:
        raise RuntimeError(f"{desc}: no examples found in the dataset")
    ids = np.concatenate(chunks)
    return ids[:max_tokens]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=list(DATASETS), default="tinystories")
    parser.add_argument("--tokens", type=int, default=300_000_000,
                         help="training tokens to write (default ~300M)")
    parser.add_argument("--val-tokens", type=int, default=10_000_000,
                         help="validation tokens to write (default 10M)")
    parser.add_argument("--out", default="data", help="output directory (default: data)")
    args = parser.parse_args()

    hf_name, hf_config = DATASETS[args.dataset]
    print(f"streaming {hf_name}" + (f" ({hf_config})" if hf_config else "") + " ...")
    ds = load_dataset(hf_name, hf_config, split="train", streaming=True)

    enc = tiktoken.get_encoding("gpt2")
    eot = eot_token(enc)

    # One shared iterator: tokenizing train first, then continuing the same
    # iterator for val, guarantees the two splits never overlap.
    example_iter = iter(ds)
    print(f"tokenizing train split (target ~{args.tokens:,} tokens) ...")
    train_ids = tokenize_split(example_iter, enc, eot, args.tokens, "train")
    print(f"tokenizing val split (target ~{args.val_tokens:,} tokens) ...")
    val_ids = tokenize_split(example_iter, enc, eot, args.val_tokens, "val")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, ids in [("train", train_ids), ("val", val_ids)]:
        path = out_dir / f"{name}.bin"
        mm = np.memmap(path, dtype=np.uint16, mode="w+", shape=ids.shape)
        mm[:] = ids
        mm.flush()
        print(f"wrote {path}: {len(ids):,} tokens ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
