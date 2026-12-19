"""HellaSwag validation accuracy for a gpt2/train.py checkpoint, using the
standard "pick the ending with lowest average per-token loss" method. Also
runs pretrained Hugging Face GPT-2 as a reference row. Run from the repo
root:

    python gpt2/eval_hellaswag.py --checkpoint /path/to/ckpt_4999.pt
    python gpt2/eval_hellaswag.py --checkpoint ... --limit 200   # quick check
    python gpt2/eval_hellaswag.py --checkpoint ... --skip_hf     # ours only

Downloads the HellaSwag dataset (and HF GPT-2, unless --skip_hf) on first use.
"""

import os

# Must be set before huggingface_hub (pulled in by datasets/transformers below)
# is first imported anywhere in the process: HF's xet download backend has a
# bug where refreshing its connection info 404s on some repos/files, so
# disable it up front and fall back to the regular HTTP download path.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import argparse
import sys
from pathlib import Path

import tiktoken
import torch
import torch.nn.functional as F
from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpt2.model import GPT2  # noqa: E402

ENC = tiktoken.get_encoding("gpt2")


def encode_example(example):
    """Build the 4 (context + ending) token-id rows for one HellaSwag item.

    Returns (rows, masks, label): rows[i] is context tokens + ending[i]'s
    tokens; masks[i] is the same length, 0 over the context and 1 over the
    ending, so the context's own prediction loss can be excluded later;
    label is the gold ending index (0-3).
    """
    ctx_ids = ENC.encode_ordinary(example["ctx"])
    rows, masks = [], []
    for ending in example["endings"]:
        end_ids = ENC.encode_ordinary(" " + ending)
        rows.append(ctx_ids + end_ids)
        masks.append([0] * len(ctx_ids) + [1] * len(end_ids))
    return rows, masks, int(example["label"])


def pad_batch(rows, pad_id=0):
    max_len = max(len(r) for r in rows)
    ids = torch.full((len(rows), max_len), pad_id, dtype=torch.long)
    for i, r in enumerate(rows):
        ids[i, :len(r)] = torch.tensor(r, dtype=torch.long)
    return ids


@torch.no_grad()
def predict(model, rows, masks, device, block_size):
    """Return the index (0-3) of the ending with the lowest average
    per-token loss, scored only over each ending's own tokens."""
    rows = [r[:block_size] for r in rows]
    masks = [m[:block_size] for m in masks]
    ids = pad_batch(rows).to(device)
    logits, _ = model(ids)

    losses = []
    for i, (row, mask) in enumerate(zip(rows, masks)):
        n = len(row)
        pred = logits[i, :n - 1]                                   # predicts row[1:]
        target = ids[i, 1:n]
        ending_mask = torch.tensor(mask[1:n], device=device, dtype=torch.bool)
        per_token = F.cross_entropy(pred, target, reduction="none")
        losses.append(per_token[ending_mask].mean().item())
    return min(range(len(losses)), key=lambda i: losses[i])


def evaluate(model, device, block_size, limit=None):
    # Recent `datasets` versions dropped support for loading by the old bare
    # canonical name ("hellaswag"); it now has to be the namespaced Hub repo
    # id. Rowan/hellaswag mirrors the original dataset with the same schema
    # (ctx, endings, label) used below.
    ds = load_dataset("Rowan/hellaswag", split="validation")
    correct, total = 0, 0
    for i, example in enumerate(ds):
        if limit is not None and i >= limit:
            break
        rows, masks, label = encode_example(example)
        pred = predict(model, rows, masks, device, block_size)
        correct += int(pred == label)
        total += 1
    return correct / total, total


def load_ours(checkpoint, device):
    # weights_only=False: PyTorch >=2.6 defaults to True, which refuses to
    # unpickle our GPT2Config class. Safe here since this is a checkpoint
    # gpt2/train.py wrote itself, not an untrusted download.
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    model = GPT2(ckpt["config"]).to(device).eval()
    model.load_state_dict(ckpt["model"])
    return model, ckpt["config"].n_positions


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--limit", type=int, default=None,
                    help="score only this many examples (for a quick run)")
    p.add_argument("--skip_hf", action="store_true", help="skip the HF GPT-2 reference row")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, block_size = load_ours(args.checkpoint, device)
    acc, n = evaluate(model, device, block_size, args.limit)
    print(f"{'ours':<12} {acc * 100:5.1f}%  ({n} examples, random guessing is 25.0%)")

    if not args.skip_hf:
        hf_model = GPT2.from_hf("gpt2").to(device).eval()
        acc, n = evaluate(hf_model, device, hf_model.config.n_positions, args.limit)
        print(f"{'HF gpt2':<12} {acc * 100:5.1f}%  ({n} examples)")


if __name__ == "__main__":
    main()
