"""Supervised fine-tuning (SFT) of a gpt2/train.py checkpoint on the Alpaca
instruction dataset. Run from the repo root, after
gpt2/prepare_sft_data.py has written <data_dir>/sft_train.pt and sft_val.pt:

    python gpt2/train_sft.py --init_from /content/drive/MyDrive/gpt2-train/ckpt_4999.pt
    python gpt2/train_sft.py --init_from ... --out_dir /content/drive/MyDrive/gpt2-sft

See days/day-sft-gpt2.md for what the TODO does, how this differs from
gpt2/train.py's resume logic, and how to run this end to end on a Colab T4.
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import tiktoken
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.gpu_specs import peak_fp16_for  # noqa: E402
from gpt2.generate import generate  # noqa: E402
from gpt2.model import GPT2  # noqa: E402
from gpt2.prepare_data import eot_token  # noqa: E402
from gpt2.prepare_sft_data import ALPACA_PROMPT_NO_INPUT  # noqa: E402
from gpt2.train import (  # noqa: E402
    estimate_mfu,
    find_latest_checkpoint,
    lr_at,
    make_optimizer,
    save_checkpoint,
    setup_precision,
)


def get_args():
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--init_from", required=True,
                    help="pretrained checkpoint to start from (a gpt2/train.py ckpt_*.pt)")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_steps", type=int, default=1000)
    p.add_argument("--lr", type=float, default=6e-5)
    p.add_argument("--min_lr_frac", type=float, default=0.1)
    p.add_argument("--warmup_steps", type=int, default=50)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--log_interval", type=int, default=10)
    p.add_argument("--eval_interval", type=int, default=100)
    p.add_argument("--eval_batches", type=int, default=20)
    p.add_argument("--sample_interval", type=int, default=100)
    p.add_argument("--out_dir", default="/content/drive/MyDrive/gpt2-sft")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--seed", type=int, default=1337)
    return p.parse_args()


# ---------------------------------------------------------------- data -----

def load_examples(path):
    return torch.load(path)


# ------------------------------------------------- TODO: the SFT batch ----

def get_sft_batch(examples, batch_size, eot, device):
    """Sample batch_size examples, right-pad them to the batch's longest
    one, and build (x, y): x[b] is example b's tokens up to its last-but-one
    position, y[b] is the next-token targets, with -100 (F.cross_entropy's
    default ignore_index, so these positions contribute nothing to the
    loss) wherever the target is (a) still part of the prompt, or (b)
    padding.

    examples: a list of {"ids": LongTensor (L,), "prompt_len": int}, as
    written by gpt2/prepare_sft_data.py.

    TODO:
      - pick batch_size random examples (sampling with replacement is fine)
      - max_len = the longest example's len(ids) - 1 in this batch (the -1
        is because x/y are built from consecutive token pairs, so an
        L-token example gives L - 1 of them)
      - for each example: x = ids[:-1], y = ids[1:].clone(); set
        y[: prompt_len - 1] = -100 (these are the targets that are still
        inside the prompt); right-pad x out to max_len with `eot` and y out
        to max_len with -100
      - stack the batch into (B, max_len) tensors and move them to device

      Right-padding needs no attention mask here, unlike most padded
      transformer setups. Attention is causal, and every pad token comes
      after every real token in its sequence -- can a real token's score
      ever end up depending on a pad token, in either direction?
    """
    raise NotImplementedError("get_sft_batch")


@torch.no_grad()
def estimate_val_loss(model, val_examples, eot, args, device):
    model.eval()
    losses = []
    for _ in range(args.eval_batches):
        x, y = get_sft_batch(val_examples, args.batch_size, eot, device)
        _, loss = model(x, targets=y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


# ------------------------------------------------------------- sampling ---

def sample(model, tokenizer, device):
    model.eval()
    for instruction in ["Give three tips for staying healthy.",
                         "What is the capital of France?"]:
        prompt = ALPACA_PROMPT_NO_INPUT.format(instruction=instruction)
        new_ids = generate(model, tokenizer, prompt, 60, use_cache=False)
        print(f"  sample: {instruction!r} -> {tokenizer.decode(new_ids)!r}")
    model.train()


# ------------------------------------------------------------------ main --

def main():
    args = get_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype, scaler = setup_precision(device)
    print(f"device: {device}, dtype: {amp_dtype}")

    data_dir = Path(args.data_dir)
    train_examples = load_examples(data_dir / "sft_train.pt")
    val_examples = load_examples(data_dir / "sft_val.pt")
    tokenizer = tiktoken.get_encoding("gpt2")
    eot = eot_token(tokenizer)

    out_dir = Path(args.out_dir)
    start_step = 0
    latest = find_latest_checkpoint(out_dir)
    if latest is not None:
        # resuming an interrupted SFT run: same as gpt2/train.py's resume --
        # model, optimizer and step all come back from this run's own ckpt.
        print(f"resuming SFT from {latest}")
        ckpt = torch.load(latest, map_location=device, weights_only=False)
        config = ckpt["config"]
        raw_model = GPT2(config).to(device)
        raw_model.load_state_dict(ckpt["model"])
        optimizer = make_optimizer(raw_model, args)
        optimizer.load_state_dict(ckpt["optimizer"])
        if scaler is not None and ckpt["scaler"] is not None:
            scaler.load_state_dict(ckpt["scaler"])
        start_step = ckpt["step"] + 1
    else:
        # the first SFT step: only the pretrained *weights* carry over.
        # This is a new training run on top of them, not a continuation of
        # the pretraining run -- so a fresh optimizer, starting at step 0,
        # not pretraining's saved optimizer state or step count.
        print(f"starting SFT from {args.init_from}")
        pre_ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
        config = pre_ckpt["config"]
        raw_model = GPT2(config).to(device)
        raw_model.load_state_dict(pre_ckpt["model"])
        optimizer = make_optimizer(raw_model, args)

    model = torch.compile(raw_model) if args.compile else raw_model

    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    peak_tflops = peak_fp16_for(gpu_name)
    print(f"gpu: {gpu_name}" + (f" (peak {peak_tflops:.0f} TFLOPS fp16/bf16)" if peak_tflops else ""))

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "log.csv"
    write_header = not csv_path.exists()
    csv_file = csv_path.open("a", newline="")
    csv_writer = csv.writer(csv_file)
    if write_header:
        csv_writer.writerow(["step", "train_loss", "val_loss", "lr", "tok_per_sec", "mfu"])

    running_loss = None
    for step in range(start_step, args.max_steps):
        lr = lr_at(step, args)
        for group in optimizer.param_groups:
            group["lr"] = lr

        t0 = time.perf_counter()
        x, y = get_sft_batch(train_examples, args.batch_size, eot, device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype):
            _, loss = model(x, targets=y)
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        if scaler is not None:
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0

        tok_per_sec = x.numel() / dt
        mfu = estimate_mfu(raw_model, tok_per_sec, peak_tflops)
        loss_val = loss.item()
        running_loss = loss_val if running_loss is None else 0.9 * running_loss + 0.1 * loss_val

        val_loss = None
        if args.eval_interval and step % args.eval_interval == 0 and step > start_step:
            val_loss = estimate_val_loss(model, val_examples, eot, args, device)
            print(f"  step {step:6d}  val loss {val_loss:.4f}")

        if step % args.log_interval == 0 or val_loss is not None:
            print(f"step {step:6d}  loss {running_loss:.4f}  lr {lr:.2e}  "
                  f"{tok_per_sec:9.0f} tok/s  mfu {mfu * 100:5.1f}%")
            csv_writer.writerow([step, f"{loss_val:.4f}",
                                  f"{val_loss:.4f}" if val_loss is not None else "",
                                  f"{lr:.6e}", f"{tok_per_sec:.1f}", f"{mfu:.4f}"])
            csv_file.flush()

        if args.sample_interval and step % args.sample_interval == 0 and step > start_step:
            sample(raw_model, tokenizer, device)
            save_checkpoint(out_dir / f"ckpt_{step}.pt", raw_model, optimizer, scaler, step, config)

    save_checkpoint(out_dir / f"ckpt_{args.max_steps - 1}.pt", raw_model, optimizer, scaler,
                     args.max_steps - 1, config)
    csv_file.close()
    print(f"done. log: {csv_path}")


if __name__ == "__main__":
    main()
