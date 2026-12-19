"""Train gpt2/model.py from scratch. Run from the repo root, after
gpt2/prepare_data.py has written <data_dir>/train.bin and val.bin:

    python gpt2/train.py
    python gpt2/train.py --compile --batch_size 32 --out_dir /content/drive/MyDrive/gpt2-train

See days/day-train-gpt2.md for what each TODO does, how MFU is computed, and
how to run this end to end on a Colab T4, including resuming after a
disconnect.
"""

import argparse
import csv
import sys
import time
from pathlib import Path
import math

import numpy as np
import tiktoken
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.gpu_specs import peak_fp16_for  # noqa: E402
from gpt2.generate import generate  # noqa: E402
from gpt2.model import GPT2, GPT2Config  # noqa: E402


def get_args():
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    # model (defaults: small enough to train on a single T4)
    p.add_argument("--n_layer", type=int, default=6)
    p.add_argument("--n_head", type=int, default=6)
    p.add_argument("--n_embd", type=int, default=384)
    p.add_argument("--block_size", type=int, default=512)
    # data
    p.add_argument("--data_dir", default="data")
    # optimization
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--accum_steps", type=int, default=1,
                    help="gradient accumulation steps (raise this if batch_size won't fit)")
    p.add_argument("--max_steps", type=int, default=5000)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--min_lr_frac", type=float, default=0.1,
                    help="cosine decay floor, as a fraction of --lr")
    p.add_argument("--warmup_steps", type=int, default=200)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0)
    # logging / eval / checkpointing
    p.add_argument("--log_interval", type=int, default=10)
    p.add_argument("--eval_interval", type=int, default=250)
    p.add_argument("--eval_batches", type=int, default=50)
    p.add_argument("--sample_interval", type=int, default=250)
    p.add_argument("--out_dir", default="/content/drive/MyDrive/gpt2-train",
                    help="checkpoint + log directory (default: a Colab Drive path, "
                         "since Colab sessions disconnect but Drive persists)")
    # misc
    p.add_argument("--compile", action="store_true")
    p.add_argument("--seed", type=int, default=1337)
    return p.parse_args()


# ---------------------------------------------------------------- data -----

def load_shard(path):
    return np.memmap(path, dtype=np.uint16, mode="r")


def get_batch(shard, batch_size, block_size, device):
    """batch_size random (x, y) windows of block_size tokens. y is x shifted
    one token later: y[i] is the target for x[i], at every position."""
    ix = torch.randint(len(shard) - block_size - 1, (batch_size,))
    x = torch.stack([torch.from_numpy(shard[i:i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(shard[i + 1:i + 1 + block_size].astype(np.int64)) for i in ix])
    if device.type == "cuda":
        x = x.pin_memory().to(device, non_blocking=True)
        y = y.pin_memory().to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)
    return x, y


@torch.no_grad()
def estimate_val_loss(model, val_shard, args, device):
    model.eval()
    losses = []
    for _ in range(args.eval_batches):
        x, y = get_batch(val_shard, args.batch_size, args.block_size, device)
        _, loss = model(x, targets=y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


# ------------------------------------------------------------ precision ---

def setup_precision(device):
    """fp16 + GradScaler on GPUs without bf16 tensor cores (e.g. the T4),
    bf16 (no scaler needed -- its exponent range matches fp32) elsewhere.
    CPU falls back to plain fp32, no autocast.

    torch.cuda.is_bf16_supported() only means "this device can hold a bf16
    tensor" -- true on basically everything, since it just needs a cast, not
    Tensor Core support. Actual bf16 Tensor Core acceleration needs Ampere or
    later (compute capability >= 8.0); the T4 (Turing, 7.5) does not have it,
    so is_bf16_supported() alone would wrongly pick bf16 there.
    """
    if device.type != "cuda":
        return torch.float32, None
    major, _ = torch.cuda.get_device_capability(device)
    if major >= 8 and torch.cuda.is_bf16_supported():
        return torch.bfloat16, None
    return torch.float16, torch.cuda.amp.GradScaler()


# --------------------------------------------------------- TODO 1: LR ------

def lr_at(step, args):
    """Linear warmup for args.warmup_steps, then cosine decay to
    args.min_lr_frac * args.lr by args.max_steps.

    TODO 1: implement the schedule.
      step < warmup_steps:   lr rises linearly from 0 up to args.lr
      step >= warmup_steps:  lr follows a cosine curve down to
                              args.min_lr_frac * args.lr by max_steps, and
                              stays there if step overshoots max_steps
      math.cos(0) and math.cos(math.pi) give you the two ends of a curve
      that falls from 1 to -1. How do you rescale that into something that
      starts at 1.0 and ends at args.min_lr_frac, then multiply by args.lr?
    """
    if step < args.warmup_steps:
        return args.lr * (step / args.warmup_steps)

    # Stay at minimum learning rate
    if step >= args.max_steps:
        return args.min_lr_frac * args.lr

    # Calculate progress through cosine decay
    progress = (step - args.warmup_steps) / (args.max_steps - args.warmup_steps)

    # Cosine decay
    cosine = 0.5 * (1 + math.cos(math.pi * progress))

    # Scale between minimum and maximum learning rate
    scale = args.min_lr_frac + (1 - args.min_lr_frac) * cosine

    return args.lr * scale


# ---------------------------------------------- TODO 2: the training step --

def train_step(model, optimizer, scaler, batches, amp_dtype, device, args):
    """One optimizer step, accumulated over len(batches) micro-batches.
    batches is a list of (x, y) pairs already on device. Returns the mean
    loss over the accumulated micro-batches (a plain float, for logging).

    TODO 2: for each (x, y) in batches:
      - run the forward pass inside `with torch.autocast(device_type=device.type,
        dtype=amp_dtype):` and get (logits, loss) from the model
      - scale the loss by 1 / len(batches) before calling backward (autograd
        sums the per-micro-batch gradients as you go -- if you didn't rescale
        first, what would the accumulated gradient's magnitude end up being,
        compared to one giant batch of size len(batches) * batch_size?)
      - call backward: scaler.scale(loss).backward() if scaler is not None,
        else loss.backward()
    Then, once per optimizer step (after the loop over micro-batches, not
    inside it):
      - if scaler is not None, call scaler.unscale_(optimizer) before
        clipping -- why would clipping the still-scaled gradients give the
        wrong clip threshold?
      - torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
      - step the optimizer: scaler.step(optimizer); scaler.update() if there
        is a scaler, else optimizer.step()
      - optimizer.zero_grad(set_to_none=True)
    """
    total_loss = 0.0

    for x, y in batches:
        with torch.autocast(device_type=device.type, dtype=amp_dtype):
            logits, loss = model(x, targets=y)

        # Average loss across micro-batches
        loss = loss / len(batches)
        total_loss += loss.item()

        # Backpropagation
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()

    # Restore original gradient magnitudes
    if scaler is not None:
        scaler.unscale_(optimizer)

    # Gradient clipping
    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

    # Update weights
    if scaler is not None:
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()

    # Clear gradients
    optimizer.zero_grad(set_to_none=True)

    return total_loss





# ------------------------------------------- TODO 3: AdamW parameter groups-

def make_optimizer(model, args):
    """AdamW with weight decay applied only to 2D weight matrices (the
    Linear and Embedding weights) -- never to biases or LayerNorm gains.

    TODO 3: split list(model.named_parameters()) into two groups by
      p.dim() (2 for every weight matrix here, 1 for every bias and every
      LayerNorm weight/bias), then:
        torch.optim.AdamW(
            [{"params": decay_params, "weight_decay": args.weight_decay},
             {"params": no_decay_params, "weight_decay": 0.0}],
            lr=args.lr, betas=(0.9, 0.95),
        )
      Weight decay pulls every weight it's applied to a little towards
      zero each step, as a regularizer. A LayerNorm weight sits at 1.0 so
      that, at init, it does nothing; a bias sits at 0. What would pulling
      either of those towards zero do to what the layer computes?
    """
    decay_params = []
    no_decay_params = []

    for name, p in model.named_parameters():
        if p.dim() == 2:
            decay_params.append(p)
        else:
            no_decay_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": args.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=args.lr,
        betas=(0.9, 0.95),
    )

    return optimizer


# --------------------------------------------------------------- MFU -------

def estimate_mfu(model, tok_per_sec, peak_tflops):
    """Model FLOPs Utilization: achieved FLOPs/s as a fraction of the GPU's
    peak. flops_per_token ~= 6*N (every parameter is touched by one
    multiply-add going forward, and about twice that going backward) plus a
    correction for attention, whose cost per token also grows with sequence
    length -- see the PaLM paper's appendix B; nanoGPT's estimate_mfu uses
    the same formula.
    """
    if peak_tflops is None:
        return float("nan")
    cfg = model.config
    n_params = sum(p.numel() for p in model.parameters()) - model.wpe.weight.numel()
    L, H, Q, T = cfg.n_layer, cfg.n_head, cfg.n_embd // cfg.n_head, cfg.n_positions
    flops_per_token = 6 * n_params + 12 * L * H * Q * T
    flops_per_sec = flops_per_token * tok_per_sec
    return flops_per_sec / (peak_tflops * 1e12)


# ------------------------------------------------------- checkpointing ----

def save_checkpoint(path, model, optimizer, scaler, step, config):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "step": step,
        "config": config,
    }, tmp)
    tmp.replace(path)  # atomic-ish: a crash mid-write never leaves a half-written ckpt_N.pt
    print(f"  wrote {path}")


def find_latest_checkpoint(out_dir):
    out_dir = Path(out_dir)
    ckpts = sorted(out_dir.glob("ckpt_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    return ckpts[-1] if ckpts else None


# ------------------------------------------------------------- sampling ---

def sample(model, tokenizer, device):
    model.eval()
    for prompt in ["Once upon a time", "The scientist looked at the data and"]:
        new_ids = generate(model, tokenizer, prompt, 40, use_cache=False)
        print(f"  sample: {prompt!r} -> {tokenizer.decode(new_ids)!r}")
    model.train()


# ------------------------------------------------------------------ main --

def main():
    args = get_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype, scaler = setup_precision(device)
    print(f"device: {device}, dtype: {amp_dtype}")

    data_dir = Path(args.data_dir)
    train_shard = load_shard(data_dir / "train.bin")
    val_shard = load_shard(data_dir / "val.bin")
    tokenizer = tiktoken.get_encoding("gpt2")

    config = GPT2Config(n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd,
                         n_positions=args.block_size)
    raw_model = GPT2.from_config(config).to(device)
    optimizer = make_optimizer(raw_model, args)

    out_dir = Path(args.out_dir)
    start_step = 0
    latest = find_latest_checkpoint(out_dir)
    if latest is not None:
        print(f"resuming from {latest}")
        # weights_only=False: PyTorch >=2.6 defaults to True, which refuses to
        # unpickle our GPT2Config class. Safe here since this checkpoint was
        # written by this same script, not an untrusted download.
        ckpt = torch.load(latest, map_location=device, weights_only=False)
        raw_model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if scaler is not None and ckpt["scaler"] is not None:
            scaler.load_state_dict(ckpt["scaler"])
        start_step = ckpt["step"] + 1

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
        batches = [get_batch(train_shard, args.batch_size, args.block_size, device)
                   for _ in range(args.accum_steps)]
        loss = train_step(model, optimizer, scaler, batches, amp_dtype, device, args)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0

        tok_per_sec = (args.batch_size * args.block_size * args.accum_steps) / dt
        mfu = estimate_mfu(raw_model, tok_per_sec, peak_tflops)
        running_loss = loss if running_loss is None else 0.9 * running_loss + 0.1 * loss

        val_loss = None
        if args.eval_interval and step % args.eval_interval == 0 and step > start_step:
            val_loss = estimate_val_loss(model, val_shard, args, device)
            print(f"  step {step:6d}  val loss {val_loss:.4f}")

        if step % args.log_interval == 0 or val_loss is not None:
            print(f"step {step:6d}  loss {running_loss:.4f}  lr {lr:.2e}  "
                  f"{tok_per_sec:9.0f} tok/s  mfu {mfu * 100:5.1f}%")
            csv_writer.writerow([step, f"{loss:.4f}",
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
