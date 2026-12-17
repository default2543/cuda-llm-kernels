# Training GPT-2 from scratch on a single T4

**Done when:** `train.py` runs for the full `--max_steps`, val loss is steadily
decreasing (not flat, not diverging), the periodic samples read as recognizable
English (not necessarily *good* English — this is a 6-layer, ~30M-parameter model
on TinyStories, not GPT-2 small), `eval_hellaswag.py` has printed an accuracy
above the 25% random-guessing floor, and `plot_training.py` has written both PNGs.

You write three pieces inside `gpt2/train.py`: the learning-rate schedule, the
training step (autocast, gradient accumulation, scaling, clipping), and the
AdamW parameter groups. `gpt2/model.py` gets two small additions: a `targets`
argument to `GPT2.forward` (one more TODO for you) and a fully-written
`from_config` classmethod with GPT-2's weight initialization. Everything else —
data prep, logging, checkpointing, resuming, plotting, HellaSwag eval — is
already written.

---

## 1. How training differs from inference

`gpt2/model.py`'s `forward` already does almost everything training needs: embed,
run the 12 (or here, 6) blocks, `ln_f`, `lm_head`. Two differences:

- **No KV cache.** Inference caches keys/values because it generates one token
  at a time and doesn't want to recompute the past. Training feeds a whole
  `block_size`-token window at once and needs gradients through the *entire*
  window, so there's nothing to cache — every position's loss depends on every
  earlier position via the (already causal) attention mask.
- **A loss, not just logits.** Inference stops at logits and argmaxes. Training
  needs a single scalar to call `.backward()` on: the average cross-entropy
  between the predicted next-token distribution at every position and the
  actual next token. That's the one TODO left in `model.py` — see below.

Everything downstream (the optimizer step, mixed precision, gradient
accumulation) is new machinery that inference never needed, because inference
never computes a gradient.

## 2. The `model.py` TODO: `targets` and the loss

`GPT2.forward` now takes an optional `targets: (B, T)` tensor of next-token ids.
When it's given, you return `(logits, loss)` instead of `(logits, new_caches)`.
`logits` is `(B, T, V)`; `F.cross_entropy` wants a 2-D input `(N, V)` and a 1-D
target `(N,)`. Flattening `(B, T, V) -> (B*T, V)` and `(B, T) -> (B*T,)` reduces
this to one call. The hint in the file points at the PyTorch call that merges
two leading dimensions of a tensor into one, and asks whether it needs the
tensor to be contiguous first — `logits` coming out of a `Linear` is already
contiguous, but it's worth knowing which reshape calls can silently copy data
and which can't.

## 3. `from_config` and GPT-2's init

`from_hf` loads *someone else's* trained weights. `from_config` builds a model
with *no* trained weights — just an initialization scheme chosen so training
starts somewhere reasonable. It's fully written in `model.py`, with a comment
explaining the two pieces:

- Every weight starts as `normal(0, 0.02)` — small enough that signals don't
  blow up going through many stacked blocks before training has taught the
  model anything.
- `attn.c_proj` and `mlp.c_proj` — the last linear layer in each sub-layer,
  the one that writes back into the residual stream — get an extra
  `1/sqrt(2*n_layer)` shrink. Read the comment in the file for why: it's about
  keeping the residual stream's variance from compounding across depth.

## 4. The `train.py` TODOs

### TODO 1 — the LR schedule

Three well-known pieces, used almost everywhere LLMs are trained:

- **Warmup.** At step 0 the model's weights are freshly randomized, so the
  first gradients can point in wild directions. A high learning rate applied
  to a bad gradient estimate can throw the weights somewhere training never
  recovers from. Warmup starts the learning rate at (near) zero and raises it
  linearly, so early, noisy gradients only get to make small moves.
- **Cosine decay.** After warmup, the LR follows a cosine curve down to a
  floor (`min_lr_frac * lr`) by the end of training, rather than staying flat
  or dropping off a cliff. Early in training, large steps are fine and help
  the model move quickly out of the random-init region; late in training,
  smaller steps let it settle into a sharper minimum instead of bouncing
  around one.
- **The floor, not zero.** Decaying all the way to 0 would mean the model
  does essentially nothing useful in its last steps. Stopping at ~10% of the
  peak keeps it still learning until the very end.

### TODO 2 — the training step

Four ideas bundled into one function:

- **Autocast.** Running the forward pass in fp16 or bf16 instead of fp32 is
  most of mixed precision's speedup — half the memory traffic for the same
  activations, and the T4's (and any newer GPU's) tensor cores run those
  dtypes much faster than fp32. `torch.autocast` picks, per-operation, which
  ones are safe to run at reduced precision (matmuls) and which need fp32 for
  numerical stability (things like softmax and loss) — you don't have to
  decide that yourself.
- **Loss scaling (fp16 only).** fp16 has a much narrower exponent range than
  fp32. Small gradients can underflow to exactly zero in fp16 before they
  ever reach the optimizer, silently stalling learning. `GradScaler`
  multiplies the loss by a large factor before `backward()`, which scales
  every gradient up by the same factor and out of the underflow range, then
  divides back out (`unscale_`) before the optimizer actually uses them. bf16
  has fp32's exponent range (just less mantissa precision), so it never needs
  this — which is why `scaler` is `None` whenever `amp_dtype` is bf16.
- **Gradient accumulation.** If `batch_size` is as large as the GPU's memory
  allows but you still want a larger *effective* batch, you can run several
  smaller micro-batches, add up their gradients, and only step the optimizer
  once every `accum_steps` micro-batches. Scaling each micro-batch's loss by
  `1/accum_steps` before `backward()` is what makes the accumulated gradient
  match what you'd have gotten from one large batch, instead of being
  `accum_steps` times too big.
- **Gradient clipping.** Occasionally a batch produces an unusually large
  gradient (a bad batch, or an unlucky numerical spike). Clipping rescales
  the whole gradient vector so its norm never exceeds a fixed value (`1.0`
  here), capping how much damage any single step can do. It happens after
  `unscale_` and before `optimizer.step()`, because clipping the *scaled*
  fp16 gradients would clip against the wrong threshold.

### TODO 3 — weight decay groups

Weight decay nudges every parameter it applies to slightly towards zero each
step, as a regularizer against overfitting. That's a sensible thing to do to
a weight matrix (it discourages any single connection from growing too
confident). It's *not* sensible for:

- **Biases** — there's no sense in which "smaller bias" is more regularized;
  a bias just shifts an activation, and shrinking it towards zero is an
  arbitrary preference with no regularization benefit.
- **LayerNorm weight and bias** — the weight starts at 1 (meaning "do
  nothing to the normalized output's scale") and the bias at 0 ("do nothing
  to its shift"). Decaying the weight towards 0 would be actively decaying
  *away from* the identity transform LayerNorm is supposed to default to.

Splitting by `p.dim()` is a convenient proxy for this: every weight matrix in
this model is 2-D, and every bias and every LayerNorm parameter is 1-D.

## 5. What MFU is

**Model FLOPs Utilization** = (FLOPs/s your training step is actually
achieving) / (the GPU's peak FLOPs/s). It answers "how much of the hardware
is the model actually using," independent of how fast the GPU itself is —
a number you can compare across different GPUs or model sizes.

`estimate_mfu` in `train.py` computes `flops_per_token ≈ 6*N + 12*L*H*Q*T`
(the `6*N` is the dominant cost: one matmul per parameter forward, about
twice that backward; the second term is attention's extra cost, which also
grows with sequence length `T`) and multiplies by measured tokens/sec, then
divides by the GPU's peak dense fp16/bf16 Tensor Core FLOPs from
`bench/gpu_specs.py`.

**What's good on a T4:** the T4 is an inference-oriented, low-power GPU with
comparatively weak Tensor Cores and no bf16 support, so even a well-written
training loop on a T4 typically lands around **15-30% MFU**. Compare against
the plain-PyTorch GPT-2 *inference* benchmark from `days/day-gpt2.md` — that
decode loop was memory-bound at batch 1, nowhere near this ceiling; training
uses much larger batches and both forward and backward passes, which is
compute-heavier and pushes utilization higher. Well-optimized training on
server GPUs (A100, H100) with large batches and `torch.compile` can reach
40-55%; on a T4 with small models and `--compile` on, aim to beat ~15% before
assuming something is wrong, and don't be surprised to plateau well under 50%.

## 6. Running it end to end in Colab

```
%cd /content
!git clone <your repo url>      # or: %cd cuda-llm-kernels && git pull
%cd /content/cuda-llm-kernels
!pip install -q -r requirements.txt
```

Mount Drive first, since `--out_dir` defaults to a Drive path and Colab
sessions disconnect without warning — anything only on the Colab VM's local
disk is gone when that happens:

```python
from google.colab import drive
drive.mount('/content/drive')
```

Then:

```
!python gpt2/prepare_data.py --dataset tinystories --tokens 300_000_000
!python gpt2/train.py --compile --out_dir /content/drive/MyDrive/gpt2-train
!python gpt2/plot_training.py /content/drive/MyDrive/gpt2-train/log.csv
!python gpt2/eval_hellaswag.py --checkpoint /content/drive/MyDrive/gpt2-train/ckpt_4999.pt --limit 500
```

Show the plots with:

```python
from IPython.display import Image
display(Image("/content/drive/MyDrive/gpt2-train/log_loss.png"))
display(Image("/content/drive/MyDrive/gpt2-train/log_tokens_per_sec.png"))
```

**Resuming after a disconnect.** `train.py` always checks `--out_dir` for the
highest-numbered `ckpt_<step>.pt` before training starts, and resumes from it
automatically — model weights, optimizer state (including Adam's per-parameter
moment estimates, which matter for picking up cleanly, not just the weights),
and the step counter. Just re-run the exact same `train.py` command after
remounting Drive; nothing else to do.

**Rough time estimate.** ~300M tokens, batch 32 × block 512 = 16,384
tokens/step, 5000 steps ≈ 82M tokens seen (a bit under one pass over the data
at these defaults — raise `--max_steps` for more). At a modest 3,000-6,000
tok/s on a T4 with `--compile`, that's roughly 25-45 minutes of training, plus
a few minutes for `prepare_data.py` to stream and tokenize TinyStories. Your
numbers will vary with `--batch_size`, `--accum_steps`, and whether `--compile`
is on.

| What you see | Where to look |
| --- | --- |
| `NotImplementedError` from `lr_at` / `train_step` / `make_optimizer` | That TODO isn't filled in yet |
| Loss is `nan` within the first few steps | LR too high, or missing gradient clipping |
| Loss decreasing but samples still read as noise | Normal early on — check again after more steps |
| `tok_per_sec` reported but `mfu` is `nan` | `peak_fp16_for` found no match for your GPU name in `bench/gpu_specs.py` — add it |
| Resume "works" but loss jumps up right after | Optimizer state wasn't saved/loaded (check `ckpt["optimizer"]`) |
| HellaSwag accuracy near 25% | Expected for a small model on a short run — it's still above the random floor |

## Resume

Fill this in with numbers from your own run.

> Trained a from-scratch GPT-2-style model (**___** layers, **___** heads,
> **___** embedding dim, **___** context) on **___** tokens of **___**, on an
> NVIDIA **___**, reaching **___** MFU and **___** tok/s. Val loss went from
> **___** to **___** over **___** steps. HellaSwag accuracy: **___**% (random
> is 25%).

## Solutions

Try each one first.

<details>
<summary>GPT2.forward — the targets/loss TODO</summary>

```python
if targets is not None:
    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
    return logits, loss
```

</details>

<details>
<summary>train.py: lr_at (TODO 1)</summary>

```python
def lr_at(step, args):
    if step < args.warmup_steps:
        return args.lr * (step + 1) / args.warmup_steps
    if step >= args.max_steps:
        return args.lr * args.min_lr_frac
    progress = (step - args.warmup_steps) / (args.max_steps - args.warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))  # 1 -> 0
    floor = args.min_lr_frac
    return args.lr * (floor + (1 - floor) * coeff)
```

(`train.py` needs `import math` for this.)

</details>

<details>
<summary>train.py: train_step (TODO 2)</summary>

```python
def train_step(model, optimizer, scaler, batches, amp_dtype, device, args):
    total_loss = 0.0
    for x, y in batches:
        with torch.autocast(device_type=device.type, dtype=amp_dtype):
            _, loss = model(x, targets=y)
        loss = loss / len(batches)
        total_loss += loss.item()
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
    return total_loss
```

</details>

<details>
<summary>train.py: make_optimizer (TODO 3)</summary>

```python
def make_optimizer(model, args):
    decay, no_decay = [], []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        (decay if p.dim() >= 2 else no_decay).append(p)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95),
    )
```

</details>
