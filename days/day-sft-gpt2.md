# Instruction tuning (SFT) on top of a pretrained checkpoint

**Done when:** `train_sft.py` runs for the full `--max_steps` starting from a
`gpt2/train.py` checkpoint, val loss decreases, and the periodic samples show
the model actually responding to the instruction (not just continuing it as
if it were more TinyStories text) — on Alpaca, with this small a model, don't
expect polished answers, just a visible shift in *behavior*: stopping at a
sensible point instead of rambling on, and addressing the instruction instead
of ignoring it.

You write two pieces: `gpt2/prepare_sft_data.py`'s `make_example` (turn one
Alpaca row into tokens, with a prompt/response split recorded) and
`gpt2/train_sft.py`'s `get_sft_batch` (turn a handful of those examples into
a padded, loss-masked training batch). Everything else — the optimizer, the
LR schedule, mixed precision, checkpointing, resuming — is imported straight
from `gpt2/train.py`, unchanged.

---

## 1. Why SFT isn't just "more pretraining"

Pretraining (`gpt2/train.py`) trains on every token of plain text: given
everything so far, predict the next token, everywhere. There's no notion of
"instruction" vs "response" — a document is just a document.

SFT reuses that exact mechanism (next-token prediction, cross-entropy loss)
but on a different *shape* of data: pairs of (instruction, response), and —
this is the part that makes it SFT rather than "pretraining on a weirder
corpus" — a loss computed **only on the response**. The instruction is still
part of the input (the model needs to read it to produce a good response),
it just isn't a *target*: getting the instruction's own tokens "right" was
never the goal, so the gradient shouldn't push weights around to improve a
score nobody cares about. It would also be the wrong signal to learn from —
the instruction is given, not generated, so training the model to predict
it is training it to predict *someone else's writing style*, not to answer
questions.

Two mechanisms make this possible with the model exactly as it already is:

- `F.cross_entropy`'s default `ignore_index` is `-100`. Any target position
  set to `-100` contributes nothing to the loss or its gradient, and isn't
  counted in the mean either. `gpt2/model.py`'s training path
  (`F.cross_entropy(logits, targets)`) already relies on this default —
  nothing there needs to change for SFT.
- Examples have different lengths, but a batch needs one tensor. Padding the
  short ones out to the batch's longest length is the standard fix — and
  conveniently, pad targets are *also* just set to `-100`.

## 2. The `prepare_sft_data.py` TODO: `make_example`

Each Alpaca row is `{"instruction": ..., "input": ..., "output": ...}`.
`build_prompt` is already written: it picks the right template (with or
without an `input` field) and fills it in. Your job is to turn that prompt,
plus `example["output"]`, into one flat list of token ids plus the one
number (`prompt_len`) that tells `train_sft.py` where the response starts.

The response needs an end-of-text token appended after it — without one,
nothing in the training data ever shows the model what "done, stop here"
looks like, and `generate`'s greedy decoding (which has no stopping
condition of its own) would just keep producing tokens from whatever the
model learned to put after a response.

## 3. The `train_sft.py` TODO: `get_sft_batch`

This is the one new piece of machinery SFT needs that pretraining's
`get_batch` didn't: variable-length, loss-masked, padded batching.
Pretraining's `get_batch` could just slice a random fixed-size window out of
one giant token stream — every window is the same length by construction,
and every position is a valid target. Here, every example is a different
length, and part of each one (the prompt) must *not* be a target.

Work it out as: build each example's `(x, y)` pair first — `x` is the input,
`y` the next-token targets, with the prompt's region of `y` overwritten to
`-100` — then pad every `x`/`y` pair in the batch out to the same length
before stacking.

**The padding-mask question.** Padded transformer training almost always
needs an explicit attention mask, so pad positions don't get attended to.
This code doesn't add one — and still gets correct results. Work out why
before you look at the hint in the file: attention here is causal, and
every pad token you add sits *after* every real token in its sequence.
Causal masking already prevents a query at an earlier position from looking
at anything later. Can a real token's attention score ever involve a pad
token, in either direction? What about a pad token attending to another pad
token, or to real tokens before it — does it matter if *that* computation is
nonsense, given where its result ends up?

## 4. Why a fresh optimizer, not a resumed one

`train_sft.py`'s "first run" branch loads only `pre_ckpt["model"]` — the
weights — and builds a brand-new optimizer at step 0, instead of also
restoring `pre_ckpt["optimizer"]` and continuing the step count. SFT is a
new, separate training run that happens to start from pretrained weights,
not a resumption of pretraining itself: it has its own learning rate, its
own schedule, its own notion of "step 0." (Compare this to the *other*
branch, resuming an SFT run that itself got interrupted partway — there,
optimizer state and step count both do carry over, because that really is
the same run picking back up.)

## 5. Running it end to end in Colab

Needs a `gpt2/train.py` checkpoint already sitting in Drive (see
`days/day-train-gpt2.md`).

```
!python gpt2/prepare_sft_data.py
!python gpt2/train_sft.py --init_from /content/drive/MyDrive/gpt2-train/ckpt_4999.pt \
    --out_dir /content/drive/MyDrive/gpt2-sft --compile
!python gpt2/plot_training.py /content/drive/MyDrive/gpt2-sft/log.csv
```

`prepare_sft_data.py` writes `data/sft_train.pt` and `data/sft_val.pt` next
to `data/train.bin`/`val.bin` — run it from the repo root, same as
`prepare_data.py`.

**Resuming after a disconnect** works the same way `train.py`'s does:
re-run the exact same `train_sft.py` command (same `--out_dir`), and it
picks up the highest-numbered `ckpt_<step>.pt` there automatically.

| What you see | Where to look |
| --- | --- |
| `NotImplementedError` from `make_example` / `get_sft_batch` | That TODO isn't filled in yet |
| Most/all Alpaca rows get dropped | `--max-len` is shorter than most prompt+response pairs — raise it, or match it to your `--block_size` |
| Loss looks fine but samples never stop (run on past 60 tokens of nonsense) | `make_example` isn't appending `eot` after the response |
| Val loss much lower than train loss | Usually fine early in a short SFT run — the val set is tiny; don't over-read a few hundred examples |
| Samples read like TinyStories continuations, not answers | Expected for the first steps; if it never shifts, check `prompt_len` is actually masking the prompt (log `y` for one example and look for `-100`s) |

## Resume

Fill this in with numbers from your own run.

> Fine-tuned the **___**-layer, **___**-dim `gpt2/train.py` checkpoint on
> Stanford Alpaca (**___** training examples after filtering to
> `--max-len` **___**) for **___** steps on an NVIDIA **___**. Val loss went
> from **___** to **___**. Before SFT, the model continued an instruction as
> if it were more text; after, it **___**.

## Solutions

Try each one first.

<details>
<summary>prepare_sft_data.py: make_example</summary>

```python
def make_example(example, enc, eot, max_len):
    prompt_ids = enc.encode_ordinary(build_prompt(example))
    response_ids = enc.encode_ordinary(example["output"]) + [eot]
    if len(response_ids) <= 1:  # empty output, nothing but eot
        return None
    ids = prompt_ids + response_ids
    if len(ids) > max_len:
        return None
    return ids, len(prompt_ids)
```

</details>

<details>
<summary>train_sft.py: get_sft_batch</summary>

```python
def get_sft_batch(examples, batch_size, eot, device):
    picks = [examples[i] for i in torch.randint(len(examples), (batch_size,))]
    max_len = max(len(ex["ids"]) for ex in picks) - 1

    xs, ys = [], []
    for ex in picks:
        ids, prompt_len = ex["ids"], ex["prompt_len"]
        x, y = ids[:-1].clone(), ids[1:].clone()
        y[: max(prompt_len - 1, 0)] = -100

        pad = max_len - x.shape[0]
        if pad > 0:
            x = torch.cat([x, torch.full((pad,), eot, dtype=torch.long)])
            y = torch.cat([y, torch.full((pad,), -100, dtype=torch.long)])
        xs.append(x)
        ys.append(y)

    x = torch.stack(xs).to(device)
    y = torch.stack(ys).to(device)
    return x, y
```

The padding-mask question: a real token's causal mask only lets it look at
positions `<=` itself, and every pad token comes *after* every real token in
its sequence — so a real token's attention score can never involve a pad
token as a key. Pad tokens attending to real or other pad tokens, or to each
other, do produce output — it's just output nobody reads: `y` is `-100` at
every pad position, so none of it reaches the loss, and the gradient from a
position that never contributes to the loss is zero everywhere.

</details>
