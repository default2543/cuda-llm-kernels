# GPT-2 end to end, in plain PyTorch

**Done when:** `check.py` prints `PASS` for both checks, and `bench_gpt2.py` has written `bench/gpt2_latency.png`.

You write the four `forward` methods in `gpt2/model.py`. Weight loading, generation, the check and the benchmark are already there. This is the model your CUDA kernels plug into later, so its speed is the baseline they have to beat.

---

## 1. The structure

GPT-2 takes token ids and returns, for every position, a score for each of the 50257 tokens that could come next.

```
ids ─► token embedding + position embedding
        │
        ▼
     ┌─ block × 12 ─────────────────────────┐
     │  x ── LayerNorm ── attention ──► add │
     │  x ── LayerNorm ── MLP ────────► add │
     └──────────────────────────────────────┘
        │
        ▼
     LayerNorm (ln_f) ─► lm_head ─► logits
```

- **Pre-LN:** the LayerNorm sits inside each branch, before the sub-layer. The main path is only ever added to.
- **Attention** is the only part where tokens look at each other. It is *causal*: a token sees itself and earlier tokens, never later ones.
- **MLP** works on each token separately: widen 4×, apply GELU, narrow back.
- **Tied head:** `lm_head` and the token embedding `wte` are the same 50257 × 768 matrix. It turns ids into vectors on the way in and scores vectors against every token on the way out.

`B` = batch, `T` = tokens in this call, `P` = tokens already cached, 12 heads of 64.

| Step | Output shape | Weights | Parameters |
| --- | --- | --- | --- |
| `idx` | (B, T) | | |
| token embedding `wte` | (B, T, 768) | 50257 × 768 | 38.6 M |
| position embedding `wpe` | (T, 768) | 1024 × 768 | 0.8 M |
| sum | (B, T, 768) | | |
| **each block:** `ln_1` | (B, T, 768) | 768 + 768 | 1.5 K |
| `c_attn` | (B, T, 2304) | 768 → 2304 | 1.77 M |
| q | (B, 12, T, 64) | | |
| k, v (with the past) | (B, 12, P+T, 64) | | |
| scores | (B, 12, T, P+T) | | |
| weighted values, heads merged | (B, T, 768) | | |
| `attn.c_proj`, then add | (B, T, 768) | 768 → 768 | 0.59 M |
| `ln_2` | (B, T, 768) | 768 + 768 | 1.5 K |
| `mlp.c_fc` + GELU | (B, T, 3072) | 768 → 3072 | 2.36 M |
| `mlp.c_proj`, then add | (B, T, 768) | 3072 → 768 | 2.36 M |
| **after 12 blocks:** `ln_f` | (B, T, 768) | 768 + 768 | 1.5 K |
| `lm_head` | (B, T, 50257) | tied to `wte` | 0 |
| **total** | | | **124.4 M** |

One thing `from_hf` handles for you: Hugging Face stores the attention and MLP weights in a layer called `Conv1D`, as `[in, out]`. `nn.Linear` stores `[out, in]`. Loading them without a transpose fails on the shapes for `c_attn` and `c_fc`, but the square `c_proj` would load silently and give garbage.

## 2. The KV cache

To produce the next token, attention needs the new token's **query**, and the **keys and values** of every token so far. A token's key and value depend only on that token and the ones before it, so they never change once computed. The cache stores them: for each of the 12 blocks, `k` and `v`, each (B, 12, P, 64). Queries are used once and thrown away.

- **Without the cache**, every step runs the whole sequence through the model again.
- **With the cache**, the prompt runs once (the *prefill*), then each step runs one token.

**The position offset.** With a cache, the `T` queries you have now are not at the start of the sequence. Query 0 is really token number `P`. Keys are numbered from 0 (they include the past), so the score matrix is no longer square: (T, P+T). A mask built as if query 0 were token 0 would hide the past from the new token. The position embeddings have the same problem, which is what `start_pos` is for.

This bug is quiet. The prefill looks right, and only the tokens after it go wrong.

## 3. Why the two latency curves look different

**No cache.** At position `n`, the model processes all `n` tokens. The linear layers cost grows with `n`, and the attention scores grow with `n²`. So each token is slower than the one before.

**Cache.** Each step processes one token. Only the attention over past keys and values grows, and only linearly. At 288 tokens the cache is about 21 MB, small next to the weights, so the line is nearly flat.

**Cached decode is memory-bound.** To make one token, the GPU reads every block's weights and the whole of `wte` (for `lm_head`): about 124 M floats, or 495 MB. Each weight is used for one multiply and one add, then not again until the next token.

| | Value |
| --- | --- |
| Work per token | ~0.25 GFLOP |
| Data per token | ~0.5 GB |
| Flops per byte | ~0.5 |
| T4 peak compute / peak bandwidth | 8.1 TFLOP/s / 320 GB/s = ~25 flops per byte |
| Time if only compute mattered | ~0.03 ms |
| Time if only bandwidth mattered | ~1.5 ms |

The bandwidth number is about 50 times bigger, so memory sets the floor: roughly 650 tokens/s on a T4 at batch 1. Plain PyTorch will be well short of that, because at batch 1 the cost of launching many small ops from Python is large too. Closing that gap is what the rest of the project is about.

## 4. The TODOs

Work in this order. The file imports with the stubs in place, and `check.py` tells you which method is still missing.

1. `CausalSelfAttention.forward` (TODO 1 to 4)
2. `MLP.forward`
3. `Block.forward`
4. `GPT2.forward`

## 5. Make a prediction

Write your answers down before you run the benchmark.

1. How many times faster will the cache be over 256 tokens? Count the tokens each mode pushes through the model in total.
2. Will the no-cache line look like a straight line, a curve, or flat at first and then rising? Why might a GPU hide the growth at small `n`?
3. How many ms per token do you expect with the cache, compared with the 1.5 ms floor?
4. The first point of the KV-cache line is different from the rest. In which direction, and why?
5. If you doubled the batch size, would cached tokens/s (summed over the batch) double, stay the same, or land in between?

## 6. Run it in Colab

Commit and push from your laptop first. Then, in Colab with a T4 GPU:

```
%cd /content
!git clone <your repo url>      # or: %cd cuda-llm-kernels && git pull
%cd /content/cuda-llm-kernels
!pip install -q -r requirements.txt
!python gpt2/check.py
!python bench/bench_gpt2.py
```

The first run downloads the GPT-2 weights (about 0.5 GB). Show the chart with:

```
from IPython.display import Image
Image("bench/gpt2_latency.png")
```

The CSV and PNG live on the Colab machine. Download them and commit them before the session ends.

| What you see | Where to look |
| --- | --- |
| `not implemented yet` | A stub is still raising |
| Logits check fails by a little (around 0.01 to 1) | Which GELU you used |
| Logits check fails by a lot | Head reshape, mask, scaling, or a residual |
| Logits pass, no-cache matches, KV cache differs | The mask with `P > 0`, or `start_pos` |

## Resume

Fill this in with numbers from your own run.

> Implemented GPT-2 small (124M) inference from scratch in PyTorch, including multi-head causal attention and a KV cache, with greedy output token-for-token identical to Hugging Face. The KV cache raised decode throughput **___×** (**___** to **___ tokens/s**) on an NVIDIA **___**, batch 1, 256 tokens.

## Solutions

Try each one first.

<details>
<summary>CausalSelfAttention.forward</summary>

```python
def forward(self, x, kv_cache=None):
    B, T, C = x.shape

    # TODO 1
    q, k, v = self.c_attn(x).split(self.n_embd, dim=2)          # (B, T, C) each
    q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)  # (B, H, T, D)
    k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)  # (B, H, T, D)
    v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)  # (B, H, T, D)

    # TODO 2
    if kv_cache is not None:
        past_k, past_v = kv_cache                                # (B, H, P, D)
        k = torch.cat([past_k, k], dim=2)                        # (B, H, P+T, D)
        v = torch.cat([past_v, v], dim=2)                        # (B, H, P+T, D)

    # TODO 3
    total = k.shape[2]                                           # P + T
    past = total - T                                             # P
    scores = q @ k.transpose(-2, -1) / self.head_dim ** 0.5      # (B, H, T, P+T)
    query_pos = torch.arange(past, total, device=x.device)       # (T,)
    key_pos = torch.arange(total, device=x.device)               # (P+T,)
    mask = key_pos[None, :] <= query_pos[:, None]                # (T, P+T), True = may look
    scores = scores.masked_fill(~mask, float("-inf"))

    # TODO 4
    weights = F.softmax(scores, dim=-1)                          # (B, H, T, P+T)
    y = weights @ v                                              # (B, H, T, D)
    y = y.transpose(1, 2).reshape(B, T, C)                       # (B, T, C)
    return self.c_proj(y), (k, v)
```

</details>

<details>
<summary>MLP.forward</summary>

```python
def forward(self, x):
    x = self.c_fc(x)                        # (B, T, 4C)
    x = F.gelu(x, approximate="tanh")       # (B, T, 4C)
    return self.c_proj(x)                   # (B, T, C)
```

</details>

<details>
<summary>Block.forward</summary>

```python
def forward(self, x, kv_cache=None):
    a, new_cache = self.attn(self.ln_1(x), kv_cache)  # (B, T, C)
    x = x + a                                         # (B, T, C)
    x = x + self.mlp(self.ln_2(x))                    # (B, T, C)
    return x, new_cache
```

</details>

<details>
<summary>GPT2.forward</summary>

```python
def forward(self, idx, kv_caches=None, start_pos=0):
    B, T = idx.shape
    if kv_caches is None:
        kv_caches = [None] * len(self.h)
    pos = torch.arange(start_pos, start_pos + T, device=idx.device)  # (T,)
    x = self.wte(idx) + self.wpe(pos)                                # (B, T, C)

    new_caches = []
    for block, cache in zip(self.h, kv_caches):
        x, new_cache = block(x, cache)                               # (B, T, C)
        new_caches.append(new_cache)

    x = self.ln_f(x)                                                 # (B, T, C)
    return self.lm_head(x), new_caches                               # (B, T, V)
```

</details>
