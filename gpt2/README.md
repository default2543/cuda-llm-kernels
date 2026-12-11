# gpt2/

Milestone 6. GPT-2 small (124M) decode loop with a KV cache, in plain PyTorch
first, then with ops swapped for the kernels in `ext/` one at a time.

Steps:

1. Load weights with `transformers.GPT2LMHeadModel.from_pretrained("gpt2")` and copy them
   into your own module (embeddings, 12 blocks of LayerNorm → attention → LayerNorm → MLP).
2. Write `generate(prompt, n_tokens)` with greedy decoding and a KV cache. Check the output
   text matches Hugging Face's `generate` with `do_sample=False`.
3. Swap one op at a time for your kernel. After every swap, rerun and confirm the text still matches.
4. Benchmark tokens/sec at batch size 1: pure PyTorch vs your kernels. Profile with
   `torch.profiler` to get the time per op.
