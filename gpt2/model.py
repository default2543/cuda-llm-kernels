"""GPT-2 small in plain PyTorch. See days/day-gpt2.md.

Includes the forward pass, KV caching, and Hugging Face weight loading.

Shape names: B = batch, T = tokens fed in this call, P = tokens already in the
KV cache (0 if there is no cache), C = n_embd = 768, H = n_head = 12,
D = head_dim = C / H = 64, V = vocab_size.
"""

from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPT2Config:
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    vocab_size: int = 50257
    n_positions: int = 1024


class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPT2Config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        # q, k and v come out of one matrix, stacked in that order.
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)

    def forward(self, x, kv_cache=None):
        """x: (B, T, C). kv_cache: None, or (past_k, past_v), each (B, H, P, D).

        Returns (y, new_cache): y is (B, T, C) and new_cache is (k, v), each
        (B, H, P + T, D). Return the cache even when kv_cache is None, since
        that is how the prompt prefill creates it.
        """
        # TODO 1: get q, k and v, each split into heads.
        #   c_attn output:      (B, T, 3C)
        #   q, k, v:            (B, T, C) each
        #   after heads:        (B, H, T, D) each
        #   Is splitting C into (H, D) the same as reshaping straight to (B, H, T, D)?

        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        # TODO 2: add the past to k and v, if there is one.
        #   past_k, past_v:     (B, H, P, D)
        #   k, v:               (B, H, P + T, D)
        #   q:                  (B, H, T, D)       why does q not need a past?

        if kv_cache is not None:
            pastK, pastV = kv_cache
            k = torch.cat([pastK,k], dim = 2)
            v = torch.cat([pastV,v], dim = 2)
            
        # TODO 3: score every query against every key, scale, and mask.
        #   scores:             (B, H, T, P + T)
        #   The original Transformer paper says what to scale by, and why.
        #   mask:               (T, P + T)
        #   Which keys may each new query see? Draw it for P = 3, T = 2, then
        #   check that your mask still works when P = 0.

        P = k.shape[2] - T

        query_positions = torch.arange(P, P + T, device=q.device)
        key_positions = torch.arange(0, P + T, device=q.device)

        query_positions = query_positions.unsqueeze(1)
        key_positions = key_positions.unsqueeze(0)

        mask = key_positions <= query_positions

        mul1 = q @ k.transpose(-2, -1)
        mul1 = mul1 / math.sqrt(self.head_dim)
        mul1 = mul1.masked_fill(~mask, float("-inf"))

        # TODO 4: turn scores into weights, mix the values, merge the heads.
        #   weights:            (B, H, T, P + T)
        #   weights with v:     (B, H, T, D)
        #   heads merged:       (B, T, C)
        #   y after c_proj:     (B, T, C)

        weights = F.softmax(mul1, dim=-1)  # (B, H, T, P + T)

        res = weights @ v                  # (B, H, T, D)

        res = res.transpose(1, 2)          # (B, T, H, D)
        res = res.contiguous().view(B, T, C)  # (B, T, C)

        y = self.c_proj(res)               # (B, T, C)
        return y, (k, v)

class MLP(nn.Module):
    def __init__(self, config: GPT2Config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)

    def forward(self, x):
        """x: (B, T, C) -> (B, T, C)"""
        # TODO: expand, apply the nonlinearity, project back.
        #   after c_fc:         (B, T, 4C)
        #   after GELU:         (B, T, 4C)
        #   after c_proj:       (B, T, C)
        #   There is more than one GELU. Which one was GPT-2 trained with? Look
        #   at activation_function in the Hugging Face config, then at the
        #   arguments of F.gelu.
        layer = self.c_fc(x)
        gelu = F.gelu(layer, approximate="tanh")
        output = self.c_proj(gelu)

        return output



class Block(nn.Module):
    def __init__(self, config: GPT2Config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x, kv_cache=None):
        """x: (B, T, C) -> ((B, T, C), new_cache)"""
        # TODO: two sub-layers, each with a LayerNorm and a residual connection.
        #   attention branch:   (B, T, C)    plus the new cache
        #   x after branch 1:   (B, T, C)
        #   MLP branch:         (B, T, C)
        #   x after branch 2:   (B, T, C)
        #   GPT-2 is "pre-LN". What does that say about what goes into each
        #   sub-layer, and about what gets added back to what?

        normalized = self.ln_1(x)
        postAttn, newCache = self.attn(normalized,kv_cache)
        x = x + postAttn
        normalized2 = self.ln_2(x)
        x = x + self.mlp(normalized2)

        return (x,newCache)
        


class GPT2(nn.Module):
    def __init__(self, config: GPT2Config):
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.n_positions, config.n_embd)
        self.h = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight  # tied: one tensor, two uses

    def forward(self, idx, kv_caches=None, start_pos=0, targets=None):
        """idx: (B, T) token ids. kv_caches: None, or a list with one cache per block.

        start_pos is the position of idx[:, 0] in the whole sequence.
        Returns (logits, new_caches): logits is (B, T, V) and new_caches is a
        list of n_layer (k, v) pairs.

        If targets is (B, T) next-token ids, kv_caches and start_pos are
        ignored, and the return is (logits, loss) instead.
        """
        # TODO: embed, run the blocks, finish with ln_f and lm_head.
        #   token embeddings:     (B, T, C)
        #   positions:            (T,)          what is the first one?
        #   position embeddings:  (T, C)
        #   sum of the two:       (B, T, C)
        #   after each block:     (B, T, C)     each block has its own cache,
        #                                       going in and coming out
        #   after ln_f:           (B, T, C)
        #   logits:               (B, T, V)
        B, T = idx.shape

        token_embeddings = self.wte(idx)  # (B, T, C)

        # Position embeddings
        positions = torch.arange(start_pos, start_pos + T, device=idx.device)
        position_embeddings = self.wpe(positions)  # (T, C)

        # Combine embeddings
        x = token_embeddings + position_embeddings  # (B, T, C)

        # Run transformer blocks
        new_caches = []

        for i, block in enumerate(self.h):
            cache = kv_caches[i] if kv_caches is not None else None

            x, new_cache = block(x, cache)
            new_caches.append(new_cache)

        # Final layer normalization
        x = self.ln_f(x)  # (B, T, C)

        # Project to vocabulary
        logits = self.lm_head(x)  # (B, T, V)

        # TODO: training path. If targets is given, return (logits, loss)
        #   instead of (logits, new_caches) -- no KV cache is used here.
        #   logits:    (B, T, V)
        #   targets:   (B, T)     targets[b, t] is the token that should
        #                         follow position t
        #   F.cross_entropy wants a 2-D input (N, V) and a 1-D target (N,).
        #   Which call merges the first two dimensions of a tensor into one,
        #   and does the tensor need to be contiguous first?
        if targets is not None:
            temp = logits.flatten(0,1)
            targets = targets.flatten(0,1)

            loss = F.cross_entropy(temp,targets)

            return (logits, loss)


        return logits, new_caches

    @classmethod
    def from_config(cls, config: GPT2Config):
        """Build a fresh GPT2 for training from scratch, with GPT-2's own init scheme.

        Linear and Embedding weights: normal(mean=0, std=0.02). That is the
        scale GPT-2's authors found kept activations well-behaved through
        many stacked blocks at the start of training -- small enough that
        nothing saturates or blows up before the model has learned anything.

        The last Linear in each sub-layer (attn.c_proj and mlp.c_proj) gets
        an extra 1 / sqrt(2 * n_layer) factor on top of that. Every block
        adds two deltas onto the residual stream (attention's output, then
        the MLP's); if each delta kept the full 0.02 scale, the stream's
        variance would grow a little with every block added, and that growth
        compounds across all n_layer blocks by the time it reaches the top.
        Shrinking just these two outputs (the ones that write back into the
        residual stream) keeps that stream's variance roughly independent of
        depth -- the same fix GPT-2's and GPT-3's original code uses.

        LayerNorm starts at the identity: weight 1, bias 0.
        """
        model = cls(config)
        residual_std = 0.02 * (2 * config.n_layer) ** -0.5
        for name, module in model.named_modules():
            if name == "lm_head":
                continue  # tied to wte.weight, initialized below as an Embedding
            if isinstance(module, nn.Linear):
                std = residual_std if name.endswith(("attn.c_proj", "mlp.c_proj")) else 0.02
                nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        return model

    @classmethod
    def from_hf(cls, source="gpt2"):
        """Build a GPT2 holding Hugging Face's weights.

        source is a model name (downloaded on first use) or an already loaded
        GPT2LMHeadModel. The result is on the CPU, in eval mode.
        """
        from transformers import GPT2LMHeadModel

        if isinstance(source, str):
            source = GPT2LMHeadModel.from_pretrained(source)
        hf_cfg = source.config
        config = GPT2Config(
            n_layer=hf_cfg.n_layer,
            n_head=hf_cfg.n_head,
            n_embd=hf_cfg.n_embd,
            vocab_size=hf_cfg.vocab_size,
            n_positions=hf_cfg.n_positions,
        )
        model = cls(config)

        hf_state = source.state_dict()
        params = dict(model.named_parameters())  # the tied weight appears once, as wte
        loaded = set()

        # HF uses Conv1D for these, which stores weight as [in, out].
        # nn.Linear wants [out, in], so they are transposed.
        conv1d = ("c_attn.weight", "c_proj.weight", "c_fc.weight")

        with torch.no_grad():
            for hf_name, tensor in hf_state.items():
                if hf_name == "lm_head.weight":
                    assert torch.equal(tensor, hf_state["transformer.wte.weight"]), \
                        "HF lm_head is not tied to wte"
                    continue
                if hf_name.endswith((".attn.bias", ".attn.masked_bias")):
                    continue  # mask buffers saved by older transformers versions
                name = hf_name.removeprefix("transformer.")
                assert name in params, f"unexpected HF weight: {hf_name}"
                if name.endswith(conv1d):
                    tensor = tensor.t()
                assert params[name].shape == tensor.shape, \
                    f"{name}: shape {tuple(params[name].shape)} vs HF {tuple(tensor.shape)}"
                params[name].copy_(tensor)
                loaded.add(name)

        missing = set(params) - loaded
        assert not missing, f"parameters never loaded: {sorted(missing)}"
        return model.eval()
