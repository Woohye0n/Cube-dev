"""CUDA-graph decode for the GRPO sampler (grpo.py --graph-decode, opt-in; the generate() path is unchanged).

generate() spends ~27 ms per token on a group of 8 rows, nearly all of it launching the ~800 small kernels of one
decode step from Python (the GPU work is a few ms). GraphDecoder keeps generate() for the prompt -- the same
prefill, 3D positions and first draw, into a StaticCache -- and then replays ONE captured CUDA graph per token:
embedding -> text decoder -> lm_head -> draw -> output buffers.

What the graph reproduces from generate():
  * positions: generate() continues each of its 4 position rows (text, t, h, w) by +1 per token, so the token at
    cache index c has text position c and M-RoPE position c + rope_delta (Qwen3_5Model.rope_deltas, set by the
    prefill);
  * attention: the static cache has L slots; a bool mask [G, 1, 1, L] admits the filled prefix and gains one
    column per token inside the graph (each StaticLayer writes at its own device counter). attn "gqa" scores the
    8 KV heads directly (fp32 scores and softmax, bf16 P @ V with fp32 accumulation); attn "sdpa" = transformers'
    own path, which repeats K / V 4x whenever a mask is given;
  * draw: torch.multinomial's one-sample algorithm, argmax(p / Exp(1)) on the fp32 softmax of logits / T, i.e.
    generate()'s distribution (top_k 0, top_p 1, min_p None, no penalty: no logits processor acts); a row that has
    emitted a stop token gets pad_id from then on, as generate() pads finished rows;
  * weights: MergedSampler rewrites the merged LoRA weights into the same bf16 buffers at every step and the frozen
    weights never move, so a graph captured once per cache length stays valid for every later prompt.

Qwen3.5 (octo3d.build_qwen35_3d): 8 of its 32 layers are full
attention, 24 Gated DeltaNet. transformers' StaticCache builds a StaticLayer (KV, cumulative_length) for each attention layer
and a LinearAttentionLayer for each DeltaNet layer, whose conv / recurrent states have fixed shapes and are updated by
copy_ (static addresses), so the same graph works: the attention layers as above (the mask goes in as the text model's
per-layer-type dict, the DeltaNet layers get None: no padding in a group), the DeltaNet layers through their own decode
path (conv state rolled in place, FLA's fused recurrent kernel, state copied back). Two things differ from KV slots: a
cache reused for the next prompt resets its DeltaNet layers (has_previous_state off, so the prefill starts from zero
state), and the capture's warm-up steps advance those states irreversibly, so they are saved after the prefill and put
back after the capture.
"""
from __future__ import annotations

import contextlib

import torch
from transformers import StaticCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS


def gqa_decode_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    """Query tokens of one step against the masked static cache, each KV head serving its query group in place
    (no 4x copy of K / V): fp32 scores and probabilities, bf16 P @ V accumulated in fp32."""
    b, hq, lq, d = query.shape
    hkv, n = key.shape[1], key.shape[2]
    g = hq // hkv
    q = query.reshape(b * hkv, g * lq, d)
    s = torch.bmm(q, key.reshape(b * hkv, n, d).transpose(1, 2), out_dtype=torch.float32)
    s = (s.view(b, hkv, g * lq, n) * scaling).masked_fill(~attention_mask, float("-inf"))
    p = torch.softmax(s, dim=-1).to(value.dtype).view(b * hkv, g * lq, n)
    o = torch.bmm(p, value.reshape(b * hkv, n, d), out_dtype=torch.float32).to(query.dtype)
    return o.view(b, hq, lq, d).transpose(1, 2).contiguous(), None


class GraphDecoder:
    """generate() for one group (G rows of one prompt) with every token after the first drawn by a CUDA graph."""

    def __init__(self, model, group_size: int, max_new_tokens: int, stops, pad_id: int, temperature: float = 1.0,
                 attn: str = "gqa", bucket: int = 512, check_every: int = 16, max_graphs: int = 4,
                 debug: bool = False):
        if attn not in ("gqa", "sdpa"):
            raise ValueError(f"attn {attn!r}")
        self.model = model
        self.text = next(m for m in model.modules() if type(m).__name__ == "Qwen3_5TextModel")
        self.base = next(m for m in model.modules() if type(m).__name__ == "Qwen3_5Model")
        # Qwen3.5: DeltaNet layers (no KV slots) beside the attention layers; the mask then goes in per layer type
        self.hybrid = "linear_attention" in (getattr(self.text.config, "layer_types", None) or ())
        self.lm_head = model.get_output_embeddings()
        self.attn_key = self.text.config._attn_implementation
        if attn == "gqa" and self.attn_key != "sdpa":
            raise ValueError(f"attn 'gqa' replaces the model's sdpa attention, the model uses {self.attn_key!r}")
        self.attn, self.G, self.N, self.T = attn, int(group_size), int(max_new_tokens), float(temperature)
        self.bucket, self.check_every, self.max_graphs = int(bucket), int(check_every), int(max_graphs)
        dev = self.lm_head.weight.device
        self.tok = torch.zeros(self.G, 1, dtype=torch.long, device=dev)
        self.delta4 = torch.zeros(4, self.G, 1, dtype=torch.long, device=dev)   # [0, d, d, d] per row
        self.finished = torch.zeros(self.G, dtype=torch.bool, device=dev)
        self.step = torch.zeros((), dtype=torch.long, device=dev)                # next slot of the out buffers
        self.out_tok = torch.zeros(self.G, self.N, dtype=torch.long, device=dev)
        self.out_lp = torch.zeros(self.G, self.N, dtype=torch.float32, device=dev)
        self.stops_t = torch.tensor(sorted(int(s) for s in stops), device=dev)
        self.pad_t = torch.tensor(int(pad_id), device=dev)
        # tests: the graphs also copy every step's logits here (captured in, so set at construction)
        self.debug_logits = (torch.zeros(self.G, self.lm_head.weight.shape[0], device=dev) if debug else None)
        self.states: dict[int, dict] = {}                              # cache length -> cache, mask, graph
        self.capture_s: dict[int, float] = {}
        self.captures = 0                                              # graphs captured so far (LRU refills too)

    # ------------------------------------------------------------------------------------------------ internals
    @contextlib.contextmanager
    def _attention(self):
        if self.attn != "gqa":
            yield
            return
        had = "sdpa" in ALL_ATTENTION_FUNCTIONS._local_mapping
        prev = ALL_ATTENTION_FUNCTIONS._local_mapping.get("sdpa")
        ALL_ATTENTION_FUNCTIONS["sdpa"] = gqa_decode_attention
        try:
            yield
        finally:
            if had:
                ALL_ATTENTION_FUNCTIONS["sdpa"] = prev
            else:
                del ALL_ATTENTION_FUNCTIONS["sdpa"]

    def _state(self, n: int) -> dict:
        st = self.states.pop(n, None)
        if st is None:
            while len(self.states) >= self.max_graphs:                 # least recently used first
                self.states.pop(next(iter(self.states)))
            st = {"cache": StaticCache(config=self.model.config, max_cache_len=n), "graph": None, "cur": None,
                  "mask": torch.zeros(self.G, 1, 1, n, dtype=torch.bool, device=self.tok.device)}
        self.states[n] = st                                            # most recently used last
        return st

    @staticmethod
    def _kv(st) -> list:
        """The cache's attention layers (KV slots; Qwen3.5: 8 of 32)."""
        return [layer for layer in st["cache"].layers if hasattr(layer, "cumulative_length")]

    @staticmethod
    def _lin(st) -> list:
        """The cache's DeltaNet layers."""
        return [layer for layer in st["cache"].layers if hasattr(layer, "recurrent_states")]

    def _set(self, st, n_prompt: int, t0: torch.Tensor) -> None:
        """Decode state right after the prefill: n_prompt cache slots filled, t0 the next input token."""
        for layer in self._kv(st):
            layer.cumulative_length.fill_(n_prompt)
        st["mask"].zero_()
        st["mask"][..., :n_prompt] = True
        self.tok[:, 0] = t0
        self.finished.copy_(torch.isin(t0, self.stops_t))
        self.step.zero_()

    def _decode_step(self, st) -> None:
        cur = st["cur"]                                                # cache index of the input token
        st["mask"].index_fill_(3, cur.view(1), True)
        mask = {"full_attention": st["mask"], "linear_attention": None} if self.hybrid else st["mask"]
        h = self.text(inputs_embeds=self.text.embed_tokens(self.tok), attention_mask=mask,
                      position_ids=cur.view(1, 1, 1) + self.delta4, past_key_values=st["cache"],
                      use_cache=True).last_hidden_state
        logits = self.lm_head(h[:, -1]).float()
        if self.T != 1.0:
            logits = logits / self.T
        if self.debug_logits is not None:
            self.debug_logits.copy_(logits)
        probs = torch.softmax(logits, dim=-1)
        nxt = (probs / torch.empty_like(probs).exponential_()).argmax(-1)   # = torch.multinomial(probs, 1)
        nxt = torch.where(self.finished, self.pad_t, nxt)
        idx = self.step.view(1)
        self.out_tok.index_copy_(1, idx, nxt[:, None])
        self.out_lp.index_copy_(1, idx, torch.log_softmax(logits, dim=-1).gather(-1, nxt[:, None]))
        self.finished |= torch.isin(nxt, self.stops_t)
        self.tok.copy_(nxt[:, None])
        self.step.add_(1)

    def _capture(self, st) -> None:
        import time
        t = time.time()
        graph = torch.cuda.CUDAGraph()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with self._attention(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            with torch.cuda.stream(side):                              # warm-up: lazy inits, cuBLAS workspaces
                for _ in range(2):
                    self._decode_step(st)
            torch.cuda.current_stream().wait_stream(side)
            # thread_local: other threads (NCCL watchdog, pin-memory) may call CUDA during the capture
            with torch.cuda.graph(graph, capture_error_mode="thread_local"):
                self._decode_step(st)
        torch.cuda.synchronize()
        st["graph"] = graph
        self.capture_s[st["mask"].shape[-1]] = time.time() - t
        self.captures += 1

    # ------------------------------------------------------------------------------------------------- public
    def cache_len(self, n_prompt: int) -> int:
        return -(-(n_prompt + self.N) // self.bucket) * self.bucket

    @torch.no_grad()
    def generate(self, inp: dict, gen_kwargs: dict, want_logprobs: bool = False, forced=None):
        """inp / gen_kwargs as for model.generate() in sample_group (minus max_new_tokens) -> (G x n completion
        tokens, generation log-probs G x n or None); finished rows are padded with pad_id. Run it inside the same
        autocast + MergedSampler as generate(). `forced` [G, k] (tests): feed these tokens instead of the draws
        and return the logits of every step (needs debug=True)."""
        if forced is not None and self.debug_logits is None:
            raise ValueError("forced tokens need GraphDecoder(debug=True)")
        n_prompt = int(inp["input_ids"].shape[1])
        st = self._state(self.cache_len(n_prompt))
        if st["cur"] is not None:
            for layer in self._kv(st):                                 # same tensors, refilled from slot 0
                layer.cumulative_length.zero_()
            for layer in self._lin(st):                                # zero state, has_previous_state off: the
                layer.reset()                                          # prefill starts the DeltaNet states afresh
        out = self.model.generate(**inp, **gen_kwargs, max_new_tokens=1, past_key_values=st["cache"],
                                  return_dict_in_generate=True, output_scores=want_logprobs or forced is not None,
                                  disable_compile=True)
        t0 = out.sequences[:, n_prompt].clone()
        if st["cur"] is None:
            st["cur"] = self._kv(st)[0].cumulative_length               # created by the prefill (lazy init)
        filled = {int(layer.cumulative_length) for layer in self._kv(st)}
        if filled != {n_prompt}:
            raise RuntimeError(f"prefill filled {sorted(filled)} cache slots, expected {n_prompt}")
        if not all(layer.has_previous_state[0] for layer in self._lin(st)):
            raise RuntimeError("prefill left a DeltaNet layer without its state")
        d = self.base.rope_deltas.reshape(-1).to(self.delta4.device)
        if d.numel() not in (1, self.G):
            raise RuntimeError(f"rope_deltas has {d.numel()} entries for {self.G} rows")
        self.delta4.zero_()
        self.delta4[1:, :, 0] = d.expand(self.G)
        if forced is not None:
            t0 = forced[:, 0].clone()
        if st["graph"] is None:
            saved = [(layer.conv_states[0].clone(), layer.recurrent_states[0].clone()) for layer in self._lin(st)]
            self._set(st, n_prompt, t0)
            self._capture(st)                                          # its warm-up steps moved the state on
            for layer, (conv, rec) in zip(self._lin(st), saved):       # KV slots are rewound by _set; DeltaNet
                layer.conv_states[0].copy_(conv)                       # states go back to the prefill's (same
                layer.recurrent_states[0].copy_(rec)                   # addresses: the graph reads these)
            del saved
        self._set(st, n_prompt, t0)
        lp0 = None
        if want_logprobs:
            lp0 = out.scores[0].float().log_softmax(-1).gather(-1, out.sequences[:, n_prompt, None])[:, 0]
        if forced is not None:                                         # teacher forcing: logits per step
            logs = [out.scores[0].float()]
            for k in range(1, forced.shape[1]):
                st["graph"].replay()
                logs.append(self.debug_logits.clone())
                self.tok[:, 0] = forced[:, k]
            return torch.stack(logs, 1)                                # [G, k, V]
        n = 0
        while n < self.N - 1 and not (n == 0 and bool(self.finished.all())):
            st["graph"].replay()
            n += 1
            if n % self.check_every == 0 and bool(self.finished.all()):
                break
        comps = torch.cat([t0[:, None], self.out_tok[:, :n]], 1)
        lps = torch.cat([lp0[:, None], self.out_lp[:, :n]], 1) if want_logprobs else None
        return comps, lps
