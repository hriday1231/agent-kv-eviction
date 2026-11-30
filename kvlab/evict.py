"""Eviction with kvpress policies at an exact number of entries per layer, and the replies after it.
One prefill scores every policy, and each condition's cache is gathered from the full cache
and checked against the cache kvpress itself builds.
"""
from __future__ import annotations

import logging
from contextlib import contextmanager

import torch
from kvpress import (KeyDiffPress, KnormPress, KVzipPress, ObservedAttentionPress,
                     PyramidKVPress, SnapKVPress, StreamingLLMPress, TOVAPress)
from kvpress.presses.base_press import is_prefilling
from kvpress.utils import compute_n_kept, extract_keys_and_values
from transformers import DynamicCache

POLICIES = {
    "streaming_llm": StreamingLLMPress,
    "snapkv": SnapKVPress,
    "h2o": ObservedAttentionPress,       # H2O's accumulated attention, which needs eager attention
    "tova": TOVAPress,
    "knorm": KnormPress,
    "pyramidkv": PyramidKVPress,
    "keydiff": KeyDiffPress,             # kvpress's one-shot form, block-wise in its paper
}


def ratio_for(budget: int, length: int) -> float:
    """The ratio at which kvpress keeps exactly `budget` of `length` entries.

    Scorer presses keep int(length * (1 - ratio)) and PyramidKV keeps round(length * (1 - ratio)),
    and aiming a quarter of an entry past the budget lands both on it exactly."""
    return 1.0 - (budget + 0.25) / length


def make_press(policy: str, budget: int, length: int):
    return POLICIES[policy](compression_ratio=ratio_for(budget, length))


class KeptRecorder:
    """Record, per layer, the [kv_heads, n_kept] original positions a press keeps."""

    def __init__(self, press, seed: int = 0):
        self.kept: dict[int, torch.Tensor] = {}
        self._seed = seed
        original = press.compress

        def compress(module, hidden_states, keys, values, attentions, kwargs):
            k, v = original(module, hidden_states, keys, values, attentions, kwargs)
            self.kept[module.layer_idx] = self._recover(keys[0], k[0])
            return k, v

        press.compress = compress

    def _recover(self, before: torch.Tensor, after: torch.Tensor) -> torch.Tensor:
        """Positions in `before` [H, L, D] of the rows of `after` [H, n, D], verified exactly."""
        g = torch.Generator(device=before.device).manual_seed(self._seed)
        r = torch.randn(before.shape[-1], 1, dtype=torch.float64, device=before.device,
                        generator=g)
        p_in = (before.double() @ r)[..., 0]                      # [H, L]
        p_out = (after.double() @ r)[..., 0]                      # [H, n]
        order = p_in.argsort(dim=-1)
        pos = torch.searchsorted(p_in.gather(-1, order), p_out).clamp(max=before.shape[1] - 1)
        idx = order.gather(-1, pos)
        again = before.gather(1, idx.unsqueeze(-1).expand(-1, -1, before.shape[-1]))
        if not torch.equal(again, after):
            raise RuntimeError("kept-position recovery failed")
        return idx


def survival(kept: dict[int, torch.Tensor], answer_tokens: list[list[int]], length: int) -> dict:
    """Share of the answer kept, averaged over layers and KV heads. An occurrence survives whole
    when every one of its tokens is kept, and the best occurrence counts."""
    whole, any_, frac = [], [], []
    for idx in kept.values():
        mask = torch.zeros(idx.shape[0], length, dtype=torch.bool, device=idx.device)
        mask.scatter_(1, idx, True)
        best_whole = torch.zeros(idx.shape[0], dtype=torch.bool, device=idx.device)
        best_any = torch.zeros_like(best_whole)
        best_frac = torch.zeros(idx.shape[0], device=idx.device)
        for occ in answer_tokens:
            m = mask[:, occ]
            best_whole |= m.all(dim=1)
            best_any |= m.any(dim=1)
            best_frac = torch.maximum(best_frac, m.float().mean(dim=1))
        whole.append(best_whole.float())
        any_.append(best_any.float())
        frac.append(best_frac)
    return {"whole": round(torch.cat(whole).mean().item(), 4),
            "any": round(torch.cat(any_).mean().item(), 4),
            "token_frac": round(torch.cat(frac).mean().item(), 4)}


@torch.no_grad()
def prefill(model, ids: torch.Tensor, press=None, logits_to_keep: int = 0) -> DynamicCache:
    """One forward pass over the context, compressed by `press` if given. logits_to_keep=1 saves
    memory by scoring only the last position, and it leaves the cache unchanged."""
    cache = DynamicCache()
    kw = {"logits_to_keep": logits_to_keep} if logits_to_keep else {}
    if press is None:
        model(ids, past_key_values=cache, use_cache=True, **kw)
    else:
        with press(model):
            model(ids, past_key_values=cache, use_cache=True, **kw)
    return cache


@torch.no_grad()
def answer(model, cache: DynamicCache, prompt_ids: list[int], start_pos: int, stop_ids: set[int],
           max_new: int = 24) -> list[int]:
    """Greedy reply after feeding `prompt_ids` one token at a time from true position start_pos."""
    dev = model.device
    logits = None
    pos = start_pos
    for t in prompt_ids:
        logits = model(torch.tensor([[t]], device=dev), past_key_values=cache, use_cache=True,
                       position_ids=torch.tensor([[pos]], device=dev)).logits[0, -1]
        pos += 1
    out = []
    for _ in range(max_new):
        nxt = int(logits.argmax())
        if nxt in stop_ids:
            break
        out.append(nxt)
        logits = model(torch.tensor([[nxt]], device=dev), past_key_values=cache, use_cache=True,
                       position_ids=torch.tensor([[pos]], device=dev)).logits[0, -1]
        pos += 1
    return out


def slots(cache: DynamicCache) -> int:
    """Total entries held across layers. Bytes = slots x 2 (K and V) x kv_heads x head_dim x 2."""
    return sum(layer.keys.shape[-2] for layer in cache.layers)


# The shared prefix counted once. One prefill scores every policy, and each condition is gathered.

def exempt(press, prefix: int):
    """The same press with the first `prefix` positions always kept, through a score above every
    other one, or as StreamingLLM's sink. The rest compete for the remaining slots as before."""
    if isinstance(press, StreamingLLMPress):
        press.n_sink = prefix
        return press
    score = press.score

    def exempt_score(*args, **kwargs):
        s = score(*args, **kwargs)
        s[..., :prefix] = s.max().item() + 1
        return s

    press.score = exempt_score
    return press


class ScoreAll:
    """Every scorer policy's per-layer scores from one prefill.

    A press compresses each layer after its attention has run over the full context, and no
    later layer reads the compressed cache, so one prefill gives every policy's kept positions."""

    def __init__(self, policies: list[str]):
        self.presses = {p: POLICIES[p]() for p in policies}
        self.scores: dict[str, dict[int, torch.Tensor]] = {p: {} for p in policies}

    def _hook(self, module, input, kwargs, output):
        hidden_states = kwargs["hidden_states"]
        if not is_prefilling(kwargs["cache_position"], hidden_states.shape[1]):
            return output
        keys, values = extract_keys_and_values(kwargs["past_key_values"], module.layer_idx)
        for name, press in self.presses.items():
            self.scores[name][module.layer_idx] = press.score(
                module, hidden_states, keys, values, output[1], kwargs)
        return output

    @contextmanager
    def __call__(self, model):
        lm = model.model
        hooks = []
        try:
            for press in self.presses.values():
                press.post_init_from_model(model)
            for layer in lm.layers:
                layer.self_attn.rotary_emb = lm.rotary_emb
                hooks.append(layer.self_attn.register_forward_hook(self._hook, with_kwargs=True))
            yield self
        finally:
            for h in hooks:
                h.remove()


@torch.no_grad()
def scored_prefill(model, ids: torch.Tensor, policies: list[str]):
    """The full cache and the per-layer scores of every policy except StreamingLLM, whose kept
    positions depend only on the budget."""
    scorer = ScoreAll([p for p in policies if p != "streaming_llm"])
    cache = DynamicCache()
    with scorer(model):
        model(ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
    return cache, scorer.scores


def kept_indices(full: DynamicCache, scores: dict, policy: str, budget: int,
                 prefix: int = 0) -> dict[int, torch.Tensor]:
    """Per layer, the [1, kv_heads, n] positions the press keeps, in the order it keeps them.
    `budget` counts the exempt prefix too, so pass the private budget plus `prefix`."""
    out = {}
    for l, layer in enumerate(full.layers):
        length = layer.keys.shape[-2]
        n_kept = compute_n_kept(length, ratio_for(budget, length))
        if policy == "streaming_llm":
            press = StreamingLLMPress(compression_ratio=ratio_for(budget, length))
            if prefix:
                press.n_sink = prefix
            s = press.score(None, None, layer.keys, None, None, None)
        else:
            s = scores[policy][l]
            if prefix:
                s = s.clone()
                s[..., :prefix] = s.max().item() + 1
        out[l] = s.topk(n_kept, dim=-1).indices
    return out


def gather(full: DynamicCache, idx: dict[int, torch.Tensor]) -> DynamicCache:
    """A new cache holding the entries of `full` at `idx`, as ScorerPress.compress builds it."""
    data = []
    for l, layer in enumerate(full.layers):
        i = idx[l].unsqueeze(-1).expand(-1, -1, -1, layer.keys.shape[-1])
        data.append((layer.keys.gather(2, i).contiguous(), layer.values.gather(2, i).contiguous()))
    return DynamicCache(data)


def verify(model, ids: torch.Tensor, full: DynamicCache, scores: dict, policy: str, budget: int,
           prefix: int = 0) -> None:
    """Fail unless the gathered cache equals, bit for bit, the cache kvpress itself produces."""
    press = make_press(policy, budget, ids.shape[1])
    if prefix:
        press = exempt(press, prefix)
    ref = prefill(model, ids, press, logits_to_keep=1)
    got = gather(full, kept_indices(full, scores, policy, budget, prefix))
    for a, b in zip(ref.layers, got.layers):
        if not (torch.equal(a.keys, b.keys) and torch.equal(a.values, b.values)):
            raise RuntimeError(f"gathered cache differs from kvpress: {policy}, budget {budget}, "
                               f"prefix {prefix}")


def prefix_kept(idx: dict[int, torch.Tensor], prefix: int) -> float:
    """Mean share of the prefix positions kept, over every layer and KV head."""
    counts = torch.stack([(i < prefix).sum(-1).float().mean() for i in idx.values()])
    return round(float(counts.mean()) / prefix, 4)


@torch.no_grad()
def generate(model, cache: DynamicCache, prompt_ids: list[int], start_pos: int,
             stop_ids: set[int], max_new: int, one_pass: bool = True) -> list[int]:
    """Greedy reply after `prompt_ids`, with true positions from start_pos.

    One-pass feeding takes its causal mask from one layer's length, so it's refused when layers
    hold different numbers of entries. A condition and its baseline must use the same feeding."""
    dev = model.device
    lens = {layer.keys.shape[-2] for layer in cache.layers}
    if one_pass:
        if len(lens) != 1:
            raise ValueError(f"one-pass feeding needs equal layer lengths, got {sorted(lens)}")
        pos = torch.arange(start_pos, start_pos + len(prompt_ids), device=dev)[None]
        logits = model(torch.tensor([prompt_ids], device=dev), past_key_values=cache,
                       use_cache=True, position_ids=pos, logits_to_keep=1).logits[0, -1]
        pos = start_pos + len(prompt_ids)
    else:
        pos = start_pos
        for t in prompt_ids:
            logits = model(torch.tensor([[t]], device=dev), past_key_values=cache, use_cache=True,
                           position_ids=torch.tensor([[pos]], device=dev)).logits[0, -1]
            pos += 1
    out = []
    for _ in range(max_new):
        nxt = int(logits.argmax())
        if nxt in stop_ids:
            break
        out.append(nxt)
        logits = model(torch.tensor([[nxt]], device=dev), past_key_values=cache, use_cache=True,
                       position_ids=torch.tensor([[pos]], device=dev)).logits[0, -1]
        pos += 1
    return out


# KVzip scores entries by how well the model rebuilds the context from them. kvpress applies it by
# masking entries during attention, and the masks may keep different numbers per layer and head.

logging.getLogger("kvpress.presses.kvzip_press").setLevel(logging.ERROR)   # one notice per instance


class _KVzipScores(KVzipPress):
    """KVzipPress that keeps its reconstruction scores and sets no masks."""

    def compress_post(self, model):
        self.captured = self.score_val.clone()


@torch.no_grad()
def kvzip_prefill(model, ids: torch.Tensor):
    """The full cache, and KVzip's [layers, 1, kv_heads, L] scores from its reconstruction passes.
    kvpress trims each layer back to the context, so the cache holds only the prefill's entries."""
    press = _KVzipScores(compression_ratio=0.5)          # any ratio above 0 runs the scoring
    cache = DynamicCache()
    with press(model):
        model(ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
    return cache, press.captured


def kvzip_mask(model, scores: torch.Tensor, budget: int, P: int, exempt: bool) -> float:
    """Sets KVzip's masks on every attention layer, keeping on average `budget` entries per layer
    and KV head, with the first P positions exempt if asked, and returns the share of the prefix
    kept. Call clear_masks before the model touches any other cache."""
    L = scores.shape[-1]
    press = KVzipPress(compression_ratio=(L - budget + 1e-6) / L)
    s = scores.clone()
    if exempt:
        s[..., :P] = s.amax() + 1
    press.score_val = s
    press.compress_post(model)
    masked = sum(int((layer.self_attn.masked_key_indices[2] < P).sum())
                 for layer in model.model.layers)
    return round(1 - masked / (P * scores.shape[0] * scores.shape[2]), 4)


def clear_masks(model) -> None:
    for layer in model.model.layers:
        layer.self_attn.masked_key_indices = None


@torch.no_grad()
def verify_kvzip(model, ids: torch.Tensor, scores: torch.Tensor, budget: int, P: int) -> None:
    """Fail unless kvzip_mask sets exactly the masks KVzipPress itself sets on a fresh prefill."""
    L = ids.shape[1]
    with KVzipPress(compression_ratio=(L - budget + 1e-6) / L)(model):
        model(ids, past_key_values=DynamicCache(), use_cache=True, logits_to_keep=1)
    ref = [layer.self_attn.masked_key_indices for layer in model.model.layers]
    clear_masks(model)
    kvzip_mask(model, scores, budget, P, exempt=False)
    got = [layer.self_attn.masked_key_indices for layer in model.model.layers]
    clear_masks(model)
    for r, g in zip(ref, got):
        if not all(torch.equal(x.cpu(), y.cpu()) for x, y in zip(r, g)):
            raise RuntimeError(f"KVzip masks differ from kvpress at budget {budget}")
