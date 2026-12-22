"""PyTorch reference implementations for the 12 core drills in ../CORE_DRILLS.md.

Requirements: PyTorch (a current 1.x or 2.x release; CPU is enough). These are
readable interview baselines, not fused kernels. This environment had no
PyTorch installed when the pack was prepared, so this file was syntax-checked
only and is NOT runtime-verified here. In a PyTorch environment run:

    python reference/test_torch_drills.py -v

Conventions:
* logits are unnormalised floating tensors, never probabilities;
* boolean masks use True = allowed;
* q/k/v are head-major: q [B, Hq, L, D], k [B, Hq, S, D], v [B, Hq, S, Dv];
* ``attention_core`` is the single shared implementation used by drills 4-8.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


# ---------------------------------------------------------------------------
# 01. Stable softmax and masked softmax
# ---------------------------------------------------------------------------


def stable_softmax(x: Tensor) -> Tensor:
    """Softmax over the last dimension of a non-empty floating tensor."""
    if x.ndim == 0 or x.shape[-1] == 0:
        raise ValueError("x must have a non-empty last dimension")
    if not x.is_floating_point():
        raise TypeError("x must be a floating point tensor")
    row_max = x.amax(dim=-1, keepdim=True)               # [..., 1]
    exp_x = (x - row_max).exp()                          # [..., S]
    return exp_x / exp_x.sum(dim=-1, keepdim=True)       # [..., S]


def masked_softmax(scores: Tensor, allowed: Tensor) -> Tensor:
    """Softmax over allowed=True keys; fully blocked rows become all zeros.

    ``allowed`` is bool and must broadcast to ``scores.shape``. The forbidden
    entries are blocked twice: before the row maximum (so they cannot win it)
    and after ``exp`` (so a fully blocked row is exactly zero). The denominator
    is clamped to the smallest normal float to avoid division by zero.
    """
    if scores.ndim == 0 or scores.shape[-1] == 0:
        raise ValueError("scores must have a non-empty last dimension")
    if not scores.is_floating_point():
        raise TypeError("scores must be a floating point tensor")
    if allowed.dtype != torch.bool:
        raise TypeError("allowed must be bool (True = allowed)")
    try:
        allowed = torch.broadcast_to(allowed.to(device=scores.device), scores.shape)
    except RuntimeError as exc:
        raise ValueError("allowed must broadcast to scores.shape") from exc

    floor = torch.finfo(scores.dtype).min
    blocked = scores.masked_fill(~allowed, floor)                 # [..., S]
    weights = (blocked - blocked.amax(dim=-1, keepdim=True)).exp()  # [..., S]
    weights = weights.masked_fill(~allowed, 0.0)
    denominator = weights.sum(dim=-1, keepdim=True)               # [..., 1]
    denominator = denominator.clamp_min(torch.finfo(scores.dtype).tiny)
    return weights / denominator


# ---------------------------------------------------------------------------
# 02. Cross-entropy from logits (ignore_index, reduction)
# ---------------------------------------------------------------------------


def cross_entropy_from_logits(
    logits: Tensor,
    targets: Tensor,
    ignore_index: int | None = None,
    reduction: str = "mean",
) -> Tensor:
    """Multi-class cross-entropy from unnormalised ``[B, C]`` logits.

    ``targets`` are integer class ids in ``[0, C)``. Rows whose target equals
    ``ignore_index`` are excluded from both numerator and denominator; if all
    rows are ignored the result is zero, not NaN. ``reduction`` is "none"
    (returns [B]), "sum" or "mean" (mean divides only by valid rows).
    """
    if logits.ndim != 2 or targets.ndim != 1 or logits.shape[0] != targets.shape[0]:
        raise ValueError("logits must be [B, C] and targets must be [B]")
    if not logits.is_floating_point():
        raise TypeError("logits must be floating point")
    if targets.dtype not in (torch.long, torch.int):
        raise TypeError("targets must be an integer tensor")
    if reduction not in ("none", "sum", "mean"):
        raise ValueError("reduction must be 'none', 'sum' or 'mean'")
    batch, classes = logits.shape
    if classes == 0:
        raise ValueError("logits must have at least one class")

    targets = targets.to(device=logits.device, dtype=torch.long)
    valid = torch.ones(batch, dtype=torch.bool, device=logits.device)
    if ignore_index is not None:
        valid = targets != ignore_index
    safe_targets = torch.where(valid, targets, torch.zeros_like(targets))
    if bool(((safe_targets < 0) | (safe_targets >= classes)).any().item()):
        raise ValueError("target class id out of range")

    row_max = logits.amax(dim=-1, keepdim=True)                              # [B, 1]
    log_z = row_max + (logits - row_max).exp().sum(dim=-1, keepdim=True).log()  # [B, 1]
    log_probs = logits - log_z                                               # [B, C]
    nll = -log_probs.gather(-1, safe_targets[:, None]).squeeze(-1)           # [B]
    nll = nll.masked_fill(~valid, 0.0)
    if reduction == "none":
        return nll
    if reduction == "sum":
        return nll.sum()
    return nll.sum() / valid.sum().clamp_min(1).to(logits.dtype)


# ---------------------------------------------------------------------------
# 03. KL(P || Q) with a token/position mask
# ---------------------------------------------------------------------------


def kl_p_to_q(
    p_logits: Tensor,
    q_logits: Tensor,
    valid: Tensor | None = None,
    reduction: str = "mean",
) -> Tensor:
    """KL(P || Q) with P = softmax(p_logits), Q = softmax(q_logits), dim=-1.

    Inputs share ``[..., C]`` with ndim >= 2 and C > 0; the last axis is the
    class axis. ``valid`` is an optional bool mask shaped like ``logits.shape[:-1]``
    (e.g. [B, T] for token positions); False positions are excluded from
    "sum"/"mean". ``reduction="none"`` returns the per-position values [...].
    """
    if p_logits.shape != q_logits.shape or p_logits.ndim < 2:
        raise ValueError("p_logits and q_logits must share [..., C] with ndim >= 2")
    if p_logits.shape[-1] == 0:
        raise ValueError("last dimension must be non-empty")
    if not p_logits.is_floating_point() or not q_logits.is_floating_point():
        raise TypeError("p_logits and q_logits must be floating point")
    if reduction not in ("none", "sum", "mean"):
        raise ValueError("reduction must be 'none', 'sum' or 'mean'")

    log_p = torch.log_softmax(p_logits, dim=-1)              # [..., C]
    log_q = torch.log_softmax(q_logits, dim=-1)              # [..., C]
    per_item = (log_p.exp() * (log_p - log_q)).sum(dim=-1)   # [...]
    if valid is not None:
        if valid.dtype != torch.bool:
            raise TypeError("valid must be bool")
        if valid.shape != per_item.shape:
            raise ValueError("valid must have shape logits.shape[:-1]")
        valid = valid.to(device=per_item.device)
        per_item = per_item.masked_fill(~valid, 0.0)
    if reduction == "none":
        return per_item
    if reduction == "sum":
        return per_item.sum()
    if valid is None:
        return per_item.mean()
    return per_item.sum() / valid.sum().clamp_min(1).to(per_item.dtype)


# ---------------------------------------------------------------------------
# 04. Shared attention core + multi-head self-attention from X
# ---------------------------------------------------------------------------


def attention_core(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    mask: Tensor | None = None,
) -> Tensor:
    """Scaled dot-product attention over head-major tensors.

    q [B, Hq, L, D], k [B, Hq, S, D], v [B, Hq, S, Dv] -> [B, Hq, L, Dv].
    ``mask`` is bool, broadcastable to [B, Hq, L, S], True = allowed. Scores
    are scaled by 1/sqrt(D) (Q/K width, not Dv). A fully blocked query row
    returns a zero vector at the attention-core output. This readable baseline
    materialises the [B, Hq, L, S] score/weight matrix.
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k, v must be rank 4: [B, H, T, D]")
    batch, heads, _, head_dim = q.shape
    if head_dim == 0:
        raise ValueError("head_dim must be positive")
    if k.shape[:2] != (batch, heads) or v.shape[:2] != (batch, heads):
        raise ValueError("q, k, v must share batch and head dimensions")
    if k.shape[2] != v.shape[2] or k.shape[3] != head_dim:
        raise ValueError("k must be [B,H,S,D] and v must be [B,H,S,Dv]")
    if k.shape[2] == 0:
        raise ValueError("source length S must be positive")

    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(head_dim)  # [B,H,L,S]
    if mask is not None:
        if mask.dtype != torch.bool:
            raise TypeError("mask must be bool with True = allowed")
        try:
            mask = torch.broadcast_to(mask.to(device=q.device), scores.shape)
        except RuntimeError as exc:
            raise ValueError("mask must broadcast to [B,H,L,S]") from exc
        weights = masked_softmax(scores, mask)
    else:
        weights = stable_softmax(scores)
    return torch.matmul(weights, v)                                      # [B,H,L,Dv]


class MultiHeadSelfAttention(nn.Module):
    """MHA from hidden states: X [B,T,d_model] -> [B,T,d_model]."""

    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        if d_model <= 0 or num_heads <= 0 or d_model % num_heads != 0:
            raise ValueError("d_model must be positive and divisible by num_heads")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def _split_heads(self, z: Tensor) -> Tensor:
        """[B, T, H*D] -> [B, H, T, D] (a view reshape, not a transpose)."""
        batch, length, _ = z.shape
        return z.reshape(batch, length, self.num_heads, self.head_dim).transpose(1, 2)

    def _merge_heads(self, y: Tensor) -> Tensor:
        """[B, H, L, D] -> [B, L, H*D]; L is the query/output length."""
        batch, _, length, _ = y.shape
        return y.transpose(1, 2).reshape(batch, length, self.d_model)

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError("x must be [B, T, d_model]")
        q = self._split_heads(self.q_proj(x))  # [B, H, T, D]
        k = self._split_heads(self.k_proj(x))  # [B, H, T, D]
        v = self._split_heads(self.v_proj(x))  # [B, H, T, D]
        y = attention_core(q, k, v, mask)      # [B, H, T, D]
        return self.out_proj(self._merge_heads(y))  # [B, T, d_model]


# ---------------------------------------------------------------------------
# 05. Causal mask and key-padding mask
# ---------------------------------------------------------------------------


def causal_allowed_mask(
    query_length: int,
    source_length: int | None = None,
    past_length: int = 0,
    device: torch.device | None = None,
) -> Tensor:
    """Return a bool [1, 1, L, S] causal mask, True = allowed.

    Query row r has absolute position ``past_length + r``; key column c has
    position c. Key c is allowed iff ``c <= past_length + r``. Normally
    ``S == past_length + L``: prefill uses past=0, single-token decode uses
    L=1 and S=past+1. If S is larger, positions beyond past+L count as future
    keys and stay blocked for the last query.
    """
    if query_length <= 0:
        raise ValueError("query_length must be positive")
    if past_length < 0:
        raise ValueError("past_length must be non-negative")
    if source_length is None:
        source_length = past_length + query_length
    if source_length < past_length + query_length:
        raise ValueError("source_length must cover past_length + query_length")
    q_pos = past_length + torch.arange(query_length, device=device)[:, None]  # [L, 1]
    k_pos = torch.arange(source_length, device=device)[None, :]               # [1, S]
    return (k_pos <= q_pos)[None, None]                                       # [1, 1, L, S]


def self_attention_allowed_mask(
    valid: Tensor,
    causal: bool = True,
    past_length: int = 0,
) -> Tensor:
    """Combine a [B, S] key-validity mask with an optional causal mask.

    ``valid[b, s]`` is True for a real key token. The result is bool
    [B, 1, L, S] with L = S - past_length, broadcastable to [B, H, L, S].
    Only keys are masked: a padded query row is not zeroed here, so decide
    separately whether padded-query outputs enter pooling or the loss.
    """
    if valid.ndim != 2 or valid.dtype != torch.bool:
        raise ValueError("valid must be a bool tensor [B, S]")
    batch, source_length = valid.shape
    query_length = source_length - past_length
    if query_length <= 0:
        raise ValueError("past_length must be smaller than the source length")
    key_mask = valid[:, None, None, :]  # [B, 1, 1, S]
    if causal:
        return key_mask & causal_allowed_mask(
            query_length, source_length, past_length, device=valid.device
        )
    return key_mask.expand(batch, 1, query_length, source_length)


# ---------------------------------------------------------------------------
# 06. Cross-attention (L != S and Dv != D allowed)
# ---------------------------------------------------------------------------


class CrossAttention(nn.Module):
    """Query stream reads a separate memory stream; output keeps length L."""

    def __init__(
        self,
        query_dim: int,
        memory_dim: int,
        num_heads: int,
        head_dim: int,
        value_head_dim: int | None = None,
    ):
        super().__init__()
        value_head_dim = head_dim if value_head_dim is None else value_head_dim
        if min(query_dim, memory_dim, num_heads, head_dim, value_head_dim) <= 0:
            raise ValueError("all dimensions must be positive")
        self.query_dim = query_dim
        self.memory_dim = memory_dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.value_head_dim = value_head_dim
        self.qk_width = num_heads * head_dim
        self.value_width = num_heads * value_head_dim
        self.q_proj = nn.Linear(query_dim, self.qk_width)
        self.k_proj = nn.Linear(memory_dim, self.qk_width)
        self.v_proj = nn.Linear(memory_dim, self.value_width)
        self.out_proj = nn.Linear(self.value_width, query_dim)

    def _split(self, z: Tensor, head_dim: int) -> Tensor:
        """[B, T, H*head_dim] -> [B, H, T, head_dim]."""
        batch, length, _ = z.shape
        return z.reshape(batch, length, self.num_heads, head_dim).transpose(1, 2)

    def _merge(self, y: Tensor) -> Tensor:
        """[B, H, L, Dv] -> [B, L, H*Dv]; the length is query L, not memory S."""
        batch, _, length, _ = y.shape
        return y.transpose(1, 2).reshape(batch, length, self.value_width)

    def forward(
        self,
        query: Tensor,
        memory: Tensor,
        mask: Tensor | None = None,
    ) -> Tensor:
        if query.ndim != 3 or query.shape[-1] != self.query_dim:
            raise ValueError("query must be [B, L, query_dim]")
        if memory.ndim != 3 or memory.shape[-1] != self.memory_dim:
            raise ValueError("memory must be [B, S, memory_dim]")
        if query.shape[0] != memory.shape[0]:
            raise ValueError("query and memory batch sizes must match")
        q = self._split(self.q_proj(query), self.head_dim)            # [B, H, L, D]
        k = self._split(self.k_proj(memory), self.head_dim)           # [B, H, S, D]
        v = self._split(self.v_proj(memory), self.value_head_dim)     # [B, H, S, Dv]
        y = attention_core(q, k, v, mask)                             # [B, H, L, Dv]
        return self.out_proj(self._merge(y))                          # [B, L, query_dim]


# ---------------------------------------------------------------------------
# 07. Grouped-query attention
# ---------------------------------------------------------------------------


def expand_kv_heads(k: Tensor, num_query_heads: int) -> Tensor:
    """[B, Hkv, T, D] -> [B, Hq, T, D]: query head h reads KV head h // group."""
    if k.ndim != 4:
        raise ValueError("k must be [B, Hkv, T, D]")
    hkv = k.shape[1]
    if hkv <= 0 or num_query_heads <= 0 or num_query_heads % hkv != 0:
        raise ValueError("Hq must be positive and divisible by positive Hkv")
    return k.repeat_interleave(num_query_heads // hkv, dim=1)


def grouped_query_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    mask: Tensor | None = None,
) -> Tensor:
    """GQA core: q [B,Hq,L,D], k/v [B,Hkv,S,D(/Dv)] -> [B,Hq,L,Dv].

    The readable version repeats each KV head ``Hq/Hkv`` times along the head
    axis before calling ``attention_core``; a grouped kernel can avoid that
    copy. ``mask`` is broadcastable to [B, Hq, L, S].
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k, v must be [B, H, T, D]")
    if k.shape[:3] != v.shape[:3]:
        raise ValueError("k and v must share [B, Hkv, S]")
    if q.shape[0] != k.shape[0] or q.shape[-1] != k.shape[-1]:
        raise ValueError("q and k must share batch and Q/K head width")
    hq, hkv = q.shape[1], k.shape[1]
    if hq <= 0 or hkv <= 0 or hq % hkv != 0:
        raise ValueError("Hq must be positive and divisible by positive Hkv")
    k_full = expand_kv_heads(k, hq)
    v_full = expand_kv_heads(v, hq)
    return attention_core(q, k_full, v_full, mask)


class GroupedQuerySelfAttention(nn.Module):
    """GQA layer: Hq query heads, Hkv key/value heads, same head width D."""

    def __init__(self, d_model: int, num_query_heads: int, num_kv_heads: int):
        super().__init__()
        if d_model <= 0 or num_query_heads <= 0 or d_model % num_query_heads != 0:
            raise ValueError("d_model must be positive and divisible by num_query_heads")
        if num_kv_heads <= 0 or num_query_heads % num_kv_heads != 0:
            raise ValueError("num_query_heads must be divisible by num_kv_heads")
        self.d_model = d_model
        self.num_query_heads = num_query_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = d_model // num_query_heads
        q_width = num_query_heads * self.head_dim
        kv_width = num_kv_heads * self.head_dim
        self.q_proj = nn.Linear(d_model, q_width)
        self.k_proj = nn.Linear(d_model, kv_width)
        self.v_proj = nn.Linear(d_model, kv_width)
        self.out_proj = nn.Linear(q_width, d_model)

    def _split(self, z: Tensor, heads: int) -> Tensor:
        batch, length, _ = z.shape
        return z.reshape(batch, length, heads, self.head_dim).transpose(1, 2)

    def _merge(self, y: Tensor) -> Tensor:
        batch, _, length, _ = y.shape
        return y.transpose(1, 2).reshape(batch, length, self.d_model)

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError("x must be [B, T, d_model]")
        q = self._split(self.q_proj(x), self.num_query_heads)  # [B, Hq, T, D]
        k = self._split(self.k_proj(x), self.num_kv_heads)     # [B, Hkv, T, D]
        v = self._split(self.v_proj(x), self.num_kv_heads)     # [B, Hkv, T, D]
        y = grouped_query_attention(q, k, v, mask)             # [B, Hq, T, D]
        return self.out_proj(self._merge(y))                   # [B, T, d_model]


# ---------------------------------------------------------------------------
# 08. Causal self-attention with KV cache
# ---------------------------------------------------------------------------


class CausalSelfAttentionWithCache(nn.Module):
    """Causal MHA with an external KV cache; prefill and decode share one path."""

    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        if d_model <= 0 or num_heads <= 0 or d_model % num_heads != 0:
            raise ValueError("d_model must be positive and divisible by num_heads")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def _split_heads(self, z: Tensor) -> Tensor:
        batch, length, _ = z.shape
        return z.reshape(batch, length, self.num_heads, self.head_dim).transpose(1, 2)

    def _merge_heads(self, y: Tensor) -> Tensor:
        batch, _, length, _ = y.shape
        return y.transpose(1, 2).reshape(batch, length, self.d_model)

    def forward(
        self,
        x: Tensor,
        past_k: Tensor | None = None,
        past_v: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return ``(output, k, v)``; k/v are the full cache including current tokens.

        ``x`` is [B, L, d_model] (only the current chunk). Passing no past is
        prefill. With a past cache ``[B, H, P, D]`` the new K/V are appended
        along the token axis (dim=2) and the first current query gets absolute
        position P. The returned k/v hold the concatenated prefix for the next
        call. Chunked decode with L > 1 is supported by the same mask rule.
        """
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError("x must be [B, L, d_model]")
        if (past_k is None) != (past_v is None):
            raise ValueError("pass both past_k and past_v, or neither")

        q = self._split_heads(self.q_proj(x))      # [B, H, L, D]
        k_new = self._split_heads(self.k_proj(x))  # [B, H, L, D]
        v_new = self._split_heads(self.v_proj(x))  # [B, H, L, D]
        batch, _, length, _ = q.shape

        if past_k is None:
            past_length = 0
            k, v = k_new, v_new
        else:
            if past_k.ndim != 4 or past_v.ndim != 4:
                raise ValueError("past_k and past_v must be [B, H, past, D]")
            if past_k.shape != past_v.shape:
                raise ValueError("past_k and past_v must have the same shape")
            if (
                past_k.shape[0] != batch
                or past_k.shape[1] != self.num_heads
                or past_k.shape[3] != self.head_dim
            ):
                raise ValueError("past K/V must be [B, H, past, head_dim] for this layer")
            past_length = past_k.shape[2]
            k = torch.cat([past_k, k_new], dim=2)  # [B, H, P+L, D]
            v = torch.cat([past_v, v_new], dim=2)  # [B, H, P+L, D]

        mask = causal_allowed_mask(length, k.shape[2], past_length, device=x.device)
        y = attention_core(q, k, v, mask)          # [B, H, L, D]
        return self.out_proj(self._merge_heads(y)), k, v


# ---------------------------------------------------------------------------
# 09. PPO clipped policy loss
# ---------------------------------------------------------------------------


def ppo_clipped_policy_loss(
    new_logp: Tensor,
    old_logp: Tensor,
    advantage: Tensor,
    valid: Tensor,
    clip_eps: float = 0.2,
) -> Tensor:
    """PPO clipped policy surrogate, returned as a scalar loss.

    All inputs share [B, T]; ``valid`` is bool (True = response token).
    ratio = exp(new_logp - old_logp); loss = -mean_valid(min(ratio * A,
    clip(ratio, 1-eps, 1+eps) * A)). The single min handles positive and
    negative advantages; the mean denominator is the number of valid tokens.
    This is only the policy core (no value loss, entropy or GAE).
    """
    if (
        new_logp.shape != old_logp.shape
        or new_logp.shape != advantage.shape
        or valid.shape != new_logp.shape
    ):
        raise ValueError("new_logp, old_logp, advantage and valid must share [B, T]")
    if valid.dtype != torch.bool:
        raise TypeError("valid must be bool")
    if not 0.0 < clip_eps < 1.0:
        raise ValueError("clip_eps must be in (0, 1)")

    ratio = torch.exp(new_logp - old_logp)                          # [B, T]
    unclipped = ratio * advantage
    clipped = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * advantage
    surrogate = torch.minimum(unclipped, clipped)                   # [B, T]
    surrogate = surrogate.masked_fill(~valid, 0.0)
    denominator = valid.sum().clamp_min(1).to(new_logp.dtype)
    return -(surrogate.sum() / denominator)


# ---------------------------------------------------------------------------
# 10. DPO loss
# ---------------------------------------------------------------------------


def sequence_logprob(logits: Tensor, token_ids: Tensor, response_mask: Tensor) -> Tensor:
    """Sum response-token log-probabilities per sequence.

    ``logits`` [B, T, V] must already predict ``token_ids`` [B, T] position by
    position; for a causal LM the caller shifts logits and ids consistently
    (e.g. logits[:, :-1] with ids[:, 1:]). ``response_mask`` [B, T] is bool and
    selects response tokens to sum; masked ids are never range-checked and do
    not contribute. Returns [B].
    """
    if logits.ndim != 3:
        raise ValueError("logits must be [B, T, V]")
    batch, length, vocab = logits.shape
    if token_ids.shape != (batch, length) or response_mask.shape != (batch, length):
        raise ValueError("token_ids and response_mask must be [B, T]")
    if token_ids.dtype not in (torch.long, torch.int):
        raise TypeError("token_ids must be an integer tensor")
    if response_mask.dtype != torch.bool:
        raise TypeError("response_mask must be bool")
    if vocab == 0:
        raise ValueError("logits must have a non-empty vocabulary dimension")

    token_ids = token_ids.to(device=logits.device, dtype=torch.long)
    mask = response_mask.to(device=logits.device)
    safe_ids = torch.where(mask, token_ids, torch.zeros_like(token_ids))
    if bool(((safe_ids < 0) | (safe_ids >= vocab)).any().item()):
        raise ValueError("token id out of range at an unmasked position")
    log_probs = torch.log_softmax(logits, dim=-1)                        # [B, T, V]
    token_logp = log_probs.gather(-1, safe_ids[..., None]).squeeze(-1)   # [B, T]
    return token_logp.masked_fill(~mask, 0.0).sum(dim=-1)                # [B]


def dpo_loss(
    *,
    policy_chosen: Tensor,
    policy_rejected: Tensor,
    reference_chosen: Tensor,
    reference_rejected: Tensor,
    chosen_ids: Tensor,
    rejected_ids: Tensor,
    chosen_mask: Tensor,
    rejected_mask: Tensor,
    beta: float = 0.1,
) -> Tensor:
    """Sequence-level DPO loss.

    margin = (log pi(chosen) - log ref(chosen)) - (log pi(rejected) - log
    ref(rejected)); loss = mean(-logsigmoid(beta * margin)). ``*_ids`` and
    ``*_mask`` have shape [B, T]; logits have shape [B, T, V]. Reference
    logits are usually computed with no grad; this function does not detach
    them for you.
    """
    if beta <= 0:
        raise ValueError("beta must be positive")
    if policy_chosen.shape != reference_chosen.shape:
        raise ValueError("policy/reference chosen logits must have the same shape")
    if policy_rejected.shape != reference_rejected.shape:
        raise ValueError("policy/reference rejected logits must have the same shape")
    if policy_chosen.shape[0] != policy_rejected.shape[0]:
        raise ValueError("chosen and rejected batch sizes must match")
    if policy_chosen.shape[0] == 0:
        raise ValueError("batch must be non-empty")

    pi_chosen = sequence_logprob(policy_chosen, chosen_ids, chosen_mask)
    pi_rejected = sequence_logprob(policy_rejected, rejected_ids, rejected_mask)
    ref_chosen = sequence_logprob(reference_chosen, chosen_ids, chosen_mask)
    ref_rejected = sequence_logprob(reference_rejected, rejected_ids, rejected_mask)
    margin = (pi_chosen - ref_chosen) - (pi_rejected - ref_rejected)     # [B]
    return -F.logsigmoid(beta * margin).mean()


# ---------------------------------------------------------------------------
# 11. GRPO-style group-relative clipped loss (one explicit convention)
# ---------------------------------------------------------------------------


def grpo_loss(
    new_logp: Tensor,
    old_logp: Tensor,
    ref_logp: Tensor,
    rewards: Tensor,
    response_mask: Tensor,
    clip_eps: float = 0.2,
    kl_coef: float = 0.04,
    eps: float = 1e-6,
) -> tuple[Tensor, Tensor, Tensor]:
    """One explicit GRPO-style objective; returns (total, policy_loss, kl_mean).

    Shapes: log-probs and mask [B, G, T]; rewards [B, G]. There are G sampled
    completions per prompt.

    * advantage = (reward - group mean) / (group population std + eps), over
      G (dim=1); a constant group or G == 1 gives zero advantage;
    * policy term = -mean over valid tokens of min(ratio * A,
      clip(ratio, 1-eps_clip, 1+eps_clip) * A), ratio = exp(new - old);
    * kl_mean = masked average of ``exp(delta) - delta - 1`` with
      ``delta = ref_logp - new_logp``. Sampled from the new policy, this k3
      estimator targets KL(new || ref), not KL(ref || new);
    * total = policy_loss + kl_coef * kl_mean.

    Different GRPO papers/libraries choose different clipping, KL estimators,
    std corrections and length normalisation. These conventions are explicit
    so they can be compared, not presented as the only valid GRPO formula.
    """
    if new_logp.ndim != 3:
        raise ValueError("log-probs must be [B, G, T]")
    if new_logp.shape != old_logp.shape or new_logp.shape != ref_logp.shape:
        raise ValueError("new_logp, old_logp and ref_logp must share [B, G, T]")
    if response_mask.shape != new_logp.shape or response_mask.dtype != torch.bool:
        raise ValueError("response_mask must be bool [B, G, T]")
    if rewards.shape != new_logp.shape[:2]:
        raise ValueError("rewards must be [B, G]")
    if new_logp.shape[1] == 0:
        raise ValueError("group size G must be positive")
    if not 0.0 < clip_eps < 1.0:
        raise ValueError("clip_eps must be in (0, 1)")
    if kl_coef < 0:
        raise ValueError("kl_coef must be non-negative")
    if eps <= 0:
        raise ValueError("eps must be positive")

    rewards = rewards.to(device=new_logp.device, dtype=new_logp.dtype)
    response_mask = response_mask.to(device=new_logp.device)
    group_mean = rewards.mean(dim=1, keepdim=True)                    # [B, 1]
    group_std = rewards.std(dim=1, keepdim=True, unbiased=False)      # [B, 1]
    advantage = (rewards - group_mean) / (group_std + eps)            # [B, G]

    ratio = torch.exp(new_logp - old_logp)                            # [B, G, T]
    clipped_ratio = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps)
    surrogate = torch.minimum(
        ratio * advantage[..., None],
        clipped_ratio * advantage[..., None],
    )                                                                  # [B, G, T]
    delta = ref_logp - new_logp                                       # [B, G, T]
    kl_token = delta.exp() - delta - 1.0                              # k3 estimate
    token_count = response_mask.sum().clamp_min(1).to(new_logp.dtype)
    policy_loss = -(surrogate.masked_fill(~response_mask, 0.0).sum() / token_count)
    kl_mean = kl_token.masked_fill(~response_mask, 0.0).sum() / token_count
    total = policy_loss + kl_coef * kl_mean
    return total, policy_loss, kl_mean


# ---------------------------------------------------------------------------
# 12. Manual LayerNorm + pre-norm MLP residual block
# ---------------------------------------------------------------------------


def layer_norm(x: Tensor, weight: Tensor, bias: Tensor, eps: float = 1e-5) -> Tensor:
    """LayerNorm over the last dimension with population variance + affine.

    ``weight`` and ``bias`` are [D] and broadcast over all leading axes. Each
    token/row is normalised independently, so batch composition does not
    affect the result (unlike BatchNorm).
    """
    if x.ndim < 1 or x.shape[-1] == 0:
        raise ValueError("x must have a non-empty last dimension")
    if not x.is_floating_point():
        raise TypeError("x must be floating point")
    if weight.shape != (x.shape[-1],) or bias.shape != (x.shape[-1],):
        raise ValueError("weight and bias must have shape [x.shape[-1]]")
    if eps <= 0:
        raise ValueError("eps must be positive")
    mean = x.mean(dim=-1, keepdim=True)                                  # [..., 1]
    var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)                   # [..., 1]
    return (x - mean) / torch.sqrt(var + eps) * weight + bias             # [..., D]


class MLPResidualBlock(nn.Module):
    """Pre-norm residual block: y = x + fc2(GELU(fc1(LayerNorm(x))))."""

    def __init__(self, d_model: int, hidden_dim: int):
        super().__init__()
        if d_model <= 0 or hidden_dim <= 0:
            raise ValueError("d_model and hidden_dim must be positive")
        self.d_model = d_model
        self.hidden_dim = hidden_dim
        self.weight = nn.Parameter(torch.ones(d_model))
        self.bias = nn.Parameter(torch.zeros(d_model))
        self.fc1 = nn.Linear(d_model, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, d_model)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim < 2 or x.shape[-1] != self.d_model:
            raise ValueError("x must be [..., d_model] with at least one batch dimension")
        normalized = layer_norm(x, self.weight, self.bias)              # [..., D]
        hidden = F.gelu(self.fc1(normalized))                            # [..., H]
        return x + self.fc2(hidden)                                      # [..., D]
