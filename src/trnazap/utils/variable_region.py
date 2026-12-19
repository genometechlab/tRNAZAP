"""
Locating the variable (tRNA) region of a read from its segmentation logits.

Three methods, chosen with ``region_method``:

- ``"first_last"``: argmax label per token; the region runs from the first to
  the last token labelled tRNA. One stray tRNA token far from the rest stretches
  the region to it. This is how every archive before ``region_method`` existed
  was made.
- ``"max_sum"``: score each token with the log-odds of being tRNA,
  ``log p(tRNA) - log(1 - p(tRNA))``, and take the contiguous stretch with the
  largest total score (maximum subarray, as Kadane's algorithm finds it). Stray
  tokens are left out, short dips inside the region are bridged.
- ``"viterbi"``: the best labelling of the whole read in which the labels follow
  the read's layout, 1 -> 2 -> 0 -> 3, each as one block (the order CRFSmoother's
  transition matrix allows). The region is the tRNA block. Same path as
  CRFSmoother's Viterbi decoding, computed without a loop over tokens.

locate_variable_region() handles a whole batch at once on any device, so
inference can run it on the GPU; ReadResultDetailed runs the same function on a
single read on the CPU. Scores are computed in float64 (float32 on MPS, which has
no float64), so both agree except on exact numerical ties.
"""

from typing import Sequence, Union

import torch

REGION_METHODS = ("first_last", "max_sum", "viterbi")
DEFAULT_REGION_METHOD = "max_sum"       # what new inference runs use
LEGACY_REGION_METHOD = "first_last"     # what archives without a recorded method used

TRNA_CLASS = 0
# Label order along a read (signal order): trimmed start, 3' adapter, tRNA, 5' adapter
SEGMENT_ORDER = (1, 2, 0, 3)


def validate_region_method(method: str) -> str:
    """Return ``method`` if it is a known region method, else raise ValueError."""
    if method not in REGION_METHODS:
        raise ValueError(
            f"Unknown region_method {method!r}; expected one of {', '.join(REGION_METHODS)}"
        )
    return method


def locate_variable_region(
    seg_logits: torch.Tensor,
    lengths: Union[torch.Tensor, Sequence[int]],
    method: str,
) -> torch.Tensor:
    """
    Token range of the variable region for each read of a batch.

    Args
    ----
    seg_logits : [B, T, C] segmentation logits (padded past each read's length)
    lengths    : [B] number of real tokens per read
    method     : "first_last", "max_sum" or "viterbi"

    Returns
    -------
    [B, 2] int64 tensor on seg_logits' device: (first, last) token of the region,
    both inclusive; (-1, -1) where no region was found.
    """
    validate_region_method(method)
    if seg_logits.ndim != 3:
        raise ValueError(f"seg_logits must be [B, T, C], got shape {tuple(seg_logits.shape)}")
    device = seg_logits.device
    work = torch.float32 if device.type == "mps" else torch.float64
    x = seg_logits.to(work)
    B, T, _ = x.shape
    lengths = torch.as_tensor(lengths, device=device, dtype=torch.long).reshape(B)
    valid = torch.arange(T, device=device) < lengths[:, None]  # [B, T]

    if method == "first_last":
        return _first_last(x, valid)
    elif method == "max_sum":
        return _max_sum(x, valid)
    elif method == 'viterbi':
        return _viterbi(x, lengths)
    else:
        raise ValueError(
                    f"Unknown region_method {method!r}; expected one of {', '.join(REGION_METHODS)}"
                )

def _no_region(found: torch.Tensor, start: torch.Tensor, end: torch.Tensor) -> torch.Tensor:
    out = torch.stack([start, end], dim=1)
    return torch.where(found[:, None], out, torch.full_like(out, -1))


def _first_last(x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    is_trna = (x.argmax(-1) == TRNA_CLASS) & valid
    T = x.shape[1]
    first = is_trna.int().argmax(1)                       # first True (argmax takes the first max)
    last = T - 1 - is_trna.flip(1).int().argmax(1)
    return _no_region(is_trna.any(1), first, last)


def _max_sum(x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    # log p0 - log(1 - p0) = x0 - logsumexp(other classes): the softmax normalizer cancels
    others = x.clone()
    others[..., TRNA_CLASS] = float("-inf")
    score = x[..., TRNA_CLASS] - torch.logsumexp(others, dim=-1)
    score = torch.where(valid, score, torch.zeros_like(score))

    # Best stretch ending at token e = P[e+1] - min(P[0..e]), with P the prefix sums
    B, T = score.shape
    P = torch.cat([torch.zeros(B, 1, dtype=score.dtype, device=score.device), score.cumsum(1)], 1)
    run_min, run_min_idx = torch.cummin(P[:, :-1], dim=1)  # ties -> last index, as Kadane restarts
    gain = P[:, 1:] - run_min
    gain = torch.where(valid, gain, torch.full_like(gain, float("-inf")))
    best, end = gain.max(1)                                # ties -> first end, as Kadane keeps the first best
    start = run_min_idx.gather(1, end[:, None])[:, 0]
    return _no_region(best > 0, start, end)


def _viterbi(x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """
    Best path whose labels run through SEGMENT_ORDER, each label one block; the
    path may start and end at any label but cannot skip one in between.

    With C_k the prefix sums of label k's logits, the best path over tokens
    [0, t) that ends in label k is
        F_k[t] = C_k[t] + max(0,                                  # read starts in k
                              max_{1 <= u < t} F_{k-1}[u] - C_k[u])  # k's block is [u, t)
    one cumsum and one cummax per label. cummax's indices give each block's start.
    """
    B, T, _ = x.shape
    dev, dt = x.device, x.dtype
    neg_inf = torch.full((B, 1), float("-inf"), dtype=dt, device=dev)
    zeros = torch.zeros((B, 1), dtype=dt, device=dev)

    F, from_start, block_start = [], [], []
    prev = None
    for k, label in enumerate(SEGMENT_ORDER):
        C = torch.cat([zeros, x[..., label].cumsum(1)], 1)                 # [B, T+1]
        if prev is None:
            F_k = torch.cat([neg_inf, C[:, 1:]], 1)                         # must start in label 0
            fresh = torch.ones(B, T + 1, dtype=torch.bool, device=dev)
            idx = torch.zeros(B, T + 1, dtype=torch.long, device=dev)
        else:
            G = prev[:, 1:T] - C[:, 1:T]                                    # u = 1 .. T-1
            if G.shape[1]:
                H, H_idx = torch.cummax(G, dim=1)
                H_idx = H_idx + 1                                           # back to token positions
            else:
                H = G
                H_idx = torch.zeros_like(G, dtype=torch.long)
            # H at t uses u < t: t = 1 has no u; t = 2..T use H[:, t-2]
            H = torch.cat([neg_inf, neg_inf, H], 1)                         # indexed by t = 0..T
            H_idx = torch.cat([torch.zeros(B, 2, dtype=torch.long, device=dev), H_idx], 1)
            fresh = H <= 0                                                  # starting in k beats continuing
            F_k = C + torch.clamp(H, min=0)
            F_k[:, 0] = float("-inf")
            idx = torch.where(fresh, torch.zeros_like(H_idx), H_idx)
        F.append(F_k)
        from_start.append(fresh)
        block_start.append(idx)
        prev = F_k

    rows = torch.arange(B, device=dev)
    final = torch.stack([F_k[rows, lengths] for F_k in F], 1)               # [B, K]
    last_label = final.argmax(1)                                            # position in SEGMENT_ORDER

    # Walk back from the end: block k covers [start_k, end_k)
    trna_k = SEGMENT_ORDER.index(TRNA_CLASS)
    end = lengths.clone()
    alive = torch.ones(B, dtype=torch.bool, device=dev)    # labels <= k are still on the path
    region_start = torch.full((B,), -1, dtype=torch.long, device=dev)
    region_end = torch.full((B,), -1, dtype=torch.long, device=dev)
    for k in range(len(SEGMENT_ORDER) - 1, -1, -1):
        on_path = alive & (last_label >= k)
        start = block_start[k][rows, end]
        if k == trna_k:
            region_start = torch.where(on_path, start, region_start)
            region_end = torch.where(on_path, end - 1, region_end)
        stop = from_start[k][rows, end]
        alive = alive & ~(on_path & stop)
        end = torch.where(on_path, start, end)

    found = (region_start >= 0) & (lengths > 0)
    return _no_region(found, region_start, region_end)
