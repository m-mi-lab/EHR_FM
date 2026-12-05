"""The removal operator on one tokenised record.

A sampler (keep_mask, burst_mask) decides which tokens are withheld.
apply_removal then deletes them as events: an event left without content disappears with its
time-gap token, and the time-gap tokens of the surviving events are recomputed from their timestamps.
"""

import re

import numpy as np

from src.data.dataset import PAD

STRUCTURAL = (
    "MEDS_DEATH",
    "MEDS_BIRTH",
    "TIME",
    "TRANSFER_TO",
    "ICU",
    "HOSPITAL_ADMISSION",
    "HOSPITAL_DISCHARGE",
    "SERVICE",
    "GENDER",
    "RACE",
    "MARITAL",
    "AGE_T1",
    "AGE_T2",
    "[MASK]",
)
_DEC = re.compile(r"//_Q_(\d+)$")
TIME_EDGES_YEARS = (
    1.90258e-06,
    9.51293e-06,
    1.902587e-05,
    5.707762e-05,
    0.00011415525,
    0.00034246575,
    0.0006849315,
    0.00136986301,
    0.00273972602,
    0.00547945205,
    0.0109589041,
    0.01917808219,
    0.03835616438,
    0.08219178082,
    0.16438356164,
    0.32876712328,
    1,
    2,
    5,
    10,
    20,
    40,
)
SEC_PER_YEAR = 31556926.08
_EDGES = np.array(TIME_EDGES_YEARS)


def build_lookups(itos):
    """Per token id: value bin (-1 if none), whether it is structural, the code without its bin."""
    n = len(itos)
    dec = np.full(n, -1, dtype=np.int16)
    struct = np.zeros(n, dtype=bool)
    stems = []
    for i, c in enumerate(itos):
        m = _DEC.search(c)
        if m:
            dec[i] = int(m.group(1))
        struct[i] = c.startswith(STRUCTURAL) or c == "[PAD]"
        stems.append(_DEC.sub("", c))
    return dec, struct, np.array(stems, dtype=object)


def solve_alpha(scores, fraction, beta, lo=-8.0, hi=8.0, tol=1e-4):
    """Bisect alpha so that mean(expit(alpha + beta * score)) equals the fraction."""
    s = np.asarray(scores, dtype=np.float64)
    f = lambda a: float(np.mean(1.0 / (1.0 + np.exp(-(a + beta * s)))) - fraction)
    if f(lo) > 0 or f(hi) < 0:
        return lo if f(lo) > 0 else hi
    for _ in range(60):
        mid = (lo + hi) / 2
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return (lo + hi) / 2


def keep_mask(valid, *, fraction, beta=0.0, score=None, eligible=None, rng):
    """Keep-mask that withholds round(fraction * n_eligible) of the eligible tokens of one record.

    They are sampled without replacement with weight expit(alpha + beta * score); beta = 0 is
    uniform. The exact count keeps how much is withheld the same whatever beta decides about which.
    """
    keep = valid.copy()
    if fraction <= 0:
        return keep
    allowed = valid if eligible is None else (valid & eligible)
    idx = np.flatnonzero(allowed)
    if idx.size == 0:
        return keep
    s = np.zeros(idx.size) if score is None else np.asarray(score)[idx].astype(float)
    a = solve_alpha(s, fraction, beta)
    p = 1.0 / (1.0 + np.exp(-(a + beta * s)))
    k = int(round(fraction * idx.size))
    if k <= 0:
        return keep
    k = min(k, idx.size)
    w = np.clip(p, 1e-12, None)
    key = rng.random(idx.size) ** (1.0 / w)
    drop = idx[np.argsort(-key)[:k]]
    keep[drop] = False
    return keep


def burst_mask(valid, eligible, fraction, rng, mean_run):
    """Keep-mask that withholds round(fraction * n_eligible) tokens in contiguous runs.

    The run length is geometric with mean mean_run whatever the fraction, so clustering and
    amount vary independently.
    """
    keep = valid.copy()
    idx = np.flatnonzero(eligible)
    if idx.size == 0:
        return keep
    k = int(round(fraction * idx.size))
    if k <= 0:
        return keep
    k = min(k, idx.size)
    dropped = 0
    guard = 0
    while dropped < k and guard < 10000:
        guard += 1
        start = int(rng.integers(0, idx.size))
        run = max(1, int(rng.geometric(1.0 / mean_run)))
        run = min(run, k - dropped)
        sel = idx[start : start + run]
        new_drop = sel[keep[sel]]
        if new_drop.size:
            keep[new_drop] = False
            dropped += int(new_drop.size)
    if dropped < k:
        rest = idx[keep[idx]]
        need = k - dropped
        if rest.size:
            keep[rng.choice(rest, size=min(need, rest.size), replace=False)] = False
    return keep


def time_bin(gap_us):
    """1-based bin of a time gap in microseconds, by the edges the tokeniser uses."""
    return 1 + int((_EDGES < gap_us / 1e6 / SEC_PER_YEAR).sum())


def time_ids(stoi):
    """({bin: token id}, set of the token ids) of the time-gap tokens."""
    ids = {
        k: stoi[f"TIME//DELTA//TOKEN//_Q_{k}"]
        for k in range(1, 40)
        if f"TIME//DELTA//TOKEN//_Q_{k}" in stoi
    }
    return ids, set(ids.values())


def apply_removal(
    codes, keep, max_len, ev_start, ev_time_us, t_prev_us, time_id_of_bin, time_id_set, prefix_len
):
    """Delete the withheld tokens as events: (codes, mask, number of events that disappeared).

    An event that loses all its content disappears with its time-gap token, and the time-gap token
    of every surviving event is recomputed, as if the tokeniser had never seen what was removed.
    """
    n_tokens = int((codes != PAD).sum())
    body = codes[prefix_len:n_tokens]
    keep_body = keep[prefix_len:n_tokens]
    bounds = list(ev_start) + [len(body)]
    out = list(codes[:prefix_len])
    previous_time = t_prev_us
    disappeared = 0
    for e in range(len(ev_start)):
        a, b = int(bounds[e]), int(bounds[e + 1])
        if b <= a:
            continue
        tokens, kept = body[a:b], keep_body[a:b]
        has_time_gap = int(tokens[0]) in time_id_set
        content = tokens[1:] if has_time_gap else tokens
        content_kept = kept[1:] if has_time_gap else kept
        if len(content) and not content_kept.any():
            disappeared += 1
            continue
        if has_time_gap and previous_time >= 0:
            out.append(time_id_of_bin[time_bin(int(ev_time_us[e]) - previous_time)])
        elif has_time_gap:
            out.append(int(tokens[0]))
        out.extend(int(x) for x in content[content_kept])
        previous_time = int(ev_time_us[e])
    out = np.array(out[:max_len], dtype=np.int64)
    result = np.zeros(max_len, dtype=np.int64)
    result[: len(out)] = out
    return result, (result != PAD).astype(np.int64), disappeared


def check_removal(original, valid, eligible, keep, new_codes, time_id_set, prefix_len, fraction):
    """Check one record after removal and return the fraction of its eligible tokens withheld.

    The prefix must be intact and the kept content unchanged and in order; only time-gap tokens
    may differ.
    """
    kept = original[keep & valid]
    new = new_codes[new_codes != PAD]
    assert np.array_equal(new[:prefix_len], original[:prefix_len]), "prefix changed"
    before = [int(x) for x in kept[prefix_len:] if int(x) not in time_id_set]
    after = [int(x) for x in new[prefix_len:] if int(x) not in time_id_set]
    assert before == after, "kept content tokens changed under removal"
    n_eligible = int(eligible.sum())
    realized = int((eligible & ~keep).sum()) / max(n_eligible, 1)
    assert abs(realized - fraction) < max(
        0.02, 2.0 / max(n_eligible, 1)
    ), f"realized {realized:.3f} != requested {fraction:.3f}"
    return realized
