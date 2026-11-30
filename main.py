#!/usr/bin/env python3
"""Vibration trend classification and onset estimation."""
from __future__ import annotations

import json
import os
from pathlib import Path


def median(a: list[float]) -> float:
    b = sorted(a)
    n = len(b)
    if not n:
        return 0.0
    if n % 2:
        return b[n // 2]
    return 0.5 * (b[n // 2 - 1] + b[n // 2])


def mad(a: list[float], m: float | None = None) -> float:
    if not a:
        return 0.0
    if m is None:
        m = median(a)
    return median([abs(x - m) for x in a])


def robust_baseline(vals: list[float]) -> float:
    if len(vals) < 3:
        return median(vals)
    m = median(vals)
    s = mad(vals, m) or 0.05 * m
    trimmed = [x for x in vals if x <= m + 4 * s]
    if len(trimmed) < max(3, len(vals) // 2):
        trimmed = vals
    return median(trimmed)


def detect_floor(values: list[float]) -> float | None:
    vs = sorted(values)
    n = len(vs)
    vmin = vs[0]
    best: tuple[float, float] | None = None
    # Scan gaps; medians of sorted prefixes/suffixes are O(1).
    for j in range(1, n - 5):
        lo, hi = vs[j], vs[j + 1]
        if lo <= 0:
            continue
        ratio = hi / lo
        if ratio < 3:
            continue
        n_lo, n_hi = j + 1, n - j - 1
        if n_lo < 2 or n_hi < 8:
            continue
        high_med = vs[j + 1 + (n_hi - 1) // 2]
        low_med = vs[(n_lo - 1) // 2]
        if lo > 0.25 * high_med:
            continue
        if low_med > 3.0 * vmin and lo > 5 * vmin:
            continue
        if high_med < 3 * low_med and ratio < 5:
            continue
        score = ratio * min(n_lo, 25)
        if best is None or score > best[0]:
            best = (score, (lo * hi) ** 0.5)
    if best:
        return best[1]
    # Interleaved floor: try a few percentile cuts only (O(1) each).
    best_gap: tuple[float, float] | None = None
    for frac in (0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45):
        j = int(frac * (n - 1))
        if j < 8 or j > n - 13:
            continue
        lows, highs = vs[: j + 1], vs[j + 1 :]
        low_med = vs[j // 2]
        high_med = highs[(len(highs) - 1) // 2]
        if high_med < 2.5 * low_med:
            continue
        if low_med > 3.5 * vmin:
            continue
        if min(highs) < 1.4 * max(lows) and high_med < 3 * low_med:
            continue
        # Tightness of the low cluster via IQR-ish span.
        low_q = lows[len(lows) // 4]
        if lows[-1] > 3 * low_med and (lows[-1] - low_q) > 0.55 * low_med * 2:
            continue
        gap = high_med / low_med
        if best_gap is None or gap > best_gap[0]:
            thr = (
                (max(lows) * min(highs)) ** 0.5
                if min(highs) > max(lows)
                else 0.5 * (low_med + high_med)
            )
            best_gap = (gap, thr)
    return best_gap[1] if best_gap else None


def remove_glitches(t: list[float], v: list[float]) -> tuple[list[float], list[float]]:
    n = len(v)
    if n < 8:
        return t, v
    keep = [True] * n
    for i in range(n):
        lo, hi = max(0, i - 4), min(n, i + 5)
        neigh = [v[j] for j in range(lo, hi) if j != i]
        m = median(neigh)
        s = mad(neigh, m) or 0.05 * abs(m) or 1e-12
        if v[i] > m + 8 * s and v[i] > 1.8 * m:
            left = v[i - 1] if i else m
            right = v[i + 1] if i + 1 < n else m
            if left < m + 4 * s and right < m + 4 * s:
                keep[i] = False
    return [t[i] for i in range(n) if keep[i]], [v[i] for i in range(n) if keep[i]]


def classify(timestamps: list[float], values: list[float]) -> tuple[str, float | None]:
    thr = detect_floor(values)
    if thr is None:
        at, av = list(timestamps), list(values)
    else:
        at = [ti for ti, vi in zip(timestamps, values) if vi >= thr]
        av = [vi for vi in values if vi >= thr]
    if len(at) < 15 or at[-1] - at[0] < 14:
        return "insufficient_data", None
    at, av = remove_glitches(at, av)
    if len(at) < 15 or at[-1] - at[0] < 14:
        return "insufficient_data", None

    n = len(at)
    t0, t1 = at[0], at[-1]
    span = t1 - t0
    early_end = min(t0 + max(12.0, 0.28 * span), t1 - 14)
    early_idx = [i for i in range(n) if at[i] <= early_end]
    if len(early_idx) < 6:
        early_idx = list(range(min(n, max(6, n // 3))))
        early_end = at[early_idx[-1]]
    early_vals = [av[i] for i in early_idx]
    base = robust_baseline(early_vals)
    noise = mad(early_vals, base) or 0.04 * base
    need_early = max(2.8 * noise, 0.12 * base)

    # Suffix maxima so each candidate is O(1) in the post length.
    smax = [0.0] * n
    smax[-1] = av[-1]
    for i in range(n - 2, -1, -1):
        smax[i] = av[i] if av[i] > smax[i + 1] else smax[i + 1]
    late10 = median(av[-min(10, n) :])

    def is_change(k: int) -> bool:
        if at[k - 1] - t0 < 10:
            return False
        if t1 - at[k] < 3:
            return False
        local_pre = av[max(0, k - 12) : k]
        ref = robust_baseline(local_pre)
        local_noise = mad(local_pre, ref) or 0.04 * ref
        need_local = max(2.8 * local_noise, 0.12 * ref)
        w = min(7, n - k)
        if w < 3:
            return False
        post_early = av[k : k + w]
        post_early_m = median(post_early)
        peak = smax[k]
        local_ok = post_early_m >= ref + need_local or post_early_m >= ref * 1.18
        early_ok = post_early_m >= base + need_early
        already_high = ref >= base + 0.7 * need_early
        if already_high:
            if not local_ok:
                return False
        elif not (local_ok and early_ok):
            return False
        elev_n = sum(1 for x in post_early if x >= ref + 0.55 * need_local)
        if elev_n < max(2, (w + 1) // 2):
            return False
        elev_persist = late10 >= ref + 0.4 * need_local
        if not already_high:
            elev_persist = elev_persist or late10 >= base + 0.5 * need_early
        spike_like = peak >= max(ref, base) + need_local and late10 <= ref + 0.45 * (peak - ref)
        if not elev_persist and not spike_like:
            return False
        if abs(post_early_m - base) / max(base, 1e-9) < 0.12 and post_early_m < base + need_early:
            return False
        return True

    onset_k = None
    for pass_early_gate in (True, False):
        for k in range(6, n - 2):
            if pass_early_gate and at[k] <= early_end:
                continue
            if is_change(k):
                onset_k = k
                break
        if onset_k is not None:
            break
    if onset_k is None:
        return "no_change", None

    k = onset_k
    local_pre = av[max(0, k - 12) : k]
    ref = robust_baseline(local_pre)
    need = max(2.8 * (mad(local_pre, ref) or 0.04 * ref), 0.12 * ref)
    i = k
    while i > 6 and at[i - 1] - t0 >= 10 and av[i - 1] >= ref + 0.35 * need:
        i -= 1
    while i < n and av[i] < ref + 0.55 * need:
        i += 1
    if i >= n:
        i = k
    k = i
    onset_t = 0.5 * (at[k - 1] + at[k]) if k > 0 else at[k]

    n_pre, n_post = k, n - k
    pre_span = at[k - 1] - t0 if k else 0
    post_span = t1 - at[k] if k < n else 0
    post = av[k:]
    ref = robust_baseline(av[max(0, k - 15) : k]) if k else base
    need = max(2.8 * (mad(av[max(0, k - 15) : k], ref) or 0.04 * ref), 0.12 * ref)
    late_m = median(post[-min(12, len(post)) :])
    early_post = median(post[: min(10, len(post))])
    # Bound classification sorts on long posts.
    mid_start = min(5, len(post) // 4)
    mid_slice = post[mid_start:]
    if len(mid_slice) > 400:
        step = len(mid_slice) // 400
        mid_slice = mid_slice[::step]
    mid_late = median(mid_slice) if mid_slice else median(post)
    peak = smax[k]
    post_med = mid_late if len(post) > 40 else median(post)

    confirmed = n_pre >= 6 and pre_span >= 10 and n_post >= 7 and post_span >= 14
    if not confirmed:
        if 2 <= n_post <= 5:
            mid = 0.5 * (at[k - 1] + at[k]) if k else at[k]
            if t1 - mid < 7:
                return "insufficient_data", None
        if n_post == 6 or (7 <= post_span < 14):
            return "insufficient_data", None
        return "no_change", None

    recovered = (
        peak >= ref * 1.25
        and late_m <= ref + 0.4 * (peak - ref)
        and late_m < early_post * 0.9
    )
    rising = late_m > early_post * 1.25 and late_m > mid_late * 1.08 and late_m > ref * 1.4
    if late_m > post_med * 1.2 and late_m > early_post * 1.2 and late_m > ref * 1.4:
        rising = True
    plateau = (
        late_m >= ref * 1.15
        and mid_late >= ref * 1.15
        and abs(late_m - mid_late) / max(mid_late, 1e-9) < 0.25
    )

    if recovered:
        return "spike_recovery", onset_t
    if rising and not plateau:
        return "sustained_rise", onset_t
    if plateau or late_m >= ref + 0.5 * need or late_m >= ref * 1.10:
        return "step_stable", onset_t
    if rising:
        return "sustained_rise", onset_t
    return "no_change", None


def main() -> None:
    in_dir = Path(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
    out_dir = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in sorted(in_dir.glob("*.in")):
        data = json.loads(path.read_text(encoding="utf-8"))
        label, onset = classify(data["timestamps"], data["values"])
        out = {"label": label, "onset_time": onset}
        (out_dir / f"{path.stem}.out").write_text(
            json.dumps(out, separators=(",", ":")) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
