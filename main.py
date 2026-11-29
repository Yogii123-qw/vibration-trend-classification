"""Vibration trend classification and onset estimation.

Reads one JSON line {timestamps, values} from MAKEFUN_INPUT_DIR and writes
one JSON line {label, onset_time} to MAKEFUN_OUTPUT_DIR. Python 3.13 stdlib
only. All level work is done in log10 space because the data is
multiplicative: floor readings sit far below the active baseline, noise is
heavy tailed, and steps and rises are ratios, not absolute differences.
"""

import json
import math
import os
import statistics

LOG = math.log10


def med(xs):
    return statistics.median(xs)


def mad(xs, center):
    if not xs:
        return 0.0
    return med([abs(x - center) for x in xs]) or 0.0


def to_log(v):
    if v is None or v <= 0:
        return -9.0
    try:
        return LOG(v)
    except (ValueError, OverflowError):
        return -9.0


def separate(ts, vals):
    """Split readings into floor and active.

    Returns (active_ts, active_log, clean_ts, clean_log) where active keeps
    every non-floor timestamp (glitches included, per the rules) and clean
    drops glitch values from level statistics.
    """
    n = len(ts)
    lg = [to_log(v) for v in vals]
    order = sorted(range(n), key=lambda i: lg[i])
    slg = [lg[i] for i in order]
    best_gap, best_k = 0.0, -1
    for k in range(n - 1):
        g = slg[k + 1] - slg[k]
        if g > best_gap:
            best_gap, best_k = g, k
    floor = [False] * n
    if best_gap >= 0.4:
        thr = (slg[best_k] + slg[best_k + 1]) / 2.0
        for i in range(n):
            if lg[i] < thr:
                floor[i] = True
    elif best_gap >= 0.15:
        # Small gap: trust it only when floor and active coexist in time
        # (recurring operating levels), never for a pure prefix/suffix split.
        thr = (slg[best_k] + slg[best_k + 1]) / 2.0
        lo_t = [ts[i] for i in range(n) if lg[i] < thr]
        hi_t = [ts[i] for i in range(n) if lg[i] >= thr]
        if lo_t and hi_t:
            span = ts[-1] - ts[0]
            ov = min(lo_t[-1], hi_t[-1]) - max(lo_t[0], hi_t[0])
            if span > 0 and ov > 0.30 * span:
                for i in range(n):
                    if lg[i] < thr:
                        floor[i] = True
    n_floor = sum(floor)
    n_hi = n - n_floor
    if n_floor and n_hi <= 3:
        # The "high" cluster is a couple of stray readings, not a regime.
        floor = [False] * n
        n_floor = 0
    if n_floor and n_floor <= 3:
        # A couple of isolated low readings are glitches, not a floor.
        floor = [False] * n
    act_idx = [i for i in range(n) if not floor[i]]
    act_ts = [ts[i] for i in act_idx]
    act_lg = [lg[i] for i in act_idx]
    # Glitch values: isolated points far from both neighbouring medians.
    drop = set()
    m = len(act_idx)
    for a in range(m):
        prev = act_lg[max(0, a - 3):a]
        nxt = act_lg[a + 1:a + 4]
        if prev and nxt and abs(med(prev) - med(nxt)) < 0.15:
            if abs(act_lg[a] - med(prev)) > 0.7 and abs(act_lg[a] - med(nxt)) > 0.7:
                drop.add(a)
    clean_ts = [act_ts[a] for a in range(m) if a not in drop]
    clean_lg = [act_lg[a] for a in range(m) if a not in drop]
    return act_ts, act_lg, clean_ts, clean_lg


def winslope(ts, ys):
    """Slope in dex/day from tertile window medians (immune to duplicate
    timestamps and to a short ramp at the start of the window)."""
    if len(ts) < 6:
        return 0.0
    t0, t1 = ts[0], ts[-1]
    if t1 - t0 < 1:
        return 0.0
    third = (t1 - t0) / 3.0
    a = [y for tt, y in zip(ts, ys) if tt <= t0 + third]
    b = [y for tt, y in zip(ts, ys) if tt >= t0 + 2 * third]
    ta = [tt for tt in ts if tt <= t0 + third]
    tb = [tt for tt in ts if tt >= t0 + 2 * third]
    if not a or not b or not ta or not tb:
        return 0.0
    dt = med(tb) - med(ta)
    if dt < 1:
        return 0.0
    return (med(b) - med(a)) / dt


def onset_v1(ct, cv):
    """First sustained departure from a trailing 21-day local baseline.

    The trailing baseline adapts to the cycle phase, so a cycle peak does
    not read as a departure. A candidate needs its next-5 median and its
    readings 3..10 ahead both above baseline + threshold, which rejects
    restart transients and cycle bumps that decay back within days.
    """
    n = len(ct)
    for a in range(n - 10):
        prev = [cv[j] for j in range(a) if ct[a] - ct[j] <= 21.0]
        if len(prev) < 6:
            continue
        base = med(prev)
        th = max(0.08, 2.0 * mad(prev, base))
        if med(cv[a:a + 5]) > base + th and med(cv[a + 3:a + 10]) > base + th:
            return ct[a]
    return None


def onset_flatflat(ct, cv):
    """Onset for a step: the breakpoint minimising flat-plus-flat SSE.

    A line post-segment would absorb a small step as a slow drift, so a
    step onset is scored with two constants instead. Prefix sums keep the
    grid search O(N).
    """
    n = len(ct)
    s1 = [0.0] * (n + 1)
    s2 = [0.0] * (n + 1)
    for i in range(n):
        y = cv[i]
        s1[i + 1] = s1[i] + y
        s2[i + 1] = s2[i] + y * y

    def sse_const(a, b):
        cnt = b - a
        if cnt <= 0:
            return 0.0
        sy = s1[b] - s1[a]
        return (s2[b] - s2[a]) - sy * sy / cnt

    best = None
    for k in range(6, n - 7):
        if ct[k - 1] - ct[0] < 10 or ct[-1] - ct[k] < 14:
            continue
        cost = sse_const(0, k) + sse_const(k, n)
        if best is None or cost < best[0]:
            best = (cost, k)
    if best is None:
        return None
    return ct[best[1]]


def onset_piecewise(ct, cv):
    """Onset from a flat-plus-line piecewise fit in log space.

    A level-threshold departure lags a slow rise by threshold/slope, which
    can exceed the 4-day tolerance, so the onset is instead the breakpoint
    that minimises the total squared error of a constant pre-segment plus
    a linear post-segment. Prefix sums make the grid search O(N).
    """
    n = len(ct)
    s1 = [0.0] * (n + 1)
    s2 = [0.0] * (n + 1)
    st = [0.0] * (n + 1)
    sty = [0.0] * (n + 1)
    st2 = [0.0] * (n + 1)
    for i in range(n):
        y = cv[i]
        t = ct[i]
        s1[i + 1] = s1[i] + y
        s2[i + 1] = s2[i] + y * y
        st[i + 1] = st[i] + t
        sty[i + 1] = sty[i] + t * y
        st2[i + 1] = st2[i] + t * t

    def sse_const(a, b):
        cnt = b - a
        if cnt <= 0:
            return 0.0
        sy = s1[b] - s1[a]
        return (s2[b] - s2[a]) - sy * sy / cnt

    def sse_line(a, b):
        cnt = b - a
        if cnt <= 1:
            return 0.0
        sy = s1[b] - s1[a]
        syy = s2[b] - s2[a]
        sx = st[b] - st[a]
        sxy = sty[b] - sty[a]
        sxx = st2[b] - st2[a]
        den = cnt * sxx - sx * sx
        if abs(den) < 1e-9:
            return syy - sy * sy / cnt
        ss = syy - sy * sy / cnt - (cnt * sxy - sx * sy) ** 2 / (cnt * den)
        return ss if ss > 0.0 else 0.0

    best = None
    for k in range(6, n - 7):
        if ct[k - 1] - ct[0] < 10 or ct[-1] - ct[k] < 14:
            continue
        cost = sse_const(0, k) + sse_line(k, n)
        if best is None or cost < best[0]:
            best = (cost, k)
    if best is None:
        return None
    return ct[best[1]]


def check_spike(ct, cv):
    """Return (label, onset) for a genuine spike with recovery, else None."""
    n = len(ct)
    if n < 15 or ct[-1] - ct[0] < 14:
        return None
    t0, t1 = ct[0], ct[-1]
    pre = [cv[j] for j in range(n) if ct[j] <= t0 + 0.30 * (t1 - t0)]
    if len(pre) < 6:
        pre = cv[:max(6, n // 4)]
    base = med(pre)
    mx = max(cv)
    if mx - base < 0.25:
        return None
    imx = cv.index(mx)
    # Elevated run containing the peak: values above base + 0.10 dex, broken
    # by any long sampling gap (a spike is one contiguous episode, and the
    # recovery readings after a weeks-long gap are not part of it).
    lo = imx
    while lo > 0 and cv[lo - 1] > base + 0.10 and ct[lo] - ct[lo - 1] <= 7.0:
        lo -= 1
    hi = imx
    while hi < n - 1 and cv[hi + 1] > base + 0.10 and ct[hi + 1] - ct[hi] <= 7.0:
        hi += 1
    run = cv[lo:hi + 1]
    run_t = ct[lo:hi + 1]
    if len(run) < 3 or run_t[-1] - run_t[0] < 1.0:
        return None
    if med(run) - base < 0.15:
        return None
    onset = ct[lo]
    # Confirmed-change preconditions on the onset itself.
    pre_n = sum(1 for tt in ct if tt < onset)
    pre_span = onset - ct[0] if pre_n else 0.0
    post = [j for j in range(n) if ct[j] >= onset]
    if pre_n < 6 or pre_span < 10 or len(post) < 7 or ct[-1] - onset < 14:
        return None
    # Recovery: the late post-onset readings return near the baseline.
    post_t = [ct[j] for j in post]
    post_v = [cv[j] for j in post]
    late = [v for tt, v in zip(post_t, post_v)
            if tt >= post_t[0] + 0.75 * (post_t[-1] - post_t[0])]
    # Recovery: the late post-onset readings return near the baseline. The
    # brief allows recovery "fully or mostly", and the public spike example
    # recovers to about 0.11 dex above its pre-spike median, so 0.15 dex.
    if not late:
        late = post_v[-max(6, len(post_v) // 4):]
    if med(late) - base > 0.15:
        return None
    return ("spike_recovery", onset)


def best_split(ct, cv):
    """Best two-median level split under the confirmed-change constraints.

    A mean-based prefix-sum scan ranks every split in O(N); the top few
    separated candidates are then scored exactly by median difference, so
    the cost stays linear even at 30000 points (a per-split median would
    be quadratic).
    """
    n = len(ct)
    ps = [0.0] * (n + 1)
    for i, y in enumerate(cv):
        ps[i + 1] = ps[i] + y
    ranked = []
    for k in range(6, n - 7):
        if ct[k - 1] - ct[0] < 10 or ct[-1] - ct[k] < 14:
            continue
        d = (ps[n] - ps[k]) / (n - k) - ps[k] / k
        ranked.append((abs(d), k))
    if not ranked:
        return None
    ranked.sort(reverse=True)
    chosen = []
    for _, k in ranked:
        if all(abs(k - c) > max(5, n // 50) for c in chosen):
            chosen.append(k)
        if len(chosen) >= 5:
            break
    best = None
    for k in chosen:
        d = med(cv[k:]) - med(cv[:k])
        if best is None or abs(d) > abs(best[0]):
            best = (d, k)
    return best


def check_rule_c(act_ts, act_lg, ct, cv):
    """Rule C: only 2-5 elevated active readings at the very end, spanning
    under 7 days from the midpoint rule. Returns True when it triggers."""
    n = len(ct)
    if n < 15 or ct[-1] - ct[0] < 14:
        return False
    # A return to an earlier high regime does not trigger C.
    early = med(cv[:max(6, n // 3)])
    for k in range(5, 1, -1):
        if k >= n:
            continue
        tail = cv[-k:]
        rest = cv[:-k]
        if len(rest) < 6:
            continue
        base = med(rest)
        if min(tail) <= base + 0.10:
            continue
        if abs(med(tail) - early) < 0.10:
            continue
        # A decaying tail is a restart transient, not a departure.
        if tail[-1] < tail[0] - 0.10:
            continue
        t_pre = ct[-k - 1]
        t_first = ct[-k]
        mid = (t_pre + t_first) / 2.0
        if ct[-1] - mid < 7.0:
            return True
    return False


def solve(ts, vals):
    if len(ts) < 4 or len(ts) != len(vals):
        return {"label": "insufficient_data", "onset_time": None}
    # The spec promises strictly increasing times, and the public examples
    # carry repeated end timestamps; sort once so every later span and
    # window computation is chronological and deterministic either way.
    order = sorted(range(len(ts)), key=lambda i: ts[i])
    ts = [ts[i] for i in order]
    vals = [vals[i] for i in order]
    act_ts, _act_lg, ct, cv = separate(ts, vals)
    # Rules A and B take precedence regardless of shape.
    if len(act_ts) < 15:
        return {"label": "insufficient_data", "onset_time": None}
    if act_ts[-1] - act_ts[0] < 14:
        return {"label": "insufficient_data", "onset_time": None}
    if len(ct) < 15:
        return {"label": "insufficient_data", "onset_time": None}
    sp = check_spike(ct, cv)
    if sp is not None:
        return {"label": sp[0], "onset_time": sp[1]}
    bs = best_split(ct, cv)
    if bs is None:
        label = "insufficient_data" if check_rule_c(act_ts, None, ct, cv) else "no_change"
        return {"label": label, "onset_time": None}
    d, k = bs
    pre, post = cv[:k], cv[k:]
    pooled = (mad(pre, med(pre)) + mad(post, med(post))) / 2.0
    if abs(d) <= max(0.05, 3.0 * pooled):
        label = "insufficient_data" if check_rule_c(act_ts, None, ct, cv) else "no_change"
        return {"label": label, "onset_time": None}
    # Rise versus step from the whole series, not from the split segment:
    # the split point lands late inside a gradual rise, so a post-split
    # slope understates it. A rise keeps climbing through the second half;
    # a step is flat there even though its end level is higher.
    t0, t1 = ct[0], ct[-1]
    span = t1 - t0
    early = [cv[j] for j in range(len(ct)) if ct[j] <= t0 + 0.25 * span]
    late = [cv[j] for j in range(len(ct)) if ct[j] >= t0 + 0.75 * span]
    mid = t0 + 0.5 * span
    sh_t = [ct[j] for j in range(len(ct)) if ct[j] >= mid]
    sh_v = [cv[j] for j in range(len(ct)) if ct[j] >= mid]
    if (med(late) - med(early)) > 0.10 and winslope(sh_t, sh_v) > 0.004:
        label = "sustained_rise"
    else:
        label = "step_stable"
    # Onset estimator by shape. A step is scored flat-plus-flat, because a
    # line post-segment would absorb a small step as a slow drift. A fast
    # rise is caught by the trailing-baseline departure, which tracks the
    # cycle phase; a slow rise lags any level threshold by threshold/slope,
    # so it is scored flat-plus-line instead.
    if label == "step_stable":
        onset = onset_flatflat(ct, cv)
    elif winslope(sh_t, sh_v) > 0.015:
        onset = onset_v1(ct, cv)
    else:
        onset = onset_piecewise(ct, cv)
    if onset is None:
        onset = ct[k]
    # The refined onset must still satisfy the confirmed-change constraints.
    pre_n = sum(1 for tt in ct if tt < onset)
    post_n = sum(1 for tt in ct if tt >= onset)
    if pre_n < 6 or post_n < 7 or onset - ct[0] < 10 or ct[-1] - onset < 14:
        onset = ct[k]
    return {"label": label, "onset_time": onset}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            data = json.loads(fh.readline())
        result = solve(data["timestamps"], data["values"])
        with open(os.path.join(out_dir, name[:-3] + ".out"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
