"""Vibration trend classification and onset estimation.

Reads irregularly sampled vibration series (timestamps in elapsed days,
positive amplitudes) and classifies the underlying baseline trend:
sustained_rise / step_stable / spike_recovery / no_change /
insufficient_data, estimating the onset time of any change.

Method (all original work, standard library only):
  1. Work in log10(value): baselines are multiplicative, so level shifts
     are additive in log space and noise is roughly homoscedastic.
  2. Separate "floor" readings (low values logged while the sensor is
     inactive) from active readings: the floor is a tight low cluster
     separated from the active values by the first large gap in the
     sorted log-values below the median, with a time-local rescue for
     readings that sit near the local active level (recurring operating
     levels must not be mistaken for floor).
  3. Remove isolated glitches (single readings far from the local
     median whose neighbours are on-level) for level estimation only;
     glitches still count as active readings for the data rules.
  4. Apply the data rules (A: <15 active readings; B: active span
     <14 days) -> insufficient_data.
  5. Segment the time-binned active series with exact dynamic
     programming (Gaussian cost, BIC-style penalty scaled to a robust
     noise estimate) and classify the shape: flat -> no_change; one
     step to a persistent plateau -> step_stable; a rise that keeps
     rising through the end -> sustained_rise; a rise that returns
     (mostly) to the earlier baseline -> spike_recovery.  A departure
     that cannot be confirmed (too few / too short post-onset data,
     rule C tail) -> insufficient_data.
  6. Refine the onset from the pre-change upper envelope: scan back
     from the end of the elevation for the last reading at or below
     the envelope, and report the midpoint between it and the next
     active reading (inside the bracketing interval, so within the
     4-day tolerance).
"""

import bisect
import json
import math
import os
import statistics

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")

# --- small robust helpers -------------------------------------------------

def _median(xs):
    return statistics.median(xs)


def _mad_sigma(xs):
    """Robust sigma from median absolute deviation."""
    if len(xs) < 2:
        return 0.0
    m = _median(xs)
    return 1.4826 * _median([abs(x - m) for x in xs])


def _clamp(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)


# --- floor / active separation ---------------------------------------------

def separate_floor(t, y):
    """Return a boolean list: True where the reading is active.

    The floor is the tight low cluster of log-values, separated from the
    active values by the largest gap of >=0.18 dex in the sorted
    log-values below the median (the first gap can sit inside a
    spread-out floor cluster).  Readings first marked as floor are
    rescued if they sit within 0.2 dex of the local active level
    (a recurring operating level, not floor).
    """
    n = len(y)
    if n == 0:
        return []
    order = sorted(range(n), key=lambda i: y[i])
    sy = [y[i] for i in order]
    med = sy[n // 2]
    thr = None
    best_gap = 0.0
    for a, b in zip(sy, sy[1:]):
        if b > med:
            break
        gap = b - a
        if gap >= 0.18 and gap > best_gap:
            # the floor must stay a minority of the readings
            below = sum(1 for v in sy if v <= a)
            if below < 0.4 * n:
                best_gap = gap
                thr = 0.5 * (a + b)
    if thr is None:
        return [True] * n
    active = [v > thr for v in y]
    act_idx = [i for i, a in enumerate(active) if a]
    if not act_idx:
        return [True] * n
    act_t = [t[i] for i in act_idx]
    for i in range(n):
        if active[i]:
            continue
        p = bisect.bisect_left(act_t, t[i])
        near = act_idx[max(0, p - 6):p + 6]
        if not near:
            continue
        local = _median([y[j] for j in near])
        if abs(y[i] - local) <= 0.2:
            active[i] = True
    return active


# --- glitch removal (level estimation only) ---------------------------------

def remove_glitches(t, y):
    """Return a boolean list over the given (active) readings: True =
    keep for level estimation.  A reading is a glitch when both
    immediate neighbours sit on the local level while it deviates far.
    """
    n = len(y)
    keep = [True] * n
    if n < 5:
        return keep
    sig = _mad_sigma([y[i + 1] - y[i] for i in range(n - 1)]) / math.sqrt(2.0)
    dev = max(0.30, 5.0 * sig)
    for i in range(n):
        lo = max(0, i - 5)
        hi = min(n, i + 6)
        local = _median(y[lo:hi])
        if abs(y[i] - local) <= dev:
            continue
        # isolated? both immediate neighbours on-level
        ok = True
        for j in (i - 1, i + 1):
            if 0 <= j < n and abs(y[j] - local) > 0.15:
                ok = False
                break
        if ok:
            keep[i] = False
    return keep


# --- time binning ------------------------------------------------------------

def bin_series(t, y, w):
    """Median per time bin of width w days. Returns (centres, medians)."""
    if not t:
        return [], []
    t0 = t[0]
    bins = {}
    for ti, yi in zip(t, y):
        b = int((ti - t0) / w)
        bins.setdefault(b, []).append(yi)
    cs, ms = [], []
    for b in sorted(bins):
        cs.append(t0 + (b + 0.5) * w)
        ms.append(_median(bins[b]))
    return cs, ms


# --- exact segmentation (dynamic programming) ---------------------------------

def dp_segment(x, t, min_bins, min_span, penalty):
    """Optimal partition of x into segments.

    A segment needs >= min_bins points and must span >= min_span days
    (time, not bin count: with sparse sampling a bin-count minimum
    would forbid every split).  Cost of a segment is its (unweighted)
    sum of squared errors around its mean, plus `penalty` per segment.
    Returns a list of (start, end) index pairs, end exclusive.
    """
    n = len(x)
    if n < 2 * min_bins:
        return [(0, n)]
    pre = [0.0]
    pre2 = [0.0]
    for v in x:
        pre.append(pre[-1] + v)
        pre2.append(pre2[-1] + v * v)

    def cost(i, j):
        m = j - i
        s = pre[j] - pre[i]
        s2 = pre2[j] - pre2[i]
        c = s2 - s * s / m
        return c if c > 0.0 else 0.0

    INF = float("inf")
    dp = [INF] * (n + 1)
    bk = [-1] * (n + 1)
    dp[0] = -penalty  # first segment pays no extra penalty
    for j in range(min_bins, n + 1):
        for i in range(0, j - min_bins + 1):
            if dp[i] == INF:
                continue
            if t[j - 1] - t[i] < min_span:
                continue
            c = dp[i] + penalty + cost(i, j)
            if c < dp[j]:
                dp[j] = c
                bk[j] = i
    # if no split was affordable, the whole series is one segment
    if bk[n] < 0:
        return [(0, n)]
    segs = []
    j = n
    while j > 0:
        i = bk[j]
        if i < 0:
            return [(0, n)]
        segs.append((i, j))
        j = i
    segs.reverse()
    return segs


def _seg_levels(x, segs):
    return [_median(x[a:b]) for a, b in segs]


def _theil_sen(t, x):
    """Robust linear slope (median of pairwise slopes, sampled)."""
    n = len(x)
    if n < 3:
        return 0.0
    slopes = []
    step = 1 if n <= 60 else (n // 60 + 1)
    idx = list(range(0, n, step))
    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            dt = t[idx[b]] - t[idx[a]]
            if dt > 1e-9:
                slopes.append((x[idx[b]] - x[idx[a]]) / dt)
    return _median(slopes) if slopes else 0.0


# --- onset refinement ---------------------------------------------------------

def _quantile(sorted_xs, q):
    if not sorted_xs:
        return 0.0
    pos = q * (len(sorted_xs) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_xs) - 1)
    return sorted_xs[lo] + (sorted_xs[hi] - sorted_xs[lo]) * (pos - lo)


def walk_back_onset(tc, yc, split_t, pre_level, delta):
    """First reading that departs from pre_level at/after the change.

    Scan backwards from the first reading at/after split_t while
    readings stay above pre_level + delta; the onset is the midpoint
    between the first elevated reading and the previous active
    reading.  For a gradual rise the split sits mid-rise, so the scan
    may legitimately travel a long way back; only if it reaches the
    very first reading do we fall back to the split itself.
    """
    n = len(tc)
    j = bisect.bisect_left(tc, split_t)
    if j >= n:
        j = n - 1
    k = j
    while k > 0 and yc[k - 1] > pre_level + delta:
        k -= 1
    if k == 0:
        return split_t
    return 0.5 * (tc[k - 1] + tc[k])


# --- main classification -------------------------------------------------------

def _raw_sigma(tc, yc):
    """Robust noise of clean active log-values: MAD of residuals vs a
    rolling median (11-reading window)."""
    n = len(yc)
    if n < 5:
        return 0.0
    res = []
    for i in range(n):
        lo = max(0, i - 5)
        hi = min(n, i + 6)
        res.append(yc[i] - _median(yc[lo:hi]))
    return _mad_sigma(res)


def _peak_median(ts, xs):
    """Max of a 3-point rolling median; returns (level, centre time)."""
    n = len(xs)
    best = xs[0]
    bt = ts[0]
    for i in range(n):
        lo = max(0, i - 1)
        hi = min(n, i + 2)
        m = _median(xs[lo:hi])
        if m > best:
            best, bt = m, ts[i]
    return best, bt


def classify(t_raw, v_raw):
    """Return (label, onset_time or None)."""
    n = len(t_raw)
    if n == 0:
        return "insufficient_data", None
    y = [math.log10(v) if v > 0 else -9.0 for v in v_raw]
    active = separate_floor(t_raw, y)
    ta = [t for t, a in zip(t_raw, active) if a]
    ya = [v for v, a in zip(y, active) if a]
    na = len(ta)
    # Rule A: fewer than 15 active readings.
    if na < 15:
        return "insufficient_data", None
    # Rule B: active span under 14 days.
    if ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None

    keep = remove_glitches(ta, ya)
    tc = [t for t, k in zip(ta, keep) if k]
    yc = [v for v, k in zip(ya, keep) if k]
    if len(tc) < 15:
        tc, yc = ta, ya

    span = tc[-1] - tc[0]
    # time-binned medians for shape analysis
    w = max(0.5, span / 120.0)
    bc, bx = bin_series(tc, yc, w)
    nb = len(bx)
    if nb < 4:
        return "no_change", None
    # noise scales: binned-diff sigma drives the DP penalty; raw MAD
    # sigma drives the classification threshold (robust to spikes)
    diffs = [bx[i + 1] - bx[i] for i in range(nb - 1)]
    sigma = _mad_sigma(diffs) / math.sqrt(2.0)
    sigma = max(sigma, 0.005)
    thresh = max(0.07, 3.0 * _raw_sigma(tc, yc))

    minlen = 3
    penalty = 4.0 * sigma * sigma * math.log(max(nb, 3))
    segs = dp_segment(bx, bc, minlen, 7.0, penalty)
    # cap the segment count: merge the weakest splits if too many
    while len(segs) > 6:
        levels = _seg_levels(bx, segs)
        gaps = [abs(levels[i + 1] - levels[i]) for i in range(len(levels) - 1)]
        m = min(range(len(gaps)), key=lambda i: gaps[i])
        segs = segs[:m] + [(segs[m][0], segs[m + 1][1])] + segs[m + 2:]
    levels = _seg_levels(bx, segs)

    # start / end levels from the clean active readings
    def level_in(t_lo, t_hi):
        vals = [v for t, v in zip(tc, yc) if t_lo <= t <= t_hi]
        return _median(vals) if vals else None

    start_level = level_in(tc[0], tc[0] + 14.0)
    end_level = level_in(tc[-1] - 14.0, tc[-1])
    if start_level is None:
        start_level = levels[0]
    if end_level is None:
        end_level = levels[-1]
    slope = _theil_sen(bc, bx)

    # smoothed binned series + its peak.  A spike is a short
    # elevation the DP cannot isolate (minimum segment ~7 days), so
    # the peak is taken over the whole series; the duration filter
    # below keeps an early glitch/transient from posing as a spike.
    pre0 = levels[0]
    sb = []
    for i in range(nb):
        lo = max(0, i - 1)
        hi = min(nb, i + 2)
        sb.append(_median(bx[lo:hi]))
    peak_idx = max(range(nb), key=lambda i: sb[i])
    peak_level, peak_time = sb[peak_idx], bc[peak_idx]
    peak_elev = peak_level - pre0
    elev = [v > pre0 + thresh for v in sb]
    a = peak_idx
    while a > 0 and elev[a - 1]:
        a -= 1
    b = peak_idx
    while b < nb - 1 and elev[b + 1]:
        b += 1
    elev_span = bc[b] - bc[a]

    # is there any real departure at all?
    level_range = max(levels) - min(levels)
    trend_move = abs(slope) * span
    tail3 = _median(yc[-3:])
    tail_elev = tail3 - pre0
    if (level_range < thresh and trend_move < thresh
            and peak_elev < thresh and tail_elev < thresh):
        return "no_change", None

    # primary change: the largest upward jump between consecutive
    # segments, else the strongest trend break
    jump = 0.0
    jump_i = -1
    for i in range(len(levels) - 1):
        d = levels[i + 1] - levels[i]
        if d > jump:
            jump, jump_i = d, i
    if jump_i >= 0:
        split_dp = bc[segs[jump_i + 1][0]]
        pre_level = levels[jump_i]
    else:
        split_dp = None
        pre_level = start_level

    # shape first (levels only): a spike peaks, stays up for a
    # multi-day run, then comes back down toward the earlier baseline.
    # A brief transient after a gap is not a spike.
    is_spike = (peak_elev >= thresh
                and (peak_level - levels[-1]) >= 0.5 * peak_elev
                and elev_span >= 1.5)

    # onset anchor: for a spike, the start of its elevated run (the
    # DP jump may sit on an unrelated drift); for a step/rise, the
    # DP boundary; with no jump at all, the elevated run's start.
    if is_spike:
        split_t = bc[a]
    elif split_dp is not None:
        split_t = split_dp
    elif any(elev):
        split_t = bc[a]
    else:
        split_t = bc[-1]

    # onset: walk back from the split to the last reading at or below
    # the pre-change upper envelope.  The envelope tracks the top of
    # the pre-change wobble: when the first segment's values spread
    # widely (recurring operating levels / cycles) it is the segment
    # maximum, otherwise the 90th percentile.  A fixed offset above
    # the baseline is late for gradual rises, while a low percentile
    # lets the walk run through a wobble.  The envelope is capped
    # below the post-change level so a small step is not swallowed,
    # and floored at the baseline plus a little noise when the first
    # segment is short.
    t_cut = bc[segs[0][1] - 1] + 0.5 * w
    first_vals = sorted(v for t, v in zip(tc, yc) if t <= t_cut)
    if len(first_vals) >= 10:
        q90 = _quantile(first_vals, 0.90)
        q10 = _quantile(first_vals, 0.10)
        if q90 - q10 > 0.08:
            envelope = first_vals[-1]
        else:
            envelope = q90
    else:
        envelope = pre0 + max(0.06, 2.5 * sigma)
    envelope = max(envelope, pre0 + 0.03)
    ref_level = peak_level if is_spike else levels[-1]
    cap = pre_level + 0.5 * max(0.0, ref_level - pre_level)
    if envelope > cap:
        envelope = cap
    onset = walk_back_onset(tc, yc, split_t, envelope, 0.0)
    onset = _clamp(onset, ta[0], ta[-1])

    # confirmation: enough ACTIVE readings (glitches included) on
    # both sides of the onset, per the spec
    pre_ts = [t for t in ta if t < onset]
    post_ts = [t for t in ta if t >= onset]
    n_pre = len(pre_ts)
    n_post = len(post_ts)
    span_pre = (pre_ts[-1] - pre_ts[0]) if n_pre else 0.0
    span_post = (post_ts[-1] - post_ts[0]) if n_post else 0.0
    if n_pre < 6 or span_pre < 10.0 or n_post < 7 or span_post < 14.0:
        # A tail that decays back toward the baseline is a restart
        # transient, not a rule-C departure (the spec: a restart
        # transient does not trigger C): it does not count as a
        # change.  A genuine rule-C tail stays elevated to the end.
        if span_post < 14.0 and n_post >= 2:
            post_vals = [v for t, v in zip(tc, yc) if t >= onset]
            if len(post_vals) >= 2:
                peak_post = max(post_vals)
                last_post = _median(post_vals[-2:])
                if last_post < pre0 + 0.5 * max(0.0, peak_post - pre0):
                    return "no_change", None
        return "insufficient_data", None

    # final label
    if is_spike:
        return "spike_recovery", onset

    # rise measured against the pre-change level: the median of the
    # segment levels before the primary jump (a single segment just
    # before the jump can be biased by drift or a cycle phase, while
    # the median over the whole pre-change run is not)
    if jump_i >= 0:
        pre_rise = _median(levels[:jump_i + 1])
    else:
        pre_rise = start_level
    rise_local = levels[-1] - pre_rise
    total_rise = levels[-1] - levels[0]
    if rise_local >= thresh:
        last_seg = segs[-1]
        last_slope = _theil_sen(bc[last_seg[0]:last_seg[1]],
                                bx[last_seg[0]:last_seg[1]])
        last_span = bc[last_seg[1] - 1] - bc[last_seg[0]] \
            if last_seg[1] - last_seg[0] > 1 else 0.0
        big_r = max(0.5 * thresh, 0.2 * total_rise)
        big_n = max(thresh, 0.3 * total_rise)
        rising_at_end = last_slope * max(last_span, 1.0) > big_r
        n_up = sum(1 for i in range(len(levels) - 1)
                   if levels[i + 1] - levels[i] > big_n)
        gradual = jump < 0.6 * max(total_rise, 1e-9)
        if rising_at_end or n_up >= 2 or gradual:
            return "sustained_rise", onset
        return "step_stable", onset

    return "no_change", None

def process_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as f:
        line = f.read().strip()
    data = json.loads(line)
    t = [float(x) for x in data["timestamps"]]
    v = [float(x) for x in data["values"]]
    try:
        label, onset = classify(t, v)
    except Exception:
        label, onset = "no_change", None
    if label in ("sustained_rise", "step_stable", "spike_recovery"):
        if onset is None:
            onset = float(t[len(t) // 2])
        onset = _clamp(float(onset), t[0], t[-1])
    else:
        onset = None
    out = {"label": label, "onset_time": onset}
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(out) + "\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    if not names:
        return
    for fn in names:
        stem = fn[:-3]
        process_file(os.path.join(in_dir, fn),
                     os.path.join(out_dir, stem + ".out"))


if __name__ == "__main__":
    main()
