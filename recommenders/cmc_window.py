"""
Two-round search for a transition (e.g. a CMC) along one concentration.

Data in, suggestions out. No robot code and no units: concentrations are in whatever
units the caller uses, signals are whatever the dye gives (intensity or a ratio).

    round1_levels(top)                       -> round-1 concentrations (no CMC guess needed)
    recommend(conc, signal, direction, top)  -> round-2 concentrations + what was decided
    fit_check(conc, signal)                  -> does one sigmoid describe a finished curve?
    describe_flat(conc, signal, zero_signal) -> why a curve shows no transition

The rules and the evidence behind each number (simulation on the 11-30 three-dye SDS
run, and the literature review) are in docs/plans/adaptive_cmc_recommender.md.
"""
import math

import numpy as np
from scipy.optimize import curve_fit

# Round 1
ROUND1_LEVELS = 12
ROUND1_DECADES = 5.0          # top concentration down to top / 10**5
GUESS_BELOW = 100.0           # with a guess: guess / 100 ...
GUESS_ABOVE = 30.0            # ... to guess x 30 (clipped to the round-1 range)
# "Found a transition" (rule 3)
FOUND_SNR = 5.0               # fitted change >= 5 x scatter of the wells around the fit
MIN_SIDE_WELLS = 2            # wells on each side of the fitted midpoint
# Near the top (rule 4)
NEAR_TOP_SNR = 5.0            # top well moved by > 5 x scatter of the other wells
NEAR_TOP_DECADES = 1.0        # round 2 then fills top / 10 ... top
# Round-2 window (rule 1)
WINDOW_WIDTHS = 3.5           # half-width = round-1 step + 3.5 fitted widths ...
MIN_HALF_DECADES = math.log10(2.0)  # ... and at least 2x either side
TOP_EXTRA = 3.0               # top end reaches 3x further (other dyes may sit above round-1 dye)
PACKED_BELOW_DECADES = 0.5    # half-width below this: packed around the CMC (focus 2), else spread (focus 1)
# Fit
_LN9 = math.log(9.0)          # 10%..90% of a logistic step spans 2 ln 9 widths
_P95 = math.log(19.0)         # 95% point lies ln 19 widths past the midpoint
# fit_check: scatter around the fit > 3.5 x replicate scatter. Good 11-30 SDS fits reach 2.7x
# (coumarin-6 keeps rising a little above the CMC); a two-step curve gives ~25x.
POOR_FIT_FACTOR = 3.5


def round1_levels(top, n=ROUND1_LEVELS, decades=ROUND1_DECADES, guess=None):
    """n concentrations, evenly spaced in log, from top / 10**decades to top.
    With a guess: guess / 100 to guess x 30 instead, kept inside that range."""
    if top <= 0 or n < 2 or decades <= 0:
        raise ValueError("round1_levels needs top > 0, n >= 2 and decades > 0")
    lo, hi = math.log10(top) - decades, math.log10(top)
    if guess is not None:
        if guess <= 0:
            raise ValueError("guess must be positive")
        lo = max(lo, math.log10(guess / GUESS_BELOW))
        hi = min(hi, math.log10(guess * GUESS_ABOVE))
        if hi - lo < 1.0:
            raise ValueError(f"guess {guess:g} leaves less than one decade below the top ({top:g})")
    return [float(v) for v in 10 ** np.linspace(lo, hi, n)]


def _sigmoid(x, lo, hi, x0, w):
    return lo + (hi - lo) / (1.0 + np.exp(np.clip(-(x - x0) / w, -700, 700)))


def fit_sigmoid(conc, signal):
    """4-parameter sigmoid in log10 concentration (wells with conc > 0).
    Returns dict(lo, hi, x0, w, scatter, n) or None. x0 is kept inside the data range."""
    conc, signal = np.asarray(conc, float), np.asarray(signal, float)
    ok = (conc > 0) & np.isfinite(signal)
    x, y = np.log10(conc[ok]), signal[ok]
    if len(x) < 5 or np.ptp(x) == 0:
        return None
    order = np.argsort(x)
    x, y = x[order], y[order]
    k = int(np.argmax(np.abs(np.diff(y))))
    x0_guess = (x[k] + x[k + 1]) / 2
    best = None
    for w_guess in (0.05, 0.2, 0.5):
        try:
            p, _ = curve_fit(_sigmoid, x, y, p0=[y[:3].mean(), y[-3:].mean(), x0_guess, w_guess],
                             bounds=([-np.inf, -np.inf, x.min(), 0.005], [np.inf, np.inf, x.max(), 1.5]),
                             maxfev=4000)
        except (RuntimeError, ValueError):
            continue
        res = float(np.sum((_sigmoid(x, *p) - y) ** 2))
        if best is None or res < best[1]:
            best = (p, res)
    if best is None:
        return None
    (lo, hi, x0, w), res = best
    scatter = math.sqrt(res / max(len(x) - 4, 1))
    return dict(lo=float(lo), hi=float(hi), x0=float(x0), w=float(w), scatter=scatter, n=int(len(x)))


def describe_fit(f):
    """Midpoint, onset (10%), end (90%) in concentration units, and the 10-90% width as a fold."""
    return dict(midpoint=10 ** f["x0"], onset=10 ** (f["x0"] - _LN9 * f["w"]),
                end=10 ** (f["x0"] + _LN9 * f["w"]), width_fold=10 ** (2 * _LN9 * f["w"]),
                change=f["hi"] - f["lo"], snr=abs(f["hi"] - f["lo"]) / max(f["scatter"], 1e-12))


def _window(x0, half_lo, half_hi, top_x, n, bottom_x=None):
    """n levels (log10) from x0 - half_lo to x0 + half_hi, clipped to [bottom_x, top_x];
    packed near x0 when narrow."""
    half_hi = min(half_hi, top_x - x0)
    if bottom_x is not None:
        half_lo = min(half_lo, x0 - bottom_x)
    focus = 2.0 if max(half_lo, half_hi) < PACKED_BELOW_DECADES else 1.0
    t = np.linspace(-1.0, 1.0, n)
    s = np.sinh(focus * t) / np.sinh(focus)
    x = x0 + np.where(s < 0, s * half_lo, s * half_hi)
    if half_hi <= 0 or len(np.unique(np.round(x, 9))) < n:   # CMC right at the top: even spacing up to it
        x = np.linspace(x0 - half_lo, top_x, n)
    return x


def recommend(conc, signal, direction, top, levels=12):
    """Round-2 concentrations from round-1 data (one read).

    conc, signal: round-1 wells; direction: "up" if the signal rises with concentration,
    "down" if it falls (pyrene I1/I3); top: highest concentration a well can reach.
    Returns dict(levels, decision found / near_top / none, fit, warnings).
    The caller adds a 0 level and replicates.
    """
    if direction not in ("up", "down"):
        raise ValueError("direction must be 'up' or 'down'")
    conc, signal = np.asarray(conc, float), np.asarray(signal, float)
    keep = (conc > 0) & np.isfinite(signal)
    conc, signal = conc[keep], signal[keep]
    if len(conc) < 5:
        raise ValueError("recommend needs at least 5 round-1 wells with concentration > 0")
    top_x = math.log10(top)
    xs = np.sort(np.unique(np.log10(conc)))
    step = float(np.median(np.diff(xs))) if len(xs) > 1 else 0.0
    sign = 1.0 if direction == "up" else -1.0
    warnings = []

    f = fit_sigmoid(conc, signal)
    found = False
    if f is not None:
        d = describe_fit(f)
        x = np.log10(conc)
        found = (d["snr"] >= FOUND_SNR and sign * d["change"] > 0
                 and (x < f["x0"]).sum() >= MIN_SIDE_WELLS and (x > f["x0"]).sum() >= MIN_SIDE_WELLS)
    if found:
        half = max(MIN_HALF_DECADES, step + WINDOW_WIDTHS * f["w"])
        # Clipped to round 1's range: the top the stock allows, and round 1's lowest level
        # (the range the substocks were planned for).
        x = _window(f["x0"], half, half + math.log10(TOP_EXTRA), top_x, levels, bottom_x=float(xs.min()))
        if f["x0"] + _P95 * f["w"] > top_x:
            warnings.append("CMC near top of range: the change is not finished at the top concentration; "
                            "use a more concentrated stock")
        return dict(levels=[float(v) for v in 10 ** x], decision="found",
                    fit=dict(f, **describe_fit(f)), warnings=warnings)

    # Not found: has only the top well moved (CMC just below the top)?
    order = np.argsort(conc)
    y = signal[order]
    rest = y[:-2]
    spread = float(np.std(rest, ddof=1)) if len(rest) > 1 else 0.0
    if spread > 0 and sign * (y[-1] - np.median(rest)) > NEAR_TOP_SNR * spread:
        warnings.append("CMC near top of range: only the top round-1 well moved; "
                        "round 2 fills the top decade; use a more concentrated stock")
        x = np.linspace(top_x - NEAR_TOP_DECADES, top_x, levels)
        return dict(levels=[float(v) for v in 10 ** x], decision="near_top",
                    fit=None if f is None else dict(f, **describe_fit(f)), warnings=warnings)

    warnings.append("no transition found in round 1; round 2 spreads over the whole round-1 range")
    x = np.linspace(float(xs.min()), top_x, levels)
    return dict(levels=[float(v) for v in 10 ** x], decision="none",
                fit=None if f is None else dict(f, **describe_fit(f)), warnings=warnings)


def fit_check(conc, signal, replicate_scatter=None):
    """After a run: fit one sigmoid and flag a poor fit (rule 6).

    replicate_scatter: SD between replicate wells (same units as signal); by default pooled
    (root-mean-square) over wells that share a concentration, comparable with the scatter
    around the fit when noise grows with the signal. Returns the fit description plus
    poor_fit (bool) and a message, or None if nothing can be fitted.
    """
    conc, signal = np.asarray(conc, float), np.asarray(signal, float)
    f = fit_sigmoid(conc, signal)
    if f is None:
        return None
    if replicate_scatter is None:
        variances = [np.var(signal[conc == c], ddof=1) for c in np.unique(conc[conc > 0])
                     if (conc == c).sum() > 1]
        replicate_scatter = float(np.sqrt(np.mean(variances))) if variances else None
    out = dict(f, **describe_fit(f), replicate_scatter=replicate_scatter, poor_fit=False, message="")
    if replicate_scatter and f["scatter"] > POOR_FIT_FACTOR * replicate_scatter:
        out["poor_fit"] = True
        out["message"] = (f"note only (no data removed): wells sit {f['scatter'] / replicate_scatter:.1f}x "
                          "further from one S-curve than replicates from each other; check the plot")
    return out


def describe_flat(conc, signal, zero_signal, direction):
    """Why a curve shows no transition (rule 5), from its 0-concentration wells.

    Returns "above_range" (every well like the 0 well: nothing aggregated; CMC above the top),
    "below_range" (every well moved the expected way: CMC below the bottom), or "weak"
    (neither: the dye responds too weakly or the data is noise).
    """
    signal = np.asarray(signal, float)[np.asarray(conc, float) > 0]
    zero = np.asarray(zero_signal, float)
    if len(signal) < 2 or len(zero) < 1:
        return "weak"
    sign = 1.0 if direction == "up" else -1.0
    noise = float(np.std(signal, ddof=1))
    if len(zero) > 1:
        noise = max(noise, float(np.std(zero, ddof=1)))
    shift = sign * (np.median(signal) - np.median(zero))
    if abs(shift) <= 2 * noise:
        return "above_range"
    if shift > 0 and np.all(sign * (signal - np.median(zero)) > 2 * noise):
        return "below_range"
    return "weak"
