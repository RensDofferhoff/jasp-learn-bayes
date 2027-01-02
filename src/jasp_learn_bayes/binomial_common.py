"""Shared Binomial Estimation & Testing math, data parsing, options, and Altair plot builders."""

from __future__ import annotations

import math
from typing import Any, Literal, Sequence

import altair as alt
import numpy as np
import polars as pl
from pydantic import BaseModel
from scipy import integrate, optimize, special, stats

import jasp
import jasp_bayes as jbayes

from ._common import (
    format_fraction_input,
    format_num_short,
    hdi_density,
    hdi_discrete,
    import_jaspbayes,
    series_to_factor_labels,
)


class BinomialModelSpec(jasp.OptionsModel):
    name: jasp.QmlStr = ""
    type: Literal["beta", "spike"] = "beta"
    beta_prior_alpha: Any = "1"
    beta_prior_beta: Any = "1"
    spike_point: Any = "0.5"
    truncation_lower: Any = "0"
    truncation_upper: Any = "1"
    prior_weight: Any = "1"


class ParsedBinomialModel(BaseModel):
    name: str
    type: Literal["beta", "spike"]
    alpha: float
    beta: float
    spike_point: float
    lower: float
    upper: float
    prior_weight: float
    alpha_str: str
    beta_str: str
    spike_str: str
    lower_str: str
    upper_str: str
    raw_alpha: Any = "1"
    raw_beta: Any = "1"
    raw_lower: Any = "0"
    raw_upper: Any = "1"


def evaluate_models(
    raw_models: Sequence[BinomialModelSpec], *, kind: Literal["binEst", "binTest"]
) -> list[ParsedBinomialModel]:
    """Validate and evaluate formula fields in QML model specifications."""
    default_prefix = "Hypothesis" if kind == "binTest" else "Model"
    parsed: list[ParsedBinomialModel] = []
    seen_names: set[str] = set()

    for idx, m in enumerate(raw_models, start=1):
        name = str(m.name).strip() if m.name is not None else ""
        if not name:
            name = f"{default_prefix} {idx}"
        if name in seen_names:
            label = "Hypothesis" if kind == "binTest" else "Model"
            raise ValueError(f"Please remove duplicates from the {label} names.")
        seen_names.add(name)

        a = jasp.parse_formula_num(m.beta_prior_alpha, 1.0, "betaPriorAlpha")
        b = jasp.parse_formula_num(m.beta_prior_beta, 1.0, "betaPriorBeta")
        sp = jasp.parse_formula_num(m.spike_point, 0.5, "spikePoint")
        lo = jasp.parse_formula_num(m.truncation_lower, 0.0, "truncationLower")
        hi = jasp.parse_formula_num(m.truncation_upper, 1.0, "truncationUpper")
        pw = jasp.parse_formula_num(m.prior_weight, 1.0, "priorWeight")

        if a <= 0.0:
            raise ValueError(f"The parameter 'betaPriorAlpha' for model/hypothesis '{name}' must be positive.")
        if b <= 0.0:
            raise ValueError(f"The parameter 'betaPriorBeta' for model/hypothesis '{name}' must be positive.")
        if pw <= 0.0:
            raise ValueError(f"The parameter 'priorWeight' for model/hypothesis '{name}' must be positive.")
        if sp < 0.0 or sp > 1.0:
            raise ValueError(f"The parameter 'spikePoint' for model/hypothesis '{name}' must be between 0 and 1.")
        if lo < 0.0 or lo > 1.0 or hi < 0.0 or hi > 1.0 or lo > hi:
            raise ValueError(f"The truncation range for model/hypothesis '{name}' must be within [0, 1] interval.")

        parsed.append(
            ParsedBinomialModel(
                name=name,
                type=m.type,
                alpha=a,
                beta=b,
                spike_point=sp,
                lower=lo,
                upper=hi,
                prior_weight=pw,
                alpha_str=format_fraction_input(m.beta_prior_alpha, a),
                beta_str=format_fraction_input(m.beta_prior_beta, b),
                spike_str=format_fraction_input(m.spike_point, sp),
                lower_str=format_fraction_input(m.truncation_lower, lo),
                upper_str=format_fraction_input(m.truncation_upper, hi),
                raw_alpha=m.beta_prior_alpha,
                raw_beta=m.beta_prior_beta,
                raw_lower=m.truncation_lower,
                raw_upper=m.truncation_upper,
            )
        )

    if kind == "binTest" and parsed:
        tot_w = sum(m.prior_weight for m in parsed)
        if tot_w > 0.0:
            for m in parsed:
                m.prior_weight /= tot_w

    return parsed


def clean_sequence_str(seq: str) -> list[str]:
    if not seq:
        return []
    norm = seq.replace(",", "\n").replace(";", "\n")
    return [tok.strip() for tok in norm.split("\n") if tok.strip()]


def _clean_binary_labels(
    raw_items: Sequence[str | None],
    key_success: Sequence[str],
    key_failure: Sequence[str],
) -> list[int]:
    ks = set(str(x) for x in key_success)
    kf = set(str(x) for x in key_failure)
    clean = [str(x) for x in raw_items if x is not None]

    if not kf and ks:
        return [1 if x in ks else 0 for x in clean]
    if not ks and kf:
        return [0 if x in kf else 1 for x in clean]
    out: list[int] = []
    valid = ks | kf
    for x in clean:
        if x in valid:
            out.append(1 if x in ks else 0)
    return out


def read_binomial_data(
    data: jasp.Dataset | None,
    *,
    input_type: str,
    counts_successes: int,
    counts_failures: int,
    var_selected: str,
    var_successes: Sequence[str],
    var_failures: Sequence[str],
    seq_text: str,
    seq_successes: Sequence[str],
    seq_failures: Sequence[str],
) -> dict[str, Any]:
    """Read binomial data cleanly from counts, sequence, or dataset variable (D11-safe)."""
    if input_type == "counts":
        return {
            "y": None,
            "n_successes": int(counts_successes),
            "n_failures": int(counts_failures),
        }

    if input_type == "sequence":
        raw_seq = clean_sequence_str(seq_text)
        if not raw_seq:
            return {"y": [], "n_successes": 0, "n_failures": 0}
        y = _clean_binary_labels(raw_seq, seq_successes, seq_failures)
        return {
            "y": y,
            "n_successes": sum(1 for v in y if v == 1),
            "n_failures": sum(1 for v in y if v == 0),
        }

    # input_type == "variable"
    if data is None or data.num_rows == 0 or not var_selected or var_selected not in data.columns:
        return {"y": [], "n_successes": 0, "n_failures": 0}

    sub = data.select([var_selected])
    df = sub.to_polars()
    labels = series_to_factor_labels(df.get_column(var_selected))
    y = _clean_binary_labels(labels, var_successes, var_failures)
    return {
        "y": y,
        "n_successes": sum(1 for v in y if v == 1),
        "n_failures": sum(1 for v in y if v == 0),
    }


def emit_data_summary_table(
    report: jasp.Report, bin_data: dict[str, Any], *, input_type: str, show_summary: bool
) -> None:
    if not show_summary or input_type == "counts":
        return
    s = int(bin_data["n_successes"])
    f = int(bin_data["n_failures"])
    tot = s + f
    rows = [
        {"variable": "Successes", "counts": s, "proportion": (s / tot) if tot > 0 else ""},
        {"variable": "Failures", "counts": f, "proportion": (f / tot) if tot > 0 else ""},
        {"variable": "Total", "counts": tot, "proportion": ""},
    ]
    report.table(
        "summaryTable",
        title="Data Summary",
        columns=[
            jasp.TableColumn(key="variable", label="", type="string"),
            jasp.TableColumn(key="counts", label="Counts", type="int"),
            jasp.TableColumn(key="proportion", label="Proportion", type="number"),
        ],
        rows=rows,
    )


# ---------------------------------------------------------------------------
# Truncated Beta & Beta-Binomial exact math (matching LSbinomialcommon.R)
# ---------------------------------------------------------------------------

_GL_X, _GL_W = np.polynomial.legendre.leggauss(64)


exp_safe = jbayes.safe_exp


def format_ci_text(
    ci_type: str,
    mass: float,
    segs: Sequence[tuple[float, float]],
    cov: float,
    bf_val: float,
    n_round: int = 3,
) -> str:
    if not segs or any(not (math.isfinite(a) and math.isfinite(b)) for a, b in segs):
        return "∅"
    fmt = f".{n_round}f"
    coords = " ∪ ".join(f"[{a:{fmt}}, {b:{fmt}}]" for a, b in segs)
    if ci_type == "central":
        return f"{mass * 100:g}% CI: {coords}"
    if ci_type == "HPD":
        return f"{mass * 100:g}% HPD: {coords}"
    if ci_type == "support":
        return f"SI (BF={bf_val:g}): {coords}"
    return f"P({coords}) = {cov:.3f}"


def parse_brace_points(val: Any) -> list[float]:
    """Parse brace-formatted multi-point modes like `'{0, 1}'` into float coordinates."""
    if not isinstance(val, str):
        return []
    s = val.strip()
    if not (s.startswith("{") and s.endswith("}")):
        return []
    out: list[float] = []
    for tok in s[1:-1].split(","):
        tok_s = tok.strip()
        if not tok_s:
            continue
        try:
            fv = float(tok_s)
        except ValueError:
            return []
        if math.isfinite(fv):
            out.append(fv)
    return out


def _beta_log_mass(lo: float, hi: float, a: float, b: float) -> float:
    """Compute log Beta mass over `[lo, hi]` accurately across lower/upper tails."""
    lo_c = max(0.0, float(lo))
    hi_c = min(1.0, float(hi))
    if hi_c <= lo_c:
        return float("-inf")
    if lo_c <= 0.0 and hi_c >= 1.0:
        return 0.0
    c_lo = float(stats.beta.cdf(lo_c, a, b))
    c_hi = float(stats.beta.cdf(hi_c, a, b))
    s_lo = float(stats.beta.sf(lo_c, a, b))
    s_hi = float(stats.beta.sf(hi_c, a, b))
    if c_hi <= s_lo:
        diff = c_hi - c_lo
        scale = c_hi
        exact_end = lo_c <= 0.0
    else:
        diff = s_lo - s_hi
        scale = s_lo
        exact_end = hi_c >= 1.0
    if diff > 0.0 and math.isfinite(diff) and (exact_end or diff > 1e-10 * scale):
        return math.log(diff)
    half = 0.5 * (hi_c - lo_c)
    mid = 0.5 * (lo_c + hi_c)
    pts = half * _GL_X + mid
    lpdf = stats.beta.logpdf(pts, a, b)
    mask = np.isfinite(lpdf) & (_GL_W > 0.0)
    if not np.any(mask):
        return float("-inf")
    return jbayes.logsumexp(lpdf[mask] + np.log(half * _GL_W[mask]))


def beta_pdf_trunc(x: np.ndarray | float, a: float, b: float, lo: float = 0.0, hi: float = 1.0) -> np.ndarray:
    xa = np.asarray(x, dtype=np.float64)
    if lo == 0.0 and hi == 1.0:
        return stats.beta.pdf(xa, a, b)
    log_mass = _beta_log_mass(lo, hi, a, b)
    if not math.isfinite(log_mass):
        return np.full_like(xa, np.nan, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        log_dens = stats.beta.logpdf(xa, a, b) - log_mass
        vals = np.exp(log_dens)
    return np.where((xa >= lo) & (xa <= hi), vals, 0.0)


def _beta_cdf_trunc_scalar(xv: float, a: float, b: float, lo: float, hi: float, log_mass: float) -> float:
    if xv <= lo:
        return 0.0
    if xv >= hi:
        return 1.0
    c_hi = float(stats.beta.cdf(hi, a, b))
    s_lo = float(stats.beta.sf(lo, a, b))
    if c_hi <= s_lo:
        lm = _beta_log_mass(lo, xv, a, b)
        return float(np.clip(exp_safe(lm - log_mass), 0.0, 1.0)) if math.isfinite(lm) else 0.0
    rm = _beta_log_mass(xv, hi, a, b)
    return float(np.clip(1.0 - exp_safe(rm - log_mass), 0.0, 1.0)) if math.isfinite(rm) else 1.0


def beta_cdf_trunc(x: np.ndarray | float, a: float, b: float, lo: float = 0.0, hi: float = 1.0) -> np.ndarray:
    xa = np.asarray(x, dtype=np.float64)
    if lo == 0.0 and hi == 1.0:
        return stats.beta.cdf(xa, a, b)
    log_mass = _beta_log_mass(lo, hi, a, b)
    if not math.isfinite(log_mass):
        return np.full_like(xa, np.nan, dtype=np.float64)
    diff = exp_safe(log_mass)
    c_hi = float(stats.beta.cdf(hi, a, b))
    s_lo = float(stats.beta.sf(lo, a, b))
    if diff > 1e-10 * max(min(c_hi, s_lo), 1e-300):
        if c_hi <= s_lo:
            c1 = float(stats.beta.cdf(lo, a, b))
            raw = (stats.beta.cdf(xa, a, b) - c1) / diff
        else:
            s1 = float(stats.beta.sf(lo, a, b))
            raw = (s1 - stats.beta.sf(xa, a, b)) / diff
        raw = np.where(xa < lo, 0.0, raw)
        raw = np.where(xa > hi, 1.0, raw)
        return np.clip(raw, 0.0, 1.0)
    flat = [_beta_cdf_trunc_scalar(float(v), a, b, lo, hi, log_mass) for v in xa.ravel()]
    return np.asarray(flat, dtype=np.float64).reshape(xa.shape)


def beta_ppf_trunc(q: float, a: float, b: float, lo: float = 0.0, hi: float = 1.0) -> float:
    if lo == 0.0 and hi == 1.0:
        return float(stats.beta.ppf(q, a, b))
    if q <= 0.0:
        return float(lo)
    if q >= 1.0:
        return float(hi)
    c1 = float(stats.beta.cdf(lo, a, b))
    c2 = float(stats.beta.cdf(hi, a, b))
    s1 = float(stats.beta.sf(lo, a, b))
    s2 = float(stats.beta.sf(hi, a, b))
    if c2 <= s1 and (c2 - c1) > 1e-12 * max(c2, 1.0):
        return float(stats.beta.ppf(c1 + q * (c2 - c1), a, b))
    if (s1 - s2) > 1e-12 * max(s1, 1.0):
        return float(stats.beta.isf(s1 - q * (s1 - s2), a, b))
    try:
        return float(
            optimize.brentq(
                lambda p: float(beta_cdf_trunc(p, a, b, lo, hi)) - q,
                lo,
                hi,
                xtol=1e-15,
                maxiter=200,
            )
        )
    except Exception:
        return float("nan")


def beta_mean_trunc(a: float, b: float, lo: float = 0.0, hi: float = 1.0) -> float:
    if lo == 0.0 and hi == 1.0:
        return float(a / (a + b))
    log_mass = _beta_log_mass(lo, hi, a, b)
    if not math.isfinite(log_mass):
        return float("nan")
    val, _ = integrate.quad(lambda x: x * float(beta_pdf_trunc(x, a, b, lo, hi)), lo, hi)
    if math.isfinite(val):
        return float(val)
    half = 0.5 * (hi - lo)
    pts = half * _GL_X + 0.5 * (lo + hi)
    lpdf = stats.beta.logpdf(pts, a, b) - log_mass
    mask = np.isfinite(lpdf) & (_GL_W > 0.0)
    return float(np.sum(pts[mask] * np.exp(lpdf[mask]) * half * _GL_W[mask])) if np.any(mask) else float("nan")


def beta_mode_trunc(a: float, b: float, lo: float = 0.0, hi: float = 1.0) -> float | str:
    if lo == 0.0 and hi == 1.0:
        if a == 1.0 and b == 1.0:
            return "[0, 1]"
        if a < 1.0 and b < 1.0 and a == b:
            return "{0, 1}"
        if a <= 1.0 and b > 1.0:
            return 0.0
        if a > 1.0 and b <= 1.0:
            return 1.0
        return float((a - 1.0) / (a + b - 2.0))
    if a == 1.0 and b == 1.0:
        return f"[{format_num_short(lo)}, {format_num_short(hi)}]"
    if a < 1.0 and b < 1.0 and a == b and abs(lo - (1.0 - hi)) < 1e-12:
        return f"{{{format_num_short(lo)}, {format_num_short(hi)}}}"
    if a > 1.0 and b > 1.0:
        return float(min(hi, max(lo, (a - 1.0) / (a + b - 2.0))))
    if a <= 1.0 and b >= 1.0:
        return float(lo)
    if a >= 1.0 and b <= 1.0:
        return float(hi)
    if lo <= 0.0:
        return 0.0
    if hi >= 1.0:
        return 1.0
    lp_lo = (a - 1.0) * math.log(lo) + (b - 1.0) * math.log1p(-lo)
    lp_hi = (a - 1.0) * math.log(hi) + (b - 1.0) * math.log1p(-hi)
    return float(lo if lp_lo >= lp_hi else hi)


def estimate_binomial_model(n_succ: int, n_fail: int, model: ParsedBinomialModel) -> dict[str, Any]:
    if model.type == "spike":
        return {
            "distribution": f"spike at {model.spike_str}",
            "mean": model.spike_point,
            "median": model.spike_point,
            "mode": model.spike_point,
            "lCI": model.spike_point,
            "uCI": model.spike_point,
        }
    a = model.alpha + n_succ
    b = model.beta + n_fail
    lo = model.lower
    hi = model.upper
    a_str = format_fraction_input(model.raw_alpha, a)
    b_str = format_fraction_input(model.raw_beta, b)
    if lo == 0.0 and hi == 1.0:
        dist_txt = f"beta({a_str}, {b_str})"
    else:
        dist_txt = f"beta({a_str}, {b_str})T[{model.lower_str}, {model.upper_str}]"
    try:
        m_val = beta_mean_trunc(a, b, lo, hi)
        med_val = beta_ppf_trunc(0.5, a, b, lo, hi)
        mode_val = beta_mode_trunc(a, b, lo, hi)
        l_ci = beta_ppf_trunc(0.025, a, b, lo, hi)
        u_ci = beta_ppf_trunc(0.975, a, b, lo, hi)
    except Exception:
        m_val = med_val = mode_val = l_ci = u_ci = float("nan")
    return {
        "distribution": dist_txt,
        "mean": m_val,
        "median": med_val,
        "mode": mode_val,
        "lCI": l_ci,
        "uCI": u_ci,
    }


def bbinom_pmf_trunc(
    x: np.ndarray | int, size: int, a: float, b: float, lo: float = 0.0, hi: float = 1.0
) -> np.ndarray:
    xa = np.atleast_1d(np.asarray(x, dtype=np.int64))
    if lo == 0.0 and hi == 1.0:
        return stats.betabinom.pmf(xa, size, a, b)
    out = np.empty(len(xa), dtype=np.float64)
    for idx, xi in enumerate(xa.tolist()):
        try:
            val, _ = integrate.quad(
                lambda p: float(stats.binom.pmf(xi, size, p) * beta_pdf_trunc(p, a, b, lo, hi)),
                lo,
                hi,
            )
            out[idx] = val
        except Exception:
            out[idx] = float("nan")
    return out


def bbinom_cdf_array(size: int, a: float, b: float, lo: float = 0.0, hi: float = 1.0) -> np.ndarray:
    k = np.arange(0, size + 1, dtype=np.int64)
    if lo == 0.0 and hi == 1.0:
        return stats.betabinom.cdf(k, size, a, b)
    pmf = bbinom_pmf_trunc(k, size, a, b, lo, hi)
    return np.cumsum(pmf)


def bbinom_ppf_trunc(q: float, size: int, a: float, b: float, lo: float = 0.0, hi: float = 1.0) -> int:
    cdf = np.round(bbinom_cdf_array(size, a, b, lo, hi), 10)
    matches = np.flatnonzero(cdf >= q)
    if len(matches) == 0:
        return int(size)
    return int(matches[0])


def predict_binomial_model(
    n_succ: int, n_fail: int, model: ParsedBinomialModel, n_future: int, *, prop: bool = False
) -> dict[str, Any]:
    d = float(n_future) if prop else 1.0
    if model.type == "spike":
        sp = model.spike_point
        if sp == 0.0:
            mode_val: float | str = 0.0
        elif sp == 1.0:
            mode_val = float(n_future) / d
        elif abs((n_future + 1) * sp - round((n_future + 1) * sp)) < 1e-7:
            k1 = (n_future + 1) * sp - 1.0
            k2 = (n_future + 1) * sp
            mode_val = f"{{{format_num_short(k1 / d)}, {format_num_short(k2 / d)}}}"
        else:
            mode_val = float(math.floor((n_future + 1) * sp)) / d
        return {
            "distribution": f"binomial({n_future}, {model.spike_str})",
            "mean": sp * n_future / d,
            "median": float(stats.binom.ppf(0.5, n_future, sp)) / d,
            "mode": mode_val,
            "lCI": float(stats.binom.ppf(0.025, n_future, sp)) / d,
            "uCI": float(stats.binom.ppf(0.975, n_future, sp)) / d,
            "SD": math.sqrt(n_future * sp * (1.0 - sp)) / d,
        }

    a = model.alpha + n_succ
    b = model.beta + n_fail
    lo = model.lower
    hi = model.upper
    a_str = format_fraction_input(model.raw_alpha, a)
    b_str = format_fraction_input(model.raw_beta, b)
    if lo == 0.0 and hi == 1.0:
        dist_txt = f"beta-binomial({n_future}, {a_str}, {b_str})"
    else:
        dist_txt = f"binomial({n_future}, beta({a_str}, {b_str})T[{model.lower_str}, {model.upper_str}])"

    k_grid = np.arange(0, n_future + 1, dtype=np.int64)
    pmf = bbinom_pmf_trunc(k_grid, n_future, a, b, lo, hi)
    if lo == 0.0 and hi == 1.0:
        mean_val = (a * n_future / (a + b)) / d
        sd_val = math.sqrt((n_future * a * b * (n_future + a + b)) / (((a + b) ** 2) * (a + b + 1.0))) / d
    else:
        mean_raw = float(np.sum(k_grid * pmf))
        ex2 = float(np.sum((k_grid**2) * pmf))
        mean_val = mean_raw / d
        sd_val = math.sqrt(max(ex2 - mean_raw**2, 0.0)) / d

    med_val = float(bbinom_ppf_trunc(0.5, n_future, a, b, lo, hi)) / d
    l_ci = float(bbinom_ppf_trunc(0.025, n_future, a, b, lo, hi)) / d
    u_ci = float(bbinom_ppf_trunc(0.975, n_future, a, b, lo, hi)) / d

    if lo == 0.0 and hi == 1.0 and a == 1.0 and b == 1.0:
        mode_out: float | str = f"[0, {format_num_short(n_future / d)}]"
    elif lo == 0.0 and hi == 1.0 and a < 1.0 and b < 1.0 and a == b:
        mode_out = f"{{0, {format_num_short(n_future / d)}}}"
    elif lo == 0.0 and hi == 1.0 and a <= 1.0 and b > 1.0:
        mode_out = 0.0
    elif lo == 0.0 and hi == 1.0 and a > 1.0 and b <= 1.0:
        mode_out = float(n_future) / d
    else:
        pmf_r = np.round(pmf, 10)
        modes = k_grid[pmf_r == np.max(pmf_r)]
        if len(modes) > 1:
            mode_out = "{" + ", ".join(format_num_short(float(v) / d) for v in modes) + "}"
        else:
            mode_out = float(modes[0]) / d

    return {
        "distribution": dist_txt,
        "mean": mean_val,
        "median": med_val,
        "mode": mode_out,
        "lCI": l_ci,
        "uCI": u_ci,
        "SD": sd_val,
    }


def predict_pmf(n_succ: int, n_fail: int, model: ParsedBinomialModel, n_future: int) -> np.ndarray:
    k = np.arange(0, n_future + 1, dtype=np.int64)
    if model.type == "spike":
        return stats.binom.pmf(k, n_future, model.spike_point)
    a = model.alpha + n_succ
    b = model.beta + n_fail
    return bbinom_pmf_trunc(k, n_future, a, b, model.lower, model.upper)


def test_models_marginal(
    n_succ: int, n_fail: int, models: Sequence[ParsedBinomialModel]
) -> dict[str, list[Any]]:
    """Compute prior model weights, marginal log-likelihoods (via `jaspbayes_rs`), and posterior model probs."""
    n_tot = int(n_succ + n_fail)
    priors = [float(m.prior_weight) for m in models]
    names = [m.name for m in models]
    log_liks: list[float] = []

    jb = import_jaspbayes() if n_tot > 0 else None

    for m in models:
        if n_tot == 0:
            log_liks.append(0.0)
            continue
        if m.type == "spike":
            ll = float(stats.binom.logpmf(n_succ, n_tot, m.spike_point))
            log_liks.append(float("nan") if math.isnan(ll) else ll)
        else:
            # Use pure-Rust jaspbayes_rs.binomial_bf relative to theta0=0.5 for exact Beta-Binomial marginal likelihood
            res = jb.binomial_bf(
                int(n_succ),
                int(n_tot),
                theta0=0.5,
                prior_a=float(m.alpha),
                prior_b=float(m.beta),
                alternative="two-sided",
                ci_level=0.95,
            )
            ll = float(res["log_bf10"]) + float(stats.binom.logpmf(n_succ, n_tot, 0.5))
            if not (m.lower == 0.0 and m.upper == 1.0):
                log_pr_mass = _beta_log_mass(m.lower, m.upper, m.alpha, m.beta)
                log_po_mass = _beta_log_mass(m.lower, m.upper, m.alpha + n_succ, m.beta + n_fail)
                if math.isnan(log_pr_mass) or not math.isfinite(log_pr_mass) or math.isnan(log_po_mass):
                    ll = float("nan")
                elif log_po_mass == float("-inf"):
                    ll = float("-inf")
                else:
                    ll += log_po_mass - log_pr_mass
            log_liks.append(float("nan") if math.isnan(ll) else ll)

    if n_tot == 0:
        posts = list(priors)
    elif any(math.isnan(v) for v in log_liks):
        posts = [float("nan")] * len(models)
    else:
        if not any(math.isfinite(ll) and pr > 0.0 for ll, pr in zip(log_liks, priors)):
            raise ValueError("All hypotheses have zero marginal likelihood (-Inf) for the observed data.")
        posts = jbayes.compute_php_from_log_bfs(log_liks, priors)

    return {
        "name": names,
        "prior": priors,
        "logLik": log_liks,
        "posterior": posts,
    }


# ---------------------------------------------------------------------------
# Density grid, intervals, and Altair Vega-Lite v6 chart builders
# ---------------------------------------------------------------------------

def beta_density_grid(
    n_succ: int, n_fail: int, model: ParsedBinomialModel, *, which: Literal["Prior", "Posterior"]
) -> tuple[np.ndarray, np.ndarray]:
    x = np.round(np.linspace(0.001, 0.999, 999), 5)
    s_eff, f_eff = (0, 0) if which == "Prior" else (n_succ, n_fail)
    a = model.alpha + s_eff
    b = model.beta + f_eff
    dx = 0.001
    y = (beta_cdf_trunc(x + dx, a, b, model.lower, model.upper) - beta_cdf_trunc(x - dx, a, b, model.lower, model.upper)) / (2.0 * dx)
    y = np.where(np.isfinite(y), np.round(y, 10), np.nan)
    return x, y


def beta_fine_grid_for_hpd(a: float, b: float, lo: float, hi: float) -> tuple[np.ndarray, np.ndarray]:
    x = np.concatenate([[0.0005], np.round(np.linspace(0.0015, 0.9985, 998), 4), [0.9995]])
    y_mid = beta_pdf_trunc(x[1:-1], a, b, lo, hi)
    y_left = float(beta_cdf_trunc(0.001, a, b, lo, hi)) * 1000.0
    y_right = (1.0 - float(beta_cdf_trunc(0.999, a, b, lo, hi))) * 1000.0
    y = np.concatenate([[y_left], y_mid, [y_right]])
    return x, np.where(np.isfinite(y), y, 0.0)


def _beta_hdi_quantile(
    alpha: float, beta: float, lower: float, upper: float, coverage: float
) -> list[tuple[float, float]] | None:
    """Port of upstream PR #332 `.betaHDIQuantileLS` for exact tail-accurate HPD intervals."""
    if coverage >= 1.0 or max(alpha, beta) > 1e15:
        return None
    f_lower = float(stats.beta.cdf(lower, alpha, beta))
    f_upper = float(stats.beta.cdf(upper, alpha, beta))
    if f_upper <= f_lower:
        return None
    s_lower = float(stats.beta.sf(lower, alpha, beta))
    s_upper = float(stats.beta.sf(upper, alpha, beta))
    if f_upper <= s_lower:
        mass = f_upper - f_lower
        mass_from = f_upper
    else:
        mass = s_lower - s_upper
        mass_from = s_lower
    if not math.isfinite(mass) or mass <= 1e-8 * mass_from:
        return None

    lbeta_ab = float(special.betaln(alpha, beta))

    def _q_trunc(p_l: float, p_r: float) -> tuple[float, float, float, float]:
        if p_l <= 0.0:
            return (
                lower,
                1.0 - lower,
                math.log(lower) if lower > 0.0 else float("-inf"),
                math.log1p(-lower) if lower < 1.0 else float("-inf"),
            )
        if p_r <= 0.0:
            return (
                upper,
                1.0 - upper,
                math.log(upper) if upper > 0.0 else float("-inf"),
                math.log1p(-upper) if upper < 1.0 else float("-inf"),
            )
        p_left = f_lower + p_l * mass
        p_right = s_upper + p_r * mass
        if p_left <= p_right:
            x = float(stats.beta.ppf(p_left, alpha, beta))
            xc = (1.0 - x) if x <= 0.5 else float(stats.beta.isf(p_left, beta, alpha))
        else:
            xc = float(stats.beta.ppf(p_right, beta, alpha))
            x = (1.0 - xc) if xc <= 0.5 else float(stats.beta.isf(p_right, alpha, beta))
        if x > 0.5:
            log_x = math.log1p(-xc) if xc < 1.0 else float("-inf")
        elif x > 0.0:
            log_x = math.log(x)
        else:
            log_x = (math.log(p_left) + math.log(alpha) + lbeta_ab) / alpha
        if xc > 0.5:
            log_xc = math.log1p(-x) if x < 1.0 else float("-inf")
        elif xc > 0.0:
            log_xc = math.log(xc)
        else:
            log_xc = (math.log(p_right) + math.log(beta) + lbeta_ab) / beta
        return (x, xc, log_x, log_xc)

    def _end_accurate(p_l: float, p_r: float) -> bool:
        if p_l <= 0.0 or p_r <= 0.0:
            return True
        x, xc, _, _ = _q_trunc(p_l, p_r)
        if not (math.isfinite(x) and math.isfinite(xc)):
            return False
        p_left = f_lower + p_l * mass
        p_right = s_upper + p_r * mass
        if p_left <= p_right:
            cdf_val = (
                float(stats.beta.cdf(x, alpha, beta))
                if x <= 0.5
                else float(stats.beta.sf(xc, beta, alpha))
            )
            tail_err = p_left - cdf_val
        else:
            sf_val = (
                float(stats.beta.cdf(xc, beta, alpha))
                if xc <= 0.5
                else float(stats.beta.sf(x, alpha, beta))
            )
            tail_err = p_right - sf_val
        return math.isfinite(tail_err) and abs(tail_err) <= 1e-6 * mass

    def _log_density(qt: tuple[float, float, float, float]) -> float:
        t1 = 0.0 if alpha == 1.0 else (alpha - 1.0) * qt[2]
        t2 = 0.0 if beta == 1.0 else (beta - 1.0) * qt[3]
        return t1 + t2

    def _equal_density(p_max: float, *, rising: bool) -> tuple[float, float] | None:
        def _diff(p: float, q: float) -> float:
            return _log_density(_q_trunc(p, 1.0 - p)) - _log_density(_q_trunc(1.0 - q, q))

        sgn = 1.0 if rising else -1.0
        d_start = sgn * _diff(0.0, p_max)
        d_end = sgn * _diff(p_max, 0.0)
        if math.isnan(d_start) or math.isnan(d_end):
            return None
        if d_start >= 0.0:
            return (0.0, p_max)
        if d_end <= 0.0:
            return (p_max, 0.0)
        d_mid = sgn * _diff(0.5 * p_max, p_max - 0.5 * p_max)
        if math.isnan(d_mid):
            return None
        rtol = 4.0 * float(np.finfo(float).eps)
        try:
            if d_mid >= 0.0:
                p_root = float(
                    optimize.brentq(
                        lambda p: _diff(p, p_max - p),
                        0.0,
                        0.5 * p_max,
                        xtol=1e-300,
                        rtol=rtol,
                        maxiter=2000,
                    )
                )
                return (p_root, p_max - p_root)
            q_root = float(
                optimize.brentq(
                    lambda q: _diff(p_max - q, q),
                    0.0,
                    p_max - 0.5 * p_max,
                    xtol=1e-300,
                    rtol=rtol,
                    maxiter=2000,
                )
            )
            return (p_max - q_root, q_root)
        except Exception:
            return None

    hdi: list[tuple[float, float]] = []
    if alpha < 1.0 and beta < 1.0:
        pq = _equal_density(coverage, rising=False)
        if pq is None:
            return None
        p_val = 0.0 if pq[0] < 1e-12 * coverage else pq[0]
        q_val = 0.0 if pq[1] < 1e-12 * coverage else pq[1]
        if p_val > 0.0:
            if not _end_accurate(p_val, 1.0 - p_val):
                return None
            hdi.append((float(lower), float(_q_trunc(p_val, 1.0 - p_val)[0])))
        if q_val > 0.0:
            if not _end_accurate(1.0 - q_val, q_val):
                return None
            hdi.append((float(_q_trunc(1.0 - q_val, q_val)[0]), float(upper)))
    else:
        pq = _equal_density(1.0 - coverage, rising=True)
        if pq is None:
            return None
        if not (_end_accurate(pq[0], 1.0 - pq[0]) and _end_accurate(1.0 - pq[1], pq[1])):
            return None
        hdi.append((float(_q_trunc(pq[0], 1.0 - pq[0])[0]), float(_q_trunc(1.0 - pq[1], pq[1])[0])))

    if not hdi:
        return None
    for seg_lo, seg_hi in hdi:
        if (
            not (math.isfinite(seg_lo) and math.isfinite(seg_hi))
            or seg_lo < lower
            or seg_hi > upper
            or seg_lo > seg_hi
        ):
            return None
    return hdi


def compute_param_ci(
    n_succ: int,
    n_fail: int,
    model: ParsedBinomialModel,
    ci_type: str,
    mass: float,
    custom_lo: float,
    custom_hi: float,
    bf_thresh: float,
) -> tuple[list[tuple[float, float]], float]:
    """Return `(intervals_list, coverage)` for a single model's parameter distribution."""
    if model.type == "spike":
        sp = model.spike_point
        if ci_type == "custom":
            cov = 1.0 if (custom_lo <= sp <= custom_hi) else 0.0
            return [(custom_lo, custom_hi)], cov
        return [(sp, sp)], 1.0

    a = model.alpha + n_succ
    b = model.beta + n_fail
    lo, hi = model.lower, model.upper

    if ci_type == "central":
        if mass >= 1.0:
            return [(lo, hi)], 1.0
        q_lo = beta_ppf_trunc((1.0 - mass) / 2.0, a, b, lo, hi)
        q_hi = beta_ppf_trunc(1.0 - (1.0 - mass) / 2.0, a, b, lo, hi)
        return [(q_lo, q_hi)], mass

    if ci_type == "HPD":
        if mass >= 1.0:
            return [(lo, hi)], 1.0
        if a == 1.0 and b == 1.0:
            q_lo = beta_ppf_trunc((1.0 - mass) / 2.0, a, b, lo, hi)
            q_hi = beta_ppf_trunc(1.0 - (1.0 - mass) / 2.0, a, b, lo, hi)
            return [(q_lo, q_hi)], mass
        exact_segs = _beta_hdi_quantile(a, b, lo, hi, mass)
        if exact_segs is not None:
            return exact_segs, mass
        gx, gy = beta_fine_grid_for_hpd(a, b, lo, hi)
        segs = hdi_density(gx, gy, mass, allow_split=True)
        out: list[tuple[float, float]] = []
        for s_lo, s_hi in segs:
            c_lo = 0.0 if s_lo <= gx[0] else round(s_lo, 5)
            c_hi = 1.0 if s_hi >= gx[-1] else round(s_hi, 5)
            out.append((c_lo, c_hi))
        return out, mass

    if ci_type == "custom":
        if custom_hi >= hi and custom_lo <= lo:
            cov = 1.0
        else:
            cov = max(0.0, float(beta_cdf_trunc(custom_hi, a, b, lo, hi) - beta_cdf_trunc(custom_lo, a, b, lo, hi)))
        return [(custom_lo, custom_hi)], cov

    # support interval (BF > bf_thresh)
    gx, gy_post = beta_fine_grid_for_hpd(a, b, lo, hi)
    _, gy_prior = beta_fine_grid_for_hpd(model.alpha, model.beta, lo, hi)
    with np.errstate(divide="ignore", invalid="ignore"):
        bf_ratio = np.where(gy_prior > 0.0, gy_post / gy_prior, 0.0)
    mask = bf_ratio > bf_thresh
    segs = _contiguous_true_segments(gx, mask)
    if not segs:
        return [], 0.0
    fixed: list[tuple[float, float]] = []
    cov = 0.0
    for s_lo, s_hi in segs:
        c_lo = 0.0 if s_lo <= gx[0] else s_lo
        c_hi = 1.0 if s_hi >= gx[-1] else s_hi
        fixed.append((c_lo, c_hi))
        cov += max(0.0, float(beta_cdf_trunc(c_hi, a, b, lo, hi) - beta_cdf_trunc(c_lo, a, b, lo, hi)))
    return fixed, cov


def compute_pred_ci(
    n_succ: int,
    n_fail: int,
    model: ParsedBinomialModel,
    n_future: int,
    ci_type: str,
    mass: float,
    custom_lo: float,
    custom_hi: float,
    *,
    prop: bool = False,
) -> tuple[list[tuple[float, float]], float]:
    d = float(n_future) if prop else 1.0
    k_grid = np.arange(0, n_future + 1, dtype=np.int64)
    pmf = predict_pmf(n_succ, n_fail, model, n_future)

    if ci_type == "central":
        if model.type == "spike":
            q_lo = float(stats.binom.ppf((1.0 - mass) / 2.0 + 1e-5, n_future, model.spike_point))
            q_hi = float(stats.binom.ppf(1.0 - (1.0 - mass) / 2.0, n_future, model.spike_point))
        else:
            a = model.alpha + n_succ
            b = model.beta + n_fail
            q_lo = float(bbinom_ppf_trunc((1.0 - mass) / 2.0 + 1e-5, n_future, a, b, model.lower, model.upper))
            q_hi = float(bbinom_ppf_trunc(1.0 - (1.0 - mass) / 2.0, n_future, a, b, model.lower, model.upper))
        return [(q_lo / d, q_hi / d)], mass

    if ci_type == "HPD":
        segs = hdi_discrete(k_grid, pmf, mass, allow_split=True)
        return [(s_lo / d, s_hi / d) for s_lo, s_hi in segs], mass

    # custom
    c_lo = custom_lo * n_future if prop else custom_lo
    c_hi = custom_hi * n_future if prop else custom_hi
    if c_hi > n_future:
        raise ValueError("The upper CI limit is higher than the number of future observations.")
    if c_lo > n_future:
        raise ValueError("The lower CI limit is higher than the number of future observations.")
    if c_lo > c_hi:
        raise ValueError("The lower CI limit is higher than the upper CI limit.")
    in_rng = (k_grid >= c_lo) & (k_grid <= c_hi)
    cov = float(np.sum(pmf[in_rng]))
    return [(c_lo / d, c_hi / d)], cov


def _contiguous_true_segments(x: np.ndarray, mask: np.ndarray) -> list[tuple[float, float]]:
    segs: list[tuple[float, float]] = []
    in_seg = False
    start = 0
    for i, flag in enumerate(mask.tolist()):
        if flag and not in_seg:
            in_seg = True
            start = i
        elif not flag and in_seg:
            in_seg = False
            segs.append((float(x[start]), float(x[i - 1])))
    if in_seg:
        segs.append((float(x[start]), float(x[-1])))
    return segs


def _normalize_point_ests(
    point_est: tuple[float, float, str] | Sequence[tuple[float, float, str]] | None,
) -> list[dict[str, Any]]:
    if point_est is None:
        return []
    if (
        isinstance(point_est, tuple)
        and len(point_est) == 3
        and not isinstance(point_est[0], (tuple, list))
    ):
        items: Sequence[tuple[float, float, str]] = [point_est]  # type: ignore[list-item]
    else:
        items = point_est  # type: ignore[assignment]
    return [
        {"x": float(px), "y": float(py), "label": str(plbl)}
        for px, py, plbl in items
        if math.isfinite(px) and math.isfinite(py)
    ]


def plot_overlying_distributions(
    lines: Sequence[tuple[str, np.ndarray, np.ndarray]],
    spikes: Sequence[tuple[str, float, float]],
    *,
    x_label: str = "Population proportion θ",
    y_label: str = "Density",
    x_domain: tuple[float, float] = (0.0, 1.0),
    obs_x: float | None = None,
    ci_intervals: Sequence[tuple[float, float]] | None = None,
    ci_label: str | None = None,
    point_est: tuple[float, float, str] | Sequence[tuple[float, float, str]] | None = None,
    show_legend: bool = True,
    width: int = 560,
    height: int = 340,
) -> alt.LayerChart:
    """Plot overlying continuous densities and/or discrete spikes with optional CI and point estimate."""
    pe_rows = _normalize_point_ests(point_est)
    has_lines = any(len(y) > 0 for _, _, y in lines)
    has_spikes = len(spikes) > 0
    dual_axis = has_lines and has_spikes

    max_y_line = max((float(np.nanmax(y)) for _, _, y in lines if len(y) > 0), default=0.0)
    max_raw_spike = max((float(h) for _, _, h in spikes), default=0.0)
    has_annot = bool(ci_intervals or pe_rows or ci_label)

    if dual_axis:
        max_y = max(max_y_line, 1e-6)
        y_top = max_y * (1.28 if has_annot else 1.08)
        max_prob = max(max_raw_spike, 1e-6)
        y_top_prob = max_prob * (1.28 if has_annot else 1.12)
    else:
        max_y = max(max_y_line if has_lines else max_raw_spike, 1e-6)
        y_top = max_y * (1.28 if has_annot else 1.08)
        y_top_prob = y_top

    x_enc = alt.X("x:Q", title=x_label, scale=alt.Scale(domain=list(x_domain)))
    y_title_left = "Probability" if (not has_lines and has_spikes and y_label == "Density") else y_label
    y_enc = alt.Y(
        "y:Q",
        title=y_title_left,
        scale=alt.Scale(domain=[0.0, y_top]),
        axis=alt.Axis(orient="left") if dual_axis else alt.Axis(),
    )
    y_prob_enc = (
        alt.Y(
            "y:Q",
            title="Probability",
            scale=alt.Scale(domain=[0.0, y_top_prob], nice=True),
            axis=alt.Axis(orient="right", grid=False),
        )
        if dual_axis
        else y_enc
    )

    all_groups: list[str] = []
    for gname, _, _ in lines:
        if gname not in all_groups:
            all_groups.append(gname)
    for gname, _, _ in spikes:
        if gname not in all_groups:
            all_groups.append(gname)

    dash_prior = ("Prior" in all_groups) and ("Posterior" in all_groups)
    legend_obj = alt.Legend(title=None) if show_legend else None
    color_enc = alt.Color(
        "group:N",
        title=None,
        sort=all_groups if all_groups else None,
        legend=legend_obj,
    )
    dash_enc = (
        alt.StrokeDash(
            "group:N",
            title=None,
            sort=all_groups,
            scale=alt.Scale(
                domain=all_groups,
                range=[[6, 4] if g == "Prior" else [1, 0] for g in all_groups],
            ),
            legend=legend_obj,
        )
        if dash_prior
        else None
    )

    dens_layers: list[alt.Chart] = []
    spike_layers: list[alt.Chart] = []

    if ci_intervals and lines:
        # Shade under the first (or marginal) curve within CI intervals, interpolating exact boundaries (PR #330).
        _, gx, gy = lines[0]
        gx_a = np.asarray(gx, dtype=np.float64)
        gy_a = np.asarray(gy, dtype=np.float64)
        fin = np.isfinite(gx_a) & np.isfinite(gy_a)
        gx_f, gy_f = gx_a[fin], gy_a[fin]
        if len(gx_f) >= 2:
            for c_lo, c_hi in ci_intervals:
                if not (math.isfinite(c_lo) and math.isfinite(c_hi)) or c_hi <= c_lo:
                    continue
                m = (gx_f > c_lo) & (gx_f < c_hi)
                y_ends = np.interp([c_lo, c_hi], gx_f, gy_f)
                sx = np.concatenate([[c_lo], gx_f[m], [c_hi]])
                sy = np.concatenate([[float(y_ends[0])], gy_f[m], [float(y_ends[1])]])
                shade_df = pl.DataFrame({"x": sx.tolist(), "y": sy.tolist(), "y0": [0.0] * len(sx)})
                dens_layers.append(
                    alt.Chart(shade_df)
                    .mark_area(opacity=0.28, clip=True)
                    .encode(x=x_enc, y=y_enc, y2="y0:Q")
                )

    if lines:
        line_rows: list[dict[str, Any]] = []
        for gname, gx, gy in lines:
            for xv, yv in zip(gx.tolist(), gy.tolist()):
                if math.isfinite(xv) and math.isfinite(yv):
                    line_rows.append({"x": xv, "y": yv, "group": gname})
        if line_rows:
            ldf = pl.DataFrame(line_rows)
            line_enc_kw: dict[str, Any] = {
                "x": x_enc,
                "y": y_enc,
                "color": color_enc,
                "tooltip": [
                    alt.Tooltip("group:N", title="Distribution"),
                    alt.Tooltip("x:Q", format=".3f", title=x_label),
                    alt.Tooltip("y:Q", format=".4f", title=y_title_left),
                ],
            }
            if dash_enc is not None:
                line_enc_kw["strokeDash"] = dash_enc
            dens_layers.append(
                alt.Chart(ldf)
                .mark_line(strokeWidth=2.0, clip=True)
                .encode(**line_enc_kw)
            )

    if spikes:
        sp_rows: list[dict[str, Any]] = []
        pt_rows: list[dict[str, Any]] = []
        for gname, sx, sh in spikes:
            y_end = max(float(sh), 1e-5)
            sp_rows.append({"x": float(sx), "y": 0.0, "y2": y_end, "group": gname})
            pt_rows.append({"x": float(sx), "y": y_end, "group": gname})
        sdf = pl.DataFrame(sp_rows)
        pdf = pl.DataFrame(pt_rows)
        sp_rule_kw: dict[str, Any] = {
            "x": x_enc,
            "y": y_prob_enc,
            "y2": "y2:Q",
            "color": color_enc,
            "tooltip": [
                alt.Tooltip("group:N", title="Spike"),
                alt.Tooltip("x:Q", format=".3f", title=x_label),
                alt.Tooltip("y2:Q", format=".4f", title="Probability"),
            ],
        }
        if dash_enc is not None:
            sp_rule_kw["strokeDash"] = dash_enc
        spike_layers.append(
            alt.Chart(sdf)
            .mark_rule(strokeWidth=2.2, clip=True)
            .encode(**sp_rule_kw)
        )
        spike_layers.append(
            alt.Chart(pdf)
            .mark_point(shape="triangle-up", filled=True, size=110, clip=True)
            .encode(
                x=x_enc,
                y=y_prob_enc,
                color=color_enc,
                tooltip=[
                    alt.Tooltip("group:N", title="Spike"),
                    alt.Tooltip("x:Q", format=".3f", title=x_label),
                    alt.Tooltip("y:Q", format=".4f", title="Probability"),
                ],
            )
        )

    if obs_x is not None and math.isfinite(obs_x):
        obs_df = pl.DataFrame([{"x": float(obs_x), "y": 0.0, "label": "Observed"}])
        obs_layer = (
            alt.Chart(obs_df)
            .mark_point(shape="cross", angle=45, size=110, strokeWidth=2.4, clip=False)
            .encode(
                x=x_enc,
                y=y_enc if (has_lines or not has_spikes) else y_prob_enc,
                tooltip=[alt.Tooltip("label:N", title="Data"), alt.Tooltip("x:Q", format=".3f", title=x_label)],
            )
        )
        if has_lines or not has_spikes:
            dens_layers.append(obs_layer)
        else:
            spike_layers.append(obs_layer)

    if ci_intervals:
        bar_y = max_y * 1.08
        ci_rows = [
            {"lo": float(c_lo), "hi": float(c_hi), "y": bar_y}
            for c_lo, c_hi in ci_intervals
            if math.isfinite(c_lo) and math.isfinite(c_hi)
        ]
        if ci_rows:
            ci_layer = (
                alt.Chart(pl.DataFrame(ci_rows))
                .mark_rule(strokeWidth=2.0, clip=True)
                .encode(
                    x=alt.X("lo:Q", title=x_label, scale=alt.Scale(domain=list(x_domain))),
                    x2="hi:Q",
                    y=y_enc if (has_lines or not has_spikes) else y_prob_enc,
                )
            )
            if has_lines or not has_spikes:
                dens_layers.append(ci_layer)
            else:
                spike_layers.append(ci_layer)

    if pe_rows:
        if dual_axis:
            spike_xs = [float(sx) for _, sx, _ in spikes]
            pe_spike = [r for r in pe_rows if any(abs(r["x"] - sx) < 1e-6 for sx in spike_xs)]
            pe_dens = [r for r in pe_rows if r not in pe_spike]
            if pe_dens:
                dens_layers.append(
                    alt.Chart(pl.DataFrame(pe_dens))
                    .mark_point(filled=True, size=90, clip=True)
                    .encode(
                        x=x_enc,
                        y=y_enc,
                        tooltip=[alt.Tooltip("label:N", title="Point estimate"), alt.Tooltip("x:Q", format=".3f", title=x_label)],
                    )
                )
            if pe_spike:
                spike_layers.append(
                    alt.Chart(pl.DataFrame(pe_spike))
                    .mark_point(filled=True, size=90, clip=True)
                    .encode(
                        x=x_enc,
                        y=y_prob_enc,
                        tooltip=[alt.Tooltip("label:N", title="Point estimate"), alt.Tooltip("x:Q", format=".3f", title=x_label)],
                    )
                )
        else:
            pe_layer = (
                alt.Chart(pl.DataFrame(pe_rows))
                .mark_point(filled=True, size=90, clip=True)
                .encode(
                    x=x_enc,
                    y=y_enc if has_lines else y_prob_enc,
                    tooltip=[alt.Tooltip("label:N", title="Point estimate"), alt.Tooltip("x:Q", format=".3f", title=x_label)],
                )
            )
            if has_lines or not has_spikes:
                dens_layers.append(pe_layer)
            else:
                spike_layers.append(pe_layer)

    if ci_label:
        lbl_df = pl.DataFrame([{"x": 0.5 * (x_domain[0] + x_domain[1]), "y": max_y * 1.18, "lbl": ci_label}])
        lbl_layer = (
            alt.Chart(lbl_df)
            .mark_text(baseline="bottom", fontSize=11, clip=True)
            .encode(x=x_enc, y=y_enc if (has_lines or not has_spikes) else y_prob_enc, text="lbl:N")
        )
        if has_lines or not has_spikes:
            dens_layers.append(lbl_layer)
        else:
            spike_layers.append(lbl_layer)

    if dual_axis:
        dens_grp = alt.layer(*dens_layers)
        spike_grp = alt.layer(*spike_layers)
        chart = alt.layer(dens_grp, spike_grp)
        scale_kw: dict[str, Any] = {"y": "independent"}
        if show_legend:
            scale_kw["color"] = "shared"
            if dash_prior:
                scale_kw["strokeDash"] = "shared"
        chart = chart.resolve_scale(**scale_kw)
        if show_legend:
            leg_kw: dict[str, Any] = {"color": "shared"}
            if dash_prior:
                leg_kw["strokeDash"] = "shared"
            chart = chart.resolve_legend(**leg_kw)
        return chart.properties(width=width, height=height)

    layers = dens_layers + spike_layers
    if not layers:
        layers.append(
            alt.Chart(pl.DataFrame([{"x": x_domain[0], "y": 0.0}]))
            .mark_point(opacity=0.0)
            .encode(x=x_enc, y=y_enc)
        )

    chart = alt.layer(*layers)
    if show_legend and (lines or spikes):
        scale_kw = {"color": "shared"}
        leg_kw = {"color": "shared"}
        if dash_prior:
            scale_kw["strokeDash"] = "shared"
            leg_kw["strokeDash"] = "shared"
        chart = chart.resolve_scale(**scale_kw).resolve_legend(**leg_kw)
    return chart.properties(width=width, height=height)


def plot_stacked_distributions(
    items: Sequence[tuple[str, Literal["beta", "spike"], Any]],
    *,
    x_label: str = "Population proportion θ",
    x_domain: tuple[float, float] = (0.0, 1.0),
    highlight_ci: tuple[float, float] | None = None,
    obs_x: float | None = None,
    width: int = 520,
    row_height: int = 95,
) -> alt.VConcatChart:
    """Plot vertically stacked distributions (beta curves or spikes) cleanly in Vega-Lite."""
    subcharts: list[alt.Chart | alt.LayerChart] = []
    n_items = len(items)
    for idx, (label, kind, payload) in enumerate(items):
        is_last = idx == (n_items - 1)
        x_enc = alt.X(
            "x:Q",
            title=x_label if is_last else None,
            scale=alt.Scale(domain=list(x_domain)),
            axis=alt.Axis() if is_last else alt.Axis(labels=False, ticks=False, title=None),
        )
        layers: list[alt.Chart] = []
        if kind == "beta":
            gx, gy = payload
            max_y = max(float(np.nanmax(gy)) if len(gy) > 0 else 1.0, 1e-6)
            y_enc = alt.Y(
                "y:Q",
                title=label,
                scale=alt.Scale(domain=[0.0, max_y * 1.12]),
                axis=alt.Axis(labels=False, ticks=False),
            )
            df = pl.DataFrame(
                {
                    "x": gx.tolist(),
                    "y": np.where(np.isfinite(gy), gy, 0.0).tolist(),
                    "y0": [0.0] * len(gx),
                }
            )
            if highlight_ci is not None:
                c_lo, c_hi = highlight_ci
                gx_a = np.asarray(gx, dtype=np.float64)
                gy_a = np.where(np.isfinite(gy), np.asarray(gy, dtype=np.float64), 0.0)
                if math.isfinite(c_lo) and math.isfinite(c_hi) and c_hi > c_lo and len(gx_a) >= 2:
                    m = (gx_a > c_lo) & (gx_a < c_hi)
                    y_ends = np.interp([c_lo, c_hi], gx_a, gy_a)
                    sx = np.concatenate([[c_lo], gx_a[m], [c_hi]])
                    sy = np.concatenate([[float(y_ends[0])], gy_a[m], [float(y_ends[1])]])
                    hdf = pl.DataFrame(
                        {"x": sx.tolist(), "y": sy.tolist(), "y0": [0.0] * len(sx)}
                    )
                    layers.append(
                        alt.Chart(hdf)
                        .mark_area(opacity=0.45, clip=True)
                        .encode(x=x_enc, y=y_enc, y2="y0:Q")
                    )
            else:
                layers.append(
                    alt.Chart(df)
                    .mark_area(opacity=0.30, clip=True)
                    .encode(x=x_enc, y=y_enc, y2="y0:Q")
                )
            layers.append(
                alt.Chart(df)
                .mark_line(strokeWidth=1.8, clip=True)
                .encode(
                    x=x_enc,
                    y=y_enc,
                    tooltip=[
                        alt.Tooltip("x:Q", format=".3f", title=x_label),
                        alt.Tooltip("y:Q", format=".4f", title="Density"),
                    ],
                )
            )
        else:
            sx, sh = payload
            y_end = max(float(sh), 1e-5)
            y_enc = alt.Y(
                "y:Q",
                title=label,
                scale=alt.Scale(domain=[0.0, y_end * 1.15]),
                axis=alt.Axis(labels=False, ticks=False),
            )
            sdf = pl.DataFrame([{"x": float(sx), "y": 0.0, "y2": y_end}])
            pdf = pl.DataFrame([{"x": float(sx), "y": y_end}])
            layers.append(
                alt.Chart(sdf)
                .mark_rule(strokeWidth=2.2)
                .encode(
                    x=x_enc,
                    y=y_enc,
                    y2="y2:Q",
                    tooltip=[
                        alt.Tooltip("x:Q", format=".3f", title=x_label),
                        alt.Tooltip("y2:Q", format=".4f", title="Probability"),
                    ],
                )
            )
            layers.append(
                alt.Chart(pdf)
                .mark_point(shape="triangle-up", filled=True, size=90)
                .encode(
                    x=x_enc,
                    y=y_enc,
                    tooltip=[
                        alt.Tooltip("x:Q", format=".3f", title=x_label),
                        alt.Tooltip("y:Q", format=".4f", title="Probability"),
                    ],
                )
            )

        if obs_x is not None and math.isfinite(obs_x):
            odf = pl.DataFrame([{"x": float(obs_x), "y": 0.0}])
            layers.append(
                alt.Chart(odf)
                .mark_point(shape="cross", angle=45, size=90, strokeWidth=2.0, clip=False)
                .encode(
                    x=x_enc,
                    y=y_enc,
                    tooltip=[alt.Tooltip("x:Q", format=".3f", title="Observed")],
                )
            )

        subcharts.append(alt.layer(*layers).properties(width=width, height=row_height))

    return alt.vconcat(*subcharts, spacing=4)


def plot_discrete_prediction(
    k_vals: np.ndarray,
    probs: np.ndarray,
    *,
    x_label: str,
    y_label: str = "Probability",
    prop: bool = False,
    n_future: int = 1,
    ci_intervals: Sequence[tuple[float, float]] | None = None,
    ci_label: str | None = None,
    point_est: tuple[float, float, str] | Sequence[tuple[float, float, str]] | None = None,
    obs_x: float | None = None,
    width: int = 520,
    height: int = 340,
) -> alt.LayerChart:
    """Discrete predictive bar chart (pre-binned vertical bars from y=0)."""
    pe_rows = _normalize_point_ests(point_est)
    d = float(n_future) if prop else 1.0
    xs = k_vals.astype(np.float64) / d
    step = (1.0 / d) if prop else 1.0
    half_w = 0.44 * step

    has_ci = bool(ci_intervals)
    tags: list[str] = []
    for xv in xs.tolist():
        tag = "Outside CI" if has_ci else "Probability"
        if ci_intervals:
            for c_lo, c_hi in ci_intervals:
                if c_lo - 1e-9 <= xv <= c_hi + 1e-9:
                    tag = "Inside CI"
                    break
        if obs_x is not None and abs(xv - obs_x) < 1e-9:
            tag = "Observed"
        tags.append(tag)

    df = pl.DataFrame(
        {
            "bin_start": (xs - half_w).tolist(),
            "bin_end": (xs + half_w).tolist(),
            "x_center": xs.tolist(),
            "prob": [float(p) for p in probs.tolist()],
            "tag": tags,
        }
    )
    max_y = max(float(np.nanmax(probs)) if len(probs) > 0 else 0.1, 1e-6)
    has_annot = bool(ci_intervals or pe_rows or ci_label)
    y_top = max_y * (1.28 if has_annot else 1.12)
    x_dom = [-0.5 / d, (n_future + 0.5) / d]
    x_scale = alt.Scale(domain=x_dom, nice=False)
    x_enc = alt.X("bin_start:Q", bin=alt.Bin(binned=True), title=x_label, scale=x_scale)
    x_pt_enc = alt.X("x:Q", title=x_label, scale=x_scale)
    y_scale = alt.Scale(domain=[0.0, y_top])
    y_enc = alt.Y("prob:Q", title=y_label, scale=y_scale)
    y_pt_enc = alt.Y("y:Q", title=y_label, scale=y_scale)

    tag_order = [t for t in ("Inside CI", "Outside CI", "Observed", "Probability") if t in set(tags)]
    has_colors = len(tag_order) > 1
    bar_enc: dict[str, Any] = {
        "x": x_enc,
        "x2": "bin_end:Q",
        "y": y_enc,
        "tooltip": [
            alt.Tooltip("x_center:Q", format=".3f" if prop else "d", title=x_label),
            alt.Tooltip("prob:Q", format=".4f", title=y_label),
        ],
    }
    if has_colors:
        bar_enc["color"] = alt.Color(
            "tag:N",
            title=None,
            sort=tag_order,
            legend=alt.Legend(title="Region"),
        )

    layers: list[alt.Chart] = [alt.Chart(df).mark_bar(opacity=0.82, strokeWidth=0.6, clip=True).encode(**bar_enc)]

    if ci_intervals:
        bar_y = max_y * 1.10
        ci_rows = [
            {"lo": float(c_lo) - half_w, "hi": float(c_hi) + half_w, "y": bar_y}
            for c_lo, c_hi in ci_intervals
            if math.isfinite(c_lo) and math.isfinite(c_hi)
        ]
        if ci_rows:
            layers.append(
                alt.Chart(pl.DataFrame(ci_rows))
                .mark_rule(strokeWidth=2.0, clip=True)
                .encode(
                    x=alt.X("lo:Q", title=x_label, scale=x_scale),
                    x2="hi:Q",
                    y=y_pt_enc,
                )
            )

    if pe_rows:
        pe_df = pl.DataFrame(pe_rows)
        layers.append(
            alt.Chart(pe_df)
            .mark_point(filled=True, size=90, clip=True)
            .encode(
                x=x_pt_enc,
                y=y_pt_enc,
                tooltip=[alt.Tooltip("label:N", title="Point estimate"), alt.Tooltip("x:Q", format=".3f", title=x_label)],
            )
        )

    if ci_label:
        lbl_df = pl.DataFrame([{"x": 0.5 * (x_dom[0] + x_dom[1]), "y": max_y * 1.18, "lbl": ci_label}])
        layers.append(
            alt.Chart(lbl_df)
            .mark_text(baseline="bottom", fontSize=11, clip=True)
            .encode(x=x_pt_enc, y=y_pt_enc, text="lbl:N")
        )

    chart = alt.layer(*layers)
    if has_colors:
        chart = chart.resolve_scale(color="shared").resolve_legend(color="shared")
    return chart.properties(width=width, height=height)


def plot_overlying_discrete_predictions(
    series_list: Sequence[tuple[str, np.ndarray, np.ndarray]],
    *,
    x_label: str,
    y_label: str = "Probability",
    x_domain: tuple[float, float],
    obs_x: float | None = None,
    width: int = 580,
    height: int = 340,
) -> alt.LayerChart:
    """Step/line overlay for comparing discrete predictive PMFs across models."""
    rows: list[dict[str, Any]] = []
    max_y = 1e-6
    for name, xs, ps in series_list:
        for i, (xv, pv) in enumerate(zip(xs.tolist(), ps.tolist())):
            max_y = max(max_y, float(pv))
            rows.append({"x": float(xv), "prob": float(pv), "model": name, "order": i})
    df = pl.DataFrame(rows)
    x_enc = alt.X("x:Q", title=x_label, scale=alt.Scale(domain=list(x_domain)))
    y_enc = alt.Y("prob:Q", title=y_label, scale=alt.Scale(domain=[0.0, max_y * 1.12]))
    lines = (
        alt.Chart(df)
        .mark_line(interpolate="step", strokeWidth=2.0)
        .encode(
            x=x_enc,
            y=y_enc,
            order=alt.Order("order:Q"),
            color=alt.Color("model:N", title=None, legend=alt.Legend(title=None)),
            tooltip=[
                alt.Tooltip("model:N", title="Model"),
                alt.Tooltip("x:Q", format=".3f", title=x_label),
                alt.Tooltip("prob:Q", format=".4f", title=y_label),
            ],
        )
    )
    layers: list[alt.Chart] = [lines]
    if obs_x is not None and math.isfinite(obs_x):
        odf = pl.DataFrame([{"x": float(obs_x), "prob": 0.0, "label": "Observed"}])
        layers.append(
            alt.Chart(odf)
            .mark_point(shape="cross", angle=45, size=110, strokeWidth=2.4, clip=False)
            .encode(
                x=x_enc,
                y=y_enc,
                tooltip=[
                    alt.Tooltip("label:N", title="Data"),
                    alt.Tooltip("x:Q", format=".3f", title=x_label),
                ],
            )
        )
    return (
        alt.layer(*layers)
        .resolve_scale(color="shared")
        .resolve_legend(color="shared")
        .properties(width=width, height=height)
    )


def plot_sequential_lines(
    series_rows: Sequence[dict[str, Any]],
    *,
    x_label: str = "Observation",
    y_label: str = "Population proportion θ",
    y_domain: tuple[float, float] | None = (0.0, 1.0),
    ci_rows: Sequence[dict[str, Any]] | None = None,
    dual_pt_rows: Sequence[dict[str, Any]] | None = None,
    ref_y: float | None = None,
    width: int = 580,
    height: int = 340,
) -> alt.LayerChart:
    """Sequential updating line plot with optional CI ribbons and reference line."""
    df = pl.DataFrame(list(series_rows))
    x_max = int(df.get_column("x").max()) if df.height > 0 else 1
    x_enc = alt.X("x:Q", title=x_label, scale=alt.Scale(domain=[0, max(x_max, 1)]))
    y_scale = alt.Scale(domain=list(y_domain)) if y_domain is not None else alt.Scale(zero=False)
    y_enc = alt.Y("y:Q", title=y_label, scale=y_scale)

    layers: list[alt.Chart] = []
    if ref_y is not None and math.isfinite(ref_y):
        layers.append(
            alt.Chart(pl.DataFrame({"y": [float(ref_y)]}))
            .mark_rule(strokeDash=[5, 4], opacity=0.65, strokeWidth=1.2)
            .encode(y=alt.Y("y:Q", title=y_label, scale=y_scale))
        )

    if ci_rows:
        cdf = pl.DataFrame(list(ci_rows))
        has_band = "band" in cdf.columns
        detail_enc: dict[str, Any] = {"detail": alt.Detail("band:N")} if has_band else {}
        layers.append(
            alt.Chart(cdf)
            .mark_area(opacity=0.22, clip=True)
            .encode(
                x=x_enc,
                y=alt.Y("y1:Q", title=y_label, scale=y_scale),
                y2="y2:Q",
                color=alt.Color("name:N", title=None, legend=alt.Legend(title=None)),
                **detail_enc,
            )
        )
        if has_band:
            counts = cdf.group_by("band").len()
            singles = counts.filter(pl.col("len") == 1).get_column("band").to_list()
            if singles:
                scdf = cdf.filter(pl.col("band").is_in(singles))
                layers.append(
                    alt.Chart(scdf)
                    .mark_rule(opacity=0.35, strokeWidth=2.5)
                    .encode(
                        x=x_enc,
                        y=alt.Y("y1:Q", title=y_label, scale=y_scale),
                        y2="y2:Q",
                        color=alt.Color("name:N", title=None, legend=alt.Legend(title=None)),
                    )
                )

    if df.height > 0:
        layers.append(
            alt.Chart(df)
            .mark_line(strokeWidth=2.0)
            .encode(
                x=x_enc,
                y=y_enc,
                color=alt.Color("name:N", title=None, legend=alt.Legend(title=None)),
                tooltip=[
                    alt.Tooltip("name:N", title="Model"),
                    alt.Tooltip("x:Q", title=x_label),
                    alt.Tooltip("y:Q", format=".4f", title=y_label),
                ],
            )
        )
    if dual_pt_rows:
        dpf = pl.DataFrame(list(dual_pt_rows))
        layers.append(
            alt.Chart(dpf)
            .mark_point(filled=True, size=60)
            .encode(
                x=x_enc,
                y=y_enc,
                color=alt.Color("name:N", title=None, legend=alt.Legend(title=None)),
                tooltip=[
                    alt.Tooltip("name:N", title="Model"),
                    alt.Tooltip("x:Q", title=x_label),
                    alt.Tooltip("y:Q", format=".4f", title=y_label),
                ],
            )
        )
    return (
        alt.layer(*layers)
        .resolve_scale(color="shared")
        .resolve_legend(color="shared")
        .properties(width=width, height=height)
    )
