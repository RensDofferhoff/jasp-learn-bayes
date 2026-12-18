"""Shared helpers, QML option coercion, formula parsing, HPD/MCMC diagnostics, and color validation."""

from __future__ import annotations

import ast
import fractions
import math
import re
from typing import Any, Sequence

import numpy as np
import polars as pl
from scipy import stats

import jasp

_CLEAN_ID_RE = re.compile(r"[^A-Za-z0-9_\-]+")
_HEX_COLOR_RE = re.compile(r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{4}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$")

# Standard CSS3 / X11 / R named colors (lowercase, no spaces)
_BASE_NAMED_COLORS: frozenset[str] = frozenset(
    {
        "aliceblue", "antiquewhite", "aqua", "aquamarine", "azure", "beige", "bisque", "black",
        "blanchedalmond", "blue", "blueviolet", "brown", "burlywood", "cadetblue", "chartreuse",
        "chocolate", "coral", "cornflowerblue", "cornsilk", "crimson", "cyan", "darkblue",
        "darkcyan", "darkgoldenrod", "darkgray", "darkgreen", "darkgrey", "darkkhaki",
        "darkmagenta", "darkolivegreen", "darkorange", "darkorchid", "darkred", "darksalmon",
        "darkseagreen", "darkslateblue", "darkslategray", "darkslategrey", "darkturquoise",
        "darkviolet", "deeppink", "deepskyblue", "dimgray", "dimgrey", "dodgerblue",
        "firebrick", "floralwhite", "forestgreen", "fuchsia", "gainsboro", "ghostwhite", "gold",
        "goldenrod", "gray", "green", "greenyellow", "grey", "honeydew", "hotpink", "indianred",
        "indigo", "ivory", "khaki", "lavender", "lavenderblush", "lawngreen", "lemonchiffon",
        "lightblue", "lightcoral", "lightcyan", "lightgoldenrodyellow", "lightgray", "lightgreen",
        "lightgrey", "lightpink", "lightsalmon", "lightseagreen", "lightskyblue", "lightslategray",
        "lightslategrey", "lightsteelblue", "lightyellow", "lime", "limegreen", "linen",
        "magenta", "maroon", "mediumaquamarine", "mediumblue", "mediumorchid", "mediumpurple",
        "mediumseagreen", "mediumslateblue", "mediumspringgreen", "mediumturquoise",
        "mediumvioletred", "midnightblue", "mintcream", "mistyrose", "moccasin", "navajowhite",
        "navy", "oldlace", "olive", "olivedrab", "orange", "orangered", "orchid", "palegoldenrod",
        "palegreen", "paleturquoise", "palevioletred", "papayawhip", "peachpuff", "peru", "pink",
        "plum", "powderblue", "purple", "rebeccapurple", "red", "rosybrown", "royalblue",
        "saddlebrown", "salmon", "sandybrown", "seagreen", "seashell", "sienna", "silver",
        "skyblue", "slateblue", "slategray", "slategrey", "snow", "springgreen", "steelblue",
        "tan", "teal", "thistle", "tomato", "turquoise", "violet", "wheat", "white",
        "whitesmoke", "yellow", "yellowgreen",
    }
)
_GRAY_NUM_RE = re.compile(r"^(?:gray|grey)(?:100|[1-9]?[0-9])$")


def import_jaspbayes() -> Any:
    try:
        import jaspbayes_rs as jb  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("jaspbayes_rs is required for jasp_learn_bayes.") from exc
    return jb


def is_valid_color(color: str) -> bool:
    if not isinstance(color, str):
        return False
    c = color.strip().lower()
    if not c:
        return False
    if _HEX_COLOR_RE.match(c):
        return True
    if c in _BASE_NAMED_COLORS:
        return True
    if _GRAY_NUM_RE.match(c):
        return True
    return False


def unwrap_qml(val: Any) -> Any:
    """Unwrap JASP QML payload dictionaries like `{'value': ..., 'types': ...}`."""
    if isinstance(val, dict) and "value" in val and (
        "types" in val or "optionKey" in val or len(val) <= 3
    ):
        return val["value"]
    return val


def coerce_str_list(val: Any) -> list[str]:
    v = unwrap_qml(val)
    if v is None:
        return []
    if isinstance(v, str):
        return [v] if v else []
    if isinstance(v, (list, tuple)):
        out: list[str] = []
        for item in v:
            u = unwrap_qml(item)
            if u is not None:
                s = str(u)
                if s:
                    out.append(s)
        return out
    return []


def coerce_single_str(val: Any) -> str:
    v = unwrap_qml(val)
    if v is None:
        return ""
    if isinstance(v, (list, tuple)):
        return str(unwrap_qml(v[0])) if v else ""
    return str(v)


def normalize_ci_level(val: Any, default: float = 0.95) -> float:
    v = unwrap_qml(val)
    if v is None:
        return default
    if isinstance(v, bool):
        return default
    if isinstance(v, (int, float)):
        fv = float(v)
        if 1.0 < fv <= 100.0:
            return fv / 100.0
        return fv
    try:
        fv = float(str(v).strip())
        if 1.0 < fv <= 100.0:
            return fv / 100.0
        return fv
    except ValueError:
        return default


def clean_id(text: str) -> str:
    out = _CLEAN_ID_RE.sub("_", str(text)).strip("_")
    return out if out else "item"


def make_footnotes(texts: Sequence[str | None]) -> list[jasp.Footnote]:
    clean = [str(t).strip() for t in texts if t is not None and str(t).strip()]
    return [jasp.Footnote(id=f"fn{i}", text=t) for i, t in enumerate(clean, start=1)]


_ALLOWED_FUNCS: dict[str, Any] = {
    "sqrt": math.sqrt,
    "exp": math.exp,
    "log": math.log,
    "abs": abs,
}
_ALLOWED_CONSTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}


def _eval_math_ast(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_math_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in _ALLOWED_CONSTS:
        return _ALLOWED_CONSTS[node.id]
    if isinstance(node, ast.UnaryOp):
        val = _eval_math_ast(node.operand)
        if isinstance(node.op, ast.UAdd):
            return +val
        if isinstance(node.op, ast.USub):
            return -val
        raise ValueError("Unsupported unary operator")
    if isinstance(node, ast.BinOp):
        left = _eval_math_ast(node.left)
        right = _eval_math_ast(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.Pow):
            return left**right
        raise ValueError("Unsupported binary operator")
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _ALLOWED_FUNCS:
        if len(node.args) != 1 or node.keywords:
            raise ValueError("Function requires exactly 1 positional argument")
        return float(_ALLOWED_FUNCS[node.func.id](_eval_math_ast(node.args[0])))
    raise ValueError("Unsupported expression")


def parse_formula_num(val: Any, default: float = float("nan"), name: str = "value") -> float:
    """Safely parse a numeric or QML FormulaField expression (e.g. `'1/2'`, `'sqrt(2)'`)."""
    v = unwrap_qml(val)
    if v is None:
        return default
    if isinstance(v, (list, tuple)):
        if not v:
            return default
        v = unwrap_qml(v[0])
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"Invalid numeric value for '{name}'.")
        return fv
    s = str(v).strip()
    if not s:
        return default
    try:
        fv = float(s)
        if not math.isfinite(fv):
            raise ValueError(f"Invalid numeric value for '{name}': '{s}'")
        return fv
    except ValueError:
        pass

    expr_src = s.replace("^", "**")
    try:
        tree = ast.parse(expr_src, mode="eval")
        res = float(_eval_math_ast(tree))
    except Exception as exc:
        raise ValueError(f"Invalid expression for '{name}': '{s}'") from exc
    if not math.isfinite(res):
        raise ValueError(f"Expression for '{name}' must evaluate to a finite number: '{s}'")
    return res


def is_plain_numeric_str(val: Any) -> bool:
    v = unwrap_qml(val)
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return True
    if isinstance(v, str):
        try:
            float(v.strip())
            return True
        except ValueError:
            return False
    return False


def format_num_short(x: float) -> str:
    if not math.isfinite(x):
        return str(x)
    if abs(x - round(x)) < 1e-12:
        return str(int(round(x)))
    return f"{x:g}"


def format_fraction_input(raw_inp: Any, evaluated: float) -> str:
    """Match R `.formatFractionInput`: preserve decimal if numeric input, else rational fraction."""
    if is_plain_numeric_str(raw_inp):
        return format_num_short(evaluated)
    try:
        frac = fractions.Fraction(evaluated).limit_denominator(10000)
        if abs(float(frac) - evaluated) < 1e-9:
            return str(frac)
    except Exception:
        pass
    return format_num_short(evaluated)


def series_to_numeric(series: pl.Series) -> np.ndarray:
    """Defensively convert a Polars Series (including Categorical/Enum/String) to float64."""
    if series.dtype in (
        pl.Float32, pl.Float64,
        pl.Int8, pl.Int16, pl.Int32, pl.Int64,
        pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64,
        pl.Boolean,
    ):
        return series.cast(pl.Float64).fill_null(float("nan")).to_numpy()

    out = np.full(len(series), np.nan, dtype=np.float64)
    str_vals = series.cast(pl.String).to_list()
    for idx, raw in enumerate(str_vals):
        if raw is None:
            continue
        s = str(raw).strip()
        if not s or s.lower() in {"na", "nan", "null", "none"}:
            continue
        try:
            out[idx] = float(s)
        except ValueError:
            out[idx] = np.nan
    return out


def series_to_factor_labels(series: pl.Series) -> list[str | None]:
    """Convert any Polars Series into clean string factor labels (preserving None for nulls)."""
    if series.dtype in (
        pl.Int8, pl.Int16, pl.Int32, pl.Int64,
        pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64,
    ):
        return [None if v is None else str(int(v)) for v in series.to_list()]

    if series.dtype in (pl.Float32, pl.Float64):
        vals = series.cast(pl.Float64).to_list()
        finite_vals = [v for v in vals if v is not None and math.isfinite(v)]
        all_int = all(v == int(v) for v in finite_vals)
        out: list[str | None] = []
        for v in vals:
            if v is None or not math.isfinite(v):
                out.append(None)
            elif all_int:
                out.append(str(int(v)))
            else:
                out.append(f"{v:g}")
        return out

    if series.dtype == pl.Boolean:
        return [None if v is None else ("true" if v else "false") for v in series.to_list()]

    raw_strs = series.cast(pl.String).to_list()
    return [None if v is None or str(v).strip().lower() in {"", "na", "nan"} else str(v) for v in raw_strs]


def hdi_samples(samples: np.ndarray, mass: float = 0.95) -> tuple[float, float]:
    """Shortest (Chen-Shao) empirical Highest Posterior Density interval for 1D sample array."""
    x = np.sort(np.asarray(samples, dtype=np.float64))
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return (float("nan"), float("nan"))
    if n == 1:
        return (float(x[0]), float(x[0]))
    in_cred = int(math.floor(mass * n))
    if in_cred < 1:
        in_cred = 1
    if in_cred >= n:
        return (float(x[0]), float(x[-1]))
    widths = x[in_cred:] - x[: n - in_cred]
    idx = int(np.argmin(widths))
    return (float(x[idx]), float(x[idx + in_cred]))


def hdi_density(
    x: np.ndarray, y: np.ndarray, mass: float = 0.95, *, allow_split: bool = True
) -> list[tuple[float, float]]:
    """Compute HPD interval(s) from a continuous density grid `(x, y)` matching `HDInterval::hdi.density`."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if len(xa) == 0:
        return []
    ya = np.where(np.isfinite(ya) & (ya >= 0.0), ya, 0.0)
    total = float(np.sum(ya))
    if total <= 0.0:
        return [(float(xa[0]), float(xa[-1]))]
    p = ya / total
    order = np.argsort(-p, kind="mergesort")
    cum = np.cumsum(p[order])
    cutoff_idx = int(np.searchsorted(cum, mass, side="left"))
    cutoff_idx = min(cutoff_idx, len(order) - 1)
    height = float(ya[order[cutoff_idx]])
    mask = (ya >= height) & (ya > 0.0)
    if not np.any(mask) or mass >= 1.0 or height <= 0.0:
        pos_idxs = np.where(ya > 0.0)[0]
        if len(pos_idxs) == 0:
            return [(float(xa[0]), float(xa[-1]))]
        mask = ya > 0.0

    if not allow_split:
        idxs = np.where(mask)[0]
        return [(float(xa[idxs[0]]), float(xa[idxs[-1]]))]

    intervals: list[tuple[float, float]] = []
    in_seg = False
    start = 0
    for i, flag in enumerate(mask):
        if flag and not in_seg:
            in_seg = True
            start = i
        elif not flag and in_seg:
            in_seg = False
            intervals.append((float(xa[start]), float(xa[i - 1])))
    if in_seg:
        intervals.append((float(xa[start]), float(xa[-1])))
    return intervals


def hdi_discrete(
    x: np.ndarray, probs: np.ndarray, mass: float = 0.95, *, allow_split: bool = True
) -> list[tuple[float, float]]:
    """Compute HPD interval(s) from discrete support `x` and PMF `probs`."""
    xa = np.asarray(x, dtype=np.float64)
    pa = np.asarray(probs, dtype=np.float64)
    pa = np.where(np.isfinite(pa) & (pa >= 0.0), pa, 0.0)
    s = float(np.sum(pa))
    if s <= 0.0:
        return [(float(xa[0]), float(xa[-1]))]
    pa = pa / s
    order = np.argsort(-pa, kind="mergesort")
    cum = np.cumsum(pa[order])
    idx = int(np.searchsorted(cum, mass, side="left"))
    idx = min(idx, len(order) - 1)
    thresh = float(pa[order[idx]]) - 1e-12
    mask = (pa >= thresh) & (pa > 0.0)
    if not np.any(mask) or mass >= 1.0 or thresh <= 0.0:
        mask = pa > 0.0
    if not allow_split:
        idxs = np.where(mask)[0]
        return [(float(xa[idxs[0]]), float(xa[idxs[-1]]))]
    intervals: list[tuple[float, float]] = []
    in_seg = False
    start = 0
    for i, flag in enumerate(mask):
        if flag and not in_seg:
            in_seg = True
            start = i
        elif not flag and in_seg:
            in_seg = False
            intervals.append((float(xa[start]), float(xa[i - 1])))
    if in_seg:
        intervals.append((float(xa[start]), float(xa[-1])))
    return intervals


def rank_rhat_and_ess(chains: np.ndarray) -> tuple[float, float]:
    """Vehtari et al. (2021) split rank-normalized Rhat and bulk ESS for `(n_chains, n_draws)`."""
    arr = np.asarray(chains, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    m_orig, n_orig = arr.shape
    if n_orig < 4:
        return (float("nan"), float(m_orig * n_orig))

    # Split each chain in half (drop last draw if odd)
    half = n_orig // 2
    if half < 2:
        return (float("nan"), float(m_orig * n_orig))
    arr_trimmed = arr[:, : 2 * half]
    split = np.concatenate([arr_trimmed[:, :half], arr_trimmed[:, half:]], axis=0)
    m, n = split.shape  # m = 2 * m_orig, n = half
    S = m * n

    # Check constant draws
    if float(np.ptp(split)) == 0.0:
        return (1.0, float(S))

    # Rank-normalize (Blom's inverse normal score)
    flat = split.ravel()
    ranks = stats.rankdata(flat, method="average")
    z = stats.norm.ppf((ranks - 0.375) / (S + 0.25)).reshape(m, n)

    def _rhat_and_ess_on(mat: np.ndarray) -> tuple[float, float]:
        mm, nn = mat.shape
        chain_means = mat.mean(axis=1)
        grand_mean = chain_means.mean()
        B = nn / max(mm - 1, 1) * float(np.sum((chain_means - grand_mean) ** 2))
        chain_vars = mat.var(axis=1, ddof=1)
        W = float(np.mean(chain_vars))
        if W <= 0.0:
            return (1.0, float(mm * nn))
        var_hat = ((nn - 1) / nn) * W + (1.0 / nn) * B
        rhat_val = math.sqrt(max(var_hat / W, 1.0))

        # Geyer's initial positive sequence estimator via FFT autocorrelation
        centered = mat - chain_means[:, None]
        n_fft = 1 << (2 * nn - 1).bit_length()
        fft_res = np.fft.rfft(centered, n=n_fft, axis=1)
        acf = np.fft.irfft(fft_res * np.conj(fft_res), n=n_fft, axis=1)[:, :nn]
        denom = np.maximum(chain_vars * (nn - 1), 1e-18)[:, None]
        # Note: standard biased autocovariance / nn matches Stan/posterior formula
        acov = acf / nn
        mean_acov = np.mean(acov, axis=0)
        rho = 1.0 - (W - mean_acov) / var_hat
        rho[0] = 1.0

        # Sum pairs (P_t = rho[2t] + rho[2t+1]) while positive & monotone
        tau = -1.0
        prev_p = float("inf")
        max_t = nn // 2
        for t in range(max_t):
            if 2 * t + 1 >= nn:
                break
            p_t = float(rho[2 * t] + rho[2 * t + 1])
            if p_t <= 0.0:
                break
            if t > 0 and p_t > prev_p:
                p_t = prev_p
            prev_p = p_t
            tau += 2.0 * p_t
        tau = max(tau, 1.0 / math.log10(max(mm * nn, 10)))
        ess_val = min(float(mm * nn) / max(tau, 1.0), float(mm * nn) * math.log10(max(mm * nn, 10)))
        return (rhat_val, ess_val)

    rhat_bulk, ess_bulk = _rhat_and_ess_on(z)
    # Also compute folded rank-normalized Rhat (Vehtari et al. 2021)
    folded = np.abs(split - np.median(split))
    ranks_f = stats.rankdata(folded.ravel(), method="average")
    z_f = stats.norm.ppf((ranks_f - 0.375) / (S + 0.25)).reshape(m, n)
    rhat_tail, _ = _rhat_and_ess_on(z_f)
    return (max(rhat_bulk, rhat_tail), ess_bulk)
