"""Buffon's Needle simulation and manipulation analyses (`LSBuffonsneedlesimulation`, `LSBuffonsneedlemanipulation`)."""

from __future__ import annotations

import math
from typing import Any

import altair as alt
import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy import stats

import jasp

from ._common import normalize_ci_level

_LINE_DISTANCE = 5.0


class _BuffonBaseOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    length_to_distance_proportion: int = Field(
        default=80, alias="lengthToDistanceProportion", ge=1, le=100
    )
    number_of_throws: int = Field(default=100, alias="numberOfThrows", ge=1)
    prior_alpha: float = Field(default=1.0, alias="priorAlpha", ge=0.0)
    prior_beta: float = Field(default=1.0, alias="priorBeta", ge=0.0)
    ci_level: float = Field(default=0.95, alias="ciLevel", gt=0.0, le=1.0)
    prior_posterior_proportion: bool = Field(default=False, alias="priorPosteriorProportion")
    prior_posterior_proportion_ci: bool = Field(default=False, alias="priorPosteriorProportionCi")
    prior_posterior_proportion_legend: bool = Field(
        default=False, alias="priorPosteriorProportionLegend"
    )
    prior_posterior_pi: bool = Field(default=True, alias="priorPosteriorPi")
    prior_posterior_pi_ci: bool = Field(default=False, alias="priorPosteriorPiCi")
    prior_posterior_pi_legend: bool = Field(default=False, alias="priorPosteriorPiLegend")
    highlight: bool = False
    min_val: float = Field(default=3.0, alias="min")
    max_val: float = Field(default=3.2, alias="max")
    seed: int = 1

    @model_validator(mode="before")
    @classmethod
    def _coerce(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        for k in ("ciLevel", "ci_level"):
            if k in out:
                out[k] = normalize_ci_level(out[k])
        return out


class LSBuffonsNeedleSimulationOptions(_BuffonBaseOptions):
    needle_plot: bool = Field(default=True, alias="needlePlot")
    needle_plot_crossing_needles_colored: bool = Field(
        default=False, alias="needlePlotCrossingNeedlesColored"
    )

    @model_validator(mode="before")
    @classmethod
    def _coerce_sim(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        # Upstream test-lsbuffonsneedlesimulation.R uses `showNeedlePlot`
        if "showNeedlePlot" in out and "needlePlot" not in out:
            out["needlePlot"] = out["showNeedlePlot"]
        return out


class LSBuffonsNeedleManipulationOptions(_BuffonBaseOptions):
    number_of_crosses: int = Field(default=50, alias="numberOfCrosses", ge=0)


@jasp.step(cache="always")
def _simulate_needles_step(
    n_throws: int, length_pct: int, seed: int
) -> dict[str, Any]:
    d = _LINE_DISTANCE
    l = float(length_pct) * d / 100.0
    rng = np.random.default_rng(int(seed))

    m_nx = rng.uniform(-10.0, 10.0, size=n_throws)
    m_ny = rng.uniform(-10.0, 10.0, size=n_throws)
    alpha = rng.uniform(0.0, math.pi, size=n_throws)

    half_dx = 0.5 * l * np.cos(alpha)
    half_dy = 0.5 * l * np.sin(alpha)
    ind1 = alpha > (math.pi / 2.0)

    xe = np.where(ind1, m_nx - half_dx, m_nx + half_dx)
    xs = np.where(ind1, m_nx + half_dx, m_nx - half_dx)
    ye = np.where(ind1, m_ny - half_dy, m_ny + half_dy)
    ys = np.where(ind1, m_ny + half_dy, m_ny - half_dy)

    lines_y = np.array([-10.0, -5.0, 0.0, 5.0, 10.0], dtype=np.float64)
    # A needle crosses a line y_0 iff (ye - y_0) * (ys - y_0) < 0
    cross_mat = ((ye[:, None] - lines_y[None, :]) * (ys[:, None] - lines_y[None, :])) < 0.0
    cross_count_per_needle = np.sum(cross_mat, axis=1)
    k = int(np.sum(cross_count_per_needle))
    crossing = (cross_count_per_needle >= 1).tolist()

    return {
        "k": k,
        "xs": xs.tolist(),
        "xe": xe.tolist(),
        "ys": ys.tolist(),
        "ye": ye.tolist(),
        "crossing": crossing,
    }


@jasp.step(cache="auto")
def _compute_buffon_summary(
    crosses: int,
    n_throws: int,
    length_pct: int,
    ci_level: float,
    min_val: float,
    max_val: float,
    prior_alpha: float = 1.0,
    prior_beta: float = 1.0,
) -> dict[str, float]:
    d = _LINE_DISTANCE
    l = float(length_pct) * d / 100.0
    if crosses < 0 or crosses > n_throws:
        raise ValueError("Number of crosses must be between 0 and number of tosses.")

    alpha_post = float(prior_alpha) + float(crosses)
    beta_post = float(prior_beta) + float(n_throws - crosses)
    half_tail = (1.0 - float(ci_level)) / 2.0

    mle = (2.0 * l / ((crosses / float(n_throws)) * d)) if crosses > 0 else float("inf")
    if alpha_post <= 0.0:
        med = float("inf")
        ci_lo = float("inf")
        ci_hi = float("inf")
        mass = 0.0
    elif beta_post <= 0.0:
        med = 2.0 * l / d
        ci_lo = 2.0 * l / d
        ci_hi = 2.0 * l / d
        mass = 1.0 if (min_val <= med <= max_val) else 0.0
    else:
        q_high = float(stats.beta.isf(half_tail, alpha_post, beta_post))
        q_med = float(stats.beta.isf(0.5, alpha_post, beta_post))
        q_low = float(stats.beta.isf(1.0 - half_tail, alpha_post, beta_post))
        ci_lo = 2.0 * l / (q_high * d) if q_high > 0.0 else float("inf")
        med = 2.0 * l / (q_med * d) if q_med > 0.0 else float("inf")
        ci_hi = 2.0 * l / (q_low * d) if q_low > 0.0 else float("inf")
        p_hi = min(1.0, 2.0 * l / (min_val * d)) if min_val > 0.0 else 1.0
        p_lo = min(1.0, 2.0 * l / (max_val * d)) if max_val > 0.0 else 0.0
        mass = max(
            0.0,
            float(stats.beta.cdf(p_hi, alpha_post, beta_post) - stats.beta.cdf(p_lo, alpha_post, beta_post)),
        )

    return {
        "n_throws": float(n_throws),
        "crosses": float(crosses),
        "mle": mle,
        "mass": mass,
        "median": med,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
    }


def _safe_beta_pdf(x: np.ndarray, a: float, b: float) -> np.ndarray:
    if a <= 0.0 or b <= 0.0:
        return np.zeros_like(x, dtype=np.float64)
    y = stats.beta.pdf(x, a, b)
    finite = y[np.isfinite(y)]
    cap = float(np.max(finite)) * 1.15 if len(finite) > 0 and np.max(finite) > 0 else 1.0
    return np.where(np.isfinite(y), y, cap)


def _plot_needles(sim: dict[str, Any], color_crossing: bool) -> alt.LayerChart:
    grid_df = pl.DataFrame(
        {
            "xs": [-13.0] * 5,
            "xe": [13.0] * 5,
            "ys": [-10.0, -5.0, 0.0, 5.0, 10.0],
            "ye": [-10.0, -5.0, 0.0, 5.0, 10.0],
        }
    )
    x_scale = alt.Scale(domain=[-15.0, 15.0])
    y_scale = alt.Scale(domain=[-15.0, 15.0])

    grid_layer = (
        alt.Chart(grid_df)
        .mark_rule(strokeWidth=1.4, opacity=0.75)
        .encode(
            x=alt.X("xs:Q", title=None, scale=x_scale),
            x2="xe:Q",
            y=alt.Y("ys:Q", title=None, scale=y_scale),
            y2="ye:Q",
        )
    )

    n_df = pl.DataFrame(
        {
            "xs": sim["xs"],
            "xe": sim["xe"],
            "ys": sim["ys"],
            "ye": sim["ye"],
            "status": ["Crossing" if c else "Non-crossing" for c in sim["crossing"]],
        }
    )
    enc: dict[str, Any] = {
        "x": alt.X("xs:Q", title=None, scale=x_scale),
        "x2": "xe:Q",
        "y": alt.Y("ys:Q", title=None, scale=y_scale),
        "y2": "ye:Q",
        "tooltip": [alt.Tooltip("status:N", title="Needle")],
    }
    if color_crossing:
        enc["color"] = alt.Color(
            "status:N",
            title="Needle",
            sort=["Non-crossing", "Crossing"],
            legend=alt.Legend(title="Needle"),
        )
    needle_layer = alt.Chart(n_df).mark_rule(strokeWidth=1.5).encode(**enc)
    chart = alt.layer(grid_layer, needle_layer)
    if color_crossing:
        chart = chart.resolve_scale(color="shared").resolve_legend(color="shared")
    return chart.properties(width=400, height=400)


def _plot_prop_dist(
    crosses: int,
    n_throws: int,
    prior_a: float,
    prior_b: float,
    ci_level: float,
    show_ci: bool,
    show_legend: bool,
) -> alt.LayerChart:
    x = np.linspace(0.0, 1.0, 201)
    y_post = _safe_beta_pdf(x, prior_a + crosses, prior_b + n_throws - crosses)
    y_prior = _safe_beta_pdf(x, prior_a, prior_b)

    df = pl.DataFrame(
        {
            "x": np.concatenate([x, x]).tolist(),
            "density": np.concatenate([y_post, y_prior]).tolist(),
            "group": ["Posterior"] * len(x) + ["Prior"] * len(x),
        }
    )
    max_y = max(float(np.max(y_post)), float(np.max(y_prior)), 1e-6)
    y_top = max_y * (1.28 if show_ci else 1.1)
    legend_obj = alt.Legend(title=None) if show_legend else None

    lines = (
        alt.Chart(df)
        .mark_line(strokeWidth=2.0, clip=True)
        .encode(
            x=alt.X("x:Q", title="Proportion of Crosses", scale=alt.Scale(domain=[0.0, 1.0])),
            y=alt.Y("density:Q", title="Density", scale=alt.Scale(domain=[0.0, y_top])),
            color=alt.Color("group:N", title=None, sort=["Posterior", "Prior"], legend=legend_obj),
            strokeDash=alt.StrokeDash(
                "group:N",
                title=None,
                sort=["Posterior", "Prior"],
                scale=alt.Scale(domain=["Posterior", "Prior"], range=[[1, 0], [6, 4]]),
                legend=legend_obj,
            ),
            tooltip=[
                alt.Tooltip("group:N", title="Distribution"),
                alt.Tooltip("x:Q", format=".3f", title="Proportion"),
                alt.Tooltip("density:Q", format=".4f", title="Density"),
            ],
        )
    )
    layers: list[alt.Chart] = [lines]

    a_post = float(prior_a) + float(crosses)
    b_post = float(prior_b) + float(n_throws - crosses)
    if show_ci and a_post > 0.0 and b_post > 0.0:
        half_tail = (1.0 - float(ci_level)) / 2.0
        ci_lo = float(stats.beta.ppf(half_tail, a_post, b_post))
        ci_hi = float(stats.beta.ppf(1.0 - half_tail, a_post, b_post))
        bar_y = max_y * 1.12
        ci_pct = f"{ci_level * 100:g}"
        ci_df = pl.DataFrame([{"lo": ci_lo, "hi": ci_hi, "y": bar_y}])
        layers.append(
            alt.Chart(ci_df)
            .mark_rule(strokeWidth=2.0)
            .encode(
                x=alt.X("lo:Q", title="Proportion of Crosses"),
                x2="hi:Q",
                y=alt.Y("y:Q", title="Density"),
            )
        )
        lbl_df = pl.DataFrame(
            [{"x": 0.5 * (ci_lo + ci_hi), "y": max_y * 1.20, "lbl": f"{ci_pct}% CI: [{ci_lo:.2f}, {ci_hi:.2f}]"}]
        )
        layers.append(
            alt.Chart(lbl_df)
            .mark_text(baseline="bottom", fontSize=11)
            .encode(
                x=alt.X("x:Q", title="Proportion of Crosses"),
                y=alt.Y("y:Q", title="Density"),
                text="lbl:N",
            )
        )

    chart = alt.layer(*layers)
    if show_legend:
        chart = chart.resolve_scale(color="shared").resolve_legend(color="shared")
    return chart.properties(width=480, height=320)


def _plot_pi_dist(
    crosses: int,
    n_throws: int,
    length_pct: int,
    prior_a: float,
    prior_b: float,
    ci_level: float,
    ci_lo: float,
    ci_hi: float,
    show_ci: bool,
    show_legend: bool,
    highlight: bool,
    min_val: float,
    max_val: float,
) -> alt.LayerChart:
    d = _LINE_DISTANCE
    l = float(length_pct) * d / 100.0
    x_lo_cand = min_val if highlight else 2.0
    x_hi_cand = max_val if highlight else 4.0
    x_lo = max(0.2, min(2.0, ci_lo - 0.5 if math.isfinite(ci_lo) else 2.0, x_lo_cand))
    x_hi = max(4.0, ci_hi + 0.5 if math.isfinite(ci_hi) else 4.0, x_hi_cand)
    if x_hi <= x_lo:
        x_lo, x_hi = 2.0, 4.0

    if x_hi - x_lo > 50.0:
        split = min(max(x_lo + 2.0, 25.0), x_hi * 0.5)
        x = np.unique(
            np.concatenate(
                [
                    np.linspace(x_lo, split, 180),
                    np.geomspace(split, x_hi, 220),
                ]
            )
        )
    else:
        x = np.linspace(x_lo, x_hi, 201)
    p_grid = 2.0 * l / (x * d)
    jac = 2.0 * l / ((x**2) * d)
    y_post = jac * _safe_beta_pdf(p_grid, prior_a + crosses, prior_b + n_throws - crosses)
    y_prior = jac * _safe_beta_pdf(p_grid, prior_a, prior_b)

    max_y = max(float(np.max(y_post)), float(np.max(y_prior)), 1e-6)
    y_top = max_y * (1.28 if show_ci else 1.12)
    legend_obj = alt.Legend(title=None) if show_legend else None

    layers: list[alt.Chart] = []

    if highlight and max_val > min_val:
        xi = np.linspace(min_val, max_val, 100)
        pi_grid = 2.0 * l / (xi * d)
        yi = (2.0 * l / ((xi**2) * d)) * _safe_beta_pdf(
            pi_grid, prior_a + crosses, prior_b + n_throws - crosses
        )
        rib_df = pl.DataFrame({"x": xi.tolist(), "y": yi.tolist(), "y0": [0.0] * len(xi)})
        layers.append(
            alt.Chart(rib_df)
            .mark_area(opacity=0.35, clip=True)
            .encode(
                x=alt.X("x:Q", title="π", scale=alt.Scale(domain=[x_lo, x_hi])),
                y=alt.Y("y:Q", title="Density", scale=alt.Scale(domain=[0.0, y_top])),
                y2="y0:Q",
            )
        )

    lines_df = pl.DataFrame(
        {
            "x": np.concatenate([x, x, np.array([math.pi, math.pi])]).tolist(),
            "density": np.concatenate([y_post, y_prior, np.array([0.0, max_y * 1.05])]).tolist(),
            "group": (
                ["Implied Posterior"] * len(x)
                + ["Implied Prior"] * len(x)
                + ["π"] * 2
            ),
        }
    )
    lines = (
        alt.Chart(lines_df)
        .mark_line(strokeWidth=2.0, clip=True)
        .encode(
            x=alt.X("x:Q", title="π", scale=alt.Scale(domain=[x_lo, x_hi])),
            y=alt.Y("density:Q", title="Density", scale=alt.Scale(domain=[0.0, y_top])),
            color=alt.Color(
                "group:N",
                title=None,
                sort=["Implied Posterior", "Implied Prior", "π"],
                legend=legend_obj,
            ),
            strokeDash=alt.StrokeDash(
                "group:N",
                title=None,
                sort=["Implied Posterior", "Implied Prior", "π"],
                scale=alt.Scale(
                    domain=["Implied Posterior", "Implied Prior", "π"],
                    range=[[1, 0], [6, 4], [2, 2]],
                ),
                legend=legend_obj,
            ),
            tooltip=[
                alt.Tooltip("group:N", title="Distribution"),
                alt.Tooltip("x:Q", format=".3f", title="π"),
                alt.Tooltip("density:Q", format=".4f", title="Density"),
            ],
        )
    )
    layers.append(lines)

    if show_ci and math.isfinite(ci_lo) and math.isfinite(ci_hi):
        bar_y = max_y * 1.12
        ci_pct = f"{ci_level * 100:g}"
        ci_df = pl.DataFrame([{"lo": ci_lo, "hi": ci_hi, "y": bar_y}])
        layers.append(
            alt.Chart(ci_df)
            .mark_rule(strokeWidth=2.0)
            .encode(
                x=alt.X("lo:Q", title="π"),
                x2="hi:Q",
                y=alt.Y("y:Q", title="Density"),
            )
        )
        lbl_df = pl.DataFrame(
            [{"x": 0.5 * (ci_lo + ci_hi), "y": max_y * 1.20, "lbl": f"{ci_pct}% CI: [{ci_lo:.2f}, {ci_hi:.2f}]"}]
        )
        layers.append(
            alt.Chart(lbl_df)
            .mark_text(baseline="bottom", fontSize=11)
            .encode(
                x=alt.X("x:Q", title="π"),
                y=alt.Y("y:Q", title="Density"),
                text="lbl:N",
            )
        )

    chart = alt.layer(*layers)
    if show_legend:
        chart = chart.resolve_scale(color="shared").resolve_legend(color="shared")
    return chart.properties(width=480, height=320)


def _emit_buffon_summary(report: jasp.Report, stats_res: dict[str, float], ci_level: float) -> None:
    ci_pct = f"{ci_level * 100:g}% Credible Interval"
    report.table(
        "summaryTable",
        title="Summary Table",
        columns=[
            jasp.TableColumn(key="NumObservations", label="Tosses", type="int"),
            jasp.TableColumn(key="NumCrosses", label="Crosses", type="int"),
            jasp.TableColumn(key="MLE", label="MLE for π", type="number"),
            jasp.TableColumn(key="Mass", label="Interval Mass", type="number"),
            jasp.TableColumn(key="Median", label="Median for π", type="number"),
            jasp.TableColumn(key="lowerCI", label="Lower", overtitle=ci_pct, type="number"),
            jasp.TableColumn(key="upperCI", label="Upper", overtitle=ci_pct, type="number"),
        ],
        rows=[
            {
                "NumObservations": int(stats_res["n_throws"]),
                "NumCrosses": int(stats_res["crosses"]),
                "MLE": stats_res["mle"],
                "Mass": stats_res["mass"],
                "Median": stats_res["median"],
                "lowerCI": stats_res["ci_lo"],
                "upperCI": stats_res["ci_hi"],
            }
        ],
    )


@jasp.analysis("LSBuffonsneedlesimulation", options_model=LSBuffonsNeedleSimulationOptions)
def ls_buffons_needle_simulation(
    data: jasp.Dataset | None, opts: LSBuffonsNeedleSimulationOptions
) -> jasp.Report:
    """Simulating Buffon's Needle."""
    sim = _simulate_needles_step(opts.number_of_throws, opts.length_to_distance_proportion, opts.seed)
    crosses = int(sim["k"])
    stats_res = _compute_buffon_summary(
        crosses,
        opts.number_of_throws,
        opts.length_to_distance_proportion,
        opts.ci_level,
        opts.min_val,
        opts.max_val,
        opts.prior_alpha,
        opts.prior_beta,
    )

    report = jasp.Report()
    _emit_buffon_summary(report, stats_res, opts.ci_level)

    if opts.needle_plot:
        report.plot(
            "needlePlot",
            "Needle Plot",
            _plot_needles(sim, opts.needle_plot_crossing_needles_colored),
        )
    if opts.prior_posterior_proportion:
        report.plot(
            "propDistPlot",
            "Prior and Posterior for Proportion of Crosses",
            _plot_prop_dist(
                crosses,
                opts.number_of_throws,
                opts.prior_alpha,
                opts.prior_beta,
                opts.ci_level,
                opts.prior_posterior_proportion_ci,
                opts.prior_posterior_proportion_legend,
            ),
        )
    if opts.prior_posterior_pi:
        report.plot(
            "piDistPlot",
            "Implied Prior and Posterior for π",
            _plot_pi_dist(
                crosses,
                opts.number_of_throws,
                opts.length_to_distance_proportion,
                opts.prior_alpha,
                opts.prior_beta,
                opts.ci_level,
                stats_res["ci_lo"],
                stats_res["ci_hi"],
                opts.prior_posterior_pi_ci,
                opts.prior_posterior_pi_legend,
                opts.highlight,
                opts.min_val,
                opts.max_val,
            ),
        )
    return report


@jasp.analysis("LSBuffonsneedlemanipulation", options_model=LSBuffonsNeedleManipulationOptions)
def ls_buffons_needle_manipulation(
    data: jasp.Dataset | None, opts: LSBuffonsNeedleManipulationOptions
) -> jasp.Report:
    """Manipulating Buffon's Needle."""
    crosses = int(opts.number_of_crosses)
    stats_res = _compute_buffon_summary(
        crosses,
        opts.number_of_throws,
        opts.length_to_distance_proportion,
        opts.ci_level,
        opts.min_val,
        opts.max_val,
        opts.prior_alpha,
        opts.prior_beta,
    )

    report = jasp.Report()
    _emit_buffon_summary(report, stats_res, opts.ci_level)

    if opts.prior_posterior_proportion:
        report.plot(
            "propDistPlot",
            "Prior and Posterior for Proportion of Crosses",
            _plot_prop_dist(
                crosses,
                opts.number_of_throws,
                opts.prior_alpha,
                opts.prior_beta,
                opts.ci_level,
                opts.prior_posterior_proportion_ci,
                opts.prior_posterior_proportion_legend,
            ),
        )
    if opts.prior_posterior_pi:
        report.plot(
            "piDistPlot",
            "Implied Prior and Posterior for π",
            _plot_pi_dist(
                crosses,
                opts.number_of_throws,
                opts.length_to_distance_proportion,
                opts.prior_alpha,
                opts.prior_beta,
                opts.ci_level,
                stats_res["ci_lo"],
                stats_res["ci_hi"],
                opts.prior_posterior_pi_ci,
                opts.prior_posterior_pi_legend,
                opts.highlight,
                opts.min_val,
                opts.max_val,
            ),
        )
    return report
