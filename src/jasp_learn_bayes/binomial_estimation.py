"""Binomial Estimation analysis (`LSbinomialestimation`)."""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

import jasp

from ._common import (
    clean_id,
    coerce_single_str,
    coerce_str_list,
    format_num_short,
    make_footnotes,
    normalize_ci_level,
    parse_formula_num,
    unwrap_qml,
)
from .binomial_common import (
    BinomialModelSpec,
    ParsedBinomialModel,
    beta_density_grid,
    beta_pdf_trunc,
    compute_param_ci,
    compute_pred_ci,
    emit_data_summary_table,
    estimate_binomial_model,
    evaluate_models,
    format_ci_text,
    parse_brace_points,
    plot_discrete_prediction,
    plot_overlying_discrete_predictions,
    plot_overlying_distributions,
    plot_sequential_lines,
    plot_stacked_distributions,
    predict_binomial_model,
    predict_pmf,
    read_binomial_data,
)

PointEstType = Literal["mean", "median", "mode"]
ParamCiType = Literal["central", "HPD", "custom", "support"]
PredCiType = Literal["central", "HPD", "custom"]


class LSBinomialEstimationOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    introductory_text: bool = Field(default=False, alias="introductoryText")
    color_palette: str = Field(default="colorblind", alias="colorPalette")

    # Data input (`LSbinomialdatainput.qml`)
    data_input_type: Literal["variable", "counts", "sequence"] = Field(
        default="counts", alias="dataInputType"
    )
    data_counts_successes: int = Field(default=0, alias="dataCountsSuccesses", ge=0)
    data_counts_failures: int = Field(default=0, alias="dataCountsFailures", ge=0)
    data_sequence_sequence_of_observations: str = Field(
        default="", alias="dataSequenceSequenceOfObservations"
    )
    data_sequence_successes: list[str] = Field(default_factory=list, alias="dataSequenceSuccesses")
    data_sequence_failures: list[str] = Field(default_factory=list, alias="dataSequenceFailures")
    data_variable_selected: str = Field(default="", alias="dataVariableSelected")
    data_variable_successes: list[str] = Field(default_factory=list, alias="dataVariableSuccesses")
    data_variable_failures: list[str] = Field(default_factory=list, alias="dataVariableFailures")
    data_summary: bool = Field(default=True, alias="dataSummary")

    # Models (`ComponentsList` + QML template fields)
    models: list[BinomialModelSpec] = Field(default_factory=list)
    name: Any = None
    type: Any = None
    beta_prior_alpha: Any = Field(default=None, alias="betaPriorAlpha")
    beta_prior_beta: Any = Field(default=None, alias="betaPriorBeta")
    spike_point: Any = Field(default=None, alias="spikePoint")
    truncation_lower: Any = Field(default=None, alias="truncationLower")
    truncation_upper: Any = Field(default=None, alias="truncationUpper")

    # Prior & Posterior (`LSestimationpriorandposterior.qml`)
    prior_and_posterior_point_estimate: PointEstType = Field(
        default="mean", alias="priorAndPosteriorPointEstimate"
    )
    prior_distribution_plot: bool = Field(default=False, alias="priorDistributionPlot")
    prior_distribution_plot_type: Literal["overlying", "stacked", "individual"] = Field(
        default="overlying", alias="priorDistributionPlotType"
    )
    prior_distribution_plot_individual_point_estimate: bool = Field(
        default=False, alias="priorDistributionPlotIndividualPointEstimate"
    )
    prior_distribution_plot_individual_point_estimate_type: PointEstType = Field(
        default="mean", alias="priorDistributionPlotIndividualPointEstimateType"
    )
    prior_distribution_plot_individual_ci: bool = Field(
        default=False, alias="priorDistributionPlotIndividualCi"
    )
    prior_distribution_plot_individual_ci_type: Literal["central", "HPD", "custom"] = Field(
        default="central", alias="priorDistributionPlotIndividualCiType"
    )
    prior_distribution_plot_individual_ci_mass: float = Field(
        default=0.95, alias="priorDistributionPlotIndividualCiMass", gt=0.0, le=1.0
    )
    prior_distribution_plot_individual_ci_lower: float = Field(
        default=0.25, alias="priorDistributionPlotIndividualCiLower"
    )
    prior_distribution_plot_individual_ci_upper: float = Field(
        default=0.75, alias="priorDistributionPlotIndividualCiUpper"
    )

    posterior_distribution_plot: bool = Field(default=False, alias="posteriorDistributionPlot")
    posterior_distribution_plot_type: Literal["overlying", "stacked", "individual"] = Field(
        default="overlying", alias="posteriorDistributionPlotType"
    )
    posterior_distribution_plot_individual_point_estimate: bool = Field(
        default=False, alias="posteriorDistributionPlotIndividualPointEstimate"
    )
    posterior_distribution_plot_individual_point_estimate_type: PointEstType = Field(
        default="mean", alias="posteriorDistributionPlotIndividualPointEstimateType"
    )
    posterior_distribution_plot_individual_ci: bool = Field(
        default=False, alias="posteriorDistributionPlotIndividualCi"
    )
    posterior_distribution_plot_individual_ci_type: ParamCiType = Field(
        default="central", alias="posteriorDistributionPlotIndividualCiType"
    )
    posterior_distribution_plot_individual_ci_mass: float = Field(
        default=0.95, alias="posteriorDistributionPlotIndividualCiMass", gt=0.0, le=1.0
    )
    posterior_distribution_plot_individual_ci_lower: float = Field(
        default=0.25, alias="posteriorDistributionPlotIndividualCiLower"
    )
    posterior_distribution_plot_individual_ci_upper: float = Field(
        default=0.75, alias="posteriorDistributionPlotIndividualCiUpper"
    )
    posterior_distribution_plot_individual_ci_bf: Any = Field(
        default="1", alias="posteriorDistributionPlotIndividualCiBf"
    )
    posterior_distribution_plo_prior_distribution: bool = Field(
        default=False, alias="posteriorDistributionPloPriorDistribution"
    )
    posterior_distribution_plot_observed_proportion: bool = Field(
        default=False, alias="posteriorDistributionPlotObservedProportion"
    )

    # Sequential analysis (`LSestimationsequential.qml`)
    sequential_analysis_point_estimate_plot: bool = Field(
        default=False, alias="sequentialAnalysisPointEstimatePlot"
    )
    sequential_analysis_point_estimate_plot_type: PointEstType = Field(
        default="mean", alias="sequentialAnalysisPointEstimatePlotType"
    )
    sequential_analysis_point_estimate_plot_ci: bool = Field(
        default=False, alias="sequentialAnalysisPointEstimatePlotCi"
    )
    sequential_analysis_point_estimate_plot_ci_type: Literal["central", "HPD", "support"] = Field(
        default="central", alias="sequentialAnalysisPointEstimatePlotCiType"
    )
    sequential_analysis_point_estimate_plot_ci_mass: float = Field(
        default=0.95, alias="sequentialAnalysisPointEstimatePlotCiMass", gt=0.0, le=1.0
    )
    sequential_analysis_point_estimate_plot_ci_bf: Any = Field(
        default="1", alias="sequentialAnalysisPointEstimatePlotCiBf"
    )
    sequential_analysis_point_estimate_plot_updating_table: bool = Field(
        default=False, alias="sequentialAnalysisPointEstimatePlotUpdatingTable"
    )
    sequential_analysis_interval_estimate_plot: bool = Field(
        default=False, alias="sequentialAnalysisIntervalEstimatePlot"
    )
    sequential_analysis_interval_estimate_plot_lower: float = Field(
        default=0.25, alias="sequentialAnalysisIntervalEstimatePlotLower"
    )
    sequential_analysis_interval_estimate_plot_upper: float = Field(
        default=0.75, alias="sequentialAnalysisIntervalEstimatePlotUpper"
    )
    sequential_analysis_interval_estimate_plot_type: Literal["overlying", "stacked"] = Field(
        default="overlying", alias="sequentialAnalysisIntervalEstimatePlotType"
    )
    sequential_analysis_interval_estimate_plot_updating_table: bool = Field(
        default=False, alias="sequentialAnalysisIntervalEstimatePlotUpdatingTable"
    )
    sequential_analysis_stacked_distributions_plot: bool = Field(
        default=False, alias="sequentialAnalysisStackedDistributionsPlot"
    )
    sequential_analysis_posterior_updating_table: bool = Field(
        default=False, alias="sequentialAnalysisPosteriorUpdatingTable"
    )

    # Posterior prediction (`LSestimationpredictions.qml`)
    posterior_prediction_number_of_future_trials: int = Field(
        default=10, alias="posteriorPredictionNumberOfFutureTrials", ge=1
    )
    posterior_prediction_summary_table: bool = Field(
        default=False, alias="posteriorPredictionSummaryTable"
    )
    posterior_prediction_summary_table_point_estimate: PointEstType = Field(
        default="mean", alias="posteriorPredictionSummaryTablePointEstimate"
    )
    posterior_prediction_distribution_plot: bool = Field(
        default=False, alias="posteriorPredictionDistributionPlot"
    )
    posterior_prediction_distribution_plot_type: Literal["overlying", "stacked", "individual"] = Field(
        default="overlying", alias="posteriorPredictionDistributionPlotType"
    )
    posterior_prediction_distribution_plot_individual_point_estimate: bool = Field(
        default=False, alias="posteriorPredictionDistributionPlotIndividualPointEstimate"
    )
    posterior_prediction_distribution_plot_individual_point_estimate_type: PointEstType = Field(
        default="mean", alias="posteriorPredictionDistributionPlotIndividualPointEstimateType"
    )
    posterior_prediction_distribution_plot_individual_ci: bool = Field(
        default=False, alias="posteriorPredictionDistributionPlotIndividualCi"
    )
    posterior_prediction_distribution_plot_individual_ci_type: PredCiType = Field(
        default="central", alias="posteriorPredictionDistributionPlotIndividualCiType"
    )
    posterior_prediction_distribution_plot_individual_ci_mass: float = Field(
        default=0.95, alias="posteriorPredictionDistributionPlotIndividualCiMass", gt=0.0, le=1.0
    )
    posterior_prediction_distribution_plot_individual_ci_lower: float = Field(
        default=0.0, alias="posteriorPredictionDistributionPlotIndividualCiLower"
    )
    posterior_prediction_distribution_plot_individual_ci_upper: float = Field(
        default=1.0, alias="posteriorPredictionDistributionPlotIndividualCiUpper"
    )
    posterior_prediction_distribution_plot_as_sample_proportion: bool = Field(
        default=False, alias="posteriorPredictionDistributionPlotAsSampleProportion"
    )
    posterior_prediction_distribution_plot_predictions_table: bool = Field(
        default=False, alias="posteriorPredictionDistributionPlotPredictionsTable"
    )

    @model_validator(mode="before")
    @classmethod
    def _coerce(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        if "dataVariableSelected" in out:
            out["dataVariableSelected"] = coerce_single_str(out["dataVariableSelected"])
        if "dataInputType" not in out and "data_input_type" not in out:
            if out.get("dataVariableSelected"):
                out["dataInputType"] = "variable"
        for list_k in (
            "dataVariableSuccesses",
            "dataVariableFailures",
            "dataSequenceSuccesses",
            "dataSequenceFailures",
        ):
            if list_k in out:
                out[list_k] = coerce_str_list(out[list_k])
        for ci_k in (
            "priorDistributionPlotIndividualCiMass",
            "posteriorDistributionPlotIndividualCiMass",
            "sequentialAnalysisPointEstimatePlotCiMass",
            "posteriorPredictionDistributionPlotIndividualCiMass",
        ):
            if ci_k in out:
                out[ci_k] = normalize_ci_level(out[ci_k])
        if "models" in out:
            raw_m = unwrap_qml(out["models"])
            out["models"] = list(raw_m) if isinstance(raw_m, list) else []
        return out


@jasp.step(cache="auto")
def _compute_estimation_summary_step(
    n_succ: int, n_fail: int, models_dump: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    models = [ParsedBinomialModel.model_validate(m) for m in models_dump]
    out: list[dict[str, Any]] = []
    for m in models:
        prior_res = estimate_binomial_model(0, 0, m)
        post_res = estimate_binomial_model(n_succ, n_fail, m)
        out.append({"prior": prior_res, "posterior": post_res})
    return out


@jasp.step(cache="auto")
def _compute_sequential_estimation_step(
    y: list[int],
    models_dump: list[dict[str, Any]],
    est_type: PointEstType,
    ci_enabled: bool,
    ci_type: str,
    ci_mass: float,
    ci_bf: float,
    interval_lo: float,
    interval_hi: float,
) -> dict[str, Any]:
    models = [ParsedBinomialModel.model_validate(m) for m in models_dump]
    n_obs = len(y)
    pt_rows: list[dict[str, Any]] = []
    dual_pt_rows: list[dict[str, Any]] = []
    ci_rows: list[dict[str, Any]] = []
    iv_rows: list[dict[str, Any]] = []
    table_pt_rows: list[dict[str, Any]] = []
    table_iv_rows: list[dict[str, Any]] = []

    cum_s = 0
    cum_f = 0
    for i in range(0, n_obs + 1):
        if (i % 64) == 0:
            jasp.check_cancelled()
        if i > 0:
            if y[i - 1] == 1:
                cum_s += 1
            else:
                cum_f += 1
        row_pt: dict[str, Any] = {"iteration": i}
        row_iv: dict[str, Any] = {"iteration": i}
        for m_idx, m in enumerate(models):
            est = estimate_binomial_model(cum_s, cum_f, m)
            val = est[est_type]
            num_val = float(val) if isinstance(val, (int, float)) else float("nan")
            if math.isfinite(num_val):
                pt_rows.append({"x": i, "y": num_val, "m_idx": m_idx})
            else:
                for bp in parse_brace_points(val):
                    dual_pt_rows.append({"x": i, "y": bp, "m_idx": m_idx})
            row_pt[f"m_{m_idx}_center"] = val

            if ci_enabled:
                segs, _ = compute_param_ci(
                    cum_s, cum_f, m, ci_type, ci_mass, interval_lo, interval_hi, ci_bf
                )
                for seg_idx, (s_lo, s_hi) in enumerate(segs):
                    if math.isfinite(s_lo) and math.isfinite(s_hi):
                        ci_rows.append(
                            {
                                "x": i,
                                "y1": s_lo,
                                "y2": s_hi,
                                "m_idx": m_idx,
                                "seg_idx": seg_idx,
                            }
                        )
                if not segs or any(not (math.isfinite(a) and math.isfinite(b)) for a, b in segs):
                    row_pt[f"m_{m_idx}_CI"] = "∅"
                else:
                    row_pt[f"m_{m_idx}_CI"] = " and ".join(
                        f"[{a:.3f}, {b:.3f}]" for a, b in segs
                    )

            _, cov = compute_param_ci(
                cum_s, cum_f, m, "custom", 0.95, interval_lo, interval_hi, 1.0
            )
            iv_rows.append({"x": i, "y": cov, "m_idx": m_idx})
            row_iv[f"m_{m_idx}_center"] = cov

        table_pt_rows.append(row_pt)
        table_iv_rows.append(row_iv)

    return {
        "pt_rows": pt_rows,
        "dual_pt_rows": dual_pt_rows,
        "ci_rows": ci_rows,
        "iv_rows": iv_rows,
        "table_pt_rows": table_pt_rows,
        "table_iv_rows": table_iv_rows,
    }


def _point_est_marker(
    n_succ: int, n_fail: int, model: ParsedBinomialModel, est_type: PointEstType
) -> tuple[float, float, str] | list[tuple[float, float, str]] | None:
    est = estimate_binomial_model(n_succ, n_fail, model)[est_type]
    if isinstance(est, (int, float)) and math.isfinite(float(est)):
        xv = float(est)
        if model.type == "spike":
            return (xv, 1.0, est_type.title())
        y = float(beta_pdf_trunc(xv, model.alpha + n_succ, model.beta + n_fail, model.lower, model.upper))
        if not math.isfinite(y):
            gx, gy = beta_density_grid(n_succ, n_fail, model, which="Posterior" if (n_succ + n_fail) > 0 else "Prior")
            y = float(np.interp(xv, gx, gy))
        return (xv, y, est_type.title()) if math.isfinite(y) else None
    pts = parse_brace_points(est)
    if not pts:
        return None
    if model.type == "spike":
        return [(xv, 1.0, est_type.title()) for xv in pts]
    gx, gy = beta_density_grid(n_succ, n_fail, model, which="Posterior" if (n_succ + n_fail) > 0 else "Prior")
    out: list[tuple[float, float, str]] = []
    for xv in pts:
        yv = float(beta_pdf_trunc(xv, model.alpha + n_succ, model.beta + n_fail, model.lower, model.upper))
        if not math.isfinite(yv):
            yv = float(np.interp(xv, gx, gy))
        if math.isfinite(yv):
            out.append((xv, yv, est_type.title()))
    return out or None


@jasp.analysis("LSbinomialestimation", options_model=LSBinomialEstimationOptions)
def ls_binomial_estimation(
    data: jasp.Dataset | None, opts: LSBinomialEstimationOptions
) -> jasp.Report:
    """Binomial Estimation (conjugate/truncated Beta & Spike models, sequential updating, predictions)."""
    report = jasp.Report()

    if opts.introductory_text:
        report.text(
            "introductoryText",
            "Binomial Estimation updates prior beliefs (Spike or Beta distributions) about the "
            "underlying population proportion θ after observing binary outcomes (successes and failures).",
            title="Introduction",
        )

    bin_data = read_binomial_data(
        data,
        input_type=opts.data_input_type,
        counts_successes=opts.data_counts_successes,
        counts_failures=opts.data_counts_failures,
        var_selected=opts.data_variable_selected,
        var_successes=opts.data_variable_successes,
        var_failures=opts.data_variable_failures,
        seq_text=opts.data_sequence_sequence_of_observations,
        seq_successes=opts.data_sequence_successes,
        seq_failures=opts.data_sequence_failures,
    )
    emit_data_summary_table(
        report, bin_data, input_type=opts.data_input_type, show_summary=opts.data_summary
    )

    if not opts.models:
        report.callout(
            "empty_models",
            "Add at least one prior model in the Model section to compute parameter estimates and plots.",
            level="info",
            title="No models specified",
        )
        return report

    models = evaluate_models(opts.models, kind="binEst")
    models_dump = [{**m.model_dump(mode="python"), "name": ""} for m in models]
    n_succ = int(bin_data["n_successes"])
    n_fail = int(bin_data["n_failures"])
    y_seq: list[int] = list(bin_data["y"] or [])

    # 1. Estimation Summary Table
    est_rows_raw = _compute_estimation_summary_step(n_succ, n_fail, models_dump)
    est_key = opts.prior_and_posterior_point_estimate
    est_lbl = est_key.title()
    est_rows: list[dict[str, Any]] = []
    footnotes: list[str] = []
    if (
        (opts.data_input_type == "variable" and opts.data_variable_selected and (n_succ + n_fail) == 0)
        or (
            opts.data_input_type == "sequence"
            and opts.data_sequence_sequence_of_observations.strip()
            and (n_succ + n_fail) == 0
        )
    ):
        footnotes.append("Please specify successes and failures.")

    for m, item in zip(models, est_rows_raw):
        pr = item["prior"]
        po = item["posterior"]
        est_rows.append(
            {
                "hypothesis": m.name,
                "prior": pr["distribution"],
                "priorEst": pr[est_key],
                "posterior": po["distribution"],
                "posteriorEst": po[est_key],
            }
        )
    footnotes.append(
        f"These results are based on {n_succ} {'success' if n_succ == 1 else 'successes'} "
        f"and {n_fail} {'failure' if n_fail == 1 else 'failures'}."
    )
    report.table(
        "estimatesTable",
        title="Estimation Summary",
        columns=[
            jasp.TableColumn(key="hypothesis", label="Model", type="string"),
            jasp.TableColumn(key="prior", label="Prior (θ)", type="string"),
            jasp.TableColumn(key="priorEst", label=f"Prior {est_lbl}", type="number"),
            jasp.TableColumn(key="posterior", label="Posterior (θ)", type="string"),
            jasp.TableColumn(key="posteriorEst", label=f"Posterior {est_lbl}", type="number"),
        ],
        rows=est_rows,
        footnotes=make_footnotes(footnotes),
    )

    # 2. Prior & Posterior Parameter Plots
    obs_prop = (n_succ / float(n_succ + n_fail)) if (n_succ + n_fail) > 0 else None
    for which in ("Prior", "Posterior"):
        enabled = opts.prior_distribution_plot if which == "Prior" else opts.posterior_distribution_plot
        if not enabled:
            continue
        plot_type = (
            opts.prior_distribution_plot_type
            if which == "Prior"
            else opts.posterior_distribution_plot_type
        )
        s_eff, f_eff = (0, 0) if which == "Prior" else (n_succ, n_fail)
        if plot_type == "overlying":
            lines = []
            spikes = []
            for m in models:
                if m.type == "spike":
                    spikes.append((m.name, m.spike_point, 1.0))
                else:
                    gx, gy = beta_density_grid(s_eff, f_eff, m, which=which)
                    lines.append((m.name, gx, gy))
            report.plot(f"plots{which}", f"{which} Distribution", plot_overlying_distributions(lines, spikes))
        elif plot_type == "stacked":
            items = []
            for m in models:
                if m.type == "spike":
                    items.append((m.name, "spike", (m.spike_point, 1.0)))
                else:
                    gx, gy = beta_density_grid(s_eff, f_eff, m, which=which)
                    items.append((m.name, "beta", (gx, gy)))
            report.plot(f"plots{which}", f"{which} Distribution (Stacked)", plot_stacked_distributions(items))
        else:
            # Individual plot per model
            show_pe = (
                opts.prior_distribution_plot_individual_point_estimate
                if which == "Prior"
                else opts.posterior_distribution_plot_individual_point_estimate
            )
            pe_type = (
                opts.prior_distribution_plot_individual_point_estimate_type
                if which == "Prior"
                else opts.posterior_distribution_plot_individual_point_estimate_type
            )
            show_ci = (
                opts.prior_distribution_plot_individual_ci
                if which == "Prior"
                else opts.posterior_distribution_plot_individual_ci
            )
            ci_type = (
                opts.prior_distribution_plot_individual_ci_type
                if which == "Prior"
                else opts.posterior_distribution_plot_individual_ci_type
            )
            ci_mass = (
                opts.prior_distribution_plot_individual_ci_mass
                if which == "Prior"
                else opts.posterior_distribution_plot_individual_ci_mass
            )
            ci_lo = (
                opts.prior_distribution_plot_individual_ci_lower
                if which == "Prior"
                else opts.posterior_distribution_plot_individual_ci_lower
            )
            ci_hi = (
                opts.prior_distribution_plot_individual_ci_upper
                if which == "Prior"
                else opts.posterior_distribution_plot_individual_ci_upper
            )
            ci_bf = parse_formula_num(opts.posterior_distribution_plot_individual_ci_bf, 1.0, "ciBf")

            for idx, m in enumerate(models, start=1):
                lines = []
                spikes = []
                if m.type == "spike":
                    lbl = "Prior = Posterior" if (which == "Posterior" and opts.posterior_distribution_plo_prior_distribution) else which
                    spikes.append((lbl, m.spike_point, 1.0))
                else:
                    gx, gy = beta_density_grid(s_eff, f_eff, m, which=which)
                    if which == "Posterior" and opts.posterior_distribution_plo_prior_distribution:
                        _, gy_pr = beta_density_grid(0, 0, m, which="Prior")
                        if np.allclose(gy, gy_pr, equal_nan=True):
                            lines.append(("Prior = Posterior", gx, gy))
                        else:
                            lines.append(("Posterior", gx, gy))
                            lines.append(("Prior", gx, gy_pr))
                    else:
                        lines.append((which, gx, gy))
                ci_segs: list[tuple[float, float]] | None = None
                ci_txt: str | None = None
                if show_ci:
                    ci_segs, cov = compute_param_ci(s_eff, f_eff, m, ci_type, ci_mass, ci_lo, ci_hi, ci_bf)
                    ci_txt = format_ci_text(ci_type, ci_mass, ci_segs, cov, ci_bf)
                pe_pt = _point_est_marker(s_eff, f_eff, m, pe_type) if show_pe else None
                show_obs = which == "Posterior" and opts.posterior_distribution_plot_observed_proportion
                show_leg = which == "Posterior" and (
                    opts.posterior_distribution_plo_prior_distribution or show_obs
                )
                report.plot(f"plots{which}_{idx}_{clean_id(m.name)}", f"{which}: {m.name}", plot_overlying_distributions(
                        lines,
                        spikes,
                        obs_x=obs_prop if show_obs else None,
                        ci_intervals=ci_segs,
                        ci_label=ci_txt,
                        point_est=pe_pt,
                        show_legend=show_leg,
                    ))

    # 3. Sequential Analysis
    if opts.data_input_type != "counts" and y_seq:
        need_seq = (
            opts.sequential_analysis_point_estimate_plot
            or opts.sequential_analysis_interval_estimate_plot
        )
        if need_seq:
            seq_bf = parse_formula_num(opts.sequential_analysis_point_estimate_plot_ci_bf, 1.0, "ciBf")
            seq_res = _compute_sequential_estimation_step(
                y_seq,
                models_dump,
                opts.sequential_analysis_point_estimate_plot_type,
                opts.sequential_analysis_point_estimate_plot_ci,
                opts.sequential_analysis_point_estimate_plot_ci_type,
                opts.sequential_analysis_point_estimate_plot_ci_mass,
                seq_bf,
                opts.sequential_analysis_interval_estimate_plot_lower,
                opts.sequential_analysis_interval_estimate_plot_upper,
            )
            pt_rows_named = [
                {"x": r["x"], "y": r["y"], "name": models[r["m_idx"]].name}
                for r in seq_res["pt_rows"]
            ]
            dual_pt_rows_named = [
                {"x": r["x"], "y": r["y"], "name": models[r["m_idx"]].name}
                for r in seq_res.get("dual_pt_rows", [])
            ]
            ci_rows_named = [
                {
                    "x": r["x"],
                    "y1": r["y1"],
                    "y2": r["y2"],
                    "name": models[r["m_idx"]].name,
                    "band": f"{models[r['m_idx']].name}#{r['seg_idx']}",
                }
                for r in seq_res["ci_rows"]
            ]
            iv_rows_named = [
                {"x": r["x"], "y": r["y"], "name": models[r["m_idx"]].name}
                for r in seq_res["iv_rows"]
            ]
            if opts.sequential_analysis_point_estimate_plot and (
                pt_rows_named or dual_pt_rows_named
            ):
                report.plot("plotsIterative", "Sequential Point Estimate", plot_sequential_lines(
                        pt_rows_named,
                        y_label="Population proportion θ",
                        ci_rows=ci_rows_named if opts.sequential_analysis_point_estimate_plot_ci else None,
                        dual_pt_rows=dual_pt_rows_named,
                    ))
            if opts.sequential_analysis_point_estimate_plot and opts.sequential_analysis_point_estimate_plot_updating_table:
                cols = [jasp.TableColumn(key="iteration", label="Observation", type="int")]
                for m in models:
                    cols.append(
                        jasp.TableColumn(
                            key=f"{m.name}_center",
                            label=opts.sequential_analysis_point_estimate_plot_type.title() if opts.sequential_analysis_point_estimate_plot_ci else m.name,
                            overtitle=m.name if opts.sequential_analysis_point_estimate_plot_ci else None,
                            type="number",
                        )
                    )
                    if opts.sequential_analysis_point_estimate_plot_ci:
                        cols.append(
                            jasp.TableColumn(
                                key=f"{m.name}_CI",
                                label=f"{opts.sequential_analysis_point_estimate_plot_ci_mass * 100:g}% {opts.sequential_analysis_point_estimate_plot_ci_type}",
                                overtitle=m.name,
                                type="string",
                            )
                        )
                table_pt_named = []
                for raw_r in seq_res["table_pt_rows"]:
                    nr: dict[str, Any] = {"iteration": raw_r["iteration"]}
                    for m_idx, m in enumerate(models):
                        nr[f"{m.name}_center"] = raw_r[f"m_{m_idx}_center"]
                        if opts.sequential_analysis_point_estimate_plot_ci:
                            nr[f"{m.name}_CI"] = raw_r[f"m_{m_idx}_CI"]
                    table_pt_named.append(nr)
                report.table(
                    "tableIterative",
                    title="Sequential Point Estimate Updating",
                    columns=cols,
                    rows=table_pt_named,
                )

            if opts.sequential_analysis_interval_estimate_plot:
                if opts.sequential_analysis_interval_estimate_plot_type == "overlying":
                    lo_v = opts.sequential_analysis_interval_estimate_plot_lower
                    hi_v = opts.sequential_analysis_interval_estimate_plot_upper
                    report.plot("sequentialAnalysisIntervalEstimatePlot", "Sequential Interval Estimate", plot_sequential_lines(
                            iv_rows_named,
                            y_label=f"P({lo_v:g} ≤ θ ≤ {hi_v:g})",
                        ))
                else:
                    n_obs = len(y_seq)
                    iters = (
                        np.round(np.linspace(0, n_obs, 10)).astype(int).tolist()
                        if n_obs > 10
                        else list(range(0, n_obs + 1))
                    )
                    iters = list(reversed(iters))
                    for idx, m in enumerate(models, start=1):
                        items = []
                        for it in iters:
                            cs = sum(1 for v in y_seq[:it] if v == 1)
                            cf = it - cs
                            if m.type == "spike":
                                items.append((str(it), "spike", (m.spike_point, 1.0)))
                            else:
                                gx, gy = beta_density_grid(cs, cf, m, which="Posterior")
                                items.append((str(it), "beta", (gx, gy)))
                        report.plot(f"sequentialAnalysisIntervalEstimatePlot_{idx}_{clean_id(m.name)}", f"Sequential Interval Stacked: {m.name}", plot_stacked_distributions(
                                items,
                                highlight_ci=(
                                    opts.sequential_analysis_interval_estimate_plot_lower,
                                    opts.sequential_analysis_interval_estimate_plot_upper,
                                ),
                            ))
            if (
                opts.sequential_analysis_interval_estimate_plot
                and opts.sequential_analysis_interval_estimate_plot_updating_table
            ):
                cols = [jasp.TableColumn(key="iteration", label="Observation", type="int")] + [
                    jasp.TableColumn(key=f"{m.name}_center", label=m.name, type="number")
                    for m in models
                ]
                table_iv_named = []
                for raw_r in seq_res["table_iv_rows"]:
                    nr = {"iteration": raw_r["iteration"]}
                    for m_idx, m in enumerate(models):
                        nr[f"{m.name}_center"] = raw_r[f"m_{m_idx}_center"]
                    table_iv_named.append(nr)
                report.table(
                    "tableIterativeInterval",
                    title="Sequential Interval Probability Updating",
                    columns=cols,
                    rows=table_iv_named,
                )

        if opts.sequential_analysis_stacked_distributions_plot:
            n_obs = len(y_seq)
            iters = (
                np.round(np.linspace(0, n_obs, 10)).astype(int).tolist()
                if n_obs > 10
                else list(range(0, n_obs + 1))
            )
            iters = list(reversed(iters))
            for idx, m in enumerate(models, start=1):
                items = []
                for it in iters:
                    cs = sum(1 for v in y_seq[:it] if v == 1)
                    cf = it - cs
                    if m.type == "spike":
                        items.append((str(it), "spike", (m.spike_point, 1.0)))
                    else:
                        gx, gy = beta_density_grid(cs, cf, m, which="Posterior")
                        items.append((str(it), "beta", (gx, gy)))
                report.plot(f"plotsIterativeStacked_{idx}_{clean_id(m.name)}", f"Sequential Stacked Distributions: {m.name}", plot_stacked_distributions(items))

        if opts.sequential_analysis_posterior_updating_table:
            upd_rows: list[dict[str, Any]] = []
            cs = 0
            cf = 0
            for it in range(0, len(y_seq) + 1):
                if (it % 64) == 0:
                    jasp.check_cancelled()
                if it > 0:
                    if y_seq[it - 1] == 1:
                        cs += 1
                    else:
                        cf += 1
                row: dict[str, Any] = {"iteration": it}
                for m in models:
                    row[m.name] = estimate_binomial_model(cs, cf, m)["distribution"]
                upd_rows.append(row)
            cols = [jasp.TableColumn(key="iteration", label="Observation", type="int")] + [
                jasp.TableColumn(key=m.name, label=m.name, type="string") for m in models
            ]
            report.table(
                "estimatesSequentialTable",
                title="Posterior Updating Table",
                columns=cols,
                rows=upd_rows,
            )

    # 4. Posterior Prediction
    n_future = int(opts.posterior_prediction_number_of_future_trials)
    if opts.posterior_prediction_summary_table:
        pred_key = opts.posterior_prediction_summary_table_point_estimate
        pred_lbl = pred_key.title()
        p_rows: list[dict[str, Any]] = []
        for m in models:
            post_est = estimate_binomial_model(n_succ, n_fail, m)
            pred_est = predict_binomial_model(n_succ, n_fail, m, n_future, prop=False)
            p_rows.append(
                {
                    "hypothesis": m.name,
                    "posterior": post_est["distribution"],
                    "posteriorEst": post_est[pred_key],
                    "predictive": pred_est["distribution"],
                    "predictiveEst": pred_est[pred_key],
                    "predictiveSD": pred_est["SD"],
                }
            )
        report.table(
            "predictionsTable",
            title="Prediction Summary",
            columns=[
                jasp.TableColumn(key="hypothesis", label="Model", type="string"),
                jasp.TableColumn(key="posterior", label="Posterior (θ)", type="string"),
                jasp.TableColumn(key="posteriorEst", label=f"Posterior {pred_lbl}", type="number"),
                jasp.TableColumn(key="predictive", label="Prediction (Successes)", type="string"),
                jasp.TableColumn(key="predictiveEst", label=f"Prediction {pred_lbl}", type="number"),
                jasp.TableColumn(key="predictiveSD", label="Prediction std. deviation", type="number"),
            ],
            rows=p_rows,
            footnotes=make_footnotes(
                [
                    f"The prediction for {n_future} {'observation' if n_future == 1 else 'observations'} "
                    f"is based on {n_succ} {'success' if n_succ == 1 else 'successes'} "
                    f"and {n_fail} {'failure' if n_fail == 1 else 'failures'}."
                ]
            ),
        )

    if opts.posterior_prediction_distribution_plot:
        as_prop = opts.posterior_prediction_distribution_plot_as_sample_proportion
        d = float(n_future) if as_prop else 1.0
        k_grid = np.arange(0, n_future + 1, dtype=np.int64)
        xs = k_grid.astype(np.float64) / d
        x_label = "Predicted sample proportions" if as_prop else "Predicted number of successes"
        x_dom = (-0.5 / d, (n_future + 0.5) / d)
        pred_type = opts.posterior_prediction_distribution_plot_type

        if pred_type == "overlying":
            series = [(m.name, xs, predict_pmf(n_succ, n_fail, m, n_future)) for m in models]
            report.plot("posteriorPredictionDistributionPlot", "Posterior Predictive Distribution", plot_overlying_discrete_predictions(series, x_label=x_label, x_domain=x_dom))
        elif pred_type == "stacked":
            items = [
                (m.name, "beta", (xs, predict_pmf(n_succ, n_fail, m, n_future)))
                for m in models
            ]
            report.plot("posteriorPredictionDistributionPlot", "Posterior Predictive Distribution (Stacked)", plot_stacked_distributions(items, x_label=x_label, x_domain=x_dom))
        else:
            for idx, m in enumerate(models, start=1):
                pmf = predict_pmf(n_succ, n_fail, m, n_future)
                ci_segs: list[tuple[float, float]] | None = None
                ci_txt: str | None = None
                if opts.posterior_prediction_distribution_plot_individual_ci:
                    ci_segs, cov = compute_pred_ci(
                        n_succ,
                        n_fail,
                        m,
                        n_future,
                        opts.posterior_prediction_distribution_plot_individual_ci_type,
                        opts.posterior_prediction_distribution_plot_individual_ci_mass,
                        opts.posterior_prediction_distribution_plot_individual_ci_lower,
                        opts.posterior_prediction_distribution_plot_individual_ci_upper,
                        prop=as_prop,
                    )
                    ci_txt = format_ci_text(
                        opts.posterior_prediction_distribution_plot_individual_ci_type,
                        opts.posterior_prediction_distribution_plot_individual_ci_mass,
                        ci_segs,
                        cov,
                        1.0,
                        n_round=3 if as_prop else 0,
                    )
                pe_pt: tuple[float, float, str] | list[tuple[float, float, str]] | None = None
                if opts.posterior_prediction_distribution_plot_individual_point_estimate:
                    pe_k = opts.posterior_prediction_distribution_plot_individual_point_estimate_type
                    pv = predict_binomial_model(n_succ, n_fail, m, n_future, prop=as_prop)[pe_k]
                    if isinstance(pv, (int, float)) and math.isfinite(pv):
                        k_idx = max(0, min(n_future, int(round(float(pv) * d))))
                        pe_pt = (float(pv), float(pmf[k_idx]), pe_k.title())
                    else:
                        pts = parse_brace_points(pv)
                        if pts:
                            pe_pt = [
                                (float(xv), float(pmf[max(0, min(n_future, int(round(xv * d))))]), pe_k.title())
                                for xv in pts
                            ]
                report.plot(f"posteriorPredictionDistributionPlot_{idx}_{clean_id(m.name)}", f"Posterior Prediction: {m.name}", plot_discrete_prediction(
                        k_grid,
                        pmf,
                        x_label=x_label,
                        prop=as_prop,
                        n_future=n_future,
                        ci_intervals=ci_segs,
                        ci_label=ci_txt,
                        point_est=pe_pt,
                    ))

        if opts.posterior_prediction_distribution_plot_predictions_table:
            cols = [
                jasp.TableColumn(
                    key="successes",
                    label="Proportion of Successes" if as_prop else "Successes",
                    type="number" if as_prop else "int",
                )
            ] + [
                jasp.TableColumn(key=f"hyp_{i}", label=m.name, type="number")
                for i, m in enumerate(models, start=1)
            ]
            pmfs = [predict_pmf(n_succ, n_fail, m, n_future) for m in models]
            t_rows = []
            for r_idx in range(n_future + 1):
                row: dict[str, Any] = {"successes": (r_idx / d) if as_prop else r_idx}
                for m_idx, pmf in enumerate(pmfs, start=1):
                    row[f"hyp_{m_idx}"] = float(pmf[r_idx])
                t_rows.append(row)
            report.table(
                "tablePredictions",
                title="Posterior Predictions Table",
                columns=cols,
                rows=t_rows,
            )

    return report
