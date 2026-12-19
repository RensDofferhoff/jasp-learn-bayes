"""Binomial Testing analysis (`LSbinomialtesting`)."""

from __future__ import annotations

import math
from typing import Any, Literal

import altair as alt
import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, model_validator

import jasp

from ._common import (
    clean_id,
    coerce_single_str,
    coerce_str_list,
    hdi_density,
    hdi_discrete,
    make_footnotes,
    normalize_ci_level,
    parse_formula_num,
    unwrap_qml,
)
from .binomial_common import (
    BinomialModelSpec,
    ParsedBinomialModel,
    beta_density_grid,
    beta_fine_grid_for_hpd,
    beta_pdf_trunc,
    compute_param_ci,
    compute_pred_ci,
    emit_data_summary_table,
    estimate_binomial_model,
    evaluate_models,
    exp_safe,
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
    test_models_marginal,
)
from ._common import format_num_short

PointEstType = Literal["mean", "median", "mode"]
ParamCiType = Literal["central", "HPD", "custom", "support"]
PredCiType = Literal["central", "HPD", "custom"]
BFType = Literal["BF10", "BF01", "LogBF10"]


class LSBinomialTestingOptions(BaseModel):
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

    # Hypotheses (`ComponentsList` + QML template fields)
    models: list[BinomialModelSpec] = Field(default_factory=list)
    name: Any = None
    prior_weight: Any = Field(default=None, alias="priorWeight")
    type: Any = None
    beta_prior_alpha: Any = Field(default=None, alias="betaPriorAlpha")
    beta_prior_beta: Any = Field(default=None, alias="betaPriorBeta")
    spike_point: Any = Field(default=None, alias="spikePoint")
    truncation_lower: Any = Field(default=None, alias="truncationLower")
    truncation_upper: Any = Field(default=None, alias="truncationUpper")

    # Prior and Posterior (`LStestingpriorandposterior.qml`)
    prior_distribution_plot: bool = Field(default=False, alias="priorDistributionPlot")
    prior_distribution_plot_type: Literal["conditional", "joint", "marginal"] = Field(
        default="conditional", alias="priorDistributionPlotType"
    )
    prior_distribution_plot_conditional_point_estimate: bool = Field(
        default=False, alias="priorDistributionPlotConditionalPointEstimate"
    )
    prior_distribution_plot_conditional_point_estimate_type: PointEstType = Field(
        default="mean", alias="priorDistributionPlotConditionalPointEstimateType"
    )
    prior_distribution_plot_conditional_ci: bool = Field(
        default=False, alias="priorDistributionPlotConditionalCi"
    )
    prior_distribution_plot_conditional_ci_type: Literal["central", "HPD", "custom"] = Field(
        default="central", alias="priorDistributionPlotConditionalCiType"
    )
    prior_distribution_plot_conditional_ci_mass: float = Field(
        default=0.95, alias="priorDistributionPlotConditionalCiMass", gt=0.0, le=1.0
    )
    prior_distribution_plot_conditional_ci_lower: float = Field(
        default=0.25, alias="priorDistributionPlotConditionalCiLower"
    )
    prior_distribution_plot_conditional_ci_upper: float = Field(
        default=0.75, alias="priorDistributionPlotConditionalCiUpper"
    )
    prior_distribution_plot_joint_type: Literal["overlying", "stacked"] = Field(
        default="overlying", alias="priorDistributionPlotJointType"
    )
    prior_distribution_plot_marginal_point_estimate: bool = Field(
        default=False, alias="priorDistributionPlotMarginalPointEstimate"
    )
    prior_distribution_plot_marginal_point_estimate_type: PointEstType = Field(
        default="mean", alias="priorDistributionPlotMarginalPointEstimateType"
    )
    prior_distribution_plot_marginal_ci: bool = Field(
        default=False, alias="priorDistributionPlotMarginalCi"
    )
    prior_distribution_plot_marginal_ci_type: Literal["central", "HPD", "custom"] = Field(
        default="central", alias="priorDistributionPlotMarginalCiType"
    )
    prior_distribution_plot_marginal_ci_mass: float = Field(
        default=0.95, alias="priorDistributionPlotMarginalCiMass", gt=0.0, le=1.0
    )
    prior_distribution_plot_marginal_ci_lower: float = Field(
        default=0.25, alias="priorDistributionPlotMarginalCiLower"
    )
    prior_distribution_plot_marginal_ci_upper: float = Field(
        default=0.75, alias="priorDistributionPlotMarginalCiUpper"
    )

    posterior_distribution_plot: bool = Field(default=False, alias="posteriorDistributionPlot")
    posterior_distribution_plot_type: Literal["conditional", "joint", "marginal"] = Field(
        default="conditional", alias="posteriorDistributionPlotType"
    )
    posterior_distribution_plot_conditional_point_estimate: bool = Field(
        default=False, alias="posteriorDistributionPlotConditionalPointEstimate"
    )
    posterior_distribution_plot_conditional_point_estimate_type: PointEstType = Field(
        default="mean", alias="posteriorDistributionPlotConditionalPointEstimateType"
    )
    posterior_distribution_plot_conditional_ci: bool = Field(
        default=False, alias="posteriorDistributionPlotConditionalCi"
    )
    posterior_distribution_plot_conditional_ci_type: ParamCiType = Field(
        default="central", alias="posteriorDistributionPlotConditionalCiType"
    )
    posterior_distribution_plot_conditional_ci_mass: float = Field(
        default=0.95, alias="posteriorDistributionPlotConditionalCiMass", gt=0.0, le=1.0
    )
    posterior_distribution_plot_conditional_ci_lower: float = Field(
        default=0.25, alias="posteriorDistributionPlotConditionalCiLower"
    )
    posterior_distribution_plot_conditional_ci_upper: float = Field(
        default=0.75, alias="posteriorDistributionPlotConditionalCiUpper"
    )
    posterior_distribution_plot_conditional_ci_bf: Any = Field(
        default="1", alias="posteriorDistributionPlotConditionalCiBf"
    )
    posterior_distribution_plot_joint_type: Literal["overlying", "stacked"] = Field(
        default="overlying", alias="posteriorDistributionPlotJointType"
    )
    posterior_distribution_plot_marginal_point_estimate: bool = Field(
        default=False, alias="posteriorDistributionPlotMarginalPointEstimate"
    )
    posterior_distribution_plot_marginal_point_estimate_type: PointEstType = Field(
        default="mean", alias="posteriorDistributionPlotMarginalPointEstimateType"
    )
    posterior_distribution_plot_marginal_ci: bool = Field(
        default=False, alias="posteriorDistributionPlotMarginalCi"
    )
    posterior_distribution_plot_marginal_ci_type: ParamCiType = Field(
        default="central", alias="posteriorDistributionPlotMarginalCiType"
    )
    posterior_distribution_plot_marginal_ci_mass: float = Field(
        default=0.95, alias="posteriorDistributionPlotMarginalCiMass", gt=0.0, le=1.0
    )
    posterior_distribution_plot_marginal_ci_lower: float = Field(
        default=0.25, alias="posteriorDistributionPlotMarginalCiLower"
    )
    posterior_distribution_plot_marginal_ci_upper: float = Field(
        default=0.75, alias="posteriorDistributionPlotMarginalCiUpper"
    )
    posterior_distribution_plot_marginal_ci_bf: Any = Field(
        default="1", alias="posteriorDistributionPlotMarginalCiBf"
    )
    posterior_distribution_plot_observed_proportion: bool = Field(
        default=False, alias="posteriorDistributionPlotObservedProportion"
    )

    prior_and_posterior_distribution_plot: bool = Field(
        default=False, alias="priorAndPosteriorDistributionPlot"
    )
    prior_and_posterior_distribution_plot_type: Literal["conditional", "joint", "marginal"] = Field(
        default="conditional", alias="priorAndPosteriorDistributionPlotType"
    )
    prior_and_posterior_distribution_plot_observed_proportion: bool = Field(
        default=False, alias="priorAndPosteriorDistributionPlotObservedProportion"
    )

    # Prior Predictive Performance (`LStestingpredictiveperformance.qml`)
    prior_predictive_performance_distribution_plot: bool = Field(
        default=False, alias="priorPredictivePerformanceDistributionPlot"
    )
    prior_predictive_performance_distribution_plot_type: Literal["conditional", "joint", "marginal"] = Field(
        default="conditional", alias="priorPredictivePerformanceDistributionPlotType"
    )
    prior_predictive_performance_distribution_plot_conditional_point_estimate: bool = Field(
        default=False, alias="priorPredictivePerformanceDistributionPlotConditionalPointEstimate"
    )
    prior_predictive_performance_distribution_plot_conditional_point_estimate_type: PointEstType = Field(
        default="mean", alias="priorPredictivePerformanceDistributionPlotConditionalPointEstimateType"
    )
    prior_predictive_performance_distribution_plot_conditional_ci: bool = Field(
        default=False, alias="priorPredictivePerformanceDistributionPlotConditionalCi"
    )
    prior_predictive_performance_distribution_plot_conditional_ci_type: PredCiType = Field(
        default="central", alias="priorPredictivePerformanceDistributionPlotConditionalCiType"
    )
    prior_predictive_performance_distribution_plot_conditional_ci_mass: float = Field(
        default=0.95, alias="priorPredictivePerformanceDistributionPlotConditionalCiMass", gt=0.0, le=1.0
    )
    prior_predictive_performance_distribution_plot_conditional_ci_lower: float = Field(
        default=0.0, alias="priorPredictivePerformanceDistributionPlotConditionalCiLower"
    )
    prior_predictive_performance_distribution_plot_conditional_ci_upper: float = Field(
        default=1.0, alias="priorPredictivePerformanceDistributionPlotConditionalCiUpper"
    )
    prior_predictive_performance_distribution_plot_join_type: Literal["overlying", "stacked"] = Field(
        default="overlying", alias="priorPredictivePerformanceDistributionPlotJoinType"
    )
    prior_predictive_performance_distribution_plot_marginal_point_estimate: bool = Field(
        default=False, alias="priorPredictivePerformanceDistributionPlotMarginalPointEstimate"
    )
    prior_predictive_performance_distribution_plot_marginal_point_estimate_type: PointEstType = Field(
        default="mean", alias="priorPredictivePerformanceDistributionPlotMarginalPointEstimateType"
    )
    prior_predictive_performance_distribution_plot_marginal_ci: bool = Field(
        default=False, alias="priorPredictivePerformanceDistributionPlotMarginalCi"
    )
    prior_predictive_performance_distribution_plot_marginal_ci_type: PredCiType = Field(
        default="central", alias="priorPredictivePerformanceDistributionPlotMarginalCiType"
    )
    prior_predictive_performance_distribution_plot_marginal_ci_mass: float = Field(
        default=0.95, alias="priorPredictivePerformanceDistributionPlotMarginalCiMass", gt=0.0, le=1.0
    )
    prior_predictive_performance_distribution_plot_marginal_ci_lower: float = Field(
        default=0.0, alias="priorPredictivePerformanceDistributionPlotMarginalCiLower"
    )
    prior_predictive_performance_distribution_plot_marginal_ci_upper: float = Field(
        default=1.0, alias="priorPredictivePerformanceDistributionPlotMarginalCiUpper"
    )
    prior_predictive_performance_distribution_plot_observed_number_of_successess: bool = Field(
        default=False, alias="priorPredictivePerformanceDistributionPlotObservedNumberOfSuccessess"
    )
    prior_predictive_performance_distribution_plot_predictions_table: bool = Field(
        default=False, alias="priorPredictivePerformanceDistributionPlotPredictionsTable"
    )
    prior_predictive_performance_accuracy_plot: bool = Field(
        default=False, alias="priorPredictivePerformanceAccuracyPlot"
    )
    prior_predictive_performance_accuracy_plot_type: Literal["conditional", "joint", "marginal"] = Field(
        default="conditional", alias="priorPredictivePerformanceAccuracyPlotType"
    )
    prior_predictive_performance_bf_comparison: Literal["vs", "inclusion", "best"] = Field(
        default="vs", alias="priorPredictivePerformanceBfComparison"
    )
    prior_predictive_performance_bf_vs_hypothesis: str = Field(
        default="", alias="priorPredictivePerformanceBfVsHypothesis"
    )
    prior_predictive_performance_bf_type: BFType = Field(
        default="BF10", alias="priorPredictivePerformanceBfType"
    )

    # Sequential analysis (`LStestingsequential.qml`)
    sequential_analysis_predictive_performance_plot: bool = Field(
        default=False, alias="sequentialAnalysisPredictivePerformancePlot"
    )
    sequential_analysis_predictive_performance_plot_type: Literal[
        "conditional", "joint", "marginal", "BF"
    ] = Field(default="conditional", alias="sequentialAnalysisPredictivePerformancePlotType")
    sequential_analysis_predictive_performance_plot_bf_comparison: Literal[
        "inclusion", "best", "vs"
    ] = Field(
        default="inclusion", alias="sequentialAnalysisPredictivePerformancePlotBfComparison"
    )
    sequential_analysis_predictive_performance_plot_bf_vs_hypothesis: str = Field(
        default="", alias="sequentialAnalysisPredictivePerformancePlotBfVsHypothesis"
    )
    sequential_analysis_predictive_performance_plot_bf_type: BFType = Field(
        default="BF10", alias="sequentialAnalysisPredictivePerformancePlotBfType"
    )
    sequential_analysis_predictive_performance_plot_updating_table: bool = Field(
        default=False, alias="sequentialAnalysisPredictivePerformancePlotUpdatingTable"
    )

    # Posterior Prediction (`LStestingpredictions.qml`)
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
    posterior_prediction_distribution_plot_type: Literal["conditional", "joint", "marginal"] = Field(
        default="conditional", alias="posteriorPredictionDistributionPlotType"
    )
    posterior_prediction_distribution_plot_conditional_point_estimate: bool = Field(
        default=False, alias="posteriorPredictionDistributionPlotConditionalPointEstimate"
    )
    posterior_prediction_distribution_plot_conditional_point_estimate_type: PointEstType = Field(
        default="mean", alias="posteriorPredictionDistributionPlotConditionalPointEstimateType"
    )
    posterior_prediction_distribution_plot_conditional_ci: bool = Field(
        default=False, alias="posteriorPredictionDistributionPlotConditionalCi"
    )
    posterior_prediction_distribution_plot_conditional_ci_type: PredCiType = Field(
        default="central", alias="posteriorPredictionDistributionPlotConditionalCiType"
    )
    posterior_prediction_distribution_plot_conditional_ci_mass: float = Field(
        default=0.95, alias="posteriorPredictionDistributionPlotConditionalCiMass", gt=0.0, le=1.0
    )
    posterior_prediction_distribution_plot_conditional_ci_lower: float = Field(
        default=0.0, alias="posteriorPredictionDistributionPlotConditionalCiLower"
    )
    posterior_prediction_distribution_plot_conditional_ci_upper: float = Field(
        default=1.0, alias="posteriorPredictionDistributionPlotConditionalCiUpper"
    )
    posterior_prediction_distribution_plot_join_type: Literal["overlying", "stacked"] = Field(
        default="overlying", alias="posteriorPredictionDistributionPlotJoinType"
    )
    posterior_prediction_distribution_plot_marginal_point_estimate: bool = Field(
        default=False, alias="posteriorPredictionDistributionPlotMarginalPointEstimate"
    )
    posterior_prediction_distribution_plot_marginal_point_estimate_type: PointEstType = Field(
        default="mean", alias="posteriorPredictionDistributionPlotMarginalPointEstimateType"
    )
    posterior_prediction_distribution_plot_marginal_ci: bool = Field(
        default=False, alias="posteriorPredictionDistributionPlotMarginalCi"
    )
    posterior_prediction_distribution_plot_marginal_ci_type: PredCiType = Field(
        default="central", alias="posteriorPredictionDistributionPlotMarginalCiType"
    )
    posterior_prediction_distribution_plot_marginal_ci_mass: float = Field(
        default=0.95, alias="posteriorPredictionDistributionPlotMarginalCiMass", gt=0.0, le=1.0
    )
    posterior_prediction_distribution_plot_marginal_ci_lower: float = Field(
        default=0.0, alias="posteriorPredictionDistributionPlotMarginalCiLower"
    )
    posterior_prediction_distribution_plot_marginal_ci_upper: float = Field(
        default=1.0, alias="posteriorPredictionDistributionPlotMarginalCiUpper"
    )
    posterior_prediction_distribution_plot_as_sample_proportion: bool = Field(
        default=False, alias="posteriorPredictionDistributionPlotAsSampleProportion"
    )
    posterior_prediction_distribution_plot_predictions_table: bool = Field(
        default=False, alias="posteriorPredictionDistributionPlotPredictionsTable"
    )

    # QML RadioButton names (`LStestingpredictiveperformance.qml` / `LStestingsequential.qml`)
    vs: Any = None
    BF10: Any = None
    BF01: Any = None
    LogBF10: Any = None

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
            "priorDistributionPlotConditionalCiMass",
            "priorDistributionPlotMarginalCiMass",
            "posteriorDistributionPlotConditionalCiMass",
            "posteriorDistributionPlotMarginalCiMass",
            "priorPredictivePerformanceDistributionPlotConditionalCiMass",
            "priorPredictivePerformanceDistributionPlotMarginalCiMass",
            "posteriorPredictionDistributionPlotConditionalCiMass",
            "posteriorPredictionDistributionPlotMarginalCiMass",
        ):
            if ci_k in out:
                out[ci_k] = normalize_ci_level(out[ci_k])
        if "models" in out:
            raw_m = unwrap_qml(out["models"])
            out["models"] = list(raw_m) if isinstance(raw_m, list) else []
        return out


@jasp.step(cache="auto")
def _compute_testing_step(
    n_succ: int, n_fail: int, models_dump: list[dict[str, Any]]
) -> dict[str, list[Any]]:
    models = [ParsedBinomialModel.model_validate(m) for m in models_dump]
    res = test_models_marginal(n_succ, n_fail, models)
    return {k: v for k, v in res.items() if k != "name"}


@jasp.step(cache="auto")
def _compute_sequential_testing_step(
    y: list[int],
    models_dump: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    models = [ParsedBinomialModel.model_validate(m) for m in models_dump]
    n_obs = len(y)
    steps: list[dict[str, Any]] = []
    cs = 0
    cf = 0
    for it in range(0, n_obs + 1):
        if (it % 64) == 0:
            jasp.check_cancelled()
        if it > 0:
            if y[it - 1] == 1:
                cs += 1
            else:
                cf += 1
        res = test_models_marginal(cs, cf, models)
        steps.append(
            {
                "iteration": it,
                "prior": res["prior"],
                "logLik": res["logLik"],
                "posterior": res["posterior"],
            }
        )
    return steps


def _recode_bf_val(bf10: float, bf_type: str) -> float:
    if math.isnan(bf10):
        return float("nan")
    if bf_type == "BF01":
        if bf10 == 0.0:
            return float("inf")
        if math.isinf(bf10):
            return 0.0
        return 1.0 / bf10
    if bf_type == "LogBF10":
        if bf10 <= 0.0:
            return float("-inf")
        return math.log(bf10)
    return float(bf10)


def _bf_pair_from_loglik(ll_num: float, ll_den: float, bf_type: str) -> float:
    if math.isnan(ll_num) or math.isnan(ll_den):
        return float("nan")
    if ll_num == float("-inf") and ll_den == float("-inf"):
        return float("nan")
    log_bf10 = ll_num - ll_den
    if bf_type == "LogBF10":
        return float(log_bf10)
    if bf_type == "BF01":
        return exp_safe(-log_bf10)
    return exp_safe(log_bf10)


def _inclusion_bf(po: float, pr: float, n_m: int, bf_type: str) -> float:
    if n_m < 2 or math.isnan(po) or math.isnan(pr) or not (0.0 < pr < 1.0):
        return float("nan")
    if po <= 0.0:
        if bf_type == "LogBF10":
            return float("-inf")
        return float("inf") if bf_type == "BF01" else 0.0
    if po >= 1.0:
        if bf_type == "LogBF10":
            return float("inf")
        return 0.0 if bf_type == "BF01" else float("inf")
    bf10 = (po / (1.0 - po)) / (pr / (1.0 - pr))
    return _recode_bf_val(bf10, bf_type)


def _compute_seq_values(
    res: dict[str, list[Any]],
    seq_type: str,
    bf_comp: str,
    bf_type: str,
    best_idx: int,
    vs_idx: int,
) -> list[float]:
    n_m = len(res["name"])
    if seq_type == "conditional":
        return [exp_safe(ll) if not math.isnan(ll) else float("nan") for ll in res["logLik"]]
    if seq_type == "joint":
        return [
            (exp_safe(ll) * float(pr)) if not math.isnan(ll) else float("nan")
            for ll, pr in zip(res["logLik"], res["prior"])
        ]
    if seq_type == "marginal":
        return [float(po) for po in res["posterior"]]

    bfs: list[float] = []
    for h in range(n_m):
        if bf_comp == "inclusion":
            bfs.append(_inclusion_bf(float(res["posterior"][h]), float(res["prior"][h]), n_m, bf_type))
        elif bf_comp == "best":
            bfs.append(_bf_pair_from_loglik(float(res["logLik"][h]), float(res["logLik"][best_idx]), bf_type))
        else:
            val = (
                _bf_pair_from_loglik(float(res["logLik"][h]), float(res["logLik"][vs_idx]), bf_type)
                if vs_idx >= 0
                else float("nan")
            )
            bfs.append(val)
    return bfs


def _bf_header_label(bf_type: str) -> str:
    if bf_type == "BF01":
        return "BF₀₁"
    if bf_type == "LogBF10":
        return "log(BF₁₀)"
    return "BF₁₀"


def _merge_spikes(spikes: list[tuple[float, float]]) -> list[tuple[float, float]]:
    merged: dict[float, float] = {}
    for sx, sw in spikes:
        if not (math.isfinite(sx) and math.isfinite(sw)) or sw <= 0.0:
            continue
        key = round(float(sx), 12)
        merged[key] = merged.get(key, 0.0) + float(sw)
    return sorted((sx, sw) for sx, sw in merged.items() if sw > 0.0)


def _marginal_mixture_param(
    n_succ: int,
    n_fail: int,
    models: list[ParsedBinomialModel],
    weights: list[float],
) -> tuple[np.ndarray | None, np.ndarray | None, list[tuple[float, float]]]:
    gx_ref: np.ndarray | None = None
    gy_sum: np.ndarray | None = None
    spikes: list[tuple[float, float]] = []
    which: Literal["Prior", "Posterior"] = "Prior" if (n_succ == 0 and n_fail == 0) else "Posterior"
    for m, w in zip(models, weights):
        fw = float(w)
        if not math.isfinite(fw) or fw <= 0.0:
            continue
        if m.type == "spike":
            spikes.append((m.spike_point, fw))
        else:
            gx, gy = beta_density_grid(n_succ, n_fail, m, which=which)
            if gx_ref is None:
                gx_ref = gx
                gy_sum = np.where(np.isfinite(gy), gy, 0.0) * fw
            else:
                assert gy_sum is not None
                gy_sum = gy_sum + np.where(np.isfinite(gy), gy, 0.0) * fw
    return gx_ref, gy_sum, _merge_spikes(spikes)


def _marginal_param_point_est(
    n_succ: int,
    n_fail: int,
    models: list[ParsedBinomialModel],
    weights: list[float],
    gx: np.ndarray | None,
    gy: np.ndarray | None,
    spikes: list[tuple[float, float]],
    est_type: PointEstType,
) -> tuple[Any, tuple[float, float, str] | list[tuple[float, float, str]] | None]:
    merged_sp = _merge_spikes(spikes)
    if est_type == "mean":
        x_val = sum(
            float(w) * float(estimate_binomial_model(n_succ, n_fail, m)["mean"])
            for m, w in zip(models, weights)
            if math.isfinite(w) and float(w) > 0.0
        )
        y_val = 0.0
        for sx, sw in merged_sp:
            if abs(sx - x_val) < 1e-6:
                y_val = max(y_val, sw)
        if y_val == 0.0 and gx is not None and gy is not None:
            y_val = float(np.interp(x_val, gx, gy))
        return x_val, (x_val, y_val, "Mean")

    if est_type == "median":
        pts_x: list[float] = []
        pts_m: list[float] = []
        sp_mass = sum(sw for _, sw in merged_sp)
        if gx is not None and gy is not None:
            gy_clean = np.where(np.isfinite(gy) & (gy >= 0.0), gy, 0.0)
            g_sum = float(np.sum(gy_clean))
            cont_mass = max(0.0, 1.0 - sp_mass)
            if g_sum > 0.0 and cont_mass > 0.0:
                pts_x.extend(gx.tolist())
                pts_m.extend(((gy_clean / g_sum) * cont_mass).tolist())
        for sx, sw in merged_sp:
            pts_x.append(sx)
            pts_m.append(sw)
        if not pts_x:
            return float("nan"), None
        order = np.argsort(pts_x)
        xs_s = np.asarray(pts_x)[order]
        ms_s = np.asarray(pts_m)[order]
        cs = np.cumsum(ms_s)
        idx = min(int(np.searchsorted(cs, 0.5, side="left")), len(xs_s) - 1)
        x_med = float(xs_s[idx])
        y_med: float | None = None
        for sx, sw in merged_sp:
            if abs(sx - x_med) < 1e-12:
                y_med = sw
                break
        if y_med is None:
            if gx is not None and gy is not None:
                y_med = float(np.interp(x_med, gx, gy))
            else:
                y_med = float(ms_s[idx])
        return x_med, (x_med, y_med, "Median")

    # mode
    if merged_sp:
        max_sw = max(sw for _, sw in merged_sp)
        tops = [(sx, sw) for sx, sw in merged_sp if sw >= max_sw - 1e-12]
        if len(tops) == 1:
            return tops[0][0], (tops[0][0], tops[0][1], "Mode")
        lbl = "{" + ", ".join(format_num_short(sx) for sx, _ in tops) + "}"
        return lbl, [(sx, sw, "Mode") for sx, sw in tops]

    if gx is not None and gy is not None and len(gy) > 0:
        gy_r = np.round(gy, 10)
        if np.all(gy_r == gy_r[0]):
            return "[0, 1]", None
        max_y = float(np.nanmax(gy_r))
        peak_idxs = np.where(gy_r >= max_y - 1e-10)[0].tolist()
        if not peak_idxs:
            return float("nan"), None
        snapped: list[tuple[float, float]] = []
        seen_x: set[float] = set()
        for pi in peak_idxs:
            xv = float(gx[pi])
            px = 0.0 if xv <= 0.001 + 1e-9 else (1.0 if xv >= 0.999 - 1e-9 else xv)
            key = round(px, 12)
            if key not in seen_x:
                seen_x.add(key)
                snapped.append((px, float(gy[pi])))
        if len(snapped) == 1:
            return snapped[0][0], (snapped[0][0], snapped[0][1], "Mode")
        lbl = "{" + ", ".join(format_num_short(px) for px, _ in snapped) + "}"
        return lbl, [(px, py, "Mode") for px, py in snapped]
    return float("nan"), None


def _marginal_param_ci(
    n_succ: int,
    n_fail: int,
    models: list[ParsedBinomialModel],
    prior_weights: list[float],
    post_weights: list[float],
    gx: np.ndarray | None,
    gy_post: np.ndarray | None,
    spikes_post: list[tuple[float, float]],
    ci_type: str,
    mass: float,
    c_lo: float,
    c_hi: float,
    bf_thresh: float,
) -> tuple[list[tuple[float, float]], float]:
    merged_sp = _merge_spikes(spikes_post)
    if ci_type == "central":
        pts_x: list[float] = []
        pts_m: list[float] = []
        sp_mass = sum(sw for _, sw in merged_sp)
        if gx is not None and gy_post is not None:
            gy_clean = np.where(np.isfinite(gy_post) & (gy_post >= 0.0), gy_post, 0.0)
            g_sum = float(np.sum(gy_clean))
            cont_mass = max(0.0, 1.0 - sp_mass)
            if g_sum > 0.0 and cont_mass > 0.0:
                pts_x.extend(gx.tolist())
                pts_m.extend(((gy_clean / g_sum) * cont_mass).tolist())
        for sx, sw in merged_sp:
            pts_x.append(sx)
            pts_m.append(sw)
        if not pts_x:
            return [], 0.0
        order = np.argsort(pts_x)
        xs_s = np.asarray(pts_x)[order]
        ms_s = np.asarray(pts_m)[order]
        if mass >= 1.0:
            pos = ms_s > 0.0
            if gx is not None and gy_post is not None and np.any(gy_post > 0.0):
                lo_x = 0.0 if gx[0] <= 0.001 + 1e-9 else float(gx[gy_post > 0.0][0])
                hi_x = 1.0 if gx[-1] >= 0.999 - 1e-9 else float(gx[gy_post > 0.0][-1])
                if merged_sp:
                    lo_x = min(lo_x, merged_sp[0][0])
                    hi_x = max(hi_x, merged_sp[-1][0])
                return [(lo_x, hi_x)], 1.0
            return [(float(xs_s[pos][0]), float(xs_s[pos][-1]))], 1.0
        cs = np.cumsum(ms_s)
        css = np.cumsum(ms_s[::-1])[::-1]
        half = (1.0 - mass) / 2.0
        lo_m = xs_s[cs > half]
        hi_m = xs_s[css > half]
        lo_x = float(lo_m[0]) if len(lo_m) > 0 else 0.0
        hi_x = float(hi_m[-1]) if len(hi_m) > 0 else 1.0
        return [(lo_x, hi_x)], mass

    if ci_type == "HPD":
        if mass >= 1.0:
            segs_full: list[tuple[float, float]] = []
            if gx is not None and gy_post is not None and np.any(gy_post > 0.0):
                segs_full.append((0.0, 1.0))
            for sx, _ in merged_sp:
                if not any(d_lo - 1e-12 <= sx <= d_hi + 1e-12 for d_lo, d_hi in segs_full):
                    segs_full.append((sx, sx))
            return sorted(segs_full), 1.0

        sp_segs: list[tuple[float, float]] = []
        cov = 0.0
        for sx, sw in sorted(merged_sp, key=lambda t: (-t[1], t[0])):
            if cov < mass:
                sp_segs.append((sx, sx))
                cov += sw
        dens_segs: list[tuple[float, float]] = []
        if gx is not None and gy_post is not None and cov < mass:
            sum_dens_prob = max(1.0 - cov, 1e-12)
            prop_dens = min(1.0, max(0.0, (mass - cov) / sum_dens_prob))
            gy_r = np.round(gy_post, 10)
            if np.all(gy_r == gy_r[0]) and float(gy_r[0]) > 0.0:
                dens_segs = [(0.5 - 0.5 * prop_dens, 0.5 + 0.5 * prop_dens)]
            else:
                raw_segs = hdi_density(gx, gy_post, prop_dens, allow_split=True)
                for s_lo, s_hi in raw_segs:
                    d_lo = 0.0 if s_lo <= gx[0] + 1e-9 else s_lo
                    d_hi = 1.0 if s_hi >= gx[-1] - 1e-9 else s_hi
                    dens_segs.append((d_lo, d_hi))
        kept_sp = [
            (sx, sx)
            for sx, _ in sp_segs
            if not any(d_lo - 1e-12 <= sx <= d_hi + 1e-12 for d_lo, d_hi in dens_segs)
        ]
        return sorted(dens_segs + kept_sp), mass

    if ci_type == "custom":
        pts_x = []
        pts_m = []
        sp_mass = sum(sw for _, sw in merged_sp)
        if gx is not None and gy_post is not None:
            gy_clean = np.where(np.isfinite(gy_post) & (gy_post >= 0.0), gy_post, 0.0)
            g_sum = float(np.sum(gy_clean))
            cont_mass = max(0.0, 1.0 - sp_mass)
            if g_sum > 0.0 and cont_mass > 0.0:
                pts_x.extend(gx.tolist())
                pts_m.extend(((gy_clean / g_sum) * cont_mass).tolist())
        for sx, sw in merged_sp:
            pts_x.append(sx)
            pts_m.append(sw)
        xa = np.asarray(pts_x)
        ma = np.asarray(pts_m)
        cov = float(np.sum(ma[(xa >= c_lo - 1e-12) & (xa <= c_hi + 1e-12)])) if len(xa) > 0 else 0.0
        return [(c_lo, c_hi)], min(1.0, max(0.0, cov))

    # support
    gx_pr, gy_pr, spikes_pr = _marginal_mixture_param(0, 0, models, prior_weights)
    pr_sp_map = {round(sx, 12): sw for sx, sw in spikes_pr}
    segs_sup: list[tuple[float, float]] = []
    if gx is not None and gy_post is not None and gx_pr is not None and gy_pr is not None:
        with np.errstate(divide="ignore", invalid="ignore"):
            bf_ratio = np.where(gy_pr > 0.0, gy_post / gy_pr, 0.0)
        mask = bf_ratio > bf_thresh
        in_seg = False
        start = 0
        for i, flag in enumerate(mask.tolist()):
            if flag and not in_seg:
                in_seg = True
                start = i
            elif not flag and in_seg:
                in_seg = False
                s_lo = 0.0 if gx[start] <= 0.001 + 1e-9 else float(gx[start])
                s_hi = 1.0 if gx[i - 1] >= 0.999 - 1e-9 else float(gx[i - 1])
                segs_sup.append((s_lo, s_hi))
        if in_seg:
            s_lo = 0.0 if gx[start] <= 0.001 + 1e-9 else float(gx[start])
            s_hi = 1.0 if gx[-1] >= 0.999 - 1e-9 else float(gx[-1])
            segs_sup.append((s_lo, s_hi))

    for sx, sw_po in merged_sp:
        sw_pr = pr_sp_map.get(round(sx, 12), 0.0)
        bf_sp = (sw_po / sw_pr) if sw_pr > 0.0 else 0.0
        if bf_sp > bf_thresh:
            if not any(s_lo - 1e-12 <= sx <= s_hi + 1e-12 for s_lo, s_hi in segs_sup):
                segs_sup.append((sx, sx))
    segs_sup.sort()

    cov_sup = 0.0
    if segs_sup:
        from .binomial_common import beta_cdf_trunc

        for s_lo, s_hi in segs_sup:
            if s_hi > s_lo:
                for m, w in zip(models, post_weights):
                    if m.type != "spike" and math.isfinite(w) and float(w) > 0.0:
                        cov_sup += float(w) * max(
                            0.0,
                            float(
                                beta_cdf_trunc(s_hi, m.alpha + n_succ, m.beta + n_fail, m.lower, m.upper)
                                - beta_cdf_trunc(s_lo, m.alpha + n_succ, m.beta + n_fail, m.lower, m.upper)
                            ),
                        )
        for sx, sw_po in merged_sp:
            if any(s_lo - 1e-12 <= sx <= s_hi + 1e-12 for s_lo, s_hi in segs_sup):
                cov_sup += sw_po
    return segs_sup, min(1.0, max(0.0, cov_sup))


def _marginal_pred_ci(
    xs: np.ndarray,
    pmf: np.ndarray,
    ci_type: str,
    mass: float,
    c_lo: float,
    c_hi: float,
    n_future: int,
    *,
    prop: bool,
) -> tuple[list[tuple[float, float]], float]:
    d = float(n_future) if prop else 1.0
    if ci_type == "central":
        if mass >= 1.0:
            pos = xs[pmf > 0.0]
            if len(pos) > 0:
                return [(float(pos[0]) / d, float(pos[-1]) / d)], 1.0
            return [(0.0, float(n_future) / d)], 1.0
        cs = np.cumsum(pmf)
        css = np.cumsum(pmf[::-1])[::-1]
        half = (1.0 - mass) / 2.0
        lo_m = xs[cs > half]
        hi_m = xs[css > half]
        lo_x = float(lo_m[0]) if len(lo_m) > 0 else 0.0
        hi_x = float(hi_m[-1]) if len(hi_m) > 0 else float(n_future)
        return [(lo_x / d, hi_x / d)], mass
    if ci_type == "HPD":
        if mass >= 1.0:
            pos = xs[pmf > 0.0]
            if len(pos) > 0:
                return [(float(pos[0]) / d, float(pos[-1]) / d)], 1.0
            return [(0.0, float(n_future) / d)], 1.0
        pmf_r = np.round(pmf, 10)
        if np.all(pmf_r == pmf_r[0]):
            n_bars = n_future + 1
            lo_k = max(0, int(math.floor(n_future / 2.0 - mass * n_bars / 2.0 + 0.5)))
            hi_k = min(n_future, int(math.ceil(n_future / 2.0 + mass * n_bars / 2.0 - 0.5)))
            return [(float(lo_k) / d, float(hi_k) / d)], mass
        segs = hdi_discrete(xs, pmf, mass, allow_split=True)
        return [(a / d, b / d) for a, b in segs], mass
    lo_c = c_lo * n_future if prop else c_lo
    hi_c = c_hi * n_future if prop else c_hi
    if hi_c > n_future or lo_c > n_future or lo_c > hi_c:
        raise ValueError("Invalid custom prediction CI limits.")
    cov = float(np.sum(pmf[(xs >= lo_c - 1e-9) & (xs <= hi_c + 1e-9)]))
    return [(lo_c / d, hi_c / d)], min(1.0, max(0.0, cov))


def _marginal_pred_point_est(
    xs: np.ndarray,
    pmf: np.ndarray,
    pk: PointEstType,
    n_future: int,
    *,
    prop: bool,
) -> tuple[Any, tuple[float, float, str] | list[tuple[float, float, str]] | None]:
    d = float(n_future) if prop else 1.0
    if pk == "mean":
        xm = float(np.sum(xs * pmf))
        return xm, (xm, float(np.interp(xm, xs, pmf)), "Mean")
    if pk == "median":
        idx_m = min(int(np.searchsorted(np.cumsum(pmf), 0.5)), len(xs) - 1)
        xm = float(xs[idx_m])
        return xm, (xm, float(pmf[idx_m]), "Median")
    pmf_r = np.round(pmf, 10)
    if np.all(pmf_r == pmf_r[0]):
        lo_s = format_num_short(0.0)
        hi_s = format_num_short(1.0 if prop else float(n_future))
        return f"[{lo_s}, {hi_s}]", None
    max_p = float(np.nanmax(pmf_r))
    peaks = np.where(pmf_r >= max_p - 1e-10)[0].tolist()
    if len(peaks) == 1:
        idx_m = peaks[0]
        xm = float(xs[idx_m])
        return xm, (xm, float(pmf[idx_m]), "Mode")
    lbl = "{" + ", ".join(format_num_short(float(xs[idx_m])) for idx_m in peaks) + "}"
    return lbl, [(float(xs[idx_m]), float(pmf[idx_m]), "Mode") for idx_m in peaks]


@jasp.analysis("LSbinomialtesting", options_model=LSBinomialTestingOptions)
def ls_binomial_testing(
    data: jasp.Dataset | None, opts: LSBinomialTestingOptions
) -> jasp.Report:
    """Binomial Testing (hypothesis testing with BFs, mixtures, predictive accuracy, predictions)."""
    report = jasp.Report()

    if opts.introductory_text:
        report.text(
            "introductoryText",
            "Binomial Testing compares competing Spike and Beta hypotheses for the population "
            "proportion θ via marginal likelihoods, posterior probabilities, and Bayes factors.",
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
            "Add at least one hypothesis in the Hypothesis section to compute Bayes factors and plots.",
            level="info",
            title="No hypotheses specified",
        )
        return report

    models = evaluate_models(opts.models, kind="binTest")
    models_dump = [{**m.model_dump(mode="python"), "name": ""} for m in models]
    n_succ = int(bin_data["n_successes"])
    n_fail = int(bin_data["n_failures"])
    n_tot = n_succ + n_fail
    y_seq: list[int] = list(bin_data["y"] or [])

    # 1. Testing Summary Table
    test_res = _compute_testing_step(n_succ, n_fail, models_dump)
    names = [m.name for m in models]
    priors = test_res["prior"]
    log_liks = test_res["logLik"]
    posts = test_res["posterior"]

    bf_comp = opts.prior_predictive_performance_bf_comparison
    bf_type = opts.prior_predictive_performance_bf_type
    vs_name = opts.prior_predictive_performance_bf_vs_hypothesis
    vs_idx = names.index(vs_name) if (bf_comp == "vs" and vs_name in names) else -1
    best_idx = int(np.argmax([v if not math.isnan(v) else float("-inf") for v in log_liks]))
    marglik_issue = any(math.isnan(v) for v in log_liks)

    t_rows: list[dict[str, Any]] = []
    for i, m in enumerate(models):
        if marglik_issue:
            bf_cell: Any = float("nan")
        elif bf_comp == "inclusion":
            bf_cell = _inclusion_bf(float(posts[i]), float(priors[i]), len(models), bf_type)
        elif bf_comp == "best":
            bf_cell = _bf_pair_from_loglik(float(log_liks[i]), float(log_liks[best_idx]), bf_type)
        else:
            if vs_idx < 0 or i == vs_idx:
                bf_cell = ""
            else:
                bf_cell = _bf_pair_from_loglik(float(log_liks[i]), float(log_liks[vs_idx]), bf_type)

        t_rows.append(
            {
                "hypothesis": m.name,
                "prior": float(priors[i]),
                "logLik": log_liks[i],
                "posterior": float("nan") if marglik_issue else float(posts[i]),
                "bf": bf_cell,
            }
        )

    fn_list: list[str] = []
    if (
        (opts.data_input_type == "variable" and opts.data_variable_selected and n_tot == 0)
        or (
            opts.data_input_type == "sequence"
            and opts.data_sequence_sequence_of_observations.strip()
            and n_tot == 0
        )
    ):
        fn_list.append("Please specify successes and failures.")
    fn_list.append(f"These results are based on {n_succ} success(es) and {n_fail} failure(s)")

    report.table(
        "testsTable",
        title="Testing Summary",
        columns=[
            jasp.TableColumn(key="hypothesis", label="Hypothesis", type="string"),
            jasp.TableColumn(key="prior", label="P(H)", type="number"),
            jasp.TableColumn(key="logLik", label="log(likelihood)", type="number"),
            jasp.TableColumn(key="posterior", label="P(H|data)", type="number"),
            jasp.TableColumn(key="bf", label=_bf_header_label(bf_type), type="number"),
        ],
        rows=t_rows,
        footnotes=make_footnotes(fn_list),
    )

    obs_prop = (n_succ / float(n_tot)) if n_tot > 0 else None

    # 2. Prior & Posterior Parameter Plots
    for which in ("Prior", "Posterior"):
        enabled = opts.prior_distribution_plot if which == "Prior" else opts.posterior_distribution_plot
        if not enabled:
            continue
        p_type = opts.prior_distribution_plot_type if which == "Prior" else opts.posterior_distribution_plot_type
        s_eff, f_eff = (0, 0) if which == "Prior" else (n_succ, n_fail)
        weights = priors if which == "Prior" else posts
        show_obs = which == "Posterior" and opts.posterior_distribution_plot_observed_proportion

        if p_type == "conditional":
            show_pe = (
                opts.prior_distribution_plot_conditional_point_estimate
                if which == "Prior"
                else opts.posterior_distribution_plot_conditional_point_estimate
            )
            pe_type = (
                opts.prior_distribution_plot_conditional_point_estimate_type
                if which == "Prior"
                else opts.posterior_distribution_plot_conditional_point_estimate_type
            )
            show_ci = (
                opts.prior_distribution_plot_conditional_ci
                if which == "Prior"
                else opts.posterior_distribution_plot_conditional_ci
            )
            ci_type = (
                opts.prior_distribution_plot_conditional_ci_type
                if which == "Prior"
                else opts.posterior_distribution_plot_conditional_ci_type
            )
            ci_mass = (
                opts.prior_distribution_plot_conditional_ci_mass
                if which == "Prior"
                else opts.posterior_distribution_plot_conditional_ci_mass
            )
            ci_lo = (
                opts.prior_distribution_plot_conditional_ci_lower
                if which == "Prior"
                else opts.posterior_distribution_plot_conditional_ci_lower
            )
            ci_hi = (
                opts.prior_distribution_plot_conditional_ci_upper
                if which == "Prior"
                else opts.posterior_distribution_plot_conditional_ci_upper
            )
            ci_bf = parse_formula_num(opts.posterior_distribution_plot_conditional_ci_bf, 1.0, "ciBf")

            for idx, m in enumerate(models, start=1):
                lines = []
                spikes = []
                if m.type == "spike":
                    spikes.append((which, m.spike_point, 1.0))
                else:
                    gx, gy = beta_density_grid(s_eff, f_eff, m, which=which)
                    lines.append((which, gx, gy))
                ci_segs = None
                ci_txt = None
                if show_ci:
                    ci_segs, cov = compute_param_ci(s_eff, f_eff, m, ci_type, ci_mass, ci_lo, ci_hi, ci_bf)
                    ci_txt = format_ci_text(ci_type, ci_mass, ci_segs, cov, ci_bf)
                pe_pt: Any = None
                if show_pe:
                    ev = estimate_binomial_model(s_eff, f_eff, m)[pe_type]
                    if isinstance(ev, (int, float)) and math.isfinite(ev):
                        yv = 1.0 if m.type == "spike" else float(beta_pdf_trunc(float(ev), m.alpha + s_eff, m.beta + f_eff, m.lower, m.upper))
                        if not math.isfinite(yv) and m.type != "spike":
                            gx_g, gy_g = beta_density_grid(s_eff, f_eff, m, which=which)
                            yv = float(np.interp(float(ev), gx_g, gy_g))
                        if math.isfinite(yv):
                            pe_pt = (float(ev), yv, pe_type.title())
                    else:
                        pts = parse_brace_points(ev)
                        if pts:
                            if m.type == "spike":
                                pe_pt = [(float(px), 1.0, pe_type.title()) for px in pts]
                            else:
                                gx_g, gy_g = beta_density_grid(s_eff, f_eff, m, which=which)
                                pe_list: list[tuple[float, float, str]] = []
                                for px in pts:
                                    yv = float(beta_pdf_trunc(float(px), m.alpha + s_eff, m.beta + f_eff, m.lower, m.upper))
                                    if not math.isfinite(yv):
                                        yv = float(np.interp(float(px), gx_g, gy_g))
                                    if math.isfinite(yv):
                                        pe_list.append((float(px), yv, pe_type.title()))
                                pe_pt = pe_list or None
                report.plot(f"plots{which}_{idx}_{clean_id(m.name)}", f"{which}: {m.name}", plot_overlying_distributions(
                        lines,
                        spikes,
                        obs_x=obs_prop if show_obs else None,
                        ci_intervals=ci_segs,
                        ci_label=ci_txt,
                        point_est=pe_pt,
                        show_legend=False,
                    ))

        elif p_type == "joint":
            if which == "Posterior" and (marglik_issue or sum(float(w) for w in weights if math.isfinite(w) and w > 0.0) <= 0.0):
                raise ValueError("Posterior model probabilities are undefined or all zero.")
            joint_mode = (
                opts.prior_distribution_plot_joint_type
                if which == "Prior"
                else opts.posterior_distribution_plot_joint_type
            )
            if joint_mode == "overlying":
                lines = []
                spikes = []
                for m, w in zip(models, weights):
                    fw = float(w)
                    if not math.isfinite(fw) or fw <= 0.0:
                        continue
                    if m.type == "spike":
                        spikes.append((m.name, m.spike_point, fw))
                    else:
                        gx, gy = beta_density_grid(s_eff, f_eff, m, which=which)
                        lines.append((m.name, gx, gy * fw))
                report.plot(f"plots{which}", f"{which} Distribution (Joint)", plot_overlying_distributions(lines, spikes, obs_x=obs_prop if show_obs else None))
            else:
                items = []
                for m, w in zip(models, weights):
                    fw = float(w)
                    if not math.isfinite(fw) or fw <= 0.0:
                        continue
                    if m.type == "spike":
                        items.append((m.name, "spike", (m.spike_point, fw)))
                    else:
                        gx, gy = beta_density_grid(s_eff, f_eff, m, which=which)
                        items.append((m.name, "beta", (gx, gy * fw)))
                report.plot(f"plots{which}", f"{which} Distribution (Joint Stacked)", plot_stacked_distributions(items, obs_x=obs_prop if show_obs else None))

        else:
            if which == "Posterior" and (marglik_issue or sum(float(w) for w in weights if math.isfinite(w) and w > 0.0) <= 0.0):
                raise ValueError("Posterior model probabilities are undefined or all zero.")
            # marginal
            gx, gy_m, spikes_m = _marginal_mixture_param(s_eff, f_eff, models, weights)
            lines = [("Marginal", gx, gy_m)] if (gx is not None and gy_m is not None) else []
            spikes = [("Marginal", sx, sw) for sx, sw in spikes_m]
            show_pe = (
                opts.prior_distribution_plot_marginal_point_estimate
                if which == "Prior"
                else opts.posterior_distribution_plot_marginal_point_estimate
            )
            pe_type = (
                opts.prior_distribution_plot_marginal_point_estimate_type
                if which == "Prior"
                else opts.posterior_distribution_plot_marginal_point_estimate_type
            )
            show_ci = (
                opts.prior_distribution_plot_marginal_ci
                if which == "Prior"
                else opts.posterior_distribution_plot_marginal_ci
            )
            ci_type = (
                opts.prior_distribution_plot_marginal_ci_type
                if which == "Prior"
                else opts.posterior_distribution_plot_marginal_ci_type
            )
            ci_mass = (
                opts.prior_distribution_plot_marginal_ci_mass
                if which == "Prior"
                else opts.posterior_distribution_plot_marginal_ci_mass
            )
            ci_lo = (
                opts.prior_distribution_plot_marginal_ci_lower
                if which == "Prior"
                else opts.posterior_distribution_plot_marginal_ci_lower
            )
            ci_hi = (
                opts.prior_distribution_plot_marginal_ci_upper
                if which == "Prior"
                else opts.posterior_distribution_plot_marginal_ci_upper
            )
            ci_bf = parse_formula_num(opts.posterior_distribution_plot_marginal_ci_bf, 1.0, "ciBf")

            pe_pt = (
                _marginal_param_point_est(s_eff, f_eff, models, weights, gx, gy_m, spikes_m, pe_type)[1]
                if show_pe
                else None
            )
            ci_segs = None
            ci_txt = None
            if show_ci:
                ci_segs, cov = _marginal_param_ci(
                    s_eff, f_eff, models, priors, weights, gx, gy_m, spikes_m, ci_type, ci_mass, ci_lo, ci_hi, ci_bf
                )
                ci_txt = format_ci_text(ci_type, ci_mass, ci_segs, cov, ci_bf)
            report.plot(f"plots{which}", f"{which} Distribution (Marginal)", plot_overlying_distributions(
                    lines,
                    spikes,
                    obs_x=obs_prop if show_obs else None,
                    ci_intervals=ci_segs,
                    ci_label=ci_txt,
                    point_est=pe_pt,
                    show_legend=False,
                ))

    # 3. Combined Prior and Posterior plots
    if opts.prior_and_posterior_distribution_plot:
        pp_obs = obs_prop if opts.prior_and_posterior_distribution_plot_observed_proportion else None
        pp_type = opts.prior_and_posterior_distribution_plot_type
        if pp_type == "conditional":
            for idx, m in enumerate(models, start=1):
                lines = []
                spikes = []
                if m.type == "spike":
                    spikes.append(("Prior = Posterior", m.spike_point, 1.0))
                else:
                    gx_pr, gy_pr = beta_density_grid(0, 0, m, which="Prior")
                    gx_po, gy_po = beta_density_grid(n_succ, n_fail, m, which="Posterior")
                    if np.allclose(gy_pr, gy_po, equal_nan=True):
                        lines.append(("Prior = Posterior", gx_po, gy_po))
                    else:
                        lines.append(("Posterior", gx_po, gy_po))
                        lines.append(("Prior", gx_pr, gy_pr))
                report.plot(f"priorAndPosterior_{idx}_{clean_id(m.name)}", f"Prior & Posterior: {m.name}", plot_overlying_distributions(lines, spikes, obs_x=pp_obs))
        elif pp_type == "joint":
            for idx, (m, pr_w, po_w) in enumerate(zip(models, priors, posts), start=1):
                lines = []
                spikes = []
                f_po = float(po_w) if (not marglik_issue and math.isfinite(po_w)) else 0.0
                f_pr = float(pr_w) if math.isfinite(pr_w) else 0.0
                if m.type == "spike":
                    if f_po > 0.0:
                        spikes.append(("Posterior", m.spike_point, f_po))
                    if f_pr > 0.0:
                        spikes.append(("Prior", m.spike_point, f_pr))
                else:
                    gx_pr, gy_pr = beta_density_grid(0, 0, m, which="Prior")
                    if f_po > 0.0:
                        gx_po, gy_po = beta_density_grid(n_succ, n_fail, m, which="Posterior")
                        lines.append(("Posterior", gx_po, gy_po * f_po))
                    if f_pr > 0.0:
                        lines.append(("Prior", gx_pr, gy_pr * f_pr))
                report.plot(f"priorAndPosterior_{idx}_{clean_id(m.name)}", f"Joint Prior & Posterior: {m.name}", plot_overlying_distributions(lines, spikes, obs_x=pp_obs))
        else:
            gx_pr, gy_pr_m, sp_pr = _marginal_mixture_param(0, 0, models, priors)
            gx_po, gy_po_m, sp_po = (
                (None, None, [])
                if marglik_issue
                else _marginal_mixture_param(n_succ, n_fail, models, posts)
            )
            lines = []
            if gx_po is not None and gy_po_m is not None:
                lines.append(("Posterior", gx_po, gy_po_m))
            if gx_pr is not None and gy_pr_m is not None:
                lines.append(("Prior", gx_pr, gy_pr_m))
            spikes = [("Posterior", sx, sw) for sx, sw in sp_po] + [("Prior", sx, sw) for sx, sw in sp_pr]
            report.plot("priorAndPosterior_marginal", "Marginal Prior & Posterior", plot_overlying_distributions(lines, spikes, obs_x=pp_obs))

    # 4. Prior Predictive Distribution & Accuracy
    if opts.prior_predictive_performance_distribution_plot and n_tot > 0:
        k_grid = np.arange(0, n_tot + 1, dtype=np.int64)
        xs = k_grid.astype(np.float64)
        x_dom = (-0.5, n_tot + 0.5)
        obs_k = float(n_succ) if opts.prior_predictive_performance_distribution_plot_observed_number_of_successess else None
        pp_dist_type = opts.prior_predictive_performance_distribution_plot_type

        if pp_dist_type == "conditional":
            for idx, m in enumerate(models, start=1):
                pmf = predict_pmf(0, 0, m, n_tot)
                ci_segs = None
                ci_txt = None
                if opts.prior_predictive_performance_distribution_plot_conditional_ci:
                    ci_segs, cov = compute_pred_ci(
                        0,
                        0,
                        m,
                        n_tot,
                        opts.prior_predictive_performance_distribution_plot_conditional_ci_type,
                        opts.prior_predictive_performance_distribution_plot_conditional_ci_mass,
                        opts.prior_predictive_performance_distribution_plot_conditional_ci_lower,
                        opts.prior_predictive_performance_distribution_plot_conditional_ci_upper,
                    )
                    ci_txt = format_ci_text(
                        opts.prior_predictive_performance_distribution_plot_conditional_ci_type,
                        opts.prior_predictive_performance_distribution_plot_conditional_ci_mass,
                        ci_segs,
                        cov,
                        1.0,
                        n_round=0,
                    )
                pe_pt: Any = None
                if opts.prior_predictive_performance_distribution_plot_conditional_point_estimate:
                    pk = opts.prior_predictive_performance_distribution_plot_conditional_point_estimate_type
                    pv = predict_binomial_model(0, 0, m, n_tot)[pk]
                    if isinstance(pv, (int, float)) and math.isfinite(pv):
                        k_i = max(0, min(n_tot, int(round(float(pv)))))
                        pe_pt = (float(pv), float(pmf[k_i]), pk.title())
                    else:
                        pts = parse_brace_points(pv)
                        if pts:
                            pe_pt = [
                                (float(px), float(pmf[max(0, min(n_tot, int(round(px))))]), pk.title())
                                for px in pts
                            ]
                report.plot(f"priorPredictive_{idx}_{clean_id(m.name)}", f"Prior Predictive: {m.name}", plot_discrete_prediction(
                        k_grid,
                        pmf,
                        x_label="Predicted number of successes",
                        n_future=n_tot,
                        ci_intervals=ci_segs,
                        ci_label=ci_txt,
                        point_est=pe_pt,
                        obs_x=obs_k,
                    ))
        elif pp_dist_type == "joint":
            j_mode = opts.prior_predictive_performance_distribution_plot_join_type
            if j_mode == "overlying":
                series = [(m.name, xs, predict_pmf(0, 0, m, n_tot) * float(priors[i])) for i, m in enumerate(models)]
                report.plot("priorPredictiveDistributionPlot", "Prior Predictive Distribution (Joint)", plot_overlying_discrete_predictions(
                        series, x_label="Predicted number of successes", x_domain=x_dom, obs_x=obs_k
                    ))
            else:
                items = [
                    (m.name, "beta", (xs, predict_pmf(0, 0, m, n_tot) * float(priors[i])))
                    for i, m in enumerate(models)
                ]
                report.plot("priorPredictiveDistributionPlot", "Prior Predictive Distribution (Joint Stacked)", plot_stacked_distributions(items, x_label="Predicted number of successes", x_domain=x_dom, obs_x=obs_k))
        else:
            pmf_marg = np.sum(
                [predict_pmf(0, 0, m, n_tot) * float(priors[i]) for i, m in enumerate(models)], axis=0
            )
            ci_segs = None
            ci_txt = None
            if opts.prior_predictive_performance_distribution_plot_marginal_ci:
                ci_segs, cov = _marginal_pred_ci(
                    xs,
                    pmf_marg,
                    opts.prior_predictive_performance_distribution_plot_marginal_ci_type,
                    opts.prior_predictive_performance_distribution_plot_marginal_ci_mass,
                    opts.prior_predictive_performance_distribution_plot_marginal_ci_lower,
                    opts.prior_predictive_performance_distribution_plot_marginal_ci_upper,
                    n_tot,
                    prop=False,
                )
                ci_txt = format_ci_text(
                    opts.prior_predictive_performance_distribution_plot_marginal_ci_type,
                    opts.prior_predictive_performance_distribution_plot_marginal_ci_mass,
                    ci_segs,
                    cov,
                    1.0,
                    n_round=0,
                )
            pe_pt = None
            if opts.prior_predictive_performance_distribution_plot_marginal_point_estimate:
                pk = opts.prior_predictive_performance_distribution_plot_marginal_point_estimate_type
                _, pe_pt = _marginal_pred_point_est(xs, pmf_marg, pk, n_tot, prop=False)
            report.plot("priorPredictiveDistributionPlot", "Prior Predictive Distribution (Marginal)", plot_discrete_prediction(
                    k_grid,
                    pmf_marg,
                    x_label="Predicted number of successes",
                    n_future=n_tot,
                    ci_intervals=ci_segs,
                    ci_label=ci_txt,
                    point_est=pe_pt,
                    obs_x=obs_k,
                ))

        if opts.prior_predictive_performance_distribution_plot_predictions_table:
            pmfs = [predict_pmf(0, 0, m, n_tot) for m in models]
            cols = [jasp.TableColumn(key="successes", label="Successes", type="int")]
            if pp_dist_type == "marginal":
                cols.append(jasp.TableColumn(key="marginal", label="P(Successes)", type="number"))
                pmf_m = np.sum([p * float(w) for p, w in zip(pmfs, priors)], axis=0)
                t_rows_p = [{"successes": int(k), "marginal": float(pmf_m[k])} for k in range(n_tot + 1)]
            else:
                for i, m in enumerate(models, start=1):
                    cols.append(jasp.TableColumn(key=f"hyp_{i}", label=f"P(Successes|{m.name})", type="number"))
                t_rows_p = []
                for k in range(n_tot + 1):
                    row_p: dict[str, Any] = {"successes": int(k)}
                    for i, p in enumerate(pmfs, start=1):
                        mult = 1.0 if pp_dist_type == "conditional" else float(priors[i - 1])
                        row_p[f"hyp_{i}"] = float(p[k]) * mult
                    t_rows_p.append(row_p)
            report.table("priorPredictionsTable", title="Prior Predictions Table", columns=cols, rows=t_rows_p)

    if opts.prior_predictive_performance_accuracy_plot and n_tot > 0 and not marglik_issue:
        acc_t = opts.prior_predictive_performance_accuracy_plot_type
        if acc_t == "conditional":
            acc_vals = [exp_safe(ll) for ll in log_liks]
        elif acc_t == "joint":
            acc_vals = [exp_safe(ll) * float(pr) for ll, pr in zip(log_liks, priors)]
        else:
            acc_vals = [float(po) for po in posts]
        acc_df = pl.DataFrame({"hypothesis": names, "prob": acc_vals})
        acc_chart = (
            alt.Chart(acc_df)
            .mark_bar(opacity=0.85, strokeWidth=0.6)
            .encode(
                x=alt.X("hypothesis:N", title="Hypothesis", sort=names),
                y=alt.Y("prob:Q", title="Probability"),
                tooltip=[
                    alt.Tooltip("hypothesis:N", title="Hypothesis"),
                    alt.Tooltip("prob:Q", format=".4f", title="Probability"),
                ],
            )
            .properties(width=460, height=320)
        )
        report.plot("plotsPredAccuracy", "Predictive Accuracy", acc_chart)

    # 5. Sequential Predictive Performance
    if opts.data_input_type != "counts" and y_seq and opts.sequential_analysis_predictive_performance_plot:
        seq_t = opts.sequential_analysis_predictive_performance_plot_type
        if seq_t == "BF" and len(models) < 2:
            report.callout(
                "sequentialAnalysisPredictivePerformanceWarning",
                "At least 2 hypotheses need to be specified.",
                level="warning",
                title="Sequential Predictive Performance",
            )
        else:
            seq_steps = _compute_sequential_testing_step(y_seq, models_dump)
            bf_comp = opts.sequential_analysis_predictive_performance_plot_bf_comparison
            bf_vs_name = opts.sequential_analysis_predictive_performance_plot_bf_vs_hypothesis
            bf_type_seq = opts.sequential_analysis_predictive_performance_plot_bf_type
            best_idx_seq = 0
            if seq_t == "BF" and bf_comp == "best" and seq_steps:
                lls = [v if math.isfinite(v) else float("-inf") for v in seq_steps[-1]["logLik"]]
                best_idx_seq = int(np.argmax(lls))
            vs_idx_seq = names.index(bf_vs_name) if (bf_comp == "vs" and bf_vs_name in names) else -1

            plot_rows: list[dict[str, Any]] = []
            table_rows: list[dict[str, Any]] = []
            for st in seq_steps:
                it = int(st["iteration"])
                step_res = {
                    "name": names,
                    "prior": st["prior"],
                    "logLik": st["logLik"],
                    "posterior": st["posterior"],
                }
                vals = _compute_seq_values(
                    step_res, seq_t, bf_comp, bf_type_seq, best_idx_seq, vs_idx_seq
                )
                for h_idx, m in enumerate(models):
                    if seq_t == "BF" and bf_comp == "vs" and h_idx == vs_idx_seq:
                        continue
                    v = vals[h_idx]
                    if math.isfinite(v):
                        plot_rows.append({"x": it, "y": v, "name": m.name})
                if it >= 1:
                    t_row: dict[str, Any] = {"iteration": it}
                    for h_idx, m in enumerate(models):
                        t_row[m.name] = vals[h_idx]
                    table_rows.append(t_row)

            seq_res = {"plot_rows": plot_rows, "table_rows": table_rows}
            if seq_res["plot_rows"]:
                y_lbl = (
                    _bf_header_label(opts.sequential_analysis_predictive_performance_plot_bf_type)
                    if seq_t == "BF"
                    else f"{seq_t.title()} probability"
                )
                ref_y = (
                    (0.0 if opts.sequential_analysis_predictive_performance_plot_bf_type == "LogBF10" else 1.0)
                    if seq_t == "BF"
                    else None
                )
                y_dom = None if seq_t == "BF" else (0.0, 1.0)
                report.plot("sequentialAnalysisPredictivePerformancePlot", "Sequential Predictive Performance", plot_sequential_lines(seq_res["plot_rows"], y_label=y_lbl, y_domain=y_dom, ref_y=ref_y))
            if opts.sequential_analysis_predictive_performance_plot_updating_table and seq_res["table_rows"]:
                cols = [jasp.TableColumn(key="iteration", label="Observations", type="int")] + [
                    jasp.TableColumn(key=m.name, label=m.name, type="number") for m in models
                ]
                report.table(
                    "tableIterative",
                    title="Sequential Predictive Performance Table",
                    columns=cols,
                    rows=seq_res["table_rows"],
                )

    # 6. Posterior Prediction Summary & Plots
    n_future = int(opts.posterior_prediction_number_of_future_trials)
    if opts.posterior_prediction_summary_table:
        pk = opts.posterior_prediction_summary_table_point_estimate
        plbl = pk.title()
        p_rows: list[dict[str, Any]] = []
        for i, m in enumerate(models):
            post_est = estimate_binomial_model(n_succ, n_fail, m)
            pred_est = predict_binomial_model(n_succ, n_fail, m, n_future, prop=False)
            p_rows.append(
                {
                    "hypothesis": m.name,
                    "posterior": post_est["distribution"],
                    "prob": float("nan") if marglik_issue else float(posts[i]),
                    "posteriorEst": post_est[pk],
                    "predictive": pred_est["distribution"],
                    "predictiveEst": pred_est[pk],
                }
            )
        if not marglik_issue:
            gx_po, gy_po, sp_po = _marginal_mixture_param(n_succ, n_fail, models, posts)
            marg_pe_val, _ = _marginal_param_point_est(n_succ, n_fail, models, posts, gx_po, gy_po, sp_po, pk)
            pmf_m = np.sum([predict_pmf(n_succ, n_fail, m, n_future) * float(posts[i]) for i, m in enumerate(models)], axis=0)
            xs_k = np.arange(0, n_future + 1, dtype=np.float64)
            pred_m_val, _ = _marginal_pred_point_est(xs_k, pmf_m, pk, n_future, prop=False)
            p_rows.append(
                {
                    "hypothesis": "Marginal",
                    "posterior": "",
                    "prob": "",
                    "posteriorEst": marg_pe_val,
                    "predictive": "",
                    "predictiveEst": pred_m_val,
                }
            )
        report.table(
            "predictionsTable",
            title="Prediction Summary",
            columns=[
                jasp.TableColumn(key="hypothesis", label="Model", type="string"),
                jasp.TableColumn(key="posterior", label="Posterior (θ)", type="string"),
                jasp.TableColumn(key="prob", label="P(H|data)", type="number"),
                jasp.TableColumn(key="posteriorEst", label=f"Posterior {plbl}", type="number"),
                jasp.TableColumn(key="predictive", label="Prediction (Successes)", type="string"),
                jasp.TableColumn(key="predictiveEst", label=f"Prediction {plbl}", type="number"),
            ],
            rows=p_rows,
            footnotes=make_footnotes(
                [
                    f"The prediction for {n_future} observation(s) is based on {n_succ} success(es) and {n_fail} failure(s)"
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
        pred_t = opts.posterior_prediction_distribution_plot_type

        if pred_t == "conditional":
            for idx, m in enumerate(models, start=1):
                pmf = predict_pmf(n_succ, n_fail, m, n_future)
                ci_segs = None
                ci_txt = None
                if opts.posterior_prediction_distribution_plot_conditional_ci:
                    ci_segs, cov = compute_pred_ci(
                        n_succ,
                        n_fail,
                        m,
                        n_future,
                        opts.posterior_prediction_distribution_plot_conditional_ci_type,
                        opts.posterior_prediction_distribution_plot_conditional_ci_mass,
                        opts.posterior_prediction_distribution_plot_conditional_ci_lower,
                        opts.posterior_prediction_distribution_plot_conditional_ci_upper,
                        prop=as_prop,
                    )
                    ci_txt = format_ci_text(
                        opts.posterior_prediction_distribution_plot_conditional_ci_type,
                        opts.posterior_prediction_distribution_plot_conditional_ci_mass,
                        ci_segs,
                        cov,
                        1.0,
                        n_round=3 if as_prop else 0,
                    )
                pe_pt: Any = None
                if opts.posterior_prediction_distribution_plot_conditional_point_estimate:
                    pk = opts.posterior_prediction_distribution_plot_conditional_point_estimate_type
                    pv = predict_binomial_model(n_succ, n_fail, m, n_future, prop=as_prop)[pk]
                    if isinstance(pv, (int, float)) and math.isfinite(pv):
                        k_i = max(0, min(n_future, int(round(float(pv) * d))))
                        pe_pt = (float(pv), float(pmf[k_i]), pk.title())
                    else:
                        pts = parse_brace_points(pv)
                        if pts:
                            pe_pt = [
                                (float(px), float(pmf[max(0, min(n_future, int(round(px * d))))]), pk.title())
                                for px in pts
                            ]
                report.plot(f"posteriorPrediction_{idx}_{clean_id(m.name)}", f"Posterior Prediction: {m.name}", plot_discrete_prediction(
                        k_grid,
                        pmf,
                        x_label=x_label,
                        prop=as_prop,
                        n_future=n_future,
                        ci_intervals=ci_segs,
                        ci_label=ci_txt,
                        point_est=pe_pt,
                    ))
        elif pred_t == "joint":
            if marglik_issue or sum(float(w) for w in posts if math.isfinite(w) and w > 0.0) <= 0.0:
                raise ValueError("Posterior model probabilities are undefined or all zero.")
            j_mode = opts.posterior_prediction_distribution_plot_join_type
            active = [(m, float(posts[i])) for i, m in enumerate(models) if math.isfinite(posts[i]) and float(posts[i]) > 0.0]
            if j_mode == "overlying":
                series = [
                    (m.name, xs, predict_pmf(n_succ, n_fail, m, n_future) * w)
                    for m, w in active
                ]
                report.plot("posteriorPredictionDistributionPlot", "Posterior Predictive Distribution (Joint)", plot_overlying_discrete_predictions(series, x_label=x_label, x_domain=x_dom))
            else:
                items = [
                    (m.name, "beta", (xs, predict_pmf(n_succ, n_fail, m, n_future) * w))
                    for m, w in active
                ]
                report.plot("posteriorPredictionDistributionPlot", "Posterior Predictive Distribution (Joint Stacked)", plot_stacked_distributions(items, x_label=x_label, x_domain=x_dom))
        else:
            if marglik_issue or sum(float(w) for w in posts if math.isfinite(w) and w > 0.0) <= 0.0:
                raise ValueError("Posterior model probabilities are undefined or all zero.")
            pmf_marg = np.sum(
                [predict_pmf(n_succ, n_fail, m, n_future) * float(posts[i]) for i, m in enumerate(models)],
                axis=0,
            )
            ci_segs = None
            ci_txt = None
            if opts.posterior_prediction_distribution_plot_marginal_ci:
                ci_segs, cov = _marginal_pred_ci(
                    k_grid.astype(np.float64),
                    pmf_marg,
                    opts.posterior_prediction_distribution_plot_marginal_ci_type,
                    opts.posterior_prediction_distribution_plot_marginal_ci_mass,
                    opts.posterior_prediction_distribution_plot_marginal_ci_lower,
                    opts.posterior_prediction_distribution_plot_marginal_ci_upper,
                    n_future,
                    prop=as_prop,
                )
                ci_txt = format_ci_text(
                    opts.posterior_prediction_distribution_plot_marginal_ci_type,
                    opts.posterior_prediction_distribution_plot_marginal_ci_mass,
                    ci_segs,
                    cov,
                    1.0,
                    n_round=3 if as_prop else 0,
                )
            pe_pt = None
            if opts.posterior_prediction_distribution_plot_marginal_point_estimate:
                pk = opts.posterior_prediction_distribution_plot_marginal_point_estimate_type
                _, pe_pt = _marginal_pred_point_est(xs, pmf_marg, pk, n_future, prop=as_prop)
            report.plot("posteriorPredictionDistributionPlot", "Posterior Predictive Distribution (Marginal)", plot_discrete_prediction(
                    k_grid,
                    pmf_marg,
                    x_label=x_label,
                    prop=as_prop,
                    n_future=n_future,
                    ci_intervals=ci_segs,
                    ci_label=ci_txt,
                    point_est=pe_pt,
                ))

        if opts.posterior_prediction_distribution_plot_predictions_table:
            pmfs = [predict_pmf(n_succ, n_fail, m, n_future) for m in models]
            cols = [
                jasp.TableColumn(
                    key="successes",
                    label="Proportion of Successes" if as_prop else "Successes",
                    type="number" if as_prop else "int",
                )
            ]
            if pred_t == "marginal":
                cols.append(jasp.TableColumn(key="marginal", label="P(Successes)", type="number"))
                pmf_m = np.sum([p * float(w) for p, w in zip(pmfs, posts)], axis=0)
                t_rows_p = [
                    {"successes": (k / d) if as_prop else int(k), "marginal": float(pmf_m[k])}
                    for k in range(n_future + 1)
                ]
            else:
                for i, m in enumerate(models, start=1):
                    cols.append(jasp.TableColumn(key=f"hyp_{i}", label=f"P(Successes|{m.name})", type="number"))
                t_rows_p = []
                for k in range(n_future + 1):
                    row_p: dict[str, Any] = {"successes": (k / d) if as_prop else int(k)}
                    for i, p in enumerate(pmfs, start=1):
                        mult = 1.0 if pred_t == "conditional" else float(posts[i - 1])
                        row_p[f"hyp_{i}"] = float(p[k]) * mult
                    t_rows_p.append(row_p)
            report.table("tablePredictions", title="Posterior Predictions Table", columns=cols, rows=t_rows_p)

    return report
