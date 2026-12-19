"""Binary Classification analysis (`LSbinaryclassification`)."""

from __future__ import annotations

import math
from typing import Any, Literal, Sequence

import altair as alt
import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy import optimize, special, stats

import jasp
import jasp_graphs as jg

from ._common import (
    coerce_single_str,
    is_valid_color,
    make_footnotes,
    normalize_ci_level,
    parse_formula_num,
    rank_rhat_and_ess,
    series_to_factor_labels,
    series_to_numeric,
    unwrap_qml,
)


_STAT_META: list[tuple[str, str, str, str]] = [
    ("prevalence", "Prevalence", "P(Condition = positive)", "Proportion of a population affected by the condition."),
    ("sensitivity", "Sensitivity", "P(Test = positive | Condition = positive)", "(True positive rate) Proportion of those who are affected by the condition and are correctly tested positive."),
    ("specificity", "Specificity", "P(Test = negative | Condition = negative)", "(True negative rate) Proportion of those who are not affected by the condition and are correctly tested negative."),
    ("truePositive", "True positive", "P(Condition = positive ∧ Test = positive)", "Proportion of a population affected by a condition and correctly tested positive."),
    ("falsePositive", "False positive", "P(Condition = negative ∧ Test = positive)", "Proportion of a population not affected by a condition and incorrectly tested positive."),
    ("trueNegative", "True negative", "P(Condition = negative ∧ Test = negative)", "Proportion of a population not affected by a condition and correctly tested negative."),
    ("falseNegative", "False negative", "P(Condition = positive ∧ Test = negative)", "Proportion of a population affected by a condition and incorrectly tested negative."),
    ("positivePredictiveValue", "Positive predictive value", "P(Condition = positive | Test = positive)", "Proportion of those who tested positive and are affected by the condition."),
    ("negativePredictiveValue", "Negative predictive value", "P(Condition = negative | Test = negative)", "Proportion of those who tested negative and are not affected by the condition."),
    ("falseDiscoveryRate", "False discovery rate", "P(Condition = negative | Test = positive)", "Proportion of false positives in the pool of those that test positive."),
    ("falseOmissionRate", "False omission rate", "P(Condition = positive | Test = negative)", "Proportion of false negatives in the pool of those that test negative."),
    ("falsePositiveRate", "False positive rate", "P(Test = positive | Condition = negative)", "Complement proportion to specificity."),
    ("falseNegativeRate", "False negative rate", "P(Test = negative | Condition = positive)", "Complement proportion to sensitivity."),
    ("accuracy", "Accuracy", "P(Condition = positive ∧ Test = positive ∨ Condition = negative ∧ Test = negative)", "Proportion of the population that is true positive or true negative."),
    ("pretestOdds", "Pretest odds", "P(Condition = positive) / P(Condition = negative)", "Ratio of positive to negative condition prevalence."),
    ("positiveLikelihoodRatio", "Positive likelihood ratio", "Sensitivity / (1 - Specificity)", "Ratio of true positive rate to false positive rate."),
    ("negativeLikelihoodRatio", "Negative likelihood ratio", "(1 - Sensitivity) / Specificity", "Ratio of false negative rate to true negative rate."),
    ("fMeasure", "F-measure", "2 / (Sensitivity⁻¹ + PPV⁻¹)", "Harmonic mean of sensitivity and positive predictive value."),
]
_STAT_BY_KEY = {k: (lbl, notat, interp) for k, lbl, notat, interp in _STAT_META}


class LSBinaryClassificationOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    input_type: Literal["pointEstimates", "uncertainEstimates", "data"] = Field(
        default="pointEstimates", alias="inputType"
    )
    # QML RadioButton / Group names for check_qml_options coverage
    point_estimates_rb: Any = Field(default=None, alias="pointEstimates")
    uncertain_estimates_rb: Any = Field(default=None, alias="uncertainEstimates")
    data_rb: Any = Field(default=None, alias="data")
    observed_tests_group: Any = Field(default=None, alias="observedTests")
    text_rb: Any = Field(default=None, alias="text")
    number_rb: Any = Field(default=None, alias="number")
    both_rb: Any = Field(default=None, alias="both")
    interval_rb: Any = Field(default=None, alias="interval")
    half_eye_rb: Any = Field(default=None, alias="halfEye")

    # Point estimates
    prevalence: Any = "0.1"
    sensitivity: Any = "0.8"
    specificity: Any = "0.8"

    # Beta priors
    prior_prevalence_alpha: Any = Field(default="1", alias="priorPrevalenceAlpha")
    prior_prevalence_beta: Any = Field(default="9", alias="priorPrevalenceBeta")
    prior_sensitivity_alpha: Any = Field(default="8", alias="priorSensitivityAlpha")
    prior_sensitivity_beta: Any = Field(default="2", alias="priorSensitivityBeta")
    prior_specificity_alpha: Any = Field(default="8", alias="priorSpecificityAlpha")
    prior_specificity_beta: Any = Field(default="2", alias="priorSpecificityBeta")

    # Data inputs
    marker: str = ""
    labels: str = ""
    threshold: Any = "0"

    # Uncertain counts
    true_positive: Any = Field(default=0, alias="truePositive")
    false_positive: Any = Field(default=0, alias="falsePositive")
    false_negative: Any = Field(default=0, alias="falseNegative")
    true_negative: Any = Field(default=0, alias="trueNegative")

    # Unclassified tests
    positive_tests: int = Field(default=0, alias="positiveTests", ge=0)
    negative_tests: int = Field(default=0, alias="negativeTests", ge=0)
    update_prevalence: bool = Field(default=True, alias="updatePrevalence")
    order_constraint: bool = Field(default=True, alias="orderConstraint")

    # Tables
    confusion_matrix: bool = Field(default=False, alias="confusionMatrix")
    confusion_matrix_type: Literal["text", "number", "both"] = Field(
        default="text", alias="confusionMatrixType"
    )
    confusion_matrix_additional_info: bool = Field(
        default=True, alias="confusionMatrixAdditionalInfo"
    )
    statistics: bool = True
    statistics_additional: bool = Field(default=False, alias="statisticsAdditional")
    prior_posterior: bool = Field(default=False, alias="priorPosterior")

    # Plots
    probability_positive_plot: bool = Field(default=False, alias="probabilityPositivePlot")
    probability_positive_plot_entire_distribution: bool = Field(
        default=False, alias="probabilityPositivePlotEntireDistribution"
    )
    icon_plot: bool = Field(default=False, alias="iconPlot")
    area_plot: bool = Field(default=False, alias="areaPlot")
    alluvial_plot: bool = Field(default=False, alias="alluvialPlot")
    signal_detection_plot: bool = Field(default=False, alias="signalDetectionPlot")
    roc_plot: bool = Field(default=False, alias="rocPlot")
    roc_plot_posterior_realizations: bool = Field(
        default=False, alias="rocPlotPosteriorRealizations"
    )
    roc_plot_posterior_realizations_number: int = Field(
        default=100, alias="rocPlotPosteriorRealizationsNumber", ge=0, le=1000
    )
    toc_plot: bool = Field(default=False, alias="tocPlot")
    pr_plot: bool = Field(default=False, alias="prPlot")
    pr_plot_posterior_realizations: bool = Field(
        default=False, alias="prPlotPosteriorRealizations"
    )
    pr_plot_posterior_realizations_number: int = Field(
        default=100, alias="prPlotPosteriorRealizationsNumber", ge=0, le=1000
    )
    test_characteristics_plot: bool = Field(default=False, alias="testCharacteristicsPlot")
    ppv_npv_plot: bool = Field(default=False, alias="ppvNpvPlot")
    predictive_values_by_prevalence: bool = Field(
        default=False, alias="predictiveValuesByPrevalence"
    )
    estimates_plot: bool = Field(default=False, alias="estimatesPlot")
    estimates_plot_prevalence: bool = Field(default=True, alias="estimatesPlotPrevalence")
    estimates_plot_sensitivity: bool = Field(default=True, alias="estimatesPlotSensitivity")
    estimates_plot_specificity: bool = Field(default=True, alias="estimatesPlotSpecificity")
    estimates_plot_true_positive: bool = Field(default=False, alias="estimatesPlotTruePositive")
    estimates_plot_false_positive: bool = Field(default=False, alias="estimatesPlotFalsePositive")
    estimates_plot_true_negative: bool = Field(default=False, alias="estimatesPlotTrueNegative")
    estimates_plot_false_negative: bool = Field(default=False, alias="estimatesPlotFalseNegative")
    estimates_plot_positive_predictive_value: bool = Field(
        default=False, alias="estimatesPlotPositivePredictiveValue"
    )
    estimates_plot_negative_predictive_value: bool = Field(
        default=False, alias="estimatesPlotNegativePredictiveValue"
    )
    estimates_plot_false_discovery_rate: bool = Field(
        default=False, alias="estimatesPlotFalseDiscoveryRate"
    )
    estimates_plot_false_omission_rate: bool = Field(
        default=False, alias="estimatesPlotFalseOmissionRate"
    )
    estimates_plot_false_positive_rate: bool = Field(
        default=False, alias="estimatesPlotFalsePositiveRate"
    )
    estimates_plot_false_negative_rate: bool = Field(
        default=False, alias="estimatesPlotFalseNegativeRate"
    )
    estimates_plot_accuracy: bool = Field(default=False, alias="estimatesPlotAccuracy")
    plot_estimates_type: Literal["interval", "halfEye"] = Field(
        default="interval", alias="plotEstimatesType"
    )

    # Options
    introductory_text: bool = Field(default=False, alias="introductoryText")
    compute_results: bool = Field(default=True, alias="computeResults")
    color_true_positive: str = Field(default="darkgreen", alias="colorTruePositive")
    color_false_negative: str = Field(default="red", alias="colorFalseNegative")
    color_false_positive: str = Field(default="darkorange", alias="colorFalsePositive")
    color_true_negative: str = Field(default="steelblue", alias="colorTrueNegative")
    ci: bool = True
    ci_level: float = Field(default=0.95, alias="ciLevel", gt=0.0, le=1.0)
    set_seed: bool = Field(default=False, alias="setSeed")
    seed: int = 1
    samples: int = Field(default=10000, ge=10)
    burnin: int = Field(default=500, ge=1)
    thinning: int = Field(default=1, ge=1)
    chains: int = Field(default=4, ge=1, le=50)
    varying_threshold_samples: int = Field(default=1000, alias="varyingThresholdSamples", ge=10)
    varying_threshold_burnin: int = Field(default=500, alias="varyingThresholdBurnin", ge=1)
    varying_threshold_thinning: int = Field(default=1, alias="varyingThresholdThinning", ge=1)
    varying_threshold_chains: int = Field(default=2, alias="varyingThresholdChains", ge=1, le=10)

    @model_validator(mode="before")
    @classmethod
    def _coerce(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        for k in ("marker", "labels"):
            if k in out:
                out[k] = coerce_single_str(out[k])
        for k in ("ciLevel", "ci_level"):
            if k in out:
                out[k] = normalize_ci_level(out[k])
        return out


def _compute_derived_metrics(
    prev: np.ndarray | float, sens: np.ndarray | float, spec: np.ndarray | float
) -> dict[str, Any]:
    prev = np.asarray(prev, dtype=float)
    sens = np.asarray(sens, dtype=float)
    spec = np.asarray(spec, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        tp = prev * sens
        fp = (1.0 - prev) * (1.0 - spec)
        tn = (1.0 - prev) * spec
        fn = prev * (1.0 - sens)
        ppv = tp / (tp + fp)
        npv = tn / (tn + fn)
        fdr = 1.0 - ppv
        forate = 1.0 - npv
        fpr = 1.0 - spec
        fnr = 1.0 - sens
        acc = tp + tn
        pre_odds = prev / (1.0 - prev)
        plr = sens / (1.0 - spec)
        nlr = (1.0 - sens) / spec
        f1 = 2.0 / (1.0 / sens + 1.0 / ppv)
    return {
        "prevalence": prev,
        "sensitivity": sens,
        "specificity": spec,
        "truePositive": tp,
        "falsePositive": fp,
        "trueNegative": tn,
        "falseNegative": fn,
        "positivePredictiveValue": ppv,
        "negativePredictiveValue": npv,
        "falseDiscoveryRate": fdr,
        "falseOmissionRate": forate,
        "falsePositiveRate": fpr,
        "falseNegativeRate": fnr,
        "accuracy": acc,
        "pretestOdds": pre_odds,
        "positiveLikelihoodRatio": plr,
        "negativeLikelihoodRatio": nlr,
        "fMeasure": f1,
    }


def _round_preserve_sum(x: np.ndarray, total: int) -> np.ndarray:
    scaled = x * float(total)
    y = np.floor(scaled).astype(np.int64)
    diff = int(round(float(np.sum(scaled))) - int(np.sum(y)))
    if diff > 0:
        idx = np.argsort(scaled - y)[-diff:]
        y[idx] += 1
    return y


def _draw_posterior_samples_impl(
    tp: float,
    fp: float,
    fn: float,
    tn: float,
    pos_tests: int,
    neg_tests: int,
    update_prevalence: bool,
    order_constraint: bool,
    a_pi0: float,
    b_pi0: float,
    a_se0: float,
    b_se0: float,
    a_sp0: float,
    b_sp0: float,
    n_samples: int,
    burnin: int,
    thinning: int,
    chains: int,
    seed: int,
) -> dict[str, np.ndarray]:
    """Deterministic vectorized sampler for the 3-parameter Beta-Binomial binary classification model."""
    pos = tp + fn
    neg = tn + fp
    a_pi = a_pi0 + (pos if update_prevalence else 0.0)
    b_pi = b_pi0 + (neg if update_prevalence else 0.0)
    a_se = a_se0 + tp
    b_se = b_se0 + fn
    a_sp = a_sp0 + tn
    b_sp = b_sp0 + fp

    rng = np.random.default_rng(int(seed))

    if pos_tests == 0 and neg_tests == 0:
        pi_chains = rng.beta(a_pi, b_pi, size=(chains, n_samples))
        if not order_constraint:
            se_chains = rng.beta(a_se, b_se, size=(chains, n_samples))
            sp_chains = rng.beta(a_sp, b_sp, size=(chains, n_samples))
        else:
            # Estimate unconstrained acceptance probability P(se >= 1 - sp)
            probe_se = rng.beta(a_se, b_se, size=2000)
            probe_sp = rng.beta(a_sp, b_sp, size=2000)
            acc_rate = float(np.mean(probe_se >= (1.0 - probe_sp)))
            if acc_rate >= 0.15:
                # Exact i.i.d. rejection sampling across chains
                need = chains * n_samples
                accepted_se: list[np.ndarray] = []
                accepted_sp: list[np.ndarray] = []
                got = 0
                batch_sz = max(int(math.ceil(need / max(acc_rate, 0.05) * 1.15)), 1024)
                while got < need:
                    jasp.check_cancelled()
                    cand_se = rng.beta(a_se, b_se, size=batch_sz)
                    cand_sp = rng.beta(a_sp, b_sp, size=batch_sz)
                    ok = cand_se >= (1.0 - cand_sp)
                    if np.any(ok):
                        accepted_se.append(cand_se[ok])
                        accepted_sp.append(cand_sp[ok])
                        got += int(np.sum(ok))
                se_chains = np.concatenate(accepted_se)[:need].reshape(chains, n_samples)
                sp_chains = np.concatenate(accepted_sp)[:need].reshape(chains, n_samples)
            else:
                # Exact truncated-Beta Gibbs sampler for strong constraint conflict
                se_cur = np.full(chains, 0.8, dtype=np.float64)
                sp_cur = np.full(chains, 0.5, dtype=np.float64)
                se_chains = np.empty((chains, n_samples), dtype=np.float64)
                sp_chains = np.empty((chains, n_samples), dtype=np.float64)
                total_steps = burnin + n_samples * thinning
                save_i = 0
                for step_i in range(total_steps):
                    if (step_i % 256) == 0:
                        jasp.check_cancelled()
                    lo_se = 1.0 - sp_cur
                    cdf_lo_se = stats.beta.cdf(lo_se, a_se, b_se)
                    u_se = cdf_lo_se + rng.random(chains) * np.maximum(1.0 - cdf_lo_se, 1e-12)
                    se_cur = np.clip(stats.beta.ppf(np.minimum(u_se, 1.0 - 1e-12), a_se, b_se), lo_se, 1.0 - 1e-12)

                    lo_sp = 1.0 - se_cur
                    cdf_lo_sp = stats.beta.cdf(lo_sp, a_sp, b_sp)
                    u_sp = cdf_lo_sp + rng.random(chains) * np.maximum(1.0 - cdf_lo_sp, 1e-12)
                    sp_cur = np.clip(stats.beta.ppf(np.minimum(u_sp, 1.0 - 1e-12), a_sp, b_sp), lo_sp, 1.0 - 1e-12)
                    if step_i >= burnin and ((step_i - burnin) % thinning) == 0:
                        se_chains[:, save_i] = se_cur
                        sp_chains[:, save_i] = sp_cur
                        save_i += 1
        return {
            "prevalence": pi_chains,
            "sensitivity": se_chains,
            "specificity": sp_chains,
        }

    # General posterior with unclassified tests (pos_tests / neg_tests > 0):
    # Vectorized 3D Laplace Student-t4 Independence MH on orthogonalized diffeomorphism
    # (theta, (se-theta)/(1-theta), (sp-(1-theta))/theta) with exact disjoint 2-component
    # mixture covering both {se+sp > 1} and {se+sp < 1} when order_constraint is False.
    def _sig(v: np.ndarray) -> np.ndarray:
        return special.expit(np.clip(v, -35.0, 35.0))

    def _y_to_x_and_logjac(
        y: np.ndarray, *, flip: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        y_arr = np.asarray(y, dtype=np.float64)
        y1, y2, y3 = y_arr[..., 0], y_arr[..., 1], y_arr[..., 2]
        u1 = _sig(y1)
        u2 = _sig(y2)
        u3 = _sig(y3)
        if not flip:
            th = u1
            se = th + (1.0 - th) * u2
            sp = (1.0 - th) + th * u3
            num = th * u3
            den = (1.0 - th) * u2 + num
            pi = np.where(den > 0.0, num / np.maximum(den, 1e-300), 0.5)
        else:
            th_t = u1
            se = (1.0 - th_t) * (1.0 - u2)
            sp = th_t * (1.0 - u3)
            th = 1.0 - th_t
            num = th_t * u3
            den = (1.0 - th_t) * u2 + num
            pi = np.where(den > 0.0, num / np.maximum(den, 1e-300), 0.5)
        lu2 = special.log_expit(y2) + special.log_expit(-y2)
        lu3 = special.log_expit(y3) + special.log_expit(-y3)
        logjac = (
            2.0 * np.log(np.maximum(u1, 1e-300))
            + 2.0 * np.log(np.maximum(1.0 - u1, 1e-300))
            + lu2
            + lu3
            - np.log(np.maximum(den, 1e-300))
        )
        return (
            np.clip(pi, 1e-15, 1.0 - 1e-15),
            np.clip(se, 1e-15, 1.0 - 1e-15),
            np.clip(sp, 1e-15, 1.0 - 1e-15),
            np.clip(th, 1e-15, 1.0 - 1e-15),
            logjac,
        )

    def _log_post_x(
        pi_v: np.ndarray, se_v: np.ndarray, sp_v: np.ndarray, th_v: np.ndarray
    ) -> np.ndarray:
        return (
            (a_pi - 1.0) * np.log(pi_v)
            + (b_pi - 1.0) * np.log1p(-pi_v)
            + (a_se - 1.0) * np.log(se_v)
            + (b_se - 1.0) * np.log1p(-se_v)
            + (a_sp - 1.0) * np.log(sp_v)
            + (b_sp - 1.0) * np.log1p(-sp_v)
            + pos_tests * np.log(th_v)
            + neg_tests * np.log1p(-th_v)
        )

    def _fit_laplace_mode(*, flip: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        def _neg_lp(y_vec: np.ndarray) -> float:
            if np.any(np.abs(y_vec) > 30.0):
                return 1e30
            pi_v, se_v, sp_v, th_v, lj = _y_to_x_and_logjac(y_vec, flip=flip)
            val = float(_log_post_x(pi_v, se_v, sp_v, th_v) + lj)
            return -val if math.isfinite(val) else 1e30

        th_hat = float(np.clip((pos_tests + 1.0) / max(pos_tests + neg_tests + 2.0, 1.0), 0.02, 0.98))
        u1_0 = (1.0 - th_hat) if flip else th_hat
        y1_0 = math.log(u1_0 / (1.0 - u1_0))
        candidates = [
            np.array([y1_0, 0.5, 0.5], dtype=np.float64),
            np.array([y1_0, 1.2, 1.2], dtype=np.float64),
            np.array([y1_0, -0.5, -0.5], dtype=np.float64),
        ]
        y_init = min(candidates, key=_neg_lp)
        res = optimize.minimize(_neg_lp, y_init, method="BFGS")
        mu = res.x if np.all(np.isfinite(res.x)) else y_init
        eps = 1e-4
        H = np.zeros((3, 3), dtype=np.float64)
        f0 = _neg_lp(mu)
        for i in range(3):
            ei = np.zeros(3, dtype=np.float64)
            ei[i] = eps
            for j in range(i, 3):
                ej = np.zeros(3, dtype=np.float64)
                ej[j] = eps
                if i == j:
                    h_ij = (_neg_lp(mu + ei) - 2.0 * f0 + _neg_lp(mu - ei)) / (eps * eps)
                else:
                    h_ij = (
                        _neg_lp(mu + ei + ej)
                        - _neg_lp(mu + ei - ej)
                        - _neg_lp(mu - ei + ej)
                        + _neg_lp(mu - ei - ej)
                    ) / (4.0 * eps * eps)
                H[i, j] = H[j, i] = h_ij if math.isfinite(h_ij) else 0.0
        eigvals, eigvecs = np.linalg.eigh(H)
        eigvals = np.clip(eigvals, 1e-3, 1e6)
        cov = 1.15 * ((eigvecs * (1.0 / eigvals)) @ eigvecs.T)
        _, logdet_cov = np.linalg.slogdet(cov)
        log_z = -f0 + 1.5 * math.log(2.0 * math.pi) + 0.5 * float(logdet_cov)
        chol_l = np.linalg.cholesky(cov)
        chol_linv = np.linalg.inv(chol_l)
        return mu, chol_l, chol_linv, float(logdet_cov), float(log_z)

    df_t = 4.0
    mvt_c = float(
        special.gammaln(0.5 * (df_t + 3.0)) - special.gammaln(0.5 * df_t) - 1.5 * math.log(df_t * math.pi)
    )

    def _mvt_logpdf(y_mat: np.ndarray, mu: np.ndarray, chol_linv: np.ndarray, logdet_cov: float) -> np.ndarray:
        z = (y_mat - mu) @ chol_linv.T
        quad = np.sum(z * z, axis=-1)
        return mvt_c - 0.5 * logdet_cov - 0.5 * (df_t + 3.0) * np.log1p(quad / df_t)

    def _rvs_mvt(n: int, mu: np.ndarray, chol_l: np.ndarray) -> np.ndarray:
        g = rng.normal(size=(n, 3))
        chi = rng.chisquare(df_t, size=(n, 1))
        return mu + (g @ chol_l.T) * np.sqrt(df_t / chi)

    mode_p = _fit_laplace_mode(flip=False)
    modes: list[tuple[bool, tuple[np.ndarray, np.ndarray, np.ndarray, float, float]]] = [(False, mode_p)]
    if not order_constraint:
        mode_m = _fit_laplace_mode(flip=True)
        modes.append((True, mode_m))
        lzs = np.array([mode_p[4], mode_m[4]], dtype=np.float64)
        ws = np.exp(lzs - special.logsumexp(lzs))
    else:
        ws = np.array([1.0], dtype=np.float64)

    total_steps = burnin + n_samples * thinning
    total_draws = chains * total_steps
    if order_constraint:
        mu, chol_l, chol_linv, logdet_cov, _ = modes[0][1]
        y_prop = _rvs_mvt(total_draws, mu, chol_l)
        pi_p, se_p, sp_p, th_p, lj_p = _y_to_x_and_logjac(y_prop, flip=False)
        logq_p = _mvt_logpdf(y_prop, mu, chol_linv, logdet_cov) - lj_p
    else:
        comp_idx = (rng.random(total_draws) >= float(ws[0])).astype(np.int64)
        pi_p = np.empty(total_draws, dtype=np.float64)
        se_p = np.empty(total_draws, dtype=np.float64)
        sp_p = np.empty(total_draws, dtype=np.float64)
        th_p = np.empty(total_draws, dtype=np.float64)
        logq_p = np.empty(total_draws, dtype=np.float64)
        for c_id, (fl, md) in enumerate(modes):
            msk = comp_idx == c_id
            k_cnt = int(np.sum(msk))
            if k_cnt == 0:
                continue
            mu, chol_l, chol_linv, logdet_cov, _ = md
            y_c = _rvs_mvt(k_cnt, mu, chol_l)
            pic, sec, spc, thc, ljc = _y_to_x_and_logjac(y_c, flip=fl)
            pi_p[msk], se_p[msk], sp_p[msk], th_p[msk] = pic, sec, spc, thc
            logq_p[msk] = (
                math.log(max(float(ws[c_id]), 1e-300))
                + _mvt_logpdf(y_c, mu, chol_linv, logdet_cov)
                - ljc
            )

    logw = (_log_post_x(pi_p, se_p, sp_p, th_p) - logq_p).reshape(chains, total_steps)
    pi_p_mat = pi_p.reshape(chains, total_steps)
    se_p_mat = se_p.reshape(chains, total_steps)
    sp_p_mat = sp_p.reshape(chains, total_steps)

    pi_chains = np.empty((chains, n_samples), dtype=np.float64)
    se_chains = np.empty((chains, n_samples), dtype=np.float64)
    sp_chains = np.empty((chains, n_samples), dtype=np.float64)

    cur_pi = pi_p_mat[:, 0]
    cur_se = se_p_mat[:, 0]
    cur_sp = sp_p_mat[:, 0]
    cur_lw = logw[:, 0]
    u_acc = np.log(rng.random((chains, total_steps)))
    n_acc = 0
    save_i = 0
    for step_i in range(total_steps):
        if (step_i % 512) == 0:
            jasp.check_cancelled()
        prop_lw = logw[:, step_i]
        acc = u_acc[:, step_i] < (prop_lw - cur_lw)
        n_acc += int(np.sum(acc))
        cur_pi = np.where(acc, pi_p_mat[:, step_i], cur_pi)
        cur_se = np.where(acc, se_p_mat[:, step_i], cur_se)
        cur_sp = np.where(acc, sp_p_mat[:, step_i], cur_sp)
        cur_lw = np.where(acc, prop_lw, cur_lw)
        if step_i >= burnin and ((step_i - burnin) % thinning) == 0:
            pi_chains[:, save_i] = cur_pi
            se_chains[:, save_i] = cur_se
            sp_chains[:, save_i] = cur_sp
            save_i += 1

    # Fallback local componentwise random-walk sweep only if extreme multimodality degrades IMH acceptance (<5%)
    if (n_acc / max(total_draws, 1)) < 0.05:
        def _inv_logit(z: np.ndarray) -> np.ndarray:
            return special.expit(np.clip(z, -30.0, 30.0))

        def _lp_z(pv: np.ndarray, sev: np.ndarray, spv: np.ndarray) -> np.ndarray:
            thv = np.clip(pv * sev + (1.0 - pv) * (1.0 - spv), 1e-15, 1.0 - 1e-15)
            lpv = _log_post_x(
                np.clip(pv, 1e-15, 1.0 - 1e-15),
                np.clip(sev, 1e-15, 1.0 - 1e-15),
                np.clip(spv, 1e-15, 1.0 - 1e-15),
                thv,
            )
            if order_constraint:
                lpv = np.where(sev >= (1.0 - spv), lpv, -np.inf)
            return lpv

        z_pi = np.log(cur_pi / np.maximum(1.0 - cur_pi, 1e-15))
        z_se = np.log(cur_se / np.maximum(1.0 - cur_se, 1e-15))
        z_sp = np.log(cur_sp / np.maximum(1.0 - cur_sp, 1e-15))
        lp_cur = _lp_z(cur_pi, cur_se, cur_sp)
        step_sd = 0.2
        save_i = 0
        for step_i in range(total_steps):
            if (step_i % 512) == 0:
                jasp.check_cancelled()
            for idx_p in range(3):
                if idx_p == 0:
                    zp = z_pi + rng.normal(0.0, step_sd, size=chains)
                    pp = _inv_logit(zp)
                    lpp = _lp_z(pp, cur_se, cur_sp)
                    jac = np.log(pp * (1.0 - pp)) - np.log(cur_pi * (1.0 - cur_pi))
                    ac = np.log(rng.random(chains)) < (lpp - lp_cur + jac)
                    z_pi, cur_pi, lp_cur = np.where(ac, zp, z_pi), np.where(ac, pp, cur_pi), np.where(ac, lpp, lp_cur)
                elif idx_p == 1:
                    zp = z_se + rng.normal(0.0, step_sd, size=chains)
                    sep = _inv_logit(zp)
                    lpp = _lp_z(cur_pi, sep, cur_sp)
                    jac = np.log(sep * (1.0 - sep)) - np.log(cur_se * (1.0 - cur_se))
                    ac = np.log(rng.random(chains)) < (lpp - lp_cur + jac)
                    z_se, cur_se, lp_cur = np.where(ac, zp, z_se), np.where(ac, sep, cur_se), np.where(ac, lpp, lp_cur)
                else:
                    zp = z_sp + rng.normal(0.0, step_sd, size=chains)
                    spp = _inv_logit(zp)
                    lpp = _lp_z(cur_pi, cur_se, spp)
                    jac = np.log(spp * (1.0 - spp)) - np.log(cur_sp * (1.0 - cur_sp))
                    ac = np.log(rng.random(chains)) < (lpp - lp_cur + jac)
                    z_sp, cur_sp, lp_cur = np.where(ac, zp, z_sp), np.where(ac, spp, cur_sp), np.where(ac, lpp, lp_cur)
            if step_i >= burnin and ((step_i - burnin) % thinning) == 0:
                pi_chains[:, save_i] = cur_pi
                se_chains[:, save_i] = cur_se
                sp_chains[:, save_i] = cur_sp
                save_i += 1

    return {
        "prevalence": pi_chains,
        "sensitivity": se_chains,
        "specificity": sp_chains,
    }


@jasp.step(cache="always")
def _draw_posterior_samples_step(
    tp: float,
    fp: float,
    fn: float,
    tn: float,
    pos_tests: int,
    neg_tests: int,
    update_prevalence: bool,
    order_constraint: bool,
    a_pi0: float,
    b_pi0: float,
    a_se0: float,
    b_se0: float,
    a_sp0: float,
    b_sp0: float,
    n_samples: int,
    burnin: int,
    thinning: int,
    chains: int,
    seed: int,
) -> dict[str, np.ndarray]:
    return _draw_posterior_samples_impl(
        tp, fp, fn, tn,
        pos_tests, neg_tests, update_prevalence, order_constraint,
        a_pi0, b_pi0, a_se0, b_se0, a_sp0, b_sp0,
        n_samples, burnin, thinning, chains, seed,
    )


def _summarize_draws_table(
    chains_dict: dict[str, np.ndarray], ci_level: float
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """Summarize 18 binary classification metrics from `(chains, samples)` arrays."""
    derived = _compute_derived_metrics(
        chains_dict["prevalence"], chains_dict["sensitivity"], chains_dict["specificity"]
    )
    alpha = 1.0 - float(ci_level)
    summary_rows: list[dict[str, Any]] = []
    flat_draws: dict[str, np.ndarray] = {}

    for key, lbl, notat, interp in _STAT_META:
        mat = derived[key]
        flat = mat.ravel()
        flat_draws[key] = flat
        fin = flat[np.isfinite(flat)]
        if len(fin) == 0:
            mean_v = med_v = sd_v = lo_v = hi_v = rhat_v = ess_v = float("nan")
        else:
            mean_v = float(np.mean(fin))
            med_v = float(np.median(fin))
            sd_v = float(np.std(fin, ddof=1)) if len(fin) > 1 else 0.0
            lo_v = float(np.quantile(fin, alpha / 2.0))
            hi_v = float(np.quantile(fin, 1.0 - alpha / 2.0))
            rhat_v, ess_v = rank_rhat_and_ess(mat)
        summary_rows.append(
            {
                "variable": key,
                "statistic": lbl,
                "estimate": mean_v,
                "median": med_v,
                "sd": sd_v,
                "lowerCI": lo_v,
                "upperCI": hi_v,
                "rhat": rhat_v,
                "ssEff": ess_v,
                "notation": notat,
                "interpretation": interp,
            }
        )
    return summary_rows, flat_draws


_VARYING_THRESHOLD_KEYS = (
    "sensitivity",
    "specificity",
    "falsePositiveRate",
    "truePositive",
    "falsePositive",
    "positivePredictiveValue",
    "negativePredictiveValue",
)


def _compute_varying_threshold_draws_impl(
    marker_arr: np.ndarray,
    cond_arr: np.ndarray,
    threshold_main: float,
    pos_tests: int,
    neg_tests: int,
    update_prev: bool,
    order_constr: bool,
    a_pi0: float,
    b_pi0: float,
    a_se0: float,
    b_se0: float,
    a_sp0: float,
    b_sp0: float,
    n_samples: int,
    burnin: int,
    thinning: int,
    chains: int,
    seed: int,
) -> list[dict[str, Any]]:
    if len(marker_arr) < 50:
        thresholds = np.concatenate([marker_arr, [threshold_main]])
    else:
        qs = np.quantile(marker_arr, np.linspace(0.0, 1.0, 51))
        thresholds = np.concatenate([qs, [threshold_main]])
    thresholds = np.sort(np.unique(thresholds))

    rows: list[dict[str, Any]] = []
    for idx, th in enumerate(thresholds.tolist()):
        if (idx % 16) == 0:
            jasp.check_cancelled()
        test_pos = marker_arr >= th
        tp = float(np.sum(cond_arr & test_pos))
        fp = float(np.sum((~cond_arr) & test_pos))
        fn = float(np.sum(cond_arr & (~test_pos)))
        tn = float(np.sum((~cond_arr) & (~test_pos)))
        ch = _draw_posterior_samples_impl(
            tp, fp, fn, tn,
            pos_tests, neg_tests, update_prev, order_constr,
            a_pi0, b_pi0, a_se0, b_se0, a_sp0, b_sp0,
            n_samples, burnin, thinning, chains, seed + idx + 1,
        )
        der = _compute_derived_metrics(ch["prevalence"], ch["sensitivity"], ch["specificity"])
        metrics: dict[str, np.ndarray] = {}
        for k in _VARYING_THRESHOLD_KEYS:
            arr = der[k].ravel()
            metrics[k] = arr[np.isfinite(arr)]
        rows.append({"threshold": float(th), "metrics": metrics})
    return rows


@jasp.step(cache="always")
def _compute_varying_threshold_draws_step(
    marker_arr: np.ndarray,
    cond_arr: np.ndarray,
    threshold_main: float,
    pos_tests: int,
    neg_tests: int,
    update_prev: bool,
    order_constr: bool,
    a_pi0: float,
    b_pi0: float,
    a_se0: float,
    b_se0: float,
    a_sp0: float,
    b_sp0: float,
    n_samples: int,
    burnin: int,
    thinning: int,
    chains: int,
    seed: int,
) -> list[dict[str, Any]]:
    return _compute_varying_threshold_draws_impl(
        marker_arr,
        cond_arr,
        threshold_main,
        pos_tests,
        neg_tests,
        update_prev,
        order_constr,
        a_pi0,
        b_pi0,
        a_se0,
        b_se0,
        a_sp0,
        b_sp0,
        n_samples,
        burnin,
        thinning,
        chains,
        seed,
    )


def _summarize_varying_threshold_rows(
    draw_rows: list[dict[str, Any]], ci_level: float
) -> list[dict[str, float]]:
    alpha = 1.0 - float(ci_level)
    out: list[dict[str, float]] = []
    for item in draw_rows:
        row: dict[str, float] = {"threshold": float(item["threshold"])}
        metrics: dict[str, np.ndarray] = item["metrics"]
        for k in _VARYING_THRESHOLD_KEYS:
            fin = metrics[k]
            row[f"{k}_est"] = float(np.mean(fin)) if len(fin) else float("nan")
            row[f"{k}_lo"] = float(np.quantile(fin, alpha / 2.0)) if len(fin) else float("nan")
            row[f"{k}_hi"] = float(np.quantile(fin, 1.0 - alpha / 2.0)) if len(fin) else float("nan")
        out.append(row)
    return out


def _varying_threshold_parametric(prev: float, sens: float, spec: float) -> dict[str, np.ndarray]:
    th0 = float(stats.norm.ppf(spec))
    mean_pos = float(stats.norm.ppf(sens, loc=th0))
    se_list = [1.0]
    sp_list = [0.0]
    th_list = [float("-inf")]
    if math.isfinite(mean_pos):
        grid = np.linspace(float(stats.norm.ppf(0.01)), float(stats.norm.ppf(0.99, loc=mean_pos)), 101)
        se_list.extend(stats.norm.sf(grid, loc=mean_pos).tolist())
        sp_list.extend(stats.norm.cdf(grid, loc=0.0).tolist())
        th_list.extend(grid.tolist())
    se_list.append(0.0)
    sp_list.append(1.0)
    th_list.append(float("inf"))
    se_arr = np.asarray(se_list, dtype=np.float64)
    sp_arr = np.asarray(sp_list, dtype=np.float64)
    res = _compute_derived_metrics(prev, se_arr, sp_arr)
    res["threshold"] = np.asarray(th_list, dtype=np.float64)
    return res


def _outcome_color_scale(opts: LSBinaryClassificationOptions) -> alt.Scale:
    return alt.Scale(
        domain=["True positive", "False negative", "False positive", "True negative"],
        range=[
            opts.color_true_positive,
            opts.color_false_negative,
            opts.color_false_positive,
            opts.color_true_negative,
        ],
    )


def _extract_stat(summary_rows: list[dict[str, Any]], key: str, field: str = "estimate") -> float:
    for r in summary_rows:
        if r["variable"] == key:
            return float(r[field])
    return float("nan")


# ---------------------------------------------------------------------------
# All 12 Binary Classification Plots (theme-free Altair / jasp_graphs)
# ---------------------------------------------------------------------------

def _plot_prob_positive(
    summary_rows: list[dict[str, Any]],
    flat_draws: dict[str, np.ndarray] | None,
    opts: LSBinaryClassificationOptions,
) -> alt.Chart | alt.LayerChart:
    is_point = opts.input_type == "pointEstimates"
    if not is_point and opts.probability_positive_plot_entire_distribution and flat_draws is not None:
        # Box/interval distribution view per (result, test)
        rows = []
        mapping = [
            ("Negative", "Not tested", flat_draws["prevalence"]),
            ("Negative", "Tested", flat_draws["falseOmissionRate"]),
            ("Positive", "Not tested", flat_draws["prevalence"]),
            ("Positive", "Tested", flat_draws["positivePredictiveValue"]),
        ]
        tail = (1.0 - float(opts.ci_level)) / 2.0
        lo_lbl = f"{tail * 100:g}%"
        hi_lbl = f"{(1.0 - tail) * 100:g}%"
        for res_lbl, test_lbl, arr in mapping:
            fin = arr[np.isfinite(arr)]
            if len(fin) == 0:
                continue
            q_lo, q25, q50, q75, q_hi = np.quantile(fin, [tail, 0.25, 0.5, 0.75, 1.0 - tail]).tolist()
            rows.append(
                {
                    "result": res_lbl,
                    "test": test_lbl,
                    "q_lo": q_lo,
                    "q25": q25,
                    "q50": q50,
                    "q75": q75,
                    "q_hi": q_hi,
                    "mean": float(np.mean(fin)),
                }
            )
        df = pl.DataFrame(rows)
        x_enc = alt.X("result:N", title="Test Result")
        y_title = "P(Condition = positive)"
        col_enc = alt.Color("test:N", title=None, legend=alt.Legend(orient="bottom"))
        err = (
            alt.Chart(df)
            .mark_errorbar(ticks={"size": 10}, rule={"strokeWidth": 1.6})
            .encode(
                x=x_enc,
                xOffset=alt.XOffset("test:N"),
                y=alt.Y("q_lo:Q", title=y_title, scale=alt.Scale(domain=[0.0, 1.0])),
                y2="q_hi:Q",
                color=col_enc,
            )
        )
        iqr = (
            alt.Chart(df)
            .mark_bar(width=18, opacity=0.75)
            .encode(
                x=x_enc,
                xOffset=alt.XOffset("test:N"),
                y=alt.Y("q25:Q", title=y_title, scale=alt.Scale(domain=[0.0, 1.0])),
                y2="q75:Q",
                color=col_enc,
                tooltip=[
                    alt.Tooltip("result:N", title="Test Result"),
                    alt.Tooltip("test:N", title="Conditioning"),
                    alt.Tooltip("mean:Q", format=".3f", title="Mean"),
                    alt.Tooltip("q50:Q", format=".3f", title="Median"),
                    alt.Tooltip("q_lo:Q", format=".3f", title=lo_lbl),
                    alt.Tooltip("q_hi:Q", format=".3f", title=hi_lbl),
                ],
            )
        )
        med = (
            alt.Chart(df)
            .mark_point(filled=True, size=60)
            .encode(
                x=x_enc,
                xOffset=alt.XOffset("test:N"),
                y=alt.Y("q50:Q", title=y_title, scale=alt.Scale(domain=[0.0, 1.0])),
                color=col_enc,
            )
        )
        return (
            alt.layer(err, iqr, med)
            .resolve_scale(color="shared")
            .resolve_legend(color="shared")
            .properties(width=480, height=400)
        )

    pairs = [
        ("Negative", "Not tested", "prevalence"),
        ("Negative", "Tested", "falseOmissionRate"),
        ("Positive", "Not tested", "prevalence"),
        ("Positive", "Tested", "positivePredictiveValue"),
    ]
    rows = []
    for res_lbl, test_lbl, key in pairs:
        rows.append(
            {
                "result": res_lbl,
                "test": test_lbl,
                "mean": _extract_stat(summary_rows, key, "estimate"),
                "lower": _extract_stat(summary_rows, key, "lowerCI"),
                "upper": _extract_stat(summary_rows, key, "upperCI"),
            }
        )
    df = pl.DataFrame(rows)
    y_title = "P(Condition = positive)"
    x_enc = alt.X("result:N", title="Test Result")
    col_enc = alt.Color("test:N", title=None, legend=alt.Legend(orient="bottom"))

    bars = (
        alt.Chart(df)
        .mark_bar(opacity=0.85, strokeWidth=0.6)
        .encode(
            x=x_enc,
            xOffset=alt.XOffset("test:N"),
            y=alt.Y("mean:Q", title=y_title),
            color=col_enc,
            tooltip=[
                alt.Tooltip("result:N", title="Test Result"),
                alt.Tooltip("test:N", title="Conditioning"),
                alt.Tooltip("mean:Q", format=".4f", title="Estimate"),
            ],
        )
    )
    if is_point or not opts.ci:
        return bars.properties(width=480, height=400)

    err = (
        alt.Chart(df)
        .mark_errorbar(ticks={"size": 10}, rule={"strokeWidth": 1.6})
        .encode(
            x=x_enc,
            xOffset=alt.XOffset("test:N"),
            y=alt.Y("lower:Q", title=y_title),
            y2="upper:Q",
            color=col_enc,
        )
    )
    return (
        alt.layer(bars, err)
        .resolve_scale(color="shared")
        .resolve_legend(color="shared")
        .properties(width=480, height=400)
    )


def _plot_icon(summary_rows: list[dict[str, Any]], opts: LSBinaryClassificationOptions) -> alt.Chart:
    props = np.array(
        [
            _extract_stat(summary_rows, "falseNegative"),
            _extract_stat(summary_rows, "truePositive"),
            _extract_stat(summary_rows, "trueNegative"),
            _extract_stat(summary_rows, "falsePositive"),
        ],
        dtype=np.float64,
    )
    props = np.where(np.isfinite(props) & (props >= 0.0), props, 0.0)
    s = float(np.sum(props))
    if s > 0.0:
        props = props / s

    non_zero = props[props > 0.0]
    min_p = float(np.min(non_zero)) if len(non_zero) > 0 else 1.0
    side = 1000 if min_p < 1e-4 else (100 if min_p < 1e-2 else 10)
    n_pts = side * side
    counts = _round_preserve_sum(props, n_pts)
    labels_ordered = ["False negative", "True positive", "True negative", "False positive"]

    if side > 10:
        rect_rows: list[dict[str, Any]] = []
        cursor = 0
        for lbl, cnt in zip(labels_ordered, counts.tolist()):
            if cnt <= 0:
                continue
            start_i = cursor
            end_i = min(n_pts, cursor + int(cnt))
            cursor = end_i
            r0, c0 = divmod(start_i, side)
            r1, c1 = divmod(end_i - 1, side)
            c1_end = c1 + 1
            if r0 == r1:
                rect_rows.append({"x0": c0, "x1": c1_end, "y0": r0, "y1": r0 + 1, "outcome": lbl, "count": int(cnt)})
            else:
                if c0 > 0:
                    rect_rows.append({"x0": c0, "x1": side, "y0": r0, "y1": r0 + 1, "outcome": lbl, "count": int(cnt)})
                    r_full_s = r0 + 1
                else:
                    r_full_s = r0
                if c1_end < side:
                    r_full_e = r1
                    rect_rows.append({"x0": 0, "x1": c1_end, "y0": r1, "y1": r1 + 1, "outcome": lbl, "count": int(cnt)})
                else:
                    r_full_e = r1 + 1
                if r_full_e > r_full_s:
                    rect_rows.append({"x0": 0, "x1": side, "y0": r_full_s, "y1": r_full_e, "outcome": lbl, "count": int(cnt)})
        df_r = pl.DataFrame(rect_rows)
        return (
            alt.Chart(df_r)
            .mark_rect()
            .encode(
                x=alt.X("x0:Q", title=None, axis=None, scale=alt.Scale(domain=[0, side])),
                x2="x1:Q",
                y=alt.Y("y0:Q", title=None, axis=None, scale=alt.Scale(domain=[side, 0])),
                y2="y1:Q",
                color=alt.Color(
                    "outcome:N",
                    title=None,
                    scale=_outcome_color_scale(opts),
                    legend=alt.Legend(orient="bottom", columns=2),
                ),
                tooltip=[
                    alt.Tooltip("outcome:N", title="Outcome"),
                    alt.Tooltip("count:Q", title=f"Count (per {n_pts})"),
                ],
            )
            .properties(width=420, height=420)
        )

    outcomes: list[str] = []
    for lbl, cnt in zip(labels_ordered, counts.tolist()):
        outcomes.extend([lbl] * cnt)
    outcomes = outcomes[:n_pts]
    while len(outcomes) < n_pts:
        outcomes.append("True negative")

    xs: list[int] = []
    ys: list[int] = []
    for row in range(1, side + 1):
        cols = list(range(1, side + 1)) if (row % 2 == 1) else list(range(side, 0, -1))
        for col in cols:
            xs.append(col)
            ys.append(row)

    df = pl.DataFrame({"x": xs, "y": ys, "outcome": outcomes})
    return (
        alt.Chart(df)
        .mark_point(shape="square", filled=True, size=240)
        .encode(
            x=alt.X("x:O", title=None, axis=None),
            y=alt.Y("y:O", title=None, axis=None, sort="descending"),
            color=alt.Color(
                "outcome:N",
                title=None,
                scale=_outcome_color_scale(opts),
                legend=alt.Legend(orient="bottom", columns=2),
            ),
            tooltip=[alt.Tooltip("outcome:N", title="Outcome")],
        )
        .properties(width=420, height=420)
    )


def _plot_area(summary_rows: list[dict[str, Any]], opts: LSBinaryClassificationOptions) -> alt.LayerChart:
    prev = _extract_stat(summary_rows, "prevalence")
    sens = _extract_stat(summary_rows, "sensitivity")
    spec = _extract_stat(summary_rows, "specificity")
    rects = pl.DataFrame(
        [
            {"x0": 0.0, "x1": prev, "y0": 0.0, "y1": sens, "outcome": "True positive"},
            {"x0": 0.0, "x1": prev, "y0": sens, "y1": 1.0, "outcome": "False negative"},
            {"x0": prev, "x1": 1.0, "y0": 0.0, "y1": 1.0 - spec, "outcome": "False positive"},
            {"x0": prev, "x1": 1.0, "y0": 1.0 - spec, "y1": 1.0, "outcome": "True negative"},
        ]
    )
    x_enc = alt.X("x0:Q", title="Prevalence", scale=alt.Scale(domain=[0.0, 1.0]))
    y_enc = alt.Y("y0:Q", title="Sensitivity / (1 - Specificity)", scale=alt.Scale(domain=[0.0, 1.0]))
    area = (
        alt.Chart(rects)
        .mark_rect(opacity=0.82, strokeWidth=1.0)
        .encode(
            x=x_enc,
            x2="x1:Q",
            y=y_enc,
            y2="y1:Q",
            color=alt.Color(
                "outcome:N",
                title=None,
                scale=_outcome_color_scale(opts),
                legend=alt.Legend(orient="bottom", columns=2),
            ),
            tooltip=[alt.Tooltip("outcome:N", title="Outcome")],
        )
    )
    split_df = pl.DataFrame({"x": [prev]})
    v_line = alt.Chart(split_df).mark_rule(strokeDash=[5, 4], strokeWidth=1.5).encode(
        x=alt.X("x:Q", title="Prevalence", scale=alt.Scale(domain=[0.0, 1.0]))
    )
    return (
        alt.layer(area, v_line)
        .resolve_scale(color="shared")
        .resolve_legend(color="shared")
        .properties(width=440, height=420)
    )


def _plot_alluvial(summary_rows: list[dict[str, Any]], opts: LSBinaryClassificationOptions) -> alt.LayerChart:
    tp = _extract_stat(summary_rows, "truePositive")
    fn = _extract_stat(summary_rows, "falseNegative")
    fp = _extract_stat(summary_rows, "falsePositive")
    tn = _extract_stat(summary_rows, "trueNegative")

    # Left stack (Condition): [0, tn+fp] = Negative, [tn+fp, 1] = Positive
    # Right stack (Test): [0, tn+fn] = Negative, [tn+fn, 1] = Positive
    flows = [
        ("True negative", 0.0, tn, 0.0, tn),
        ("False positive", tn, tn + fp, tn + fn, tn + fn + fp),
        ("False negative", tn + fp, tn + fp + fn, tn, tn + fn),
        ("True positive", tn + fp + fn, 1.0, tn + fn + fp, 1.0),
    ]
    t = np.linspace(0.0, 1.0, 25)
    s = 0.5 * (1.0 - np.cos(math.pi * t))
    flow_rows: list[dict[str, Any]] = []
    for name, l0, l1, r0, r1 in flows:
        y_lo = l0 + (r0 - l0) * s
        y_hi = l1 + (r1 - l1) * s
        for tv, lo_v, hi_v in zip(t.tolist(), y_lo.tolist(), y_hi.tolist()):
            flow_rows.append({"x": tv, "y": lo_v, "y2": hi_v, "outcome": name})

    strata_rows = [
        {"x0": -0.08, "x1": 0.0, "y0": 0.0, "y1": tn + fp, "label": "Condition: Negative"},
        {"x0": -0.08, "x1": 0.0, "y0": tn + fp, "y1": 1.0, "label": "Condition: Positive"},
        {"x0": 1.0, "x1": 1.08, "y0": 0.0, "y1": tn + fn, "label": "Test: Negative"},
        {"x0": 1.0, "x1": 1.08, "y0": tn + fn, "y1": 1.0, "label": "Test: Positive"},
    ]

    x_enc = alt.X("x:Q", title="Condition → Test", scale=alt.Scale(domain=[-0.1, 1.1]), axis=alt.Axis(values=[0.0, 1.0], labels=False))
    y_enc = alt.Y("y:Q", title="Proportion of Population", scale=alt.Scale(domain=[0.0, 1.0]))

    ribbons = (
        alt.Chart(pl.DataFrame(flow_rows))
        .mark_area(opacity=0.72)
        .encode(
            x=x_enc,
            y=y_enc,
            y2="y2:Q",
            color=alt.Color(
                "outcome:N",
                title=None,
                scale=_outcome_color_scale(opts),
                legend=alt.Legend(orient="bottom", columns=2),
            ),
            tooltip=[alt.Tooltip("outcome:N", title="Outcome")],
        )
    )
    strata = (
        alt.Chart(pl.DataFrame(strata_rows))
        .mark_rect(opacity=0.35, strokeWidth=1.0)
        .encode(
            x=alt.X("x0:Q", title="Condition → Test", scale=alt.Scale(domain=[-0.1, 1.1])),
            x2="x1:Q",
            y=alt.Y("y0:Q", title="Proportion of Population", scale=alt.Scale(domain=[0.0, 1.0])),
            y2="y1:Q",
            tooltip=[alt.Tooltip("label:N", title="Stratum")],
        )
    )
    return (
        alt.layer(ribbons, strata)
        .resolve_scale(color="shared")
        .resolve_legend(color="shared")
        .properties(width=460, height=400)
    )


def _plot_signal_detection(
    summary_rows: list[dict[str, Any]],
    data_records: dict[str, Any] | None,
    opts: LSBinaryClassificationOptions,
) -> alt.LayerChart:
    if opts.input_type == "data" and data_records is not None:
        m_arr = data_records["marker"]
        c_arr = data_records["condition"]
        t_arr = data_records["test"]
        th = float(data_records["threshold"])
        _, edges = np.histogram(m_arr, bins="auto")
        rows: list[dict[str, Any]] = []
        groups = [
            ("True positive", m_arr[c_arr & t_arr]),
            ("False negative", m_arr[c_arr & (~t_arr)]),
            ("False positive", m_arr[(~c_arr) & t_arr]),
            ("True negative", m_arr[(~c_arr) & (~t_arr)]),
        ]
        for gname, gvals in groups:
            cnts, _ = np.histogram(gvals, bins=edges)
            for b0, b1, c in zip(edges[:-1].tolist(), edges[1:].tolist(), cnts.tolist()):
                if c > 0:
                    rows.append({"bin_start": b0, "bin_end": b1, "count": int(c), "outcome": gname})
        df = pl.DataFrame(rows)
        bars = (
            alt.Chart(df)
            .mark_bar(opacity=0.55)
            .encode(
                x=alt.X("bin_start:Q", bin=alt.Bin(binned=True), title="Marker"),
                x2="bin_end:Q",
                y=alt.Y("count:Q", title="Count", stack=None),
                color=alt.Color(
                    "outcome:N",
                    title=None,
                    scale=_outcome_color_scale(opts),
                    legend=alt.Legend(orient="bottom", columns=2),
                ),
                tooltip=[
                    alt.Tooltip("outcome:N", title="Outcome"),
                    alt.Tooltip("bin_start:Q", format=".2f", title="Bin Start"),
                    alt.Tooltip("bin_end:Q", format=".2f", title="Bin End"),
                    alt.Tooltip("count:Q", title="Count"),
                ],
            )
        )
        v_rule = (
            alt.Chart(pl.DataFrame({"x": [th]}))
            .mark_rule(strokeDash=[5, 4], strokeWidth=2.0)
            .encode(x=alt.X("x:Q", title="Marker"))
        )
        return (
            alt.layer(bars, v_rule)
            .resolve_scale(color="shared")
            .resolve_legend(color="shared")
            .properties(width=480, height=400)
        )

    prev = _extract_stat(summary_rows, "prevalence")
    sens = _extract_stat(summary_rows, "sensitivity")
    spec = _extract_stat(summary_rows, "specificity")
    th = float(stats.norm.ppf(spec))
    mean_pos = float(stats.norm.ppf(sens, loc=th))
    x_lo = min(float(stats.norm.ppf(0.001, loc=0.0)), float(stats.norm.ppf(0.001, loc=mean_pos)))
    x_hi = max(float(stats.norm.ppf(0.999, loc=0.0)), float(stats.norm.ppf(0.999, loc=mean_pos)))
    grid = np.linspace(x_lo, x_hi, 200)
    y_neg = (1.0 - prev) * stats.norm.pdf(grid, loc=0.0, scale=1.0)
    y_pos = prev * stats.norm.pdf(grid, loc=mean_pos, scale=1.0)

    def _seg_rows(g_x: np.ndarray, g_y: np.ndarray, outcome: str) -> list[dict[str, Any]]:
        return [{"x": float(xv), "y": float(yv), "y0": 0.0, "outcome": outcome} for xv, yv in zip(g_x, g_y)]

    m_le = grid <= th
    m_ge = grid >= th
    area_rows = (
        _seg_rows(grid[m_le], y_neg[m_le], "True negative")
        + _seg_rows(grid[m_ge], y_neg[m_ge], "False positive")
        + _seg_rows(grid[m_le], y_pos[m_le], "False negative")
        + _seg_rows(grid[m_ge], y_pos[m_ge], "True positive")
    )
    x_enc = alt.X("x:Q", title="Marker", scale=alt.Scale(domain=[x_lo, x_hi]))
    y_enc = alt.Y("y:Q", title="Density")
    areas = (
        alt.Chart(pl.DataFrame(area_rows))
        .mark_area(opacity=0.65, clip=True)
        .encode(
            x=x_enc,
            y=y_enc,
            y2="y0:Q",
            color=alt.Color(
                "outcome:N",
                title=None,
                scale=_outcome_color_scale(opts),
                legend=alt.Legend(orient="bottom", columns=2),
            ),
            tooltip=[
                alt.Tooltip("outcome:N", title="Outcome"),
                alt.Tooltip("x:Q", format=".3f", title="Marker"),
                alt.Tooltip("y:Q", format=".4f", title="Density"),
            ],
        )
    )
    line_df = pl.DataFrame(
        {
            "x": np.concatenate([grid, grid]).tolist(),
            "y": np.concatenate([y_neg, y_pos]).tolist(),
            "dist": ["Negative"] * len(grid) + ["Positive"] * len(grid),
        }
    )
    curves = (
        alt.Chart(line_df)
        .mark_line(strokeWidth=1.8, clip=True)
        .encode(
            x=x_enc,
            y=y_enc,
            detail="dist:N",
            tooltip=[
                alt.Tooltip("dist:N", title="Distribution"),
                alt.Tooltip("x:Q", format=".3f", title="Marker"),
                alt.Tooltip("y:Q", format=".4f", title="Density"),
            ],
        )
    )
    v_rule = alt.Chart(pl.DataFrame({"x": [th]})).mark_rule(strokeDash=[5, 4], strokeWidth=2.0).encode(x=x_enc)
    return (
        alt.layer(areas, curves, v_rule)
        .resolve_scale(color="shared")
        .resolve_legend(color="shared")
        .properties(width=480, height=400)
    )


def _plot_roc(
    summary_rows: list[dict[str, Any]],
    flat_draws: dict[str, np.ndarray] | None,
    thresh_rows: list[dict[str, float]] | None,
    opts: LSBinaryClassificationOptions,
) -> alt.LayerChart:
    x_enc = alt.X("x:Q", title="False Positive Rate (1-Specificity)", scale=alt.Scale(domain=[0.0, 1.0]))
    y_enc = alt.Y("y:Q", title="True Positive Rate (Sensitivity)", scale=alt.Scale(domain=[0.0, 1.0]))
    if opts.input_type == "data" and thresh_rows is not None:
        rev_rows = sorted(thresh_rows, key=lambda r: r["threshold"], reverse=True)
        fprs = [0.0] + [r["falsePositiveRate_est"] for r in rev_rows] + [1.0]
        tprs = [0.0] + [r["sensitivity_est"] for r in rev_rows] + [1.0]
        diag_df = pl.DataFrame({"x": [0.0, 1.0], "y": [0.0, 1.0]})
        curve_df = pl.DataFrame({"x": fprs, "y": tprs, "order": list(range(len(fprs)))})
        layers: list[alt.Chart] = [
            alt.Chart(diag_df).mark_line(strokeDash=[5, 4], opacity=0.65).encode(x=x_enc, y=y_enc),
            alt.Chart(curve_df)
            .mark_line(interpolate="step-after", strokeWidth=2.0, clip=True)
            .encode(
                x=x_enc,
                y=y_enc,
                order=alt.Order("order:Q"),
                tooltip=[
                    alt.Tooltip("x:Q", format=".3f", title="False Positive Rate"),
                    alt.Tooltip("y:Q", format=".3f", title="Sensitivity"),
                ],
            ),
        ]
    else:
        sens = _extract_stat(summary_rows, "sensitivity")
        spec = _extract_stat(summary_rows, "specificity")
        curve = _varying_threshold_parametric(0.5, sens, spec)
        fprs = curve["falsePositiveRate"].tolist()
        tprs = curve["sensitivity"].tolist()
        base = jg.roc_curve(
            fprs,
            tprs,
            x_label="False Positive Rate (1-Specificity)",
            y_label="True Positive Rate (Sensitivity)",
            width=460,
            height=400,
        )
        layers = list(base.layer)

    if opts.input_type != "pointEstimates" and opts.ci and flat_draws is not None:
        fpr_d = flat_draws["falsePositiveRate"]
        tpr_d = flat_draws["sensitivity"]
        fin = np.isfinite(fpr_d) & np.isfinite(tpr_d)
        fpr_f, tpr_f = fpr_d[fin], tpr_d[fin]
        if len(fpr_f) >= 20 and np.std(fpr_f) > 1e-6 and np.std(tpr_f) > 1e-6:
            if len(fpr_f) > 4000:
                step = len(fpr_f) // 4000
                fpr_sub, tpr_sub = fpr_f[::step], tpr_f[::step]
            else:
                fpr_sub, tpr_sub = fpr_f, tpr_f
            try:
                kde = stats.gaussian_kde(np.vstack([fpr_sub, tpr_sub]))
                n_grid = 48
                edges = np.linspace(0.0, 1.0, n_grid + 1)
                mids = 0.5 * (edges[:-1] + edges[1:])
                gx, gy = np.meshgrid(mids, mids)
                dens = kde(np.vstack([gx.ravel(), gy.ravel()])).reshape(n_grid, n_grid)
                flat_d = dens.ravel()
                d_sum = float(np.sum(flat_d))
                if d_sum > 0.0:
                    order = np.argsort(-flat_d, kind="mergesort")
                    cum = np.cumsum(flat_d[order] / d_sum)
                    cut_i = min(int(np.searchsorted(cum, float(opts.ci_level), side="left")), len(order) - 1)
                    lvl = float(flat_d[order[cut_i]])
                    kde_rows: list[dict[str, float]] = []
                    for r_i in range(n_grid):
                        for c_j in range(n_grid):
                            if dens[r_i, c_j] >= lvl:
                                kde_rows.append(
                                    {
                                        "x0": float(edges[c_j]),
                                        "x1": float(edges[c_j + 1]),
                                        "y0": float(edges[r_i]),
                                        "y1": float(edges[r_i + 1]),
                                    }
                                )
                    if kde_rows:
                        layers.insert(
                            0,
                            alt.Chart(pl.DataFrame(kde_rows))
                            .mark_rect(opacity=0.22)
                            .encode(x="x0:Q", x2="x1:Q", y="y0:Q", y2="y1:Q"),
                        )
            except Exception:
                pass

    if opts.input_type != "pointEstimates" and opts.roc_plot_posterior_realizations and flat_draws is not None:
        n_real = min(opts.roc_plot_posterior_realizations_number, len(flat_draws["sensitivity"]))
        if n_real > 0:
            r_rows: list[dict[str, Any]] = []
            for idx in range(n_real):
                c_i = _varying_threshold_parametric(
                    0.5, float(flat_draws["sensitivity"][idx]), float(flat_draws["specificity"][idx])
                )
                for step_j, (fv, tv) in enumerate(zip(c_i["falsePositiveRate"].tolist(), c_i["sensitivity"].tolist())):
                    if math.isfinite(fv) and math.isfinite(tv):
                        r_rows.append({"x": fv, "y": tv, "run": idx, "order": step_j})
            if r_rows:
                layers.insert(
                    1,
                    alt.Chart(pl.DataFrame(r_rows))
                    .mark_line(opacity=0.06, strokeWidth=1.0)
                    .encode(
                        x=x_enc,
                        y=y_enc,
                        detail="run:N",
                        order=alt.Order("order:Q"),
                    ),
                )

    pt_df = pl.DataFrame(
        [
            {
                "x": _extract_stat(summary_rows, "falsePositiveRate"),
                "y": _extract_stat(summary_rows, "sensitivity"),
            }
        ]
    )
    layers.append(
        alt.Chart(pt_df)
        .mark_point(filled=True, size=110)
        .encode(
            x=x_enc,
            y=y_enc,
            tooltip=[
                alt.Tooltip("x:Q", format=".3f", title="False Positive Rate"),
                alt.Tooltip("y:Q", format=".3f", title="Sensitivity"),
            ],
        )
    )
    return alt.layer(*layers).properties(width=460, height=400)


def _plot_toc(
    summary_rows: list[dict[str, Any]],
    thresh_rows: list[dict[str, float]] | None,
    opts: LSBinaryClassificationOptions,
) -> alt.LayerChart:
    prev = _extract_stat(summary_rows, "prevalence")
    if opts.input_type == "data" and thresh_rows is not None:
        rev_rows = sorted(thresh_rows, key=lambda r: r["threshold"], reverse=True)
        tps = [0.0] + [r["truePositive_est"] for r in rev_rows] + [prev]
        fps = [0.0] + [r["falsePositive_est"] for r in rev_rows] + [1.0 - prev]
    else:
        sens = _extract_stat(summary_rows, "sensitivity")
        spec = _extract_stat(summary_rows, "specificity")
        curve = _varying_threshold_parametric(prev, sens, spec)
        tps = curve["truePositive"].tolist()
        fps = curve["falsePositive"].tolist()

    x_enc = alt.X("x:Q", title="True positives + False positives", scale=alt.Scale(domain=[0.0, 1.0]))
    y_enc = alt.Y("y:Q", title="True positives", scale=alt.Scale(domain=[0.0, max(prev, 1e-3)]))

    box_df = pl.DataFrame(
        {"x": [0.0, prev, 1.0, 1.0 - prev, 0.0], "y": [0.0, prev, prev, 0.0, 0.0], "order": [0, 1, 2, 3, 4]}
    )
    diag_df = pl.DataFrame({"x": [0.0, 1.0], "y": [0.0, prev]})
    curve_df = pl.DataFrame(
        {"x": [tp + fp for tp, fp in zip(tps, fps)], "y": tps, "order": list(range(len(tps)))}
    )
    pt_df = pl.DataFrame(
        [{"x": _extract_stat(summary_rows, "truePositive") + _extract_stat(summary_rows, "falsePositive"), "y": _extract_stat(summary_rows, "truePositive")}]
    )

    return (
        alt.layer(
            alt.Chart(box_df).mark_line(strokeDash=[5, 4], opacity=0.65).encode(x=x_enc, y=y_enc, order=alt.Order("order:Q")),
            alt.Chart(diag_df).mark_line(strokeDash=[5, 4], opacity=0.65).encode(x=x_enc, y=y_enc),
            alt.Chart(curve_df)
            .mark_line(strokeWidth=2.0, clip=True)
            .encode(
                x=x_enc,
                y=y_enc,
                order=alt.Order("order:Q"),
                tooltip=[
                    alt.Tooltip("x:Q", format=".3f", title="TP + FP"),
                    alt.Tooltip("y:Q", format=".3f", title="True positives"),
                ],
            ),
            alt.Chart(pt_df)
            .mark_point(filled=True, size=110)
            .encode(
                x=x_enc,
                y=y_enc,
                tooltip=[
                    alt.Tooltip("x:Q", format=".3f", title="TP + FP"),
                    alt.Tooltip("y:Q", format=".3f", title="True positives"),
                ],
            ),
        )
        .properties(width=460, height=400)
    )


def _plot_pr(
    summary_rows: list[dict[str, Any]],
    flat_draws: dict[str, np.ndarray] | None,
    thresh_rows: list[dict[str, float]] | None,
    opts: LSBinaryClassificationOptions,
) -> alt.LayerChart:
    prev = _extract_stat(summary_rows, "prevalence")
    if opts.input_type == "data" and thresh_rows is not None:
        rev_rows = sorted(thresh_rows, key=lambda r: r["threshold"], reverse=True)
        rec = [0.0] + [r["sensitivity_est"] for r in rev_rows] + [1.0]
        prec = [1.0] + [r["positivePredictiveValue_est"] for r in rev_rows] + [prev]
    else:
        sens = _extract_stat(summary_rows, "sensitivity")
        spec = _extract_stat(summary_rows, "specificity")
        curve = _varying_threshold_parametric(prev, sens, spec)
        rec = list(reversed(curve["sensitivity"].tolist())) + [1.0]
        prec = list(reversed(curve["positivePredictiveValue"].tolist())) + [prev]
        rec = [0.0] + rec
        prec = [1.0] + prec

    rows = [
        {"x": r, "y": p, "order": idx}
        for idx, (r, p) in enumerate(zip(rec, prec))
        if math.isfinite(r) and math.isfinite(p)
    ]
    x_enc = alt.X("x:Q", title="Sensitivity (Recall)", scale=alt.Scale(domain=[0.0, 1.0]))
    y_enc = alt.Y("y:Q", title="Positive Predictive Value (Precision)", scale=alt.Scale(domain=[0.0, 1.0]))

    layers: list[alt.Chart] = [
        alt.Chart(pl.DataFrame({"y": [prev]})).mark_rule(strokeDash=[5, 4], opacity=0.65).encode(y=y_enc)
    ]
    if opts.input_type != "pointEstimates" and opts.pr_plot_posterior_realizations and flat_draws is not None:
        n_real = min(opts.pr_plot_posterior_realizations_number, len(flat_draws["sensitivity"]))
        if n_real > 0:
            r_rows: list[dict[str, Any]] = []
            for idx in range(n_real):
                c_i = _varying_threshold_parametric(
                    float(flat_draws["prevalence"][idx]),
                    float(flat_draws["sensitivity"][idx]),
                    float(flat_draws["specificity"][idx]),
                )
                for step_j, (rv, pv) in enumerate(
                    zip(c_i["sensitivity"].tolist(), c_i["positivePredictiveValue"].tolist())
                ):
                    if math.isfinite(rv) and math.isfinite(pv):
                        r_rows.append({"x": rv, "y": pv, "run": idx, "order": step_j})
            if r_rows:
                layers.append(
                    alt.Chart(pl.DataFrame(r_rows))
                    .mark_line(opacity=0.06, strokeWidth=1.0)
                    .encode(x=x_enc, y=y_enc, detail="run:N", order=alt.Order("order:Q"))
                )
    layers.append(
        alt.Chart(pl.DataFrame(rows))
        .mark_line(strokeWidth=2.0, clip=True)
        .encode(
            x=x_enc,
            y=y_enc,
            order=alt.Order("order:Q"),
            tooltip=[
                alt.Tooltip("x:Q", format=".3f", title="Sensitivity (Recall)"),
                alt.Tooltip("y:Q", format=".3f", title="PPV (Precision)"),
            ],
        )
    )
    pt_df = pl.DataFrame(
        [{"x": _extract_stat(summary_rows, "sensitivity"), "y": _extract_stat(summary_rows, "positivePredictiveValue")}]
    )
    layers.append(
        alt.Chart(pt_df)
        .mark_point(filled=True, size=110)
        .encode(
            x=x_enc,
            y=y_enc,
            tooltip=[
                alt.Tooltip("x:Q", format=".3f", title="Sensitivity (Recall)"),
                alt.Tooltip("y:Q", format=".3f", title="PPV (Precision)"),
            ],
        )
    )
    return alt.layer(*layers).properties(width=460, height=400)


def _plot_curves_with_ci(
    df_lines: pl.DataFrame,
    df_ribbons: pl.DataFrame | None,
    th_point: float,
    pts_y: Sequence[float],
    *,
    x_label: str,
    y_label: str,
    series_title: str,
    show_ci: bool,
) -> alt.LayerChart:
    x_enc = alt.X("x:Q", title=x_label, scale=alt.Scale(zero=False))
    y_enc = alt.Y("y:Q", title=y_label, scale=alt.Scale(domain=[0.0, 1.0]))
    col_enc = alt.Color("series:N", title=series_title, legend=alt.Legend(orient="bottom"))

    layers: list[alt.Chart] = [
        alt.Chart(pl.DataFrame({"x": [th_point]})).mark_rule(strokeDash=[5, 4], strokeWidth=1.5).encode(x=x_enc)
    ]
    if show_ci and df_ribbons is not None and df_ribbons.height > 0:
        layers.append(
            alt.Chart(df_ribbons)
            .mark_area(opacity=0.25, clip=True)
            .encode(
                x=x_enc,
                y=alt.Y("lo:Q", title=y_label, scale=alt.Scale(domain=[0.0, 1.0])),
                y2="hi:Q",
                color=col_enc,
                tooltip=[
                    alt.Tooltip("series:N", title=series_title),
                    alt.Tooltip("x:Q", format=".3f", title=x_label),
                    alt.Tooltip("lo:Q", format=".3f", title="Lower CI"),
                    alt.Tooltip("hi:Q", format=".3f", title="Upper CI"),
                ],
            )
        )
    layers.append(
        alt.Chart(df_lines)
        .mark_line(strokeWidth=2.0, clip=True)
        .encode(
            x=x_enc,
            y=y_enc,
            color=col_enc,
            tooltip=[
                alt.Tooltip("series:N", title=series_title),
                alt.Tooltip("x:Q", format=".3f", title=x_label),
                alt.Tooltip("y:Q", format=".3f", title=y_label),
            ],
        )
    )
    pt_rows = [{"x": th_point, "y": float(yv)} for yv in pts_y if math.isfinite(yv)]
    if pt_rows:
        layers.append(
            alt.Chart(pl.DataFrame(pt_rows))
            .mark_point(filled=True, size=100)
            .encode(
                x=x_enc,
                y=y_enc,
                tooltip=[
                    alt.Tooltip("x:Q", format=".3f", title=x_label),
                    alt.Tooltip("y:Q", format=".3f", title=y_label),
                ],
            )
        )
    return (
        alt.layer(*layers)
        .resolve_scale(color="shared")
        .resolve_legend(color="shared")
        .properties(width=480, height=400)
    )


def _plot_test_characteristics(
    summary_rows: list[dict[str, Any]],
    flat_draws: dict[str, np.ndarray] | None,
    thresh_rows: list[dict[str, float]] | None,
    opts: LSBinaryClassificationOptions,
) -> alt.LayerChart:
    if opts.input_type == "data" and thresh_rows is not None:
        l_rows: list[dict[str, Any]] = []
        r_rows: list[dict[str, Any]] = []
        for r in thresh_rows:
            th = r["threshold"]
            for k, lbl in (("sensitivity", "Sensitivity"), ("specificity", "Specificity")):
                l_rows.append({"x": th, "y": r[f"{k}_est"], "series": lbl})
                r_rows.append({"x": th, "lo": r[f"{k}_lo"], "hi": r[f"{k}_hi"], "series": lbl})
        return _plot_curves_with_ci(
            pl.DataFrame(l_rows),
            pl.DataFrame(r_rows),
            parse_formula_num(opts.threshold, 0.0, "threshold"),
            [_extract_stat(summary_rows, "sensitivity"), _extract_stat(summary_rows, "specificity")],
            x_label="Test Threshold",
            y_label="Probability",
            series_title="Characteristic",
            show_ci=opts.ci,
        )

    if opts.input_type == "pointEstimates":
        sens = _extract_stat(summary_rows, "sensitivity")
        spec = _extract_stat(summary_rows, "specificity")
        th = float(stats.norm.ppf(spec))
        mean_pos = float(stats.norm.ppf(sens, loc=th))
        grid = np.linspace(float(stats.norm.ppf(0.01)), float(stats.norm.ppf(0.99, loc=mean_pos)), 101)
        tpr = stats.norm.sf(grid, loc=mean_pos)
        tnr = stats.norm.cdf(grid, loc=0.0)
        l_rows = (
            [{"x": float(x), "y": float(y), "series": "Sensitivity"} for x, y in zip(grid, tpr)]
            + [{"x": float(x), "y": float(y), "series": "Specificity"} for x, y in zip(grid, tnr)]
        )
        return _plot_curves_with_ci(
            pl.DataFrame(l_rows),
            None,
            th,
            [sens, spec],
            x_label="Test Threshold",
            y_label="Probability",
            series_title="Characteristic",
            show_ci=False,
        )

    assert flat_draws is not None
    alpha = 1.0 - float(opts.ci_level)
    th_post = stats.norm.ppf(np.clip(flat_draws["specificity"], 1e-6, 1.0 - 1e-6))
    mp_post = stats.norm.ppf(np.clip(flat_draws["sensitivity"], 1e-6, 1.0 - 1e-6), loc=th_post)
    th_lo = float(np.mean(stats.norm.ppf(0.01)))
    th_hi = float(np.nanmean(stats.norm.ppf(0.99, loc=mp_post)))
    grid = np.linspace(min(th_lo, th_hi - 0.5), max(th_hi, th_lo + 0.5), 101)
    tpr_mat = stats.norm.sf(grid[:, None], loc=mp_post[None, :])
    tnr_mat = stats.norm.cdf(grid[:, None], loc=0.0)
    l_rows = []
    r_rows = []
    for i, xv in enumerate(grid.tolist()):
        for mat, lbl in ((tpr_mat[i], "Sensitivity"), (np.broadcast_to(tnr_mat[i], mp_post.shape), "Specificity")):
            l_rows.append({"x": xv, "y": float(np.nanmean(mat)), "series": lbl})
            r_rows.append({"x": xv, "lo": float(np.nanquantile(mat, alpha / 2.0)), "hi": float(np.nanquantile(mat, 1.0 - alpha / 2.0)), "series": lbl})
    return _plot_curves_with_ci(
        pl.DataFrame(l_rows),
        pl.DataFrame(r_rows),
        float(np.nanmean(th_post)),
        [_extract_stat(summary_rows, "sensitivity"), _extract_stat(summary_rows, "specificity")],
        x_label="Test Threshold",
        y_label="Probability",
        series_title="Characteristic",
        show_ci=opts.ci,
    )


def _plot_ppv_npv_by_threshold(
    summary_rows: list[dict[str, Any]],
    flat_draws: dict[str, np.ndarray] | None,
    thresh_rows: list[dict[str, float]] | None,
    opts: LSBinaryClassificationOptions,
) -> alt.LayerChart:
    if opts.input_type == "data" and thresh_rows is not None:
        l_rows = []
        r_rows = []
        for r in thresh_rows:
            th = r["threshold"]
            for k, lbl in (("positivePredictiveValue", "Positive"), ("negativePredictiveValue", "Negative")):
                l_rows.append({"x": th, "y": r[f"{k}_est"], "series": lbl})
                r_rows.append({"x": th, "lo": r[f"{k}_lo"], "hi": r[f"{k}_hi"], "series": lbl})
        return _plot_curves_with_ci(
            pl.DataFrame(l_rows),
            pl.DataFrame(r_rows),
            parse_formula_num(opts.threshold, 0.0, "threshold"),
            [_extract_stat(summary_rows, "positivePredictiveValue"), _extract_stat(summary_rows, "negativePredictiveValue")],
            x_label="Test Threshold",
            y_label="Predictive Value",
            series_title="Predictive Value",
            show_ci=opts.ci,
        )

    if opts.input_type == "pointEstimates":
        prev = _extract_stat(summary_rows, "prevalence")
        sens = _extract_stat(summary_rows, "sensitivity")
        spec = _extract_stat(summary_rows, "specificity")
        th = float(stats.norm.ppf(spec))
        mean_pos = float(stats.norm.ppf(sens, loc=th))
        grid = np.linspace(float(stats.norm.ppf(0.01)), float(stats.norm.ppf(0.99, loc=mean_pos)), 101)
        der = _compute_derived_metrics(prev, stats.norm.sf(grid, loc=mean_pos), stats.norm.cdf(grid, loc=0.0))
        l_rows = (
            [{"x": float(x), "y": float(y), "series": "Positive"} for x, y in zip(grid, der["positivePredictiveValue"]) if math.isfinite(y)]
            + [{"x": float(x), "y": float(y), "series": "Negative"} for x, y in zip(grid, der["negativePredictiveValue"]) if math.isfinite(y)]
        )
        return _plot_curves_with_ci(
            pl.DataFrame(l_rows),
            None,
            th,
            [_extract_stat(summary_rows, "positivePredictiveValue"), _extract_stat(summary_rows, "negativePredictiveValue")],
            x_label="Test Threshold",
            y_label="Predictive Value",
            series_title="Predictive Value",
            show_ci=False,
        )

    assert flat_draws is not None
    alpha = 1.0 - float(opts.ci_level)
    th_post = stats.norm.ppf(np.clip(flat_draws["specificity"], 1e-6, 1.0 - 1e-6))
    mp_post = stats.norm.ppf(np.clip(flat_draws["sensitivity"], 1e-6, 1.0 - 1e-6), loc=th_post)
    grid = np.linspace(float(stats.norm.ppf(0.01)), float(np.nanmean(stats.norm.ppf(0.99, loc=mp_post))), 101)
    l_rows = []
    r_rows = []
    for xv in grid.tolist():
        der = _compute_derived_metrics(
            flat_draws["prevalence"],
            stats.norm.sf(xv, loc=mp_post),
            np.full_like(mp_post, stats.norm.cdf(xv, loc=0.0)),
        )
        for k, lbl in (("positivePredictiveValue", "Positive"), ("negativePredictiveValue", "Negative")):
            arr = der[k]
            fin = arr[np.isfinite(arr)]
            if len(fin) > 0:
                l_rows.append({"x": xv, "y": float(np.mean(fin)), "series": lbl})
                r_rows.append({"x": xv, "lo": float(np.quantile(fin, alpha / 2.0)), "hi": float(np.quantile(fin, 1.0 - alpha / 2.0)), "series": lbl})
    return _plot_curves_with_ci(
        pl.DataFrame(l_rows),
        pl.DataFrame(r_rows),
        float(np.nanmean(th_post)),
        [_extract_stat(summary_rows, "positivePredictiveValue"), _extract_stat(summary_rows, "negativePredictiveValue")],
        x_label="Test Threshold",
        y_label="Predictive Value",
        series_title="Predictive Value",
        show_ci=opts.ci,
    )


def _plot_ppv_npv_by_prevalence(
    summary_rows: list[dict[str, Any]],
    flat_draws: dict[str, np.ndarray] | None,
    opts: LSBinaryClassificationOptions,
) -> alt.LayerChart:
    p_grid = np.linspace(0.0, 1.0, 101)
    if opts.input_type == "pointEstimates":
        prev = _extract_stat(summary_rows, "prevalence")
        sens = _extract_stat(summary_rows, "sensitivity")
        spec = _extract_stat(summary_rows, "specificity")
        der = _compute_derived_metrics(p_grid, sens, spec)
        l_rows = (
            [{"x": float(x), "y": float(y), "series": "Positive"} for x, y in zip(p_grid, der["positivePredictiveValue"]) if math.isfinite(y)]
            + [{"x": float(x), "y": float(y), "series": "Negative"} for x, y in zip(p_grid, der["negativePredictiveValue"]) if math.isfinite(y)]
        )
        return _plot_curves_with_ci(
            pl.DataFrame(l_rows),
            None,
            prev,
            [_extract_stat(summary_rows, "positivePredictiveValue"), _extract_stat(summary_rows, "negativePredictiveValue")],
            x_label="Prevalence",
            y_label="Predictive Value",
            series_title="Predictive Value",
            show_ci=False,
        )

    assert flat_draws is not None
    alpha = 1.0 - float(opts.ci_level)
    se_draws = flat_draws["sensitivity"]
    sp_draws = flat_draws["specificity"]
    l_rows = []
    r_rows = []
    for pv in p_grid.tolist():
        der = _compute_derived_metrics(pv, se_draws, sp_draws)
        for k, lbl in (("positivePredictiveValue", "Positive"), ("negativePredictiveValue", "Negative")):
            arr = der[k]
            fin = arr[np.isfinite(arr)]
            if len(fin) > 0:
                l_rows.append({"x": pv, "y": float(np.mean(fin)), "series": lbl})
                r_rows.append({"x": pv, "lo": float(np.quantile(fin, alpha / 2.0)), "hi": float(np.quantile(fin, 1.0 - alpha / 2.0)), "series": lbl})
    return _plot_curves_with_ci(
        pl.DataFrame(l_rows),
        pl.DataFrame(r_rows),
        _extract_stat(summary_rows, "prevalence"),
        [],
        x_label="Prevalence",
        y_label="Predictive Value",
        series_title="Predictive Value",
        show_ci=opts.ci,
    )


def _plot_estimates(
    summary_rows: list[dict[str, Any]],
    flat_draws: dict[str, np.ndarray] | None,
    opts: LSBinaryClassificationOptions,
) -> alt.LayerChart | alt.Chart | alt.VConcatChart:
    checks = [
        ("prevalence", opts.estimates_plot_prevalence),
        ("sensitivity", opts.estimates_plot_sensitivity),
        ("specificity", opts.estimates_plot_specificity),
        ("truePositive", opts.estimates_plot_true_positive),
        ("falsePositive", opts.estimates_plot_false_positive),
        ("trueNegative", opts.estimates_plot_true_negative),
        ("falseNegative", opts.estimates_plot_false_negative),
        ("positivePredictiveValue", opts.estimates_plot_positive_predictive_value),
        ("negativePredictiveValue", opts.estimates_plot_negative_predictive_value),
        ("falseDiscoveryRate", opts.estimates_plot_false_discovery_rate),
        ("falseOmissionRate", opts.estimates_plot_false_omission_rate),
        ("falsePositiveRate", opts.estimates_plot_false_positive_rate),
        ("falseNegativeRate", opts.estimates_plot_false_negative_rate),
        ("accuracy", opts.estimates_plot_accuracy),
    ]
    selected_keys = [k for k, flag in checks if flag]
    if not selected_keys:
        selected_keys = ["prevalence", "sensitivity", "specificity"]

    labels = [_STAT_BY_KEY[k][0] for k in selected_keys]
    ests = [_extract_stat(summary_rows, k, "estimate") for k in selected_keys]
    if opts.input_type != "pointEstimates" and opts.plot_estimates_type == "halfEye" and flat_draws is not None:
        subcharts: list[alt.LayerChart] = []
        n_sel = len(selected_keys)
        grid = np.linspace(0.0, 1.0, 160)
        for row_i, (k, lbl) in enumerate(zip(selected_keys, labels)):
            is_last = row_i == (n_sel - 1)
            arr = flat_draws.get(k, np.array([]))
            fin = arr[np.isfinite(arr)]
            est_v = ests[row_i]
            lo_v = _extract_stat(summary_rows, k, "lowerCI")
            hi_v = _extract_stat(summary_rows, k, "upperCI")
            x_enc = alt.X(
                "x:Q",
                title="Estimate" if is_last else None,
                scale=alt.Scale(domain=[0.0, 1.0]),
                axis=alt.Axis() if is_last else alt.Axis(labels=False, ticks=False, title=None),
            )
            dens_y = np.zeros_like(grid)
            if len(fin) >= 10 and np.std(fin) > 1e-6:
                try:
                    sub = fin[:: max(1, len(fin) // 4000)]
                    dens_y = stats.gaussian_kde(sub)(grid)
                    dens_y = np.where(np.isfinite(dens_y), dens_y, 0.0)
                except Exception:
                    dens_y = np.zeros_like(grid)
            max_y = max(float(np.max(dens_y)), 1.0)
            y_scale = alt.Scale(domain=[-0.12 * max_y, max_y * 1.15])
            y_enc = alt.Y("y:Q", title=lbl, scale=y_scale, axis=alt.Axis(labels=False, ticks=False))
            layers_row: list[alt.Chart] = []
            if float(np.max(dens_y)) > 0.0:
                d_df = pl.DataFrame({"x": grid.tolist(), "y": dens_y.tolist(), "y0": [0.0] * len(grid)})
                layers_row.append(alt.Chart(d_df).mark_area(opacity=0.35, clip=True).encode(x=x_enc, y=y_enc, y2="y0:Q"))
                layers_row.append(alt.Chart(d_df).mark_line(strokeWidth=1.4, clip=True).encode(x=x_enc, y=y_enc))
            if opts.ci and math.isfinite(lo_v) and math.isfinite(hi_v):
                layers_row.append(
                    alt.Chart(pl.DataFrame([{"x": lo_v, "x2": hi_v, "y": 0.0}]))
                    .mark_rule(strokeWidth=1.8)
                    .encode(x=x_enc, x2="x2:Q", y=y_enc)
                )
            if len(fin) > 0:
                q25, q75 = float(np.quantile(fin, 0.25)), float(np.quantile(fin, 0.75))
                layers_row.append(
                    alt.Chart(pl.DataFrame([{"x": q25, "x2": q75, "y": 0.0}]))
                    .mark_rule(strokeWidth=4.0)
                    .encode(x=x_enc, x2="x2:Q", y=y_enc)
                )
            if math.isfinite(est_v):
                layers_row.append(
                    alt.Chart(pl.DataFrame([{"x": est_v, "y": 0.0, "label": lbl}]))
                    .mark_point(filled=True, size=65)
                    .encode(
                        x=x_enc,
                        y=y_enc,
                        tooltip=[alt.Tooltip("label:N", title="Statistic"), alt.Tooltip("x:Q", format=".4f", title="Estimate")],
                    )
                )
            subcharts.append(alt.layer(*layers_row).properties(width=480, height=58))
        return alt.vconcat(*subcharts, spacing=2)

    if opts.input_type != "pointEstimates" and opts.ci:
        lows = [_extract_stat(summary_rows, k, "lowerCI") for k in selected_keys]
        highs = [_extract_stat(summary_rows, k, "upperCI") for k in selected_keys]
        return jg.forest_plot(
            labels,
            ests,
            lows,
            highs,
            zero_line=False,
            value_label="Estimate",
            label_title="Statistic",
            interval_label=f"{opts.ci_level * 100:g}% CI",
            width=480,
        )

    df = pl.DataFrame({"label": labels, "estimate": ests})
    return (
        alt.Chart(df)
        .mark_point(filled=True, size=85)
        .encode(
            x=alt.X("estimate:Q", title="Estimate", scale=alt.Scale(domain=[0.0, 1.0])),
            y=alt.Y("label:N", title=None, sort=labels),
            tooltip=[
                alt.Tooltip("label:N", title="Statistic"),
                alt.Tooltip("estimate:Q", format=".4f", title="Estimate"),
            ],
        )
        .properties(width=480, height=max(160, 40 * len(labels) + 50))
    )


@jasp.analysis("LSbinaryclassification", options_model=LSBinaryClassificationOptions)
def ls_binary_classification(
    data: jasp.Dataset | None, opts: LSBinaryClassificationOptions
) -> jasp.Report:
    """Binary Classification (point estimates, uncertain Beta priors, or marker+threshold data)."""
    report = jasp.Report()

    if opts.introductory_text:
        report.text(
            "introductoryText",
            "Binary Classification demonstrates how prevalence, sensitivity, and specificity "
            "determine predictive values (PPV, NPV) via Bayes' theorem.",
            title="Welcome to binary classification with JASP!",
        )

    # Validate prior parameters first (matching upstream .bcParseOptions precedence)
    a_pi0 = parse_formula_num(opts.prior_prevalence_alpha, 1.0, "priorPrevalenceAlpha")
    b_pi0 = parse_formula_num(opts.prior_prevalence_beta, 9.0, "priorPrevalenceBeta")
    a_se0 = parse_formula_num(opts.prior_sensitivity_alpha, 8.0, "priorSensitivityAlpha")
    b_se0 = parse_formula_num(opts.prior_sensitivity_beta, 2.0, "priorSensitivityBeta")
    a_sp0 = parse_formula_num(opts.prior_specificity_alpha, 8.0, "priorSpecificityAlpha")
    b_sp0 = parse_formula_num(opts.prior_specificity_beta, 2.0, "priorSpecificityBeta")

    if any(v <= 0.0 for v in (a_pi0, b_pi0, a_se0, b_se0, a_sp0, b_sp0)):
        raise ValueError(
            "JAGS requires strictly positive parameters for Beta priors. "
            "Set {α, β} > 0 for the prior distributions of Prevalence, Sensitivity, and Specificity."
        )

    colors = (
        opts.color_true_positive,
        opts.color_false_negative,
        opts.color_false_positive,
        opts.color_true_negative,
    )
    if not all(is_valid_color(c) for c in colors):
        raise ValueError("Some of the specified colors are not valid colors.")

    is_point = opts.input_type == "pointEstimates"
    eff_ci = False if is_point else opts.ci

    ready = bool(opts.compute_results)
    if opts.input_type == "data":
        ready = ready and bool(opts.marker and opts.labels) and (data is not None and data.num_rows > 0)

    if not ready:
        report.callout(
            "ready_hint",
            "Assign Marker and Positive condition (binary) variables (or switch Input type) to compute binary classification statistics.",
            level="info",
            title="Binary Classification",
        )
        return report

    # Extract data or parameters
    data_records: dict[str, Any] | None = None
    tp = fp = fn = tn = 0.0
    if opts.input_type == "data":
        assert data is not None
        sub = data.select([opts.marker, opts.labels])
        df = sub.to_polars()
        m_vals = series_to_numeric(df.get_column(opts.marker))
        l_vals = series_to_factor_labels(df.get_column(opts.labels))
        raw_levels = sorted({lbl for lbl in l_vals if lbl is not None})
        if len(raw_levels) != 2:
            raise ValueError("The 'Positive condition (binary)' variable must have two levels!")

        valid_pairs = [
            (float(mv), str(lv))
            for mv, lv in zip(m_vals.tolist(), l_vals)
            if math.isfinite(mv) and lv is not None
        ]
        counts_per_lvl = {lvl: sum(1 for _, lv in valid_pairs if lv == lvl) for lvl in raw_levels}
        if any(c < 1 for c in counts_per_lvl.values()):
            raise ValueError("Each condition needs at least one observation.")

        pos_level = raw_levels[1]
        neg_level = raw_levels[0]
        m_arr = np.array([mv for mv, _ in valid_pairs], dtype=np.float64)
        c_arr = np.array([lv == pos_level for _, lv in valid_pairs], dtype=bool)
        if float(np.mean(m_arr[c_arr])) < float(np.mean(m_arr[~c_arr])):
            raise ValueError(
                f"Mean of marker in positive condition ({pos_level}) needs to be larger "
                f"than the mean of marker in negative condition ({neg_level})."
            )
        th_val = parse_formula_num(opts.threshold, 0.0, "threshold")
        t_arr = m_arr >= th_val
        tp = float(np.sum(c_arr & t_arr))
        fp = float(np.sum((~c_arr) & t_arr))
        fn = float(np.sum(c_arr & (~t_arr)))
        tn = float(np.sum((~c_arr) & (~t_arr)))
        data_records = {
            "marker": m_arr,
            "condition": c_arr,
            "test": t_arr,
            "threshold": th_val,
        }
    elif opts.input_type == "uncertainEstimates":
        tp = parse_formula_num(opts.true_positive, 0.0, "truePositive")
        fp = parse_formula_num(opts.false_positive, 0.0, "falsePositive")
        fn = parse_formula_num(opts.false_negative, 0.0, "falseNegative")
        tn = parse_formula_num(opts.true_negative, 0.0, "trueNegative")

    flat_draws: dict[str, np.ndarray] | None = None
    if is_point:
        prev = parse_formula_num(opts.prevalence, 0.1, "prevalence")
        sens = parse_formula_num(opts.sensitivity, 0.8, "sensitivity")
        spec = parse_formula_num(opts.specificity, 0.8, "specificity")
        if not (0.0 < prev < 1.0 and 0.0 < sens < 1.0 and 0.0 < spec < 1.0):
            raise ValueError("Prevalence, Sensitivity, and Specificity must lie strictly in (0, 1).")
        der = _compute_derived_metrics(prev, sens, spec)
        summary_rows = [
            {
                "variable": key,
                "statistic": lbl,
                "estimate": float(der[key]),
                "lowerCI": float("nan"),
                "upperCI": float("nan"),
                "notation": notat,
                "interpretation": interp,
            }
            for key, lbl, notat, interp in _STAT_META
        ]
    else:
        eff_seed = int(opts.seed) if opts.set_seed else 1
        draw_fn = _draw_posterior_samples_step if opts.set_seed else _draw_posterior_samples_impl
        chains_dict = draw_fn(
            tp,
            fp,
            fn,
            tn,
            opts.positive_tests,
            opts.negative_tests,
            opts.update_prevalence,
            opts.order_constraint,
            a_pi0,
            b_pi0,
            a_se0,
            b_se0,
            a_sp0,
            b_sp0,
            opts.samples,
            opts.burnin,
            opts.thinning,
            opts.chains,
            eff_seed,
        )
        summary_rows, flat_draws = _summarize_draws_table(chains_dict, opts.ci_level)

    # 1. Statistics Table
    if opts.statistics:
        n_rows = len(_STAT_META) if opts.statistics_additional else 14
        cols: list[jasp.TableColumn] = [jasp.TableColumn(key="statistic", label="", type="string")]
        if is_point:
            cols.append(jasp.TableColumn(key="estimate", label="Estimate", type="number"))
        else:
            cols.extend(
                [
                    jasp.TableColumn(key="estimate", label="Mean", type="number"),
                    jasp.TableColumn(key="median", label="Median", type="number"),
                    jasp.TableColumn(key="sd", label="SD", type="number"),
                ]
            )
            if eff_ci:
                ci_pct = f"{opts.ci_level * 100:g}% Credible Interval"
                cols.extend(
                    [
                        jasp.TableColumn(key="lowerCI", label="Lower", overtitle=ci_pct, type="number"),
                        jasp.TableColumn(key="upperCI", label="Upper", overtitle=ci_pct, type="number"),
                    ]
                )
            cols.extend(
                [
                    jasp.TableColumn(key="rhat", label="Rhat", overtitle="Diagnostics", type="number"),
                    jasp.TableColumn(key="ssEff", label="Eff. Sample Size", overtitle="Diagnostics", type="number"),
                ]
            )
        cols.extend(
            [
                jasp.TableColumn(key="notation", label="Notation", type="string"),
                jasp.TableColumn(key="interpretation", label="Interpretation", type="string"),
            ]
        )
        fn_stat = (
            []
            if is_point
            else make_footnotes([f"Parameter estimates are based on {opts.samples * opts.chains} MCMC samples."])
        )
        stat_keys = [c.key for c in cols]
        report.table(
            "statistics",
            title="Statistics",
            columns=cols,
            rows=[{k: r[k] for k in stat_keys} for r in summary_rows[:n_rows]],
            footnotes=fn_stat,
        )

    # 2. Confusion Matrix Table
    if opts.confusion_matrix:
        cm_type = opts.confusion_matrix_type
        ci_txt = f"{opts.ci_level * 100:g}% CI"
        cm_cols: list[jasp.TableColumn] = [jasp.TableColumn(key="head", label="", type="string")]

        def _add_cm_group(prefix: str, title: str) -> None:
            if cm_type == "text":
                cm_cols.append(jasp.TableColumn(key=prefix, label=title, type="string"))
            elif cm_type == "number":
                cm_cols.append(jasp.TableColumn(key=f"{prefix}_value", label=title, type="number"))
            else:
                cm_cols.append(jasp.TableColumn(key=prefix, label="Outcome", overtitle=title, type="string"))
                cm_cols.append(jasp.TableColumn(key=f"{prefix}_value", label="Estimate", overtitle=title, type="number"))
            if eff_ci and cm_type != "text":
                cm_cols.append(jasp.TableColumn(key=f"{prefix}_lower", label=f"Lower {ci_txt}", type="number"))
                cm_cols.append(jasp.TableColumn(key=f"{prefix}_upper", label=f"Upper {ci_txt}", type="number"))

        _add_cm_group("pos", "Positive test")
        _add_cm_group("neg", "Negative test")
        if opts.confusion_matrix_additional_info:
            _add_cm_group("add1", "Positive/Total")
            _add_cm_group("add2", "Negative/Total")
            _add_cm_group("tot", "Total")

        def _get(k: str, fld: str) -> Any:
            return _extract_stat(summary_rows, k, fld) if k else ""

        def _lbl(k: str) -> str:
            return _STAT_BY_KEY[k][0] if k in _STAT_BY_KEY else k

        prev_est = _extract_stat(summary_rows, "prevalence", "estimate")
        prev_lo = _extract_stat(summary_rows, "prevalence", "lowerCI")
        prev_hi = _extract_stat(summary_rows, "prevalence", "upperCI")
        cm_rows = [
            {
                "head": "Positive condition",
                "pos": _lbl("truePositive"),
                "pos_value": _get("truePositive", "estimate"),
                "pos_lower": _get("truePositive", "lowerCI"),
                "pos_upper": _get("truePositive", "upperCI"),
                "neg": _lbl("falseNegative"),
                "neg_value": _get("falseNegative", "estimate"),
                "neg_lower": _get("falseNegative", "lowerCI"),
                "neg_upper": _get("falseNegative", "upperCI"),
                "add1": _lbl("sensitivity"),
                "add1_value": _get("sensitivity", "estimate"),
                "add1_lower": _get("sensitivity", "lowerCI"),
                "add1_upper": _get("sensitivity", "upperCI"),
                "add2": _lbl("falseNegativeRate"),
                "add2_value": _get("falseNegativeRate", "estimate"),
                "add2_lower": _get("falseNegativeRate", "lowerCI"),
                "add2_upper": _get("falseNegativeRate", "upperCI"),
                "tot": "Prevalence",
                "tot_value": prev_est,
                "tot_lower": prev_lo,
                "tot_upper": prev_hi,
            },
            {
                "head": "Negative condition",
                "pos": _lbl("falsePositive"),
                "pos_value": _get("falsePositive", "estimate"),
                "pos_lower": _get("falsePositive", "lowerCI"),
                "pos_upper": _get("falsePositive", "upperCI"),
                "neg": _lbl("trueNegative"),
                "neg_value": _get("trueNegative", "estimate"),
                "neg_lower": _get("trueNegative", "lowerCI"),
                "neg_upper": _get("trueNegative", "upperCI"),
                "add1": _lbl("falsePositiveRate"),
                "add1_value": _get("falsePositiveRate", "estimate"),
                "add1_lower": _get("falsePositiveRate", "lowerCI"),
                "add1_upper": _get("falsePositiveRate", "upperCI"),
                "add2": _lbl("specificity"),
                "add2_value": _get("specificity", "estimate"),
                "add2_lower": _get("specificity", "lowerCI"),
                "add2_upper": _get("specificity", "upperCI"),
                "tot": "Rareness",
                "tot_value": 1.0 - prev_est,
                "tot_lower": 1.0 - prev_hi if math.isfinite(prev_hi) else float("nan"),
                "tot_upper": 1.0 - prev_lo if math.isfinite(prev_lo) else float("nan"),
            },
        ]
        if opts.confusion_matrix_additional_info:
            cm_rows.append(
                {
                    "head": "True/Total",
                    "pos": _lbl("positivePredictiveValue"),
                    "pos_value": _get("positivePredictiveValue", "estimate"),
                    "pos_lower": _get("positivePredictiveValue", "lowerCI"),
                    "pos_upper": _get("positivePredictiveValue", "upperCI"),
                    "neg": _lbl("negativePredictiveValue"),
                    "neg_value": _get("negativePredictiveValue", "estimate"),
                    "neg_lower": _get("negativePredictiveValue", "lowerCI"),
                    "neg_upper": _get("negativePredictiveValue", "upperCI"),
                    "add1": _lbl("accuracy"),
                    "add1_value": _get("accuracy", "estimate"),
                    "add1_lower": _get("accuracy", "lowerCI"),
                    "add1_upper": _get("accuracy", "upperCI"),
                    "add2": "",
                    "add2_value": "",
                    "add2_lower": "",
                    "add2_upper": "",
                    "tot": "",
                    "tot_value": "",
                    "tot_lower": "",
                    "tot_upper": "",
                }
            )
        fn_cm = (
            make_footnotes([f"Parameter estimates are based on {opts.samples * opts.chains} MCMC samples."])
            if (not is_point and cm_type != "text")
            else []
        )
        cm_keys = [c.key for c in cm_cols]
        report.table(
            "confusionMatrix",
            title="Confusion Matrix",
            columns=cm_cols,
            rows=[{k: r[k] for k in cm_keys} for r in cm_rows],
            footnotes=fn_cm,
        )

    # 3. Prior & Posterior parameter table (hidden control in QML, supported if toggled)
    if opts.prior_posterior and not is_point:
        pp_rows = [
            {
                "parameter": "Prevalence",
                "prior": f"beta({a_pi0:g}, {b_pi0:g})",
                "posterior": f"beta({a_pi0 + tp + fn:g}, {b_pi0 + fp + tn:g})",
            },
            {
                "parameter": "Sensitivity",
                "prior": f"beta({a_se0:g}, {b_se0:g})",
                "posterior": f"beta({a_se0 + tp:g}, {b_se0 + fn:g})",
            },
            {
                "parameter": "Specificity",
                "prior": f"beta({a_sp0:g}, {b_sp0:g})",
                "posterior": f"beta({a_sp0 + tn:g}, {b_sp0 + fp:g})",
            },
        ]
        report.table(
            "priorPosterior",
            title="Priors and Posteriors",
            columns=[
                jasp.TableColumn(key="parameter", label="Parameter", type="string"),
                jasp.TableColumn(key="prior", label="Prior", type="string"),
                jasp.TableColumn(key="posterior", label="Posterior", type="string"),
            ],
            rows=pp_rows,
        )

    # 4. Compute threshold sweep only if needed for data-mode plots
    thresh_rows: list[dict[str, float]] | None = None
    need_thresh = opts.input_type == "data" and (
        opts.roc_plot or opts.toc_plot or opts.pr_plot or opts.test_characteristics_plot or opts.ppv_npv_plot
    )
    if need_thresh and data_records is not None:
        eff_seed = int(opts.seed) if opts.set_seed else 1
        thresh_fn = (
            _compute_varying_threshold_draws_step
            if opts.set_seed
            else _compute_varying_threshold_draws_impl
        )
        thresh_draws = thresh_fn(
            data_records["marker"],
            data_records["condition"],
            data_records["threshold"],
            opts.positive_tests,
            opts.negative_tests,
            opts.update_prevalence,
            opts.order_constraint,
            a_pi0,
            b_pi0,
            a_se0,
            b_se0,
            a_sp0,
            b_sp0,
            opts.varying_threshold_samples,
            opts.varying_threshold_burnin,
            opts.varying_threshold_thinning,
            opts.varying_threshold_chains,
            eff_seed,
        )
        thresh_rows = _summarize_varying_threshold_rows(thresh_draws, opts.ci_level)

    # 5. All 12 Plots
    if opts.probability_positive_plot:
        report.plot("probabilityPositivePlot", "Probability Positive", _plot_prob_positive(summary_rows, flat_draws, opts))
    if opts.icon_plot:
        report.plot("iconPlot", "Icon Plot", _plot_icon(summary_rows, opts))
    if opts.area_plot:
        report.plot("areaPlot", "Area Plot", _plot_area(summary_rows, opts))
    if opts.alluvial_plot:
        report.plot("alluvialPlot", "Alluvial Plot", _plot_alluvial(summary_rows, opts))
    if opts.signal_detection_plot:
        report.plot("signalDetectionPlot", "Signal Detection", _plot_signal_detection(summary_rows, data_records, opts))
    if opts.roc_plot:
        report.plot("rocPlot", "Receiving Operating Characteristic Curve", _plot_roc(summary_rows, flat_draws, thresh_rows, opts))
    if opts.toc_plot:
        report.plot("tocPlot", "Total Operating Characteristic Curve", _plot_toc(summary_rows, thresh_rows, opts))
    if opts.pr_plot:
        report.plot("prPlot", "Precision-recall", _plot_pr(summary_rows, flat_draws, thresh_rows, opts))
    if opts.test_characteristics_plot:
        report.plot("testCharacteristicsPlot", "Test Characteristics by Threshold", _plot_test_characteristics(summary_rows, flat_draws, thresh_rows, opts))
    if opts.ppv_npv_plot:
        report.plot("ppvNpvPlot", "PPV and NPV by Threshold", _plot_ppv_npv_by_threshold(summary_rows, flat_draws, thresh_rows, opts))
    if opts.predictive_values_by_prevalence:
        report.plot("predictiveValuesByPrevalence", "PPV and NPV by Prevalence", _plot_ppv_npv_by_prevalence(summary_rows, flat_draws, opts))
    if opts.estimates_plot:
        report.plot("estimatesPlot", "Estimates", _plot_estimates(summary_rows, flat_draws, opts))

    return report
