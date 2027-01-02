"""Permanent upstream parity and theoretical/empirical regression tests for jasp-learn-bayes."""

from __future__ import annotations

import math
from typing import Any

import polars as pl
import pytest
from pydantic import ValidationError
from scipy import optimize, stats

import jasp.testing as jt
from jasp_learn_bayes import (
    ls_binary_classification,
    ls_binomial_estimation,
    ls_binomial_testing,
    ls_buffons_needle_manipulation,
    ls_buffons_needle_simulation,
    ls_game_of_chance,
    ls_game_of_skill,
)
from jasp_learn_bayes.binary_classification import LSBinaryClassificationOptions
from jasp_learn_bayes.binomial_common import (
    BinomialModelSpec,
    beta_mean_trunc,
    beta_mode_trunc,
    beta_ppf_trunc,
    compute_param_ci,
    evaluate_models,
)
from jasp_learn_bayes.binomial_estimation import LSBinomialEstimationOptions
from jasp_learn_bayes.binomial_testing import (
    LSBinomialTestingOptions,
    test_models_marginal as eval_models_marginal,
)
from jasp_learn_bayes.buffons_needle import (
    LSBuffonsNeedleManipulationOptions,
    LSBuffonsNeedleSimulationOptions,
)


def _equal_dens_hpd(a: float, b: float, lo: float = 0.0, hi: float = 1.0) -> tuple[float, float]:
    c1, c2 = float(stats.beta.cdf(lo, a, b)), float(stats.beta.cdf(hi, a, b))

    def _end(left_x: float) -> float:
        return float(stats.beta.ppf(stats.beta.cdf(left_x, a, b) + 0.95 * (c2 - c1), a, b))

    left_root = optimize.brentq(
        lambda x: float(stats.beta.logpdf(x, a, b) - stats.beta.logpdf(_end(x), a, b)),
        lo + 1e-15,
        float(stats.beta.ppf(c1 + 0.05 * (c2 - c1), a, b)) - 1e-15,
        xtol=1e-14,
    )
    return float(left_root), _end(float(left_root))


def _spec_data_values(layer_dict: dict[str, Any], root_spec: dict[str, Any]) -> list[dict[str, Any]]:
    datasets = root_spec.get("datasets", {})
    data = layer_dict.get("data") or root_spec.get("data")
    if isinstance(data, dict) and "name" in data:
        return list(datasets.get(data["name"], []))
    if isinstance(data, dict) and "values" in data:
        return list(data["values"])
    return []


def test_pr332_hpd_exact_parity_and_truncation() -> None:
    """PR #332: exact quantile HPD intervals match upstream test-lsbinomialestimation.R across all 9 extreme Betas."""
    specs = [
        ("M1", 0, 0, BinomialModelSpec(name="M1", priorWeight="1", type="beta", betaPriorAlpha="0.5", betaPriorBeta="50000")),
        ("M2", 3, 6, BinomialModelSpec(name="M2", priorWeight="1", type="beta", betaPriorAlpha="2", betaPriorBeta="2")),
        ("M3", 0, 0, BinomialModelSpec(name="M3", priorWeight="1", type="beta", betaPriorAlpha="0.5", betaPriorBeta="0.5")),
        ("M4", 0, 0, BinomialModelSpec(name="M4", priorWeight="1", type="beta", betaPriorAlpha="3", betaPriorBeta="4", truncationLower=0.2, truncationUpper=0.6)),
        ("M5", 0, 0, BinomialModelSpec(name="M5", priorWeight="1", type="beta", betaPriorAlpha="0.001", betaPriorBeta="0.001")),
        ("M6", 3, 6, BinomialModelSpec(name="M6", priorWeight="1", type="beta", betaPriorAlpha="8", betaPriorBeta="85", truncationLower=0.47, truncationUpper=1.0)),
        ("M7", 0, 0, BinomialModelSpec(name="M7", priorWeight="1", type="beta", betaPriorAlpha="1e20", betaPriorBeta="0.5")),
        ("M8", 0, 0, BinomialModelSpec(name="M8", priorWeight="1", type="beta", betaPriorAlpha="0.5", betaPriorBeta="0.999999")),
        ("M9", 0, 0, BinomialModelSpec(name="M9", priorWeight="1", type="beta", betaPriorAlpha="3", betaPriorBeta="1e13")),
    ]
    out: dict[str, list[tuple[float, float]]] = {}
    for key, s, f, sp in specs:
        model = evaluate_models([sp], kind="estimation")[0]
        segs, cov = compute_param_ci(s, f, model, "HPD", 0.95, 0.25, 0.75, 1.0)
        assert cov == pytest.approx(0.95)
        out[key] = segs

    assert out["M1"][0] == pytest.approx((0.0, float(stats.beta.ppf(0.95, 0.5, 50000))), abs=1e-12)
    assert out["M2"][0] == pytest.approx(_equal_dens_hpd(5.0, 8.0), abs=1e-12)
    assert len(out["M3"]) == 2
    assert out["M3"][0] == pytest.approx((0.0, float(stats.beta.ppf(0.475, 0.5, 0.5))), abs=1e-12)
    assert out["M3"][1] == pytest.approx((float(stats.beta.ppf(0.525, 0.5, 0.5)), 1.0), abs=1e-12)
    assert out["M4"][0] == pytest.approx(_equal_dens_hpd(3.0, 4.0, 0.2, 0.6), abs=1e-12)
    assert len(out["M5"]) == 2
    assert out["M5"][0] == pytest.approx((0.0, float(stats.beta.ppf(0.475, 0.001, 0.001))), rel=1e-10)
    assert out["M5"][1] == pytest.approx((1.0, 1.0), abs=1e-12)
    mass_above = float(stats.beta.sf(0.47, 11.0, 91.0))
    assert out["M6"][0] == pytest.approx((0.47, float(stats.beta.isf(0.05 * mass_above, 11.0, 91.0))), rel=1e-10)
    assert out["M7"] == [(0.9995, 1.0)]
    assert len(out["M8"]) == 1
    assert out["M8"][0] == pytest.approx((0.0, float(stats.beta.ppf(0.95, 0.5, 0.999999))), rel=1e-10)
    end_g = lambda p: float(stats.gamma.ppf(p + 0.95, 3.0))
    p_g = float(
        optimize.brentq(
            lambda p: float(stats.gamma.logpdf(stats.gamma.ppf(p, 3.0), 3.0) - stats.gamma.logpdf(end_g(p), 3.0)),
            1e-10,
            0.05 - 1e-10,
            xtol=1e-14,
        )
    )
    assert out["M9"][0][0] * 1e13 == pytest.approx(float(stats.gamma.ppf(p_g, 3.0)), rel=1e-9)
    assert out["M9"][0][1] * 1e13 == pytest.approx(end_g(p_g), rel=1e-9)


def test_pr330_ci_shading_interpolation_and_m5_label() -> None:
    """PR #330: narrow HPD CIs inside a single grid cell still render non-empty interpolated shading."""
    r = jt.run(
        ls_binomial_estimation,
        pl.DataFrame(),
        {
            "dataInputType": "counts",
            "dataCountsSuccesses": 0,
            "dataCountsFailures": 0,
            "models": [
                {"name": "Narrow", "priorWeight": "1", "type": "beta", "betaPriorAlpha": "5005003", "betaPriorBeta": "4995006"},
                {"name": "Tiny", "priorWeight": "1", "type": "beta", "betaPriorAlpha": "0.001", "betaPriorBeta": "0.001"},
            ],
            "priorDistributionPlot": True,
            "priorDistributionPlotType": "individual",
            "priorDistributionPlotIndividualCi": True,
            "priorDistributionPlotIndividualCiType": "HPD",
        },
        encoded=True,
    )
    jt.assert_valid_document(r.document)
    p1 = r.plot("plotsPrior_1_Narrow").spec
    area_layers = [l for l in p1.get("layer", []) if isinstance(l.get("mark"), dict) and l["mark"].get("type") == "area"]
    assert len(area_layers) == 1
    shade_vals = _spec_data_values(area_layers[0], p1)
    assert len(shade_vals) >= 2
    assert any(v["y"] > 0.0 for v in shade_vals)

    p2 = r.plot("plotsPrior_2_Tiny").spec
    txt_layers = [l for l in p2.get("layer", []) if isinstance(l.get("mark"), dict) and l["mark"].get("type") == "text"]
    assert txt_layers
    lbl = _spec_data_values(txt_layers[0], p2)[0]["lbl"]
    assert "[0.000, 0.000]" in lbl and "[1.000, 1.000]" in lbl


def test_upper_tail_truncation_loglik_and_moments() -> None:
    """Upper-tail truncated Beta(2,2)T[0.9999999, 1.0] avoids 1-1 cancellation in logLik, mean, mode, quantiles."""
    m = evaluate_models(
        [BinomialModelSpec(name="H", priorWeight="1", type="beta", betaPriorAlpha="2", betaPriorBeta="2", truncationLower=0.9999999, truncationUpper=1.0)],
        kind="testing",
    )[0]
    res = eval_models_marginal(3, 6, [m])
    assert res["logLik"][0] == pytest.approx(-93.66405176007353, abs=1e-9)

    mean_post = beta_mean_trunc(5.0, 8.0, 0.9999999, 1.0)
    assert math.isfinite(mean_post) and 0.9999999 < mean_post < 1.0
    assert beta_mode_trunc(5.0, 8.0, 0.9999999, 1.0) == pytest.approx(0.9999999, abs=1e-12)
    q50 = beta_ppf_trunc(0.5, 5.0, 8.0, 0.9999999, 1.0)
    assert math.isfinite(q50) and 0.9999999 < q50 < 1.0


def test_impossible_spike_neg_inf_and_boundary_bf() -> None:
    """Impossible hypotheses preserve -inf logLik, posterior=0, BF=0/inf, and handle large-n overflow safely."""
    r = jt.run(
        ls_binomial_testing,
        pl.DataFrame(),
        {
            "dataInputType": "counts",
            "dataCountsSuccesses": 1,
            "dataCountsFailures": 9,
            "models": [
                {"name": "S0", "priorWeight": "1", "type": "spike", "spikePoint": "0"},
                {"name": "U", "priorWeight": "1", "type": "beta", "betaPriorAlpha": "1", "betaPriorBeta": "1"},
            ],
            "priorPredictivePerformanceBfComparison": "inclusion",
            "posteriorDistributionPlot": True,
            "posteriorDistributionPlotType": "joint",
            "priorAndPosteriorDistributionPlot": True,
            "priorAndPosteriorDistributionPlotType": "joint",
            "posteriorPredictionDistributionPlot": True,
            "posteriorPredictionDistributionPlotType": "marginal",
        },
        encoded=True,
    )
    jt.assert_valid_document(r.document)
    rows = r.table("testsTable").rows
    assert float(rows[0]["logLik"]) == float("-inf")
    assert rows[0]["posterior"] == pytest.approx(0.0)
    assert rows[0]["bf"] == pytest.approx(0.0)
    assert rows[1]["posterior"] == pytest.approx(1.0)
    assert math.isinf(float(rows[1]["bf"])) and float(rows[1]["bf"]) > 0.0

    r_big = jt.run(
        ls_binomial_testing,
        pl.DataFrame(),
        {
            "dataInputType": "counts",
            "dataCountsSuccesses": 0,
            "dataCountsFailures": 2000,
            "models": [
                {"name": "S05", "priorWeight": "1", "type": "spike", "spikePoint": "0.5"},
                {"name": "U", "priorWeight": "1", "type": "beta", "betaPriorAlpha": "1", "betaPriorBeta": "1"},
            ],
            "priorPredictivePerformanceBfComparison": "best",
            "priorPredictivePerformanceBfType": "LogBF10",
        },
        encoded=True,
    )
    big_rows = r_big.table("testsTable").rows
    assert math.isfinite(big_rows[0]["logLik"])
    assert math.isfinite(big_rows[0]["bf"])
    assert big_rows[0]["bf"] == pytest.approx(big_rows[0]["logLik"] - big_rows[1]["logLik"], rel=1e-12)

    with pytest.raises(ValueError, match="-Inf"):
        jt.run(
            ls_binomial_testing,
            pl.DataFrame(),
            {
                "dataInputType": "counts",
                "dataCountsSuccesses": 1,
                "dataCountsFailures": 1,
                "models": [
                    {"name": "S0", "priorWeight": "1", "type": "spike", "spikePoint": "0"},
                    {"name": "S1", "priorWeight": "1", "type": "spike", "spikePoint": "1"},
                ],
            },
            encoded=True,
        )


def test_marginal_flat_mode_hpd_spike_support_and_sequential_u_shape() -> None:
    """Flat mixture modes/HPDs, spike-sorted HPDs, support CIs, and U-shaped Beta(0.2,0.2) sequential plotting."""
    r_flat = jt.run(
        ls_binomial_testing,
        pl.DataFrame(),
        {
            "dataInputType": "counts",
            "dataCountsSuccesses": 0,
            "dataCountsFailures": 0,
            "models": [
                {"name": "B1", "priorWeight": "1", "type": "beta", "betaPriorAlpha": "1", "betaPriorBeta": "1"},
                {"name": "B2", "priorWeight": "1", "type": "beta", "betaPriorAlpha": "1", "betaPriorBeta": "1"},
            ],
            "posteriorDistributionPlot": True,
            "posteriorDistributionPlotType": "marginal",
            "posteriorDistributionPlotMarginalCi": True,
            "posteriorDistributionPlotMarginalCiType": "HPD",
            "posteriorDistributionPlotMarginalCiMass": 0.90,
            "posteriorDistributionPlotMarginalPointEstimate": True,
            "posteriorDistributionPlotMarginalPointEstimateType": "mode",
            "posteriorPredictionNumberOfFutureTrials": 10,
            "posteriorPredictionSummaryTable": True,
            "posteriorPredictionSummaryTablePointEstimate": "mode",
            "posteriorPredictionDistributionPlot": True,
            "posteriorPredictionDistributionPlotType": "marginal",
            "posteriorPredictionDistributionPlotMarginalCi": True,
            "posteriorPredictionDistributionPlotMarginalCiType": "HPD",
            "posteriorPredictionDistributionPlotMarginalCiMass": 0.80,
            "posteriorPredictionDistributionPlotMarginalPointEstimate": True,
            "posteriorPredictionDistributionPlotMarginalPointEstimateType": "mode",
        },
        encoded=True,
    )
    jt.assert_valid_document(r_flat.document)
    p_rows = r_flat.table("predictionsTable").rows
    assert p_rows[-1]["posteriorEst"] == "[0, 1]"
    assert p_rows[-1]["predictiveEst"] == "[0, 10]"

    post_plot = r_flat.plot("plotsPosterior").spec
    txt_l = [l for l in post_plot["layer"] if isinstance(l.get("mark"), dict) and l["mark"].get("type") == "text"]
    lbl = _spec_data_values(txt_l[0], post_plot)[0]["lbl"]
    assert "90% HPD: [0.050, 0.950]" in lbl

    pred_plot = r_flat.plot("posteriorPredictionDistributionPlot").spec
    ptxt_l = [l for l in pred_plot["layer"] if isinstance(l.get("mark"), dict) and l["mark"].get("type") == "text"]
    plbl = _spec_data_values(ptxt_l[0], pred_plot)[0]["lbl"]
    assert "80% HPD: [1, 9]" in plbl

    r_sp = jt.run(
        ls_binomial_testing,
        pl.DataFrame(),
        {
            "dataInputType": "counts",
            "dataCountsSuccesses": 8,
            "dataCountsFailures": 2,
            "models": [
                {"name": "LowSpike", "priorWeight": "1", "type": "spike", "spikePoint": "0.1"},
                {"name": "HighSpike", "priorWeight": "1", "type": "spike", "spikePoint": "0.8"},
                {"name": "Beta22", "priorWeight": "1", "type": "beta", "betaPriorAlpha": "2", "betaPriorBeta": "2"},
            ],
            "posteriorDistributionPlot": True,
            "posteriorDistributionPlotType": "marginal",
            "posteriorDistributionPlotMarginalCi": True,
            "posteriorDistributionPlotMarginalCiType": "support",
            "posteriorDistributionPlotMarginalCiBf": "1",
        },
        encoded=True,
    )
    jt.assert_valid_document(r_sp.document)
    sp_plot = r_sp.plot("plotsPosterior").spec
    def _flatten_layers(spec: dict) -> list[dict]:
        out: list[dict] = []
        for l in spec.get("layer", []):
            if "layer" in l:
                out.extend(_flatten_layers(l))
            else:
                out.append(l)
        return out
    flat_sp = _flatten_layers(sp_plot)
    stxt = [l for l in flat_sp if isinstance(l.get("mark"), dict) and l["mark"].get("type") == "text"]
    slbl = _spec_data_values(stxt[0], sp_plot)[0]["lbl"]
    assert slbl != "∅"
    # Mixed continuous + spike marginal plot uses dual independent y-axes (Density left, Probability right)
    assert sp_plot.get("resolve", {}).get("scale", {}).get("y") == "independent"

    ds = pl.DataFrame({"outcome": ["1", "0", "1", "0"]})
    r_seq = jt.run(
        ls_binomial_estimation,
        ds,
        {
            "dataVariableSelected": "outcome",
            "dataVariableSuccesses": ["1"],
            "dataVariableFailures": ["0"],
            "models": [
                {"name": "U", "priorWeight": "1", "type": "beta", "betaPriorAlpha": "0.2", "betaPriorBeta": "0.2"},
            ],
            "priorDistributionPlot": True,
            "priorDistributionPlotType": "individual",
            "priorDistributionPlotIndividualPointEstimate": True,
            "priorDistributionPlotIndividualPointEstimateType": "mode",
            "sequentialAnalysisPointEstimatePlot": True,
            "sequentialAnalysisPointEstimatePlotType": "mode",
            "sequentialAnalysisPointEstimatePlotCi": True,
            "sequentialAnalysisPointEstimatePlotCiType": "HPD",
        },
        encoded=True,
    )
    jt.assert_valid_document(r_seq.document)
    seq_vl = r_seq.plot("plotsIterative").spec
    pt_layers = [l for l in seq_vl["layer"] if isinstance(l.get("mark"), dict) and l["mark"].get("type") == "point"]
    assert len(pt_layers) >= 1
    assert len(_spec_data_values(pt_layers[0], seq_vl)) == 2
    rule_layers = [l for l in seq_vl["layer"] if isinstance(l.get("mark"), dict) and l["mark"].get("type") == "rule"]
    assert len(rule_layers) >= 1


def test_binary_classification_sampler_curves_and_plots() -> None:
    """Laplace-t4 IMH convergence (order True & False), monotone PR, coupled ROC/TOC, halfEye, ciLevel, 1000x1000 icon."""
    for order_c in (True, False):
        r_conv = jt.run(
            ls_binary_classification,
            pl.DataFrame(),
            {
                "inputType": "uncertainEstimates",
                "truePositive": 0,
                "falsePositive": 0,
                "falseNegative": 0,
                "trueNegative": 0,
                "positiveTests": 1000,
                "negativeTests": 1000,
                "orderConstraint": order_c,
                "priorPrevalenceAlpha": "1",
                "priorPrevalenceBeta": "1",
                "priorSensitivityAlpha": "1",
                "priorSensitivityBeta": "1",
                "priorSpecificityAlpha": "1",
                "priorSpecificityBeta": "1",
                "setSeed": True,
                "seed": 1,
                "estimatesPlot": True,
                "plotEstimatesType": "halfEye",
                "rocPlot": True,
                "probabilityPositivePlot": True,
                "probabilityPositivePlotEntireDistribution": True,
                "ciLevel": 0.90,
            },
            encoded=True,
        )
        jt.assert_valid_document(r_conv.document)
        stats_rows = {row["statistic"]: row for row in r_conv.table("statistics").rows}
        for k in ("Prevalence", "Sensitivity", "Specificity"):
            assert stats_rows[k]["rhat"] < 1.01
            assert stats_rows[k]["ssEff"] > 5000
        assert stats_rows["Prevalence"]["estimate"] == pytest.approx(0.5, abs=0.015)

    ds = pl.DataFrame(
        {
            "marker": [0.1, 0.2, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.92, 0.98],
            "cond": [0, 0, 0, 1, 0, 1, 0, 1, 1, 1],
        }
    )
    r_data = jt.run(
        ls_binary_classification,
        ds,
        {
            "inputType": "data",
            "marker": "marker",
            "labels": "cond",
            "positiveLabel": "1",
            "threshold": 0.5,
            "rocPlot": True,
            "tocPlot": True,
            "prPlot": True,
            "estimatesPlot": True,
            "plotEstimatesType": "halfEye",
            "samples": 400,
            "burnin": 100,
            "chains": 2,
            "varyingThresholdSamples": 100,
            "varyingThresholdBurnin": 50,
            "setSeed": True,
            "seed": 1,
        },
        encoded=True,
    )
    jt.assert_valid_document(r_data.document)
    pr_vl = r_data.plot("prPlot").spec
    line_layers = [l for l in pr_vl["layer"] if isinstance(l.get("mark"), dict) and l["mark"].get("type") == "line"]
    pr_pts = sorted(_spec_data_values(line_layers[-1], pr_vl), key=lambda d: d["order"])
    recalls = [pt["x"] for pt in pr_pts]
    assert recalls[0] == 0.0 and recalls[-1] == 1.0
    assert recalls[1] < recalls[-2]
    assert all(recalls[i] <= recalls[i + 1] + 0.03 for i in range(len(recalls) - 1))

    roc_vl = r_data.plot("rocPlot").spec
    assert any(isinstance(l.get("mark"), dict) and l["mark"].get("type") == "rect" for l in roc_vl["layer"])
    assert any(
        isinstance(l.get("mark"), dict) and l["mark"].get("interpolate") == "step-after"
        for l in roc_vl["layer"]
    )
    toc_vl = r_data.plot("tocPlot").spec
    assert toc_vl["layer"]
    he_vl = r_data.plot("estimatesPlot").spec
    assert "vconcat" in he_vl and len(he_vl["vconcat"]) >= 3

    r_pp95 = jt.run(
        ls_binary_classification,
        pl.DataFrame(),
        {
            "inputType": "uncertainEstimates",
            "positiveTests": 20,
            "negativeTests": 30,
            "samples": 500,
            "burnin": 100,
            "chains": 2,
            "setSeed": True,
            "seed": 1,
            "probabilityPositivePlot": True,
            "probabilityPositivePlotEntireDistribution": True,
            "ciLevel": 0.95,
        },
        encoded=True,
    )
    r_pp90 = jt.run(
        ls_binary_classification,
        pl.DataFrame(),
        {
            "inputType": "uncertainEstimates",
            "positiveTests": 20,
            "negativeTests": 30,
            "samples": 500,
            "burnin": 100,
            "chains": 2,
            "setSeed": True,
            "seed": 1,
            "probabilityPositivePlot": True,
            "probabilityPositivePlotEntireDistribution": True,
            "ciLevel": 0.90,
        },
        encoded=True,
    )
    sp95 = r_pp95.plot("probabilityPositivePlot").spec
    sp90 = r_pp90.plot("probabilityPositivePlot").spec
    d95 = _spec_data_values(sp95["layer"][0], sp95)[-1]
    d90 = _spec_data_values(sp90["layer"][0], sp90)[-1]
    assert (d90["q_hi"] - d90["q_lo"]) < (d95["q_hi"] - d95["q_lo"])

    for prev_val, exp_side in ((0.002, 100), (0.00005, 1000)):
        r_ic = jt.run(
            ls_binary_classification,
            pl.DataFrame(),
            {
                "inputType": "pointEstimates",
                "prevalence": str(prev_val),
                "sensitivity": "0.9",
                "specificity": "0.99",
                "iconPlot": True,
            },
            encoded=True,
        )
        jt.assert_valid_document(r_ic.document)
        ic_vl = r_ic.plot("iconPlot").spec
        assert ic_vl["mark"]["type"] == "rect"
        rect_vals = _spec_data_values(ic_vl, ic_vl)
        total_area = sum((r["x1"] - r["x0"]) * (r["y1"] - r["y0"]) for r in rect_vals)
        assert total_area == exp_side * exp_side


def test_buffon_wide_ci_formatting_cifield_boundaries_and_points() -> None:
    """Buffon wide CI >100 & 92.5% formatting, CIField 1/100 boundaries across all modules, PR #334 GameOfChance."""
    r_buf = jt.run(
        ls_buffons_needle_manipulation,
        pl.DataFrame(),
        {
            "numberOfThrows": 100,
            "numberOfCrosses": 1,
            "lengthToDistanceProportion": 80,
            "priorPosteriorPi": True,
            "priorPosteriorPiCi": True,
            "ciLevel": 0.925,
        },
        encoded=True,
    )
    jt.assert_valid_document(r_buf.document)
    buf_row = r_buf.table("summaryTable").rows[0]
    pi_vl = r_buf.plot("piDistPlot").spec
    line_vals = _spec_data_values(pi_vl["layer"][0], pi_vl)
    assert max(r["x"] for r in line_vals) >= buf_row["upperCI"] > 100.0
    txt_vals = _spec_data_values(pi_vl["layer"][2], pi_vl)
    assert txt_vals[0]["lbl"].startswith("92.5% CI:")

    for ci_val in (1, 100, 1.0):
        LSBuffonsNeedleSimulationOptions(ciLevel=ci_val)
        LSBuffonsNeedleManipulationOptions(ciLevel=ci_val)
        LSBinaryClassificationOptions(ciLevel=ci_val)
        LSBinomialEstimationOptions(
            priorDistributionPlotIndividualCiMass=ci_val,
            posteriorDistributionPlotIndividualCiMass=ci_val,
            sequentialAnalysisPointEstimatePlotCiMass=ci_val,
            posteriorPredictionDistributionPlotIndividualCiMass=ci_val,
        )
        LSBinomialTestingOptions(
            priorDistributionPlotConditionalCiMass=ci_val,
            priorDistributionPlotMarginalCiMass=ci_val,
            posteriorDistributionPlotConditionalCiMass=ci_val,
            posteriorDistributionPlotMarginalCiMass=ci_val,
            priorPredictivePerformanceDistributionPlotConditionalCiMass=ci_val,
            priorPredictivePerformanceDistributionPlotMarginalCiMass=ci_val,
            posteriorPredictionDistributionPlotConditionalCiMass=ci_val,
            posteriorPredictionDistributionPlotMarginalCiMass=ci_val,
        )

    r_sim = jt.run(
        ls_buffons_needle_simulation,
        pl.DataFrame(),
        {"numberOfThrows": 50, "ciLevel": 1.0},
        encoded=True,
    )
    jt.assert_valid_document(r_sim.document)

    r_100 = jt.run(
        ls_binomial_estimation,
        pl.DataFrame(),
        {
            "dataInputType": "counts",
            "dataCountsSuccesses": 3,
            "dataCountsFailures": 5,
            "models": [{"name": "B", "priorWeight": "1", "type": "beta", "betaPriorAlpha": "2", "betaPriorBeta": "2"}],
            "posteriorDistributionPlot": True,
            "posteriorDistributionPlotType": "individual",
            "posteriorDistributionPlotIndividualCi": True,
            "posteriorDistributionPlotIndividualCiType": "HPD",
            "posteriorDistributionPlotIndividualCiMass": 100,
        },
        encoded=True,
    )
    jt.assert_valid_document(r_100.document)

    with pytest.raises(ValidationError):
        jt.run(ls_game_of_chance, pl.DataFrame(), {"numberOfSimulatedGames": 99}, encoded=True)
    r_gc = jt.run(ls_game_of_chance, pl.DataFrame(), {"numberOfSimulatedGames": 100}, encoded=True)
    jt.assert_valid_document(r_gc.document)
    with pytest.raises(ValueError, match="probabilities of winning a point must not all be zero"):
        jt.run(ls_game_of_chance, pl.DataFrame(), {"players": [[0.0, 0.0], [0.0, 0.0]]}, encoded=True)
    r_gs = jt.run(ls_game_of_skill, pl.DataFrame(), {"numberOfSimulatedGames": 100}, encoded=True)
    jt.assert_valid_document(r_gs.document)


# ── Wave 1A Audit Remediation Tests ────────────────────────────────────────────


def test_lb_py_p1_1_sequential_bf_under_two_models_emits_warning_callout() -> None:
    """LB-Py-P1-1: Sequential BF with < 2 models emits explicit warning callout instead of NaN rows."""
    df = pl.DataFrame({"outcome": ["S", "F", "S", "S", "F", "S", "F", "S"]})
    res = jt.run(
        ls_binomial_testing,
        df,
        {
            "dataInputType": "variable",
            "dataVariableSelected": "outcome",
            "dataVariableSuccesses": ["S"],
            "dataVariableFailures": ["F"],
            "models": [
                {"value": "#", "name": "H1", "priorWeight": "1", "type": "beta", "betaPriorAlpha": "1", "betaPriorBeta": "1"}
            ],
            "sequentialAnalysisPredictivePerformancePlot": True,
            "sequentialAnalysisPredictivePerformancePlotType": "BF",
            "sequentialAnalysisPredictivePerformancePlotUpdatingTable": True,
        },
        encoded=True,
    )
    jt.assert_valid_document(res.document)
    assert "tableIterative" not in res.node_ids
    assert "sequentialAnalysisPredictivePerformancePlot" not in res.node_ids
    assert "sequentialAnalysisPredictivePerformanceWarning" in res.node_ids
    callout = res.node("sequentialAnalysisPredictivePerformanceWarning")
    assert callout.level == "warning"
    assert "At least 2 hypotheses need to be specified." in callout.content


def test_lb_shared_p1_2_buffon_summary_and_ci_use_updated_posterior() -> None:
    """LB-Shared-P1-2: Buffon's Needle Summary Table and CI bars incorporate priorAlpha/priorBeta."""
    base_opts = {
        "numberOfCrosses": 18,
        "numberOfThrows": 120,
        "lengthToDistanceProportion": 80,
        "ciLevel": 0.90,
        "min": 2.5,
        "max": 4.0,
        "priorPosteriorProportion": True,
        "priorPosteriorProportionCi": True,
        "priorPosteriorPi": True,
        "priorPosteriorPiCi": True,
    }
    r_weak = jt.run(
        ls_buffons_needle_manipulation,
        pl.DataFrame(),
        {**base_opts, "priorAlpha": 1.0, "priorBeta": 1.0},
        encoded=True,
    )
    r_strong = jt.run(
        ls_buffons_needle_manipulation,
        pl.DataFrame(),
        {**base_opts, "priorAlpha": 20.0, "priorBeta": 20.0},
        encoded=True,
    )
    row_w = r_weak.table("summaryTable").rows[0]
    row_s = r_strong.table("summaryTable").rows[0]

    # Strong Beta(20, 20) prior must shift posterior median & CI substantially compared to Beta(1, 1)
    assert not math.isclose(row_w["Median"], row_s["Median"], rel_tol=1e-2)
    assert not math.isclose(row_w["lowerCI"], row_s["lowerCI"], rel_tol=1e-2)

    # Verify exact posterior Beta(prior_alpha + 18, prior_beta + 102) on both table and propDistPlot CI bar
    a_s, b_s = 20.0 + 18.0, 20.0 + 102.0
    assert row_s["Median"] == pytest.approx(1.6 / float(stats.beta.isf(0.5, a_s, b_s)), rel=1e-10)
    assert row_s["lowerCI"] == pytest.approx(1.6 / float(stats.beta.isf(0.05, a_s, b_s)), rel=1e-10)
    assert row_s["upperCI"] == pytest.approx(1.6 / float(stats.beta.isf(0.95, a_s, b_s)), rel=1e-10)

    prop_spec = r_strong.plot("propDistPlot").spec
    ci_rule = next(ly for ly in prop_spec["layer"] if (ly.get("mark") or {}).get("type") == "rule")
    ci_vals = _spec_data_values(ci_rule, prop_spec)
    assert ci_vals[0]["lo"] == pytest.approx(float(stats.beta.ppf(0.05, a_s, b_s)), rel=1e-9)
    assert ci_vals[0]["hi"] == pytest.approx(float(stats.beta.ppf(0.95, a_s, b_s)), rel=1e-9)


def test_lb_py_p2_1_tooltips_and_clip_on_stacked_and_binary_classification() -> None:
    """LB-Py-P2-1: Stacked binomial distributions & Binary Classification curves include tooltips and clip=True."""
    def _all_layers(spec: dict[str, Any]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if "layer" in spec:
            out.extend(spec["layer"])
        for key in ("vconcat", "hconcat", "concat"):
            for sub in spec.get(key, []):
                out.extend(_all_layers(sub))
        return out

    # 1. Stacked binomial distribution plot
    r_st = jt.run(
        ls_binomial_estimation,
        pl.DataFrame(),
        {
            "dataInputType": "counts",
            "dataCountsSuccesses": 6,
            "dataCountsFailures": 4,
            "models": [
                {"value": "#", "name": "B1", "priorWeight": "1", "type": "beta", "betaPriorAlpha": "1", "betaPriorBeta": "1"},
                {"value": "#2", "name": "S1", "priorWeight": "1", "type": "spike", "spikePoint": "0.5"},
            ],
            "posteriorDistributionPlot": True,
            "posteriorDistributionPlotType": "stacked",
        },
        encoded=True,
    )
    st_layers = _all_layers(r_st.plot("plotsPosterior").spec)
    assert any("tooltip" in (ly.get("encoding") or {}) for ly in st_layers)
    area_marks = [ly.get("mark") for ly in st_layers if isinstance(ly.get("mark"), dict) and ly["mark"].get("type") == "area"]
    assert area_marks and all(m.get("clip") is True for m in area_marks)

    # 2. Binary Classification pointEstimates curves (SDT, ROC, TOC, PR, Test Characteristics, PPV/NPV)
    r_bc = jt.run(
        ls_binary_classification,
        pl.DataFrame(),
        {
            "inputType": "pointEstimates",
            "prevalence": 0.2,
            "sensitivity": 0.85,
            "specificity": 0.90,
            "signalDetectionPlot": True,
            "rocPlot": True,
            "tocPlot": True,
            "prPlot": True,
            "testCharacteristicsPlot": True,
            "ppvNpvPlot": True,
            "predictiveValuesByPrevalence": True,
        },
        encoded=True,
    )
    plot_nodes = [n for n in r_bc.document.nodes if getattr(n, "type", None) == "plot"]
    assert len(plot_nodes) >= 7
    for pn in plot_nodes:
        lys = _all_layers(pn.spec)
        assert any("tooltip" in (ly.get("encoding") or {}) for ly in lys), f"Missing tooltip on {pn.id}"
        for ly in lys:
            mk = ly.get("mark")
            if isinstance(mk, dict) and mk.get("type") == "area":
                assert mk.get("clip") is True, f"Expected clip=True on area mark in {pn.id}"

