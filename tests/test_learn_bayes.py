"""4-layer test suite for `jasp_learn_bayes` (`jaspLearnBayesNeo`, all 7 analyses)."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from scipy import stats

import jasp
import jasp.testing as jt
from jasp.cache import LocalDiskCas

from jasp_learn_bayes import (
    MODULE,
    ls_binary_classification,
    ls_binomial_estimation,
    ls_binomial_testing,
    ls_buffons_needle_manipulation,
    ls_buffons_needle_simulation,
    ls_game_of_chance,
    ls_game_of_skill,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def _num(val: Any) -> float:
    if val is None or val == "" or isinstance(val, (list, dict)):
        return float("nan")
    try:
        return float(val)
    except (TypeError, ValueError):
        return float("nan")


def _assert_close(got: Any, want: Any, *, abs_tol: float = 1e-6, rel_tol: float = 1e-6) -> None:
    g = _num(got)
    w = _num(want)
    if math.isnan(w):
        assert math.isnan(g), f"Expected NaN, got {got!r}"
    elif math.isinf(w):
        assert math.isinf(g) and (g > 0) == (w > 0), f"Expected {w}, got {got!r}"
    else:
        assert math.isclose(g, w, rel_tol=rel_tol, abs_tol=abs_tol), f"got {g!r}, want {w!r}"


def test_layer0_valid_module_qml_components_and_empty_dataset() -> None:
    """Layer 0: manifest, Description.qml, all 7 QML files + qml_components, and 0-row datasets."""
    warnings = jt.assert_valid_module(MODULE, check_qml_options=True)
    assert warnings == []

    # Verify qml_components controls are also covered on each OptionsModel
    import typing

    ui_dir = Path(MODULE.ui_dir) / "qml"
    comp_dir = ui_dir / "qml_components"
    for key, fn in MODULE.analyses.items():
        text = (ui_dir / f"{key}.qml").read_text(encoding="utf-8")
        hints = typing.get_type_hints(fn)
        opt_cls = hints[[k for k in hints if k != "return"][-1]]
        known = set(opt_cls.model_fields.keys()) | {
            f.alias for f in opt_cls.model_fields.values() if f.alias
        }
        for cf in comp_dir.glob("*.qml"):
            if cf.stem in text or f"LS.{cf.stem}" in text:
                ct = re.sub(r"//.*", "", cf.read_text(encoding="utf-8"))
                ct = re.sub(r"/\*.*?\*/", "", ct, flags=re.S)
                for m in re.finditer(r'\bname\s*:\s*"([^"]+)"', ct):
                    if m.group(1) not in {
                        "AvailableVariablesList",
                        "dataSequenceLevels",
                        "dataVariableAvailable",
                        "dataVariableLevels",
                    }:
                        assert m.group(1) in known, f"{key}: {cf.name} control {m.group(1)} missing"

    # Every analysis runs cleanly with an empty 0-row Polars DataFrame (requiresData: false)
    empty_df = pl.DataFrame()
    for key, fn in MODULE.analyses.items():
        res = jt.run(fn, empty_df, {}, encoded=True)
        jt.assert_valid_document(res.document)
        jt.assert_no_leaked_tokens(res.document)
        assert res.document.status == "complete"
        if key in {"LSbinomialestimation", "LSbinomialtesting"}:
            # With default counts=0/0 or variable empty, should run without errors
            assert res.document.nodes


def test_layer1_problem_of_points_and_buffon_oracle() -> None:
    """Layer 1: exact parity for Game of Chance, Game of Skill, and Buffon's Needle."""
    oracle = json.loads((FIXTURES_DIR / "classic_learn_bayes_oracle.json").read_text())

    # 1. LSgameofchance two-player & three-player
    for case_name in ("two_player", "three_player"):
        spec = oracle["LSgameofchance"][case_name]
        r_gc = jt.run(
            ls_game_of_chance,
            pl.DataFrame(),
            {
                "players": spec["players"],
                "pointsToWin": spec["pointsToWin"],
                "numberOfSimulatedGames": spec.get("numberOfSimulatedGames", 500),
                "ci": True,
                "seed": 1,
            },
            encoded=True,
        )
        jt.assert_valid_document(r_gc.document)
        rows = r_gc.table("summaryTable").rows
        assert len(rows) == len(spec["rows"])
        for got, want in zip(rows, spec["rows"]):
            assert got["players"] == want["player"]
            assert got["pointsGained"] == want["pointsGained"]
            _assert_close(got["pPoint"], want["pChance"], abs_tol=1e-12)
            _assert_close(got["pA"], want["pAnalytical"], abs_tol=1e-12)
            assert 0.0 <= got["pS"] <= 1.0
        assert abs(sum(r["pA"] for r in rows) - 1.0) < 1e-12
        assert "ciPlot" in r_gc.node_ids

    # 2. LSgameofskill two-player & three-player
    for case_name in ("two_player", "three_player"):
        spec = oracle["LSgameofskill"][case_name]
        r_gs = jt.run(
            ls_game_of_skill,
            pl.DataFrame(),
            {
                "players": spec["players"],
                "pointsToWin": spec["pointsToWin"],
                "numberOfSimulatedGames": 500,
                "ci": True,
                "seed": 1,
            },
            encoded=True,
        )
        jt.assert_valid_document(r_gs.document)
        rows = r_gs.table("summaryTable").rows
        assert len(rows) == len(spec["rows"])
        for got, want in zip(rows, spec["rows"]):
            assert got["players"] == want["player"]
            assert got["points"] == want["pointsGained"]
            _assert_close(got["prior"], want["prior"], abs_tol=1e-12)
            _assert_close(got["pA"], want["pAnalytical"], abs_tol=1e-12)
        assert abs(sum(r["pA"] for r in rows) - 1.0) < 1e-12
        assert "ciPlot" in r_gs.node_ids

    # 3. LSBuffonsneedlemanipulation exact summary table & plots
    bm_spec = oracle["LSBuffonsneedlemanipulation"]["default_test"]
    r_bm = jt.run(
        ls_buffons_needle_manipulation,
        pl.DataFrame(),
        {
            "numberOfCrosses": bm_spec["numberOfCrosses"],
            "numberOfThrows": bm_spec["numberOfThrows"],
            "priorAlpha": bm_spec["priorAlpha"],
            "priorBeta": bm_spec["priorBeta"],
            "lengthToDistanceProportion": bm_spec["lengthToDistanceProportion"],
            "ciLevel": bm_spec["ciLevel"],
            "min": bm_spec["min"],
            "max": bm_spec["max"],
            "highlight": True,
            "priorPosteriorProportion": True,
            "priorPosteriorProportionLegend": True,
            "priorPosteriorProportionCi": True,
            "priorPosteriorPi": True,
            "priorPosteriorPiLegend": True,
            "priorPosteriorPiCi": True,
        },
        encoded=True,
    )
    jt.assert_valid_document(r_bm.document)
    bm_row = r_bm.table("summaryTable").rows[0]
    _assert_close(bm_row["NumObservations"], bm_spec["summary"]["nThrows"], abs_tol=1e-10)
    _assert_close(bm_row["NumCrosses"], bm_spec["summary"]["crosses"], abs_tol=1e-10)
    _assert_close(bm_row["MLE"], bm_spec["summary"]["MLE"], abs_tol=1e-10)
    # Posterior Beta(priorAlpha + crosses, priorBeta + n - crosses) matches plotted density curve (LB-Shared-P1-2)
    a_p = bm_spec["priorAlpha"] + bm_spec["numberOfCrosses"]
    b_p = bm_spec["priorBeta"] + bm_spec["numberOfThrows"] - bm_spec["numberOfCrosses"]
    ratio = 2.0 * (bm_spec["lengthToDistanceProportion"] / 100.0)
    ht = (1.0 - bm_spec["ciLevel"]) / 2.0
    _assert_close(bm_row["Median"], ratio / float(stats.beta.isf(0.5, a_p, b_p)), abs_tol=1e-10)
    _assert_close(bm_row["lowerCI"], ratio / float(stats.beta.isf(ht, a_p, b_p)), abs_tol=1e-10)
    _assert_close(bm_row["upperCI"], ratio / float(stats.beta.isf(1.0 - ht, a_p, b_p)), abs_tol=1e-10)
    exp_mass = float(stats.beta.cdf(min(1.0, ratio / bm_spec["min"]), a_p, b_p) - stats.beta.cdf(min(1.0, ratio / bm_spec["max"]), a_p, b_p))
    _assert_close(bm_row["Mass"], max(0.0, exp_mass), abs_tol=1e-10)
    assert {"propDistPlot", "piDistPlot"}.issubset(set(r_bm.node_ids))

    # 4. LSBuffonsneedlesimulation formula invariant & empirical proportion
    bs_spec = oracle["LSBuffonsneedlesimulation"]["given_48_crosses"]
    r_bs = jt.run(
        ls_buffons_needle_simulation,
        pl.DataFrame(),
        {
            "numberOfThrows": 200,
            "priorAlpha": 1,
            "priorBeta": 1,
            "lengthToDistanceProportion": 80,
            "ciLevel": 0.95,
            "min": 3,
            "max": 3.2,
            "highlight": True,
            "showNeedlePlot": True,
            "needlePlotCrossingNeedlesColored": True,
            "priorPosteriorProportion": True,
            "priorPosteriorProportionLegend": True,
            "priorPosteriorProportionCi": True,
            "priorPosteriorPi": True,
            "priorPosteriorPiLegend": True,
            "priorPosteriorPiCi": True,
            "seed": 1,
        },
        encoded=True,
    )
    jt.assert_valid_document(r_bs.document)
    bs_row = r_bs.table("summaryTable").rows[0]
    assert 0 <= bs_row["NumCrosses"] <= 200
    assert bs_row["lowerCI"] < bs_row["Median"] < bs_row["upperCI"]
    assert 2.0 < bs_row["MLE"] < 5.0
    assert {"needlePlot", "propDistPlot", "piDistPlot"}.issubset(set(r_bs.node_ids))

    # Cross-check exact manipulation parity on k=48, n=100 from R simulation oracle
    r_bm48 = jt.run(
        ls_buffons_needle_manipulation,
        pl.DataFrame(),
        {
            "numberOfCrosses": 48,
            "numberOfThrows": 100,
            "priorAlpha": 1,
            "priorBeta": 1,
            "lengthToDistanceProportion": 80,
            "ciLevel": 0.95,
            "min": 3,
            "max": 3.2,
        },
        encoded=True,
    )
    bm48_row = r_bm48.table("summaryTable").rows[0]
    _assert_close(bm48_row["NumObservations"], bs_spec["summary"]["nThrows"], abs_tol=1e-10)
    _assert_close(bm48_row["NumCrosses"], bs_spec["summary"]["crosses"], abs_tol=1e-10)
    _assert_close(bm48_row["MLE"], bs_spec["summary"]["MLE"], abs_tol=1e-10)
    a_48, b_48 = 1.0 + 48.0, 1.0 + 52.0
    _assert_close(bm48_row["Median"], 1.6 / float(stats.beta.isf(0.5, a_48, b_48)), abs_tol=1e-10)
    _assert_close(bm48_row["lowerCI"], 1.6 / float(stats.beta.isf(0.025, a_48, b_48)), abs_tol=1e-10)
    _assert_close(bm48_row["upperCI"], 1.6 / float(stats.beta.isf(0.975, a_48, b_48)), abs_tol=1e-10)
    exp_m48 = float(stats.beta.cdf(1.6 / 3.0, a_48, b_48) - stats.beta.cdf(1.6 / 3.2, a_48, b_48))
    _assert_close(bm48_row["Mass"], exp_m48, abs_tol=1e-10)


def test_layer1_binary_classification_oracle(tmp_path: Path) -> None:
    """Layer 1: parity for LSbinaryclassification (pointEstimates, data CSV, and error validation)."""
    oracle = json.loads((FIXTURES_DIR / "classic_learn_bayes_oracle.json").read_text())
    ds_bc = jt.make_dataset(FIXTURES_DIR / "binaryClassification.csv", tmp_path / "bc.arrow")

    # 1. Point estimates exact parity + all non-threshold plots
    pe_spec = oracle["LSbinaryclassification"]["pointEstimates"]
    r_pe = jt.run(
        ls_binary_classification,
        ds_bc,
        {
            "introductoryText": False,
            "inputType": "pointEstimates",
            "prevalence": pe_spec["prevalence"],
            "sensitivity": pe_spec["sensitivity"],
            "specificity": pe_spec["specificity"],
            "statistics": True,
            "confusionMatrix": True,
            "confusionMatrixAdditionalInfo": True,
            "confusionMatrixType": "both",
            "probabilityPositivePlot": True,
            "iconPlot": True,
            "areaPlot": True,
            "alluvialPlot": True,
            "signalDetectionPlot": True,
            "rocPlot": True,
            "testCharacteristicsPlot": True,
            "predictiveValuesByPrevalence": True,
            "estimatesPlot": True,
            "estimatesPlotPrevalence": True,
            "estimatesPlotSensitivity": True,
            "estimatesPlotSpecificity": True,
            "estimatesPlotTruePositive": True,
            "estimatesPlotTrueNegative": True,
            "estimatesPlotFalsePositive": True,
            "estimatesPlotFalseNegative": True,
            "estimatesPlotPositivePredictiveValue": True,
            "estimatesPlotNegativePredictiveValue": True,
            "estimatesPlotFalseDiscoveryRate": True,
            "estimatesPlotFalseOmissionRate": True,
            "estimatesPlotFalsePositiveRate": True,
            "estimatesPlotFalseNegativeRate": True,
            "estimatesPlotAccuracy": True,
            "colorTruePositive": "darkgreen",
            "colorFalseNegative": "red",
            "colorFalsePositive": "darkorange",
            "colorTrueNegative": "steelblue",
        },
    )
    jt.assert_valid_document(r_pe.document)
    stat_by_name = {row["statistic"]: row["estimate"] for row in r_pe.table("statistics").rows}
    for key_lbl, want_v in pe_spec["confusionMatrix"].items():
        if key_lbl != "Rareness":
            _assert_close(stat_by_name[key_lbl], want_v, abs_tol=1e-12)
    cm_rows = r_pe.table("confusionMatrix").rows
    _assert_close(cm_rows[1]["tot_value"], pe_spec["confusionMatrix"]["Rareness"], abs_tol=1e-12)
    _assert_close(cm_rows[2]["pos_value"], pe_spec["confusionMatrix"]["Positive predictive value"], abs_tol=1e-12)

    # 2. Data mode (binaryClassification.csv) against JAGS + analytical Beta posterior means
    dc_spec = oracle["LSbinaryclassification"]["data_binaryClassification_csv"]
    r_dc = jt.run(
        ls_binary_classification,
        ds_bc,
        {
            "introductoryText": False,
            "inputType": "data",
            "marker": dc_spec["marker"],
            "labels": dc_spec["labels"],
            "threshold": dc_spec["threshold"],
            "priorPrevalenceAlpha": dc_spec["priorPrevalenceAlpha"],
            "priorPrevalenceBeta": dc_spec["priorPrevalenceBeta"],
            "priorSensitivityAlpha": dc_spec["priorSensitivityAlpha"],
            "priorSensitivityBeta": dc_spec["priorSensitivityBeta"],
            "priorSpecificityAlpha": dc_spec["priorSpecificityAlpha"],
            "priorSpecificityBeta": dc_spec["priorSpecificityBeta"],
            "statistics": True,
            "confusionMatrix": True,
            "confusionMatrixAdditionalInfo": True,
            "confusionMatrixType": "both",
            "priorPosterior": True,
            "setSeed": True,
            "seed": 1,
            "probabilityPositivePlot": True,
            "rocPlot": True,
            "tocPlot": True,
            "prPlot": True,
            "testCharacteristicsPlot": True,
            "ppvNpvPlot": True,
            "predictiveValuesByPrevalence": True,
            "alluvialPlot": True,
            "signalDetectionPlot": True,
            "estimatesPlot": True,
            "estimatesPlotPrevalence": True,
            "estimatesPlotSensitivity": True,
            "estimatesPlotSpecificity": True,
            "estimatesPlotTruePositive": True,
            "estimatesPlotTrueNegative": True,
            "estimatesPlotFalsePositive": True,
            "estimatesPlotFalseNegative": True,
            "estimatesPlotPositivePredictiveValue": True,
            "estimatesPlotNegativePredictiveValue": True,
            "estimatesPlotFalseDiscoveryRate": True,
            "estimatesPlotFalseOmissionRate": True,
            "estimatesPlotFalsePositiveRate": True,
            "estimatesPlotFalseNegativeRate": True,
            "estimatesPlotAccuracy": True,
            "plotEstimatesType": "interval",
        },
    )
    jt.assert_valid_document(r_dc.document)
    dc_stats = {row["statistic"]: row for row in r_dc.table("statistics").rows}
    for stat_name, jags_mean in dc_spec["jags_posterior_means"].items():
        # Independent exact Beta sampler vs JAGS 30k draws matches within ~0.005
        _assert_close(dc_stats[stat_name]["estimate"], jags_mean, abs_tol=5e-3, rel_tol=2e-2)
        assert dc_stats[stat_name]["rhat"] < 1.01
        assert dc_stats[stat_name]["ssEff"] > 1000
    for stat_name, exact_mean in dc_spec["exact_beta_posterior_means"].items():
        _assert_close(dc_stats[stat_name]["estimate"], exact_mean, abs_tol=3e-3)
    assert len(r_dc.table("priorPosterior").rows) == 3

    # 3. Uncertain estimates (Beta priors only & with observed counts + unclassified tests) + error conditions
    r_unc = jt.run(
        ls_binary_classification,
        pl.DataFrame(),
        {
            "inputType": "uncertainEstimates",
            "priorPrevalenceAlpha": "2",
            "priorPrevalenceBeta": "8",
            "priorSensitivityAlpha": "16",
            "priorSensitivityBeta": "4",
            "priorSpecificityAlpha": "16",
            "priorSpecificityBeta": "4",
            "statistics": True,
            "statisticsAdditional": True,
            "estimatesPlot": True,
            "plotEstimatesType": "halfEye",
            "setSeed": True,
            "seed": 1,
        },
        encoded=True,
    )
    assert len(r_unc.table("statistics").rows) == 18

    r_obs = jt.run(
        ls_binary_classification,
        pl.DataFrame(),
        {
            "inputType": "uncertainEstimates",
            "priorPrevalenceAlpha": "1",
            "priorPrevalenceBeta": "9",
            "priorSensitivityAlpha": "8",
            "priorSensitivityBeta": "2",
            "priorSpecificityAlpha": "8",
            "priorSpecificityBeta": "2",
            "truePositive": 20,
            "falsePositive": 5,
            "falseNegative": 4,
            "trueNegative": 71,
            "positiveTests": 10,
            "negativeTests": 20,
            "statistics": True,
            "confusionMatrix": True,
            "setSeed": True,
            "seed": 1,
        },
        encoded=True,
    )
    obs_stats = {r["statistic"]: r["estimate"] for r in r_obs.table("statistics").rows}
    assert 0.1 < obs_stats["Prevalence"] < 0.4
    assert 0.7 < obs_stats["Sensitivity"] < 0.95

    # Validation error checks (> 2 levels, inverted marker means, invalid threshold)
    bad_df = pl.DataFrame(
        {
            "bin": ["1", "2", "1", "2"],
            "three": ["a", "b", "c", "a"],
            "m": [0.1, 0.9, 0.2, 0.8],
            "bad_m": [0.9, 0.1, 0.8, 0.2],
        }
    )
    with pytest.raises(ValueError, match="must have two levels"):
        jt.run(
            ls_binary_classification,
            bad_df,
            {"inputType": "data", "marker": "m", "labels": "three", "threshold": "0.5"},
            encoded=True,
        )
    with pytest.raises(ValueError, match="needs to be larger"):
        jt.run(
            ls_binary_classification,
            bad_df,
            {"inputType": "data", "marker": "bad_m", "labels": "bin", "threshold": "0.5"},
            encoded=True,
        )
    with pytest.raises(ValueError, match="threshold"):
        jt.run(
            ls_binary_classification,
            bad_df,
            {"inputType": "data", "marker": "m", "labels": "bin", "threshold": "not_valid_expr"},
            encoded=True,
        )


def test_layer1_binomial_estimation_and_testing_oracle(tmp_path: Path) -> None:
    """Layer 1: numerical parity for LSbinomialestimation & LSbinomialtesting against R testthat."""
    oracle = json.loads((FIXTURES_DIR / "classic_learn_bayes_oracle.json").read_text())
    ds_debug = jt.make_dataset(FIXTURES_DIR / "debug.csv", tmp_path / "debug.arrow")

    # 1. LSbinomialestimation default variable mode on debug.csv contBinom (0/1)
    est_spec = oracle["LSbinomialestimation"]["default_debug_contBinom"]
    r_est = jt.run(
        ls_binomial_estimation,
        ds_debug,
        {
            "dataInputType": "variable",
            "dataVariableSelected": "contBinom",
            "dataVariableSuccesses": ["0"],
            "dataVariableFailures": ["1"],
            "dataSummary": True,
            "priorAndPosteriorPointEstimate": "mean",
            "posteriorPredictionNumberOfFutureTrials": 1,
            "posteriorPredictionSummaryTable": True,
            "posteriorPredictionSummaryTablePointEstimate": "mean",
            "models": [
                {
                    "name": "Models Spike",
                    "type": "spike",
                    "spikePoint": "0.5",
                    "betaPriorAlpha": "1",
                    "betaPriorBeta": "1",
                    "truncationLower": 0,
                    "truncationUpper": 1,
                },
                {
                    "name": "Models Beta",
                    "type": "beta",
                    "spikePoint": "0.5",
                    "betaPriorAlpha": "1",
                    "betaPriorBeta": "1",
                    "truncationLower": 0,
                    "truncationUpper": 1,
                },
            ],
            "priorDistributionPlot": True,
            "posteriorDistributionPlot": True,
            "posteriorDistributionPlotType": "stacked",
            "sequentialAnalysisPointEstimatePlot": True,
            "sequentialAnalysisPointEstimatePlotUpdatingTable": True,
            "sequentialAnalysisIntervalEstimatePlot": True,
            "sequentialAnalysisIntervalEstimatePlotUpdatingTable": True,
            "sequentialAnalysisPosteriorUpdatingTable": True,
            "sequentialAnalysisStackedDistributionsPlot": True,
            "posteriorPredictionDistributionPlot": True,
        },
    )
    jt.assert_valid_document(r_est.document)
    sum_map = {r["variable"]: r["counts"] for r in r_est.table("summaryTable").rows}
    assert sum_map == est_spec["summary"]
    est_rows = r_est.table("estimatesTable").rows
    for got, want in zip(est_rows, est_spec["estimates"]):
        assert got["hypothesis"] == want["name"]
        assert got["posterior"] == want["posterior"]
        _assert_close(got["posteriorEst"], want["posteriorMean"], abs_tol=1e-12)
        assert got["prior"] == want["prior"]
        _assert_close(got["priorEst"], want["priorMean"], abs_tol=1e-12)
    pred_rows = r_est.table("predictionsTable").rows
    for got, want in zip(pred_rows, est_spec["predictions"]):
        assert got["hypothesis"] == want["name"]
        assert got["predictive"] == want["dist"]
        _assert_close(got["predictiveEst"], want["mean"], abs_tol=1e-12)
        _assert_close(got["predictiveSD"], want["sd"], abs_tol=1e-12)

    # 2. LSbinomialestimation counts (3, 6) & sequence ("1;0;0,10,1,1,0 ,1 ,\n1\n")
    cnt_spec = oracle["LSbinomialestimation"]["counts_3_6"]
    r_cnt = jt.run(
        ls_binomial_estimation,
        pl.DataFrame(),
        {
            "dataInputType": "counts",
            "dataCountsSuccesses": 3,
            "dataCountsFailures": 6,
            "models": [
                {"name": "Models 1", "type": "spike", "spikePoint": "0.5"},
                {"name": "Models 2", "type": "beta", "betaPriorAlpha": "1", "betaPriorBeta": "1"},
            ],
        },
        encoded=True,
    )
    for got, want in zip(r_cnt.table("estimatesTable").rows, cnt_spec["estimates"]):
        assert got["posterior"] == want["posterior"]
        _assert_close(got["posteriorEst"], want["posteriorMean"], abs_tol=1e-12)

    seq_spec = oracle["LSbinomialestimation"]["sequence_5_3"]
    r_seq = jt.run(
        ls_binomial_estimation,
        pl.DataFrame(),
        {
            "dataInputType": "sequence",
            "dataSequenceSequenceOfObservations": "1;0;0,10,1,1,0 ,1 ,\n1\n",
            "dataSequenceSuccesses": ["1"],
            "dataSequenceFailures": ["0"],
            "dataSummary": True,
            "models": [
                {"name": "Models 1", "type": "spike", "spikePoint": "0.5"},
                {"name": "Models 2", "type": "beta", "betaPriorAlpha": "1", "betaPriorBeta": "1"},
            ],
        },
        encoded=True,
    )
    seq_sum = {r["variable"]: r["counts"] for r in r_seq.table("summaryTable").rows}
    assert seq_sum == seq_spec["summary"]
    for got, want in zip(r_seq.table("estimatesTable").rows, seq_spec["estimates"]):
        assert got["posterior"] == want["posterior"]
        _assert_close(got["posteriorEst"], want["posteriorMean"], abs_tol=1e-12)

    # 3. LSbinomialtesting default facFive (1 vs 2,3 -> 20 successes, 40 failures)
    tst_spec = oracle["LSbinomialtesting"]["default_debug_facFive"]
    base_tst_opts = {
        "dataInputType": "variable",
        "dataVariableSelected": "facFive",
        "dataVariableSuccesses": ["1"],
        "dataVariableFailures": ["2", "3"],
        "dataSummary": True,
        "models": [
            {"name": "Hypothesis Spike", "priorWeight": "1", "type": "spike", "spikePoint": "0.5"},
            {
                "name": "Hypothesis Beta",
                "priorWeight": "1",
                "type": "beta",
                "betaPriorAlpha": "1",
                "betaPriorBeta": "1",
            },
        ],
    }
    r_tst_inc = jt.run(
        ls_binomial_testing,
        ds_debug,
        dict(base_tst_opts, priorPredictivePerformanceBfComparison="inclusion", priorPredictivePerformanceBfType="BF10"),
    )
    tst_sum = {r["variable"]: r["counts"] for r in r_tst_inc.table("summaryTable").rows}
    assert tst_sum == tst_spec["summary"]
    for got, want in zip(r_tst_inc.table("testsTable").rows, tst_spec["tests_inclusion"]):
        assert got["hypothesis"] == want["name"]
        _assert_close(got["prior"], want["prior"], abs_tol=1e-12)
        _assert_close(got["logLik"], want["logLik"], abs_tol=1e-10)
        _assert_close(got["posterior"], want["posterior"], abs_tol=1e-10)
        _assert_close(got["bf"], want["bf"], abs_tol=1e-10)

    r_tst_bf01 = jt.run(
        ls_binomial_testing,
        ds_debug,
        dict(base_tst_opts, priorPredictivePerformanceBfComparison="best", priorPredictivePerformanceBfType="BF01"),
    )
    for got, want_bf in zip(r_tst_bf01.table("testsTable").rows, tst_spec["bf01_best"]):
        _assert_close(got["bf"], want_bf, abs_tol=1e-10)

    r_tst_vs = jt.run(
        ls_binomial_testing,
        ds_debug,
        dict(
            base_tst_opts,
            priorPredictivePerformanceBfComparison="vs",
            priorPredictivePerformanceBfVsHypothesis="Hypothesis Spike",
            priorPredictivePerformanceBfType="LogBF10",
        ),
    )
    for got, want_bf in zip(r_tst_vs.table("testsTable").rows, tst_spec["logbf10_vs_spike"]):
        if isinstance(want_bf, str):
            assert got["bf"] == want_bf
        else:
            _assert_close(got["bf"], want_bf, abs_tol=1e-10)

    # 4. LSbinomialtesting 5-model facFive (1 vs 4 -> 20 successes, 20 failures)
    five_spec = oracle["LSbinomialtesting"]["five_models_facFive_1_vs_4"]
    r_five = jt.run(
        ls_binomial_testing,
        ds_debug,
        {
            "dataInputType": "variable",
            "dataVariableSelected": "facFive",
            "dataVariableSuccesses": ["1"],
            "dataVariableFailures": ["4"],
            "dataSummary": True,
            "priorPredictivePerformanceBfComparison": "inclusion",
            "priorPredictivePerformanceBfType": "BF10",
            "models": [
                {"name": "Hypothesis 1", "priorWeight": "1", "type": "beta", "betaPriorAlpha": ".1", "betaPriorBeta": "1"},
                {"name": "Hypothesis 2", "priorWeight": "1", "type": "beta", "betaPriorAlpha": "1", "betaPriorBeta": ".1"},
                {"name": "Hypothesis 3", "priorWeight": "1", "type": "spike", "spikePoint": "0.3"},
                {"name": "Hypothesis 4", "priorWeight": "1", "type": "spike", "spikePoint": "0.5"},
                {"name": "Hypothesis 5", "priorWeight": "1", "type": "spike", "spikePoint": "0.6"},
            ],
        },
    )
    five_sum = {r["variable"]: r["counts"] for r in r_five.table("summaryTable").rows}
    assert five_sum == five_spec["summary"]
    for got, want in zip(r_five.table("testsTable").rows, five_spec["tests_inclusion"]):
        assert got["hypothesis"] == want["name"]
        _assert_close(got["prior"], want["prior"], abs_tol=1e-12)
        _assert_close(got["logLik"], want["logLik"], abs_tol=1e-10)
        _assert_close(got["posterior"], want["posterior"], abs_tol=1e-10)
        _assert_close(got["bf"], want["bf"], abs_tol=1e-10)


def test_layer2_cas_warm_cache_hits(tmp_path: Path) -> None:
    """Layer 2: LocalDiskCas warm cache hits (`cas_threshold_ms=0`) across analyses."""
    cas = LocalDiskCas(tmp_path / "cas")
    ds_bc = jt.make_dataset(FIXTURES_DIR / "binaryClassification.csv", tmp_path / "bc.arrow")
    ds_debug = jt.make_dataset(FIXTURES_DIR / "debug.csv", tmp_path / "debug.arrow")

    # 1. LSgameofchance CAS hit on CI toggle
    gc_opts = {
        "players": [{"values": [1, 1]}, {"values": [2, 3]}],
        "pointsToWin": 4,
        "numberOfSimulatedGames": 400,
        "ci": False,
        "seed": 1,
    }
    r_gc_cold = jt.run(ls_game_of_chance, pl.DataFrame(), gc_opts, encoded=True, cache=cas, cas_threshold_ms=0)
    assert r_gc_cold.stats.misses_persisted >= 1
    r_gc_warm = jt.run(
        ls_game_of_chance,
        pl.DataFrame(),
        dict(gc_opts, ci=True),
        encoded=True,
        cache=cas,
        cas_threshold_ms=0,
    )
    assert r_gc_warm.stats.hits >= 1

    # 2. LSgameofskill CAS hit on CI toggle
    gs_opts = {
        "players": [{"values": [1, 1]}, {"values": [2, 3]}],
        "pointsToWin": 4,
        "numberOfSimulatedGames": 400,
        "ci": False,
        "seed": 1,
    }
    r_gs_cold = jt.run(ls_game_of_skill, pl.DataFrame(), gs_opts, encoded=True, cache=cas, cas_threshold_ms=0)
    assert r_gs_cold.stats.misses_persisted >= 1
    r_gs_warm = jt.run(
        ls_game_of_skill,
        pl.DataFrame(),
        dict(gs_opts, ci=True),
        encoded=True,
        cache=cas,
        cas_threshold_ms=0,
    )
    assert r_gs_warm.stats.hits >= 1

    # 3. LSBuffonsneedlesimulation CAS hit on CI / prior / highlight / plot toggles
    bs_opts = {
        "numberOfThrows": 120,
        "lengthToDistanceProportion": 80,
        "ciLevel": 0.95,
        "seed": 1,
        "showNeedlePlot": True,
    }
    r_bs_cold = jt.run(ls_buffons_needle_simulation, pl.DataFrame(), bs_opts, encoded=True, cache=cas, cas_threshold_ms=0)
    assert r_bs_cold.stats.misses_persisted >= 1
    r_bs_warm = jt.run(
        ls_buffons_needle_simulation,
        pl.DataFrame(),
        dict(bs_opts, ciLevel=0.90, priorAlpha=2, priorBeta=2, priorPosteriorPi=True, highlight=True),
        encoded=True,
        cache=cas,
        cas_threshold_ms=0,
    )
    assert r_bs_warm.stats.hits >= 1

    # 4. LSbinaryclassification CAS hit on plots / CM display toggles (reuses posterior draws & thresh sweep!)
    bc_opts = {
        "inputType": "data",
        "marker": "marker",
        "labels": "condition",
        "threshold": "0",
        "priorPrevalenceAlpha": 1,
        "priorPrevalenceBeta": 9,
        "priorSensitivityAlpha": 8,
        "priorSensitivityBeta": 2,
        "priorSpecificityAlpha": 8,
        "priorSpecificityBeta": 2,
        "statistics": True,
        "rocPlot": True,
        "setSeed": True,
        "seed": 1,
    }
    r_bc_cold = jt.run(ls_binary_classification, ds_bc, bc_opts, cache=cas, cas_threshold_ms=0)
    assert r_bc_cold.stats.misses_persisted >= 2
    r_bc_warm = jt.run(
        ls_binary_classification,
        ds_bc,
        dict(
            bc_opts,
            confusionMatrix=True,
            confusionMatrixType="text",
            iconPlot=True,
            alluvialPlot=True,
            prPlot=True,
            estimatesPlot=True,
        ),
        cache=cas,
        cas_threshold_ms=0,
    )
    assert r_bc_warm.stats.hits >= 2

    # 5. LSbinomialtesting CAS hit on BF type / prediction plot toggles
    bt_opts = {
        "dataInputType": "variable",
        "dataVariableSelected": "facFive",
        "dataVariableSuccesses": ["1"],
        "dataVariableFailures": ["2", "3"],
        "models": [
            {"name": "Hypothesis Spike", "priorWeight": "1", "type": "spike", "spikePoint": "0.5"},
            {"name": "Hypothesis Beta", "priorWeight": "1", "type": "beta", "betaPriorAlpha": "1", "betaPriorBeta": "1"},
        ],
        "priorPredictivePerformanceBfType": "BF10",
    }
    r_bt_cold = jt.run(ls_binomial_testing, ds_debug, bt_opts, cache=cas, cas_threshold_ms=0)
    assert r_bt_cold.stats.misses_persisted >= 1
    r_bt_warm = jt.run(
        ls_binomial_testing,
        ds_debug,
        dict(
            bt_opts,
            priorPredictivePerformanceBfType="LogBF10",
            priorPredictivePerformanceAccuracyPlot=True,
            sequentialAnalysisPredictivePerformancePlot=True,
        ),
        cache=cas,
        cas_threshold_ms=0,
    )
    assert r_bt_warm.stats.hits >= 1


def test_layer3_d11_encoding_and_all_plot_modes() -> None:
    """Layer 3: D11 `_end` encoding, integer factors (0/1), QML envelopes, and EVERY plot mode."""
    df_bc = pl.read_csv(FIXTURES_DIR / "binaryClassification.csv")
    df_debug = pl.read_csv(FIXTURES_DIR / "debug.csv")

    enc_bc = pl.DataFrame(
        {
            "Marker Score (α)": df_bc["marker"],
            "Disease Status [+/-]": df_bc["condition"],
        }
    )
    enc_bin = pl.DataFrame(
        {
            "Binary Flag (0/1)": df_debug["contBinom"],
            "Rating [1..5]": df_debug["facFive"],
        }
    )

    # 1. LSbinaryclassification with D11 _end column names & ALL remaining plot modes
    r_bc_all = jt.run(
        ls_binary_classification,
        enc_bc,
        {
            "inputType": "data",
            "marker": "Marker Score (α)",
            "labels": "Disease Status [+/-]",
            "threshold": "0",
            "statistics": True,
            "confusionMatrix": True,
            "priorPosterior": True,
            "probabilityPositivePlot": True,
            "probabilityPositivePlotAll": True,
            "iconPlot": True,
            "areaPlot": True,
            "alluvialPlot": True,
            "signalDetectionPlot": True,
            "rocPlot": True,
            "tocPlot": True,
            "prPlot": True,
            "testCharacteristicsPlot": True,
            "ppvNpvPlot": True,
            "predictiveValuesByPrevalence": True,
            "estimatesPlot": True,
            "plotEstimatesType": "halfEye",
            "setSeed": True,
            "seed": 42,
        },
        encoded=True,
    )
    jt.assert_valid_document(r_bc_all.document)
    jt.assert_no_leaked_tokens(r_bc_all.document)
    expected_bc_plots = {
        "probabilityPositivePlot",
        "iconPlot",
        "areaPlot",
        "alluvialPlot",
        "signalDetectionPlot",
        "rocPlot",
        "tocPlot",
        "prPlot",
        "testCharacteristicsPlot",
        "ppvNpvPlot",
        "predictiveValuesByPrevalence",
        "estimatesPlot",
    }
    assert expected_bc_plots.issubset(set(r_bc_all.node_ids))

    # 2. LSbinomialestimation across ALL plot combinations & truncated Beta
    est_models = [
        {"name": "M1 Spike", "type": "spike", "spikePoint": "0.5"},
        {
            "name": "M2 TruncBeta",
            "type": "beta",
            "betaPriorAlpha": "2",
            "betaPriorBeta": "3",
            "truncationLower": 0.1,
            "truncationUpper": 0.9,
        },
    ]
    for p_type in ("overlying", "stacked", "individual"):
        r_est_p = jt.run(
            ls_binomial_estimation,
            enc_bin,
            {
                "dataInputType": "variable",
                "dataVariableSelected": "Binary Flag (0/1)",
                "dataVariableSuccesses": ["1"],
                "dataVariableFailures": ["0"],
                "models": est_models,
                "priorDistributionPlot": True,
                "priorDistributionPlotType": p_type,
                "priorDistributionPlotIndividualCi": True,
                "priorDistributionPlotIndividualPointEstimate": True,
                "posteriorDistributionPlot": True,
                "posteriorDistributionPlotType": p_type,
                "posteriorDistributionPlotIndividualCi": True,
                "posteriorDistributionPlotIndividualPointEstimate": True,
                "posteriorDistributionPlotObservedProportion": True,
                "posteriorDistributionPloPriorDistribution": True,
                "sequentialAnalysisPointEstimatePlot": True,
                "sequentialAnalysisPointEstimatePlotCi": True,
                "sequentialAnalysisPointEstimatePlotCiType": "HPD",
                "sequentialAnalysisIntervalEstimatePlot": True,
                "sequentialAnalysisIntervalEstimatePlotType": "stacked" if p_type == "stacked" else "overlying",
                "sequentialAnalysisStackedDistributionsPlot": p_type == "stacked",
                "posteriorPredictionNumberOfFutureTrials": 12,
                "posteriorPredictionDistributionPlot": True,
                "posteriorPredictionDistributionPlotType": p_type,
                "posteriorPredictionDistributionPlotAsSampleProportion": p_type == "individual",
                "posteriorPredictionDistributionPlotIndividualCi": True,
                "posteriorPredictionDistributionPlotIndividualPointEstimate": True,
                "posteriorPredictionDistributionPlotPredictionsTable": True,
            },
            encoded=True,
        )
        jt.assert_valid_document(r_est_p.document)
        jt.assert_no_leaked_tokens(r_est_p.document)

    # 3. LSbinomialtesting across ALL plot combinations (conditional, joint, marginal)
    tst_models = [
        {"name": "H0", "priorWeight": "1", "type": "spike", "spikePoint": "0.5"},
        {
            "name": "H1",
            "priorWeight": "2",
            "type": "beta",
            "betaPriorAlpha": "2",
            "betaPriorBeta": "2",
            "truncationLower": 0.2,
            "truncationUpper": 0.8,
        },
    ]
    for mode in ("conditional", "joint", "marginal"):
        r_tst_p = jt.run(
            ls_binomial_testing,
            enc_bin,
            {
                "dataInputType": "variable",
                "dataVariableSelected": "Rating [1..5]",
                "dataVariableSuccesses": ["1", "2"],
                "dataVariableFailures": ["3", "4", "5"],
                "models": tst_models,
                "priorDistributionPlot": True,
                "priorDistributionPlotType": mode,
                "priorDistributionPlotMarginalCi": True,
                "priorDistributionPlotMarginalPointEstimate": True,
                "posteriorDistributionPlot": True,
                "posteriorDistributionPlotType": mode,
                "posteriorDistributionPlotMarginalCi": True,
                "posteriorDistributionPlotMarginalPointEstimate": True,
                "posteriorDistributionPlotObservedProportion": True,
                "priorAndPosteriorDistributionPlot": True,
                "priorAndPosteriorDistributionPlotType": mode,
                "priorPredictivePerformanceDistributionPlot": True,
                "priorPredictivePerformanceDistributionPlotType": mode,
                "priorPredictivePerformanceDistributionPlotMarginalCi": True,
                "priorPredictivePerformanceDistributionPlotObservedNumberOfSuccessess": True,
                "priorPredictivePerformanceDistributionPlotPredictionsTable": True,
                "priorPredictivePerformanceAccuracyPlot": True,
                "priorPredictivePerformanceAccuracyPlotType": "marginal" if mode == "marginal" else "conditional",
                "sequentialAnalysisPredictivePerformancePlot": True,
                "sequentialAnalysisPredictivePerformancePlotType": mode,
                "sequentialAnalysisPredictivePerformancePlotUpdatingTable": True,
                "posteriorPredictionNumberOfFutureTrials": 8,
                "posteriorPredictionDistributionPlot": True,
                "posteriorPredictionDistributionPlotType": mode,
                "posteriorPredictionSummaryTable": True,
                "posteriorPredictionDistributionPlotPredictionsTable": True,
            },
            encoded=True,
        )
        jt.assert_valid_document(r_tst_p.document)
        jt.assert_no_leaked_tokens(r_tst_p.document)


@pytest.mark.parametrize(
    ("bf_type", "expected_label"),
    [
        ("BF10", "BF\u2081\u2080"),
        ("BF01", "BF\u2080\u2081"),
        ("LogBF10", "log(BF\u2081\u2080)"),
    ],
)
def test_regression_binomial_testing_sequential_bf_header(bf_type: str, expected_label: str) -> None:
    """Regression: sequential BF plot must use `jbayes.bf_header` (not removed `_bf_header_label`)."""
    df = pl.DataFrame(
        {
            "rating_five": [
                "1", "3", "2", "4", "1", "5", "2", "3", "4", "1",
                "2", "3", "1", "4", "2", "3", "5", "1", "4", "2",
            ]
        }
    )
    models = [
        {"name": "H0 Spike", "priorWeight": "1", "type": "spike", "spikePoint": "0.5"},
        {
            "name": "H1 Uniform",
            "priorWeight": "2",
            "type": "beta",
            "betaPriorAlpha": "1",
            "betaPriorBeta": "1",
            "truncationLower": 0.0,
            "truncationUpper": 1.0,
        },
    ]
    res = jt.run(
        ls_binomial_testing,
        df,
        {
            "dataInputType": "variable",
            "dataVariableSelected": "rating_five",
            "dataVariableSuccesses": ["1", "2"],
            "dataVariableFailures": ["3", "4"],
            "models": models,
            "sequentialAnalysisPredictivePerformancePlot": True,
            "sequentialAnalysisPredictivePerformancePlotType": "BF",
            "sequentialAnalysisPredictivePerformancePlotBfComparison": "inclusion",
            "sequentialAnalysisPredictivePerformancePlotBfType": bf_type,
            "sequentialAnalysisPredictivePerformancePlotUpdatingTable": True,
        },
    )
    assert res.document.status == "complete"
    jt.assert_valid_document(res.document)
    assert "sequentialAnalysisPredictivePerformancePlot" in res.node_ids
    assert "tableIterative" in res.node_ids
    seq_plot = next(n for n in res.document.nodes if n.id == "sequentialAnalysisPredictivePerformancePlot")
    assert expected_label in json.dumps(seq_plot.spec, ensure_ascii=False)


def _flatten_vl_layers(spec: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if "layer" in spec:
        for ly in spec["layer"]:
            out.extend(_flatten_vl_layers(ly))
    else:
        out.append(spec)
    return out


def test_p1_visual_parity_plots_regression() -> None:
    """Regression suite for Learn Bayes P1 plot fixes (clipping, labels, ticks, legends, dual-axis)."""
    # 1. Rare-prevalence binary classification: padded estimatesPlot, alluvial Pos/Neg labels, 7 x-ticks
    r_bc = jt.run(
        ls_binary_classification,
        pl.DataFrame(),
        {
            "inputType": "pointEstimates",
            "prevalence": 0.002,
            "sensitivity": 0.9,
            "specificity": 0.95,
            "alluvialPlot": True,
            "testCharacteristicsPlot": True,
            "ppvNpvPlot": True,
            "estimatesPlot": True,
            "estimatesPlotPrevalence": True,
            "estimatesPlotSensitivity": True,
            "estimatesPlotSpecificity": True,
        },
        encoded=True,
    )
    jt.assert_valid_document(r_bc.document)

    est_spec = next(n for n in r_bc.document.nodes if n.id == "estimatesPlot").spec
    est_layers = _flatten_vl_layers(est_spec)
    pt_layers = [
        ly for ly in est_layers
        if (ly["mark"]["type"] if isinstance(ly["mark"], dict) else ly["mark"]) == "point"
    ]
    assert pt_layers, "Expected point mark in estimatesPlot"
    assert pt_layers[0]["mark"].get("clip") is False
    x_sc = pt_layers[0]["encoding"]["x"]["scale"]
    assert x_sc["domain"] == [0.0, 1.0]
    assert x_sc["nice"] is False
    assert x_sc["padding"] >= 10

    alluv_spec = next(n for n in r_bc.document.nodes if n.id == "alluvialPlot").spec
    alluv_json = json.dumps(alluv_spec)
    assert '"Pos"' in alluv_json and '"Neg"' in alluv_json
    alluv_texts = [
        ly for ly in _flatten_vl_layers(alluv_spec)
        if (ly["mark"]["type"] if isinstance(ly["mark"], dict) else ly["mark"]) == "text"
    ]
    assert alluv_texts, "Expected stratum text layer in alluvialPlot"

    for pid in ("testCharacteristicsPlot", "ppvNpvPlot"):
        c_spec = next(n for n in r_bc.document.nodes if n.id == pid).spec
        c_layers = _flatten_vl_layers(c_spec)
        assert any(
            ly.get("encoding", {}).get("x", {}).get("axis", {}).get("tickCount") == 7
            for ly in c_layers
        ), f"{pid} should cap x-axis tickCount to 7"

    # 2. Binomial estimation: outside-CI legend label (not "Normal"), nice=False discrete x-domain,
    #    unclipped rotated observed cross, and ascending sequential stacked facet order
    r_est = jt.run(
        ls_binomial_estimation,
        pl.DataFrame(),
        {
            "dataInputType": "sequence",
            "dataSequenceSequenceOfObservations": "S,F,S,S,F,S",
            "dataSequenceSuccesses": "S",
            "dataSequenceFailures": "F",
            "models": [
                {"name": "TruncBeta", "type": "beta", "betaPriorAlpha": "2", "betaPriorBeta": "3",
                 "truncationLower": 0.1, "truncationUpper": 0.9},
            ],
            "posteriorDistributionPlot": True,
            "posteriorDistributionPlotType": "individual",
            "posteriorDistributionPlotObservedProportion": True,
            "posteriorDistributionPlotIndividualCi": True,
            "posteriorDistributionPlotIndividualCiType": "HPD",
            "posteriorPredictionNumberOfFutureTrials": 10,
            "posteriorPredictionDistributionPlot": True,
            "posteriorPredictionDistributionPlotType": "individual",
            "posteriorPredictionDistributionPlotAsSampleProportion": True,
            "posteriorPredictionDistributionPlotIndividualCi": True,
            "posteriorPredictionDistributionPlotIndividualCiType": "HPD",
            "sequentialAnalysisStackedDistributionsPlot": True,
        },
        encoded=True,
    )
    jt.assert_valid_document(r_est.document)

    # Observed cross on individual posterior is rotated 45 deg and unclipped
    post_spec = next(n for n in r_est.document.nodes if n.id.startswith("plotsPosterior")).spec
    cross_layers = [
        ly for ly in _flatten_vl_layers(post_spec)
        if isinstance(ly.get("mark"), dict) and ly["mark"].get("shape") == "cross"
    ]
    assert cross_layers
    assert cross_layers[0]["mark"].get("angle") == 45
    assert cross_layers[0]["mark"].get("clip") is False

    # Discrete prediction legend labels "Inside CI" / "Outside CI" (never "Normal") and nice=False on all layers
    pred_spec = next(n for n in r_est.document.nodes if n.id.startswith("posteriorPredictionDistributionPlot")).spec
    pred_json = json.dumps(pred_spec)
    assert '"Inside CI"' in pred_json and '"Outside CI"' in pred_json
    assert '"Normal"' not in pred_json
    for ly in _flatten_vl_layers(pred_spec):
        x_enc = ly.get("encoding", {}).get("x")
        if isinstance(x_enc, dict) and "scale" in x_enc:
            assert x_enc["scale"].get("nice") is False

    # Sequential stacked panels ascending (Obs 0 -> Obs 6) with height == 60
    stk_spec = next(n for n in r_est.document.nodes if n.id.startswith("plotsIterativeStacked")).spec
    panels = stk_spec["vconcat"]
    assert len(panels) == 7
    assert '"Obs 0"' in json.dumps(panels[0]) and '"Obs 6"' in json.dumps(panels[-1])
    assert panels[0]["height"] == 60

    # 3. Binomial testing: dual independent y-axes on mixed spike+beta marginal prior/posterior
    #    and observed marker present on joint overlying prior predictive plot
    r_tst = jt.run(
        ls_binomial_testing,
        pl.DataFrame(),
        {
            "dataInputType": "counts",
            "dataCountsSuccesses": 7,
            "dataCountsFailures": 3,
            "models": [
                {"name": "H0", "priorWeight": "1", "type": "spike", "spikePoint": "0.5"},
                {"name": "H1", "priorWeight": "2", "type": "beta", "betaPriorAlpha": "2", "betaPriorBeta": "2"},
            ],
            "priorAndPosteriorDistributionPlot": True,
            "priorAndPosteriorDistributionPlotType": "marginal",
            "posteriorDistributionPlotObservedProportion": True,
            "priorPredictivePerformanceDistributionPlot": True,
            "priorPredictivePerformanceDistributionPlotType": "joint",
            "priorPredictivePerformanceDistributionPlotObservedNumberOfSuccessess": True,
        },
        encoded=True,
    )
    jt.assert_valid_document(r_tst.document)

    pp_spec = next(n for n in r_tst.document.nodes if n.id == "priorAndPosterior_marginal").spec
    assert pp_spec.get("resolve", {}).get("scale", {}).get("y") == "independent"
    pp_json = json.dumps(pp_spec)
    assert '"Density"' in pp_json and '"Probability"' in pp_json

    joint_spec = next(n for n in r_tst.document.nodes if n.id == "priorPredictiveDistributionPlot").spec
    joint_cross = [
        ly for ly in _flatten_vl_layers(joint_spec)
        if isinstance(ly.get("mark"), dict) and ly["mark"].get("shape") == "cross"
    ]
    assert joint_cross, "Joint overlying prior predictive plot must include observed cross marker"
    assert joint_cross[0]["mark"].get("angle") == 45
    assert joint_cross[0]["mark"].get("clip") is False
    # Data for observed marker must use 'prob' matching y encoding
    obs_ds_name = joint_cross[0]["data"]["name"]
    obs_rows = joint_spec["datasets"][obs_ds_name]
    assert obs_rows and "prob" in obs_rows[0] and obs_rows[0]["prob"] == 0.0
