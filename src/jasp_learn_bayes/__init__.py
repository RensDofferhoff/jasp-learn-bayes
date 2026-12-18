"""JASP Learn Bayes (NEO) module in pure Python."""

from importlib.resources import files
from pathlib import Path

import jasp

from .binary_classification import LSBinaryClassificationOptions, ls_binary_classification
from .binomial_estimation import LSBinomialEstimationOptions, ls_binomial_estimation
from .binomial_testing import LSBinomialTestingOptions, ls_binomial_testing
from .buffons_needle import (
    LSBuffonsNeedleManipulationOptions,
    LSBuffonsNeedleSimulationOptions,
    ls_buffons_needle_manipulation,
    ls_buffons_needle_simulation,
)
from .problem_of_points import (
    LSGameOfChanceOptions,
    LSGameOfSkillOptions,
    ls_game_of_chance,
    ls_game_of_skill,
)

_UI_DIR = Path(str(files("jasp_learn_bayes") / "jaspLearnBayesNeo"))

MODULE = jasp.JaspModule(
    name="jaspLearnBayesNeo",
    version="0.1.0",
    analyses={
        "LSbinaryclassification": ls_binary_classification,
        "LSbinomialestimation": ls_binomial_estimation,
        "LSbinomialtesting": ls_binomial_testing,
        "LSgameofchance": ls_game_of_chance,
        "LSgameofskill": ls_game_of_skill,
        "LSBuffonsneedlesimulation": ls_buffons_needle_simulation,
        "LSBuffonsneedlemanipulation": ls_buffons_needle_manipulation,
    },
    isolation="shared",
    ui_dir=_UI_DIR if _UI_DIR.is_dir() else None,
)

__all__ = [
    "LSBinaryClassificationOptions",
    "LSBinomialEstimationOptions",
    "LSBinomialTestingOptions",
    "LSBuffonsNeedleManipulationOptions",
    "LSBuffonsNeedleSimulationOptions",
    "LSGameOfChanceOptions",
    "LSGameOfSkillOptions",
    "MODULE",
    "ls_binary_classification",
    "ls_binomial_estimation",
    "ls_binomial_testing",
    "ls_buffons_needle_manipulation",
    "ls_buffons_needle_simulation",
    "ls_game_of_chance",
    "ls_game_of_skill",
]
