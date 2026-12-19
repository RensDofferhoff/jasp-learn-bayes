"""Problem of Points analyses (`LSgameofchance`, `LSgameofskill`)."""

from __future__ import annotations

import itertools
import math
from typing import Any

import altair as alt
import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy import special, stats

import jasp

from ._common import hdi_samples, unwrap_qml


def _coerce_players(raw: Any) -> list[list[float]]:
    v = unwrap_qml(raw)
    if v is None:
        return [[1.0, 0.0], [1.0, 0.0]]
    if isinstance(v, list):
        if len(v) == 0:
            return [[1.0, 0.0], [1.0, 0.0]]
        parsed: list[list[float]] = []
        for item in v:
            item = unwrap_qml(item)
            if isinstance(item, dict) and "values" in item:
                vals = item["values"]
                if isinstance(vals, (list, tuple)) and len(vals) >= 2:
                    parsed.append([float(vals[0]), float(vals[1])])
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                parsed.append([float(item[0]), float(item[1])])
        return parsed
    return [[1.0, 0.0], [1.0, 0.0]]


class _ProblemOfPointsBaseOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    players: list[list[float]] = Field(default_factory=lambda: [[1.0, 0.0], [1.0, 0.0]])
    points_to_win: int = Field(default=2, alias="pointsToWin")
    number_of_simulated_games: int = Field(default=500, alias="numberOfSimulatedGames", ge=100)
    ci: bool = True
    seed: int = 1

    @model_validator(mode="before")
    @classmethod
    def _coerce(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        if "players" in out:
            raw_p = unwrap_qml(out["players"])
            if isinstance(raw_p, list) and len(raw_p) == 0:
                out["players"] = []
            else:
                out["players"] = _coerce_players(raw_p)
        return out


class LSGameOfChanceOptions(_ProblemOfPointsBaseOptions):
    pass


class LSGameOfSkillOptions(_ProblemOfPointsBaseOptions):
    pass


def _validate_players(
    players: list[list[float]], points_to_win: int, *, mode: str
) -> tuple[np.ndarray, np.ndarray]:
    n_players = len(players)
    if n_players < 2:
        raise ValueError("Warning: The number of players must be at least 2. Adjust the inputs!")
    if n_players > 9:
        raise ValueError("Warning: The number of players must be at most 9. Adjust the inputs!")
    if points_to_win < 1:
        raise ValueError("Warning: The number of point(s) required to win should be at least 1!")

    first_vals = np.array([float(p[0]) for p in players], dtype=np.float64)
    x_points = np.array([float(p[1]) for p in players], dtype=np.float64)
    if np.any(first_vals < 0.0) or np.any(x_points < 0.0) or not np.all(np.isfinite(first_vals)) or not np.all(np.isfinite(x_points)):
        raise ValueError("Warning: No negative input values! Adjust the inputs!")
    if float(np.sum(first_vals)) <= 0.0 and mode == "chance":
        raise ValueError("Warning: The probabilities of winning a point must not all be zero! Adjust the inputs!")
    if float(np.sum(first_vals + x_points)) <= 0.0 and mode == "skill":
        raise ValueError("Warning: At least one player must have positive prior skill or points.")

    x_int = np.rint(x_points).astype(np.int64)
    if int(np.max(x_int)) >= points_to_win:
        winner_idx = int(np.argmax(x_int))
        letter = chr(65 + winner_idx)
        raise ValueError(f"Warning: Player {letter} has already won the game. Adjust the inputs!")

    return first_vals, x_int


@jasp.step(cache="auto")
def _compute_chance_analytical(
    prob_win: list[float], x_points: list[int], points_to_win: int
) -> list[float]:
    p = np.asarray(prob_win, dtype=np.float64)
    p = p / float(np.sum(p))
    k = int(points_to_win) - np.asarray(x_points, dtype=np.int64)
    n_players = len(p)

    if n_players == 2:
        if p[0] <= 0.0:
            p0 = 0.0
        elif p[0] >= 1.0:
            p0 = 1.0
        else:
            p0 = float(stats.nbinom.cdf(int(k[1]) - 1, int(k[0]), float(p[0])))
        return [p0, 1.0 - p0]

    # Exact Negative-Multinomial summation across all other players' scores < k_j
    out: list[float] = []
    for idx in range(n_players):
        jasp.check_cancelled()
        if p[idx] <= 0.0:
            out.append(0.0)
            continue
        order = [idx] + [j for j in range(n_players) if j != idx]
        ko = k[order]
        po = p[order]
        beta = int(ko[0])

        # Filter out players with p == 0 (they can only ever get 0 points)
        active_ranges: list[range] = []
        active_p: list[float] = []
        for kj, pj in zip(ko[1:], po[1:]):
            if pj > 0.0:
                active_ranges.append(range(int(kj)))
                active_p.append(float(pj))
        if not active_ranges:
            out.append(1.0)
            continue

        total_states = 1
        for r in active_ranges:
            total_states *= len(r)
        jasp.check_limit("combinations", total_states, 2_000_000, title="Game of Chance Analytical")

        p_rest = np.asarray(active_p, dtype=np.float64)
        log_p_rest = np.log(p_rest)
        log_p0 = math.log(float(po[0]))
        g_beta = float(special.gammaln(beta))

        total_prob = 0.0
        chunk_size = 50_000
        it = itertools.product(*active_ranges)
        while True:
            jasp.check_cancelled()
            chunk = list(itertools.islice(it, chunk_size))
            if not chunk:
                break
            y = np.asarray(chunk, dtype=np.int64)
            y_sum = np.sum(y, axis=1)
            log_terms = (
                special.gammaln(beta + y_sum)
                - g_beta
                - np.sum(special.gammaln(y + 1), axis=1)
                + y @ log_p_rest
                + beta * log_p0
            )
            total_prob += float(np.sum(np.exp(log_terms)))
        out.append(total_prob)
    return out


@jasp.step(cache="always")
def _simulate_chance_games(
    prob_win: list[float], x_points: list[int], points_to_win: int, n_sim: int, seed: int
) -> dict[str, Any]:
    p = np.asarray(prob_win, dtype=np.float64)
    p = p / float(np.sum(p))
    k_init = int(points_to_win) - np.asarray(x_points, dtype=np.int64)
    n_players = len(p)

    rng = np.random.default_rng(int(seed))
    remaining = np.broadcast_to(k_init, (n_sim, n_players)).copy()
    winners = np.full(n_sim, -1, dtype=np.int64)
    active = np.ones(n_sim, dtype=bool)
    cdf = np.cumsum(p)
    cdf[-1] = 1.0

    step_idx = 0
    while np.any(active):
        step_idx += 1
        if step_idx % 32 == 0:
            jasp.check_cancelled()
        n_act = int(np.sum(active))
        u = rng.random(n_act)
        chosen = np.searchsorted(cdf, u, side="right")
        chosen = np.minimum(chosen, n_players - 1)
        act_indices = np.flatnonzero(active)
        remaining[act_indices, chosen] -= 1
        done_mask = remaining[act_indices, chosen] <= 0
        if np.any(done_mask):
            done_games = act_indices[done_mask]
            winners[done_games] = chosen[done_mask]
            active[done_games] = False

    counts = np.bincount(winners, minlength=n_players)
    p_sim = (counts / float(n_sim)).tolist()

    # Cumulative win rate of Player A (index 0) across simulated games 1..n_sim
    a_wins = (winners == 0).astype(np.float64)
    cum_wins_a = np.cumsum(a_wins)
    game_idx = np.arange(1, n_sim + 1, dtype=np.float64)
    cum_p_a = (cum_wins_a / game_idx).tolist()

    return {
        "p_sim": p_sim,
        "cum_wins_a": cum_wins_a.tolist(),
        "cum_p_a": cum_p_a,
    }


@jasp.step(cache="auto")
def _compute_skill_analytical(
    prior_skill: list[float], x_points: list[int], points_to_win: int
) -> list[float]:
    alpha = np.asarray(prior_skill, dtype=np.float64)
    x = np.asarray(x_points, dtype=np.int64)
    n_players = len(alpha)
    a_post = x.astype(np.float64) + alpha
    y_req = int(points_to_win) - x

    out: list[float] = []
    for idx in range(n_players):
        jasp.check_cancelled()
        if a_post[idx] <= 0.0:
            out.append(0.0)
            continue
        order = [idx] + [j for j in range(n_players) if j != idx]
        yo = y_req[order]
        ao = a_post[order]
        y0 = int(yo[0])
        a0 = float(ao[0])

        active_ranges: list[range] = []
        active_a: list[float] = []
        for yj, aj in zip(yo[1:], ao[1:]):
            if aj > 0.0:
                active_ranges.append(range(int(yj)))
                active_a.append(float(aj))
        if not active_ranges:
            out.append(1.0)
            continue

        total_states = 1
        for r in active_ranges:
            total_states *= len(r)
        jasp.check_limit("combinations", total_states, 2_000_000, title="Game of Skill Analytical")

        a_rest = np.asarray(active_a, dtype=np.float64)
        a_sum = a0 + float(np.sum(a_rest))
        lp2 = float(special.gammaln(a_sum) - special.gammaln(a0) - np.sum(special.gammaln(a_rest)))
        g_y0 = float(special.gammaln(y0))

        total_prob = 0.0
        chunk_size = 50_000
        it = itertools.product(*active_ranges)
        while True:
            jasp.check_cancelled()
            chunk = list(itertools.islice(it, chunk_size))
            if not chunk:
                break
            y = np.asarray(chunk, dtype=np.int64)
            y_sum = np.sum(y, axis=1) + y0
            lp1 = special.gammaln(y_sum) - (g_y0 + np.sum(special.gammaln(y + 1), axis=1))
            lp3 = (
                special.gammaln(y0 + a0)
                + np.sum(special.gammaln(y + a_rest), axis=1)
                - special.gammaln(y_sum + a_sum)
            )
            total_prob += float(np.sum(np.exp(lp1 + lp2 + lp3)))
        out.append(total_prob)
    return out


@jasp.step(cache="always")
def _simulate_skill_games(
    prior_skill: list[float], x_points: list[int], points_to_win: int, n_sim: int, seed: int
) -> dict[str, Any]:
    alpha = np.asarray(prior_skill, dtype=np.float64)
    x_init = np.asarray(x_points, dtype=np.int64)
    n_players = len(alpha)

    rng = np.random.default_rng(int(seed))
    record = np.broadcast_to(x_init, (n_sim, n_players)).copy()
    winners = np.full(n_sim, -1, dtype=np.int64)
    active = np.ones(n_sim, dtype=bool)

    step_idx = 0
    while np.any(active):
        step_idx += 1
        if step_idx % 32 == 0:
            jasp.check_cancelled()
        act_indices = np.flatnonzero(active)
        weights = record[act_indices].astype(np.float64) + alpha[None, :]
        probs = weights / np.sum(weights, axis=1, keepdims=True)
        cdfs = np.cumsum(probs, axis=1)
        cdfs[:, -1] = 1.0
        u = rng.random((len(act_indices), 1))
        chosen = np.sum(cdfs < u, axis=1)
        chosen = np.minimum(chosen, n_players - 1)
        record[act_indices, chosen] += 1
        done_mask = record[act_indices, chosen] >= points_to_win
        if np.any(done_mask):
            done_games = act_indices[done_mask]
            winners[done_games] = chosen[done_mask]
            active[done_games] = False

    counts = np.bincount(winners, minlength=n_players)
    p_sim = (counts / float(n_sim)).tolist()

    a_wins = (winners == 0).astype(np.float64)
    cum_wins_a = np.cumsum(a_wins)
    game_idx = np.arange(1, n_sim + 1, dtype=np.float64)
    cum_p_a = (cum_wins_a / game_idx).tolist()

    return {
        "p_sim": p_sim,
        "cum_wins_a": cum_wins_a.tolist(),
        "cum_p_a": cum_p_a,
    }


@jasp.step(cache="always")
def _compute_cumulative_hpd(
    cum_wins_a: list[float], n_players: int, seed: int
) -> tuple[list[float], list[float]]:
    n_sim = len(cum_wins_a)
    rng = np.random.default_rng(int(seed) + 101)
    wins = np.asarray(cum_wins_a, dtype=np.float64)
    games = np.arange(1, n_sim + 1, dtype=np.float64)
    # Beta(wins + 1, losses + (n_players - 1)) is the exact marginal of Dirichlet(wins + 1, ..., losses + 1)
    a_param = wins + 1.0
    b_param = (games - wins) + float(max(n_players - 1, 1))
    draws = rng.beta(a_param[:, None], b_param[:, None], size=(n_sim, 1000))
    lower = np.empty(n_sim, dtype=np.float64)
    upper = np.empty(n_sim, dtype=np.float64)
    for i in range(n_sim):
        if (i % 256) == 0:
            jasp.check_cancelled()
        lo, hi = hdi_samples(draws[i], mass=0.95)
        lower[i] = lo
        upper[i] = hi
    return lower.tolist(), upper.tolist()


def _build_win_prob_plot(
    p_analytical_a: float,
    cum_p_a: list[float],
    hpd_bounds: tuple[list[float], list[float]] | None,
) -> alt.LayerChart:
    n_sim = len(cum_p_a)
    games = list(range(1, n_sim + 1))

    x_enc = alt.X("game:Q", title="Number of Simulated Games", scale=alt.Scale(domain=[0, n_sim]))
    y_title = "p(A Wins the Game)"
    y_scale = alt.Scale(domain=[0.0, 1.0])

    layers: list[alt.Chart] = []

    if hpd_bounds is not None:
        lo, hi = hpd_bounds
        band_df = pl.DataFrame({"game": games, "lo": lo, "hi": hi})
        layers.append(
            alt.Chart(band_df)
            .mark_area(opacity=0.30, clip=True)
            .encode(
                x=x_enc,
                y=alt.Y("lo:Q", title=y_title, scale=y_scale),
                y2="hi:Q",
                tooltip=[
                    alt.Tooltip("game:Q", title="Games"),
                    alt.Tooltip("lo:Q", format=".3f", title="95% HPD Lower"),
                    alt.Tooltip("hi:Q", format=".3f", title="95% HPD Upper"),
                ],
            )
        )

    lines_df = pl.DataFrame(
        {
            "game": games + games,
            "prob": [float(p_analytical_a)] * n_sim + [float(v) for v in cum_p_a],
            "series": ["Analytical"] * n_sim + ["Simulated"] * n_sim,
        }
    )
    lines = (
        alt.Chart(lines_df)
        .mark_line(strokeWidth=2.0)
        .encode(
            x=x_enc,
            y=alt.Y("prob:Q", title=y_title, scale=y_scale),
            color=alt.Color("series:N", title=None, sort=["Simulated", "Analytical"]),
            strokeDash=alt.StrokeDash(
                "series:N",
                title=None,
                sort=["Simulated", "Analytical"],
                scale=alt.Scale(domain=["Simulated", "Analytical"], range=[[1, 0], [6, 4]]),
            ),
            tooltip=[
                alt.Tooltip("series:N", title="Estimate"),
                alt.Tooltip("game:Q", title="Games"),
                alt.Tooltip("prob:Q", format=".4f", title="Probability"),
            ],
        )
    )
    layers.append(lines)
    return (
        alt.layer(*layers)
        .resolve_scale(color="shared")
        .resolve_legend(color="shared")
        .properties(width=480, height=320)
    )


@jasp.analysis("LSgameofchance", options_model=LSGameOfChanceOptions)
def ls_game_of_chance(data: jasp.Dataset | None, opts: LSGameOfChanceOptions) -> jasp.Report:
    """Problem of Points: Game of Chance."""
    prob_raw, x_points = _validate_players(opts.players, opts.points_to_win, mode="chance")
    prob_norm = (prob_raw / float(np.sum(prob_raw))).tolist()
    x_list = x_points.tolist()

    p_analytical = _compute_chance_analytical(prob_norm, x_list, opts.points_to_win)
    sim_res = _simulate_chance_games(
        prob_norm, x_list, opts.points_to_win, opts.number_of_simulated_games, opts.seed
    )
    hpd_bounds = (
        _compute_cumulative_hpd(sim_res["cum_wins_a"], len(prob_norm), opts.seed)
        if opts.ci
        else None
    )

    report = jasp.Report()
    rows = [
        {
            "players": chr(65 + i),
            "pPoint": float(prob_norm[i]),
            "pointsGained": int(x_list[i]),
            "pA": float(p_analytical[i]),
            "pS": float(sim_res["p_sim"][i]),
        }
        for i in range(len(prob_norm))
    ]
    report.table(
        "summaryTable",
        title="Summary Table",
        columns=[
            jasp.TableColumn(key="players", label="Players", type="string"),
            jasp.TableColumn(key="pPoint", label="p(win 1 point)", type="number"),
            jasp.TableColumn(key="pointsGained", label="Points Gained", type="int"),
            jasp.TableColumn(key="pA", label="Analytical", overtitle="p(win the game)", type="number"),
            jasp.TableColumn(key="pS", label="Simulated", overtitle="p(win the game)", type="number"),
        ],
        rows=rows,
    )
    report.plot(
        "ciPlot",
        "Probability of Player A Winning",
        _build_win_prob_plot(p_analytical[0], sim_res["cum_p_a"], hpd_bounds),
    )
    return report


@jasp.analysis("LSgameofskill", options_model=LSGameOfSkillOptions)
def ls_game_of_skill(data: jasp.Dataset | None, opts: LSGameOfSkillOptions) -> jasp.Report:
    """Problem of Points: Game of Skill."""
    prior_raw, x_points = _validate_players(opts.players, opts.points_to_win, mode="skill")
    prior_list = prior_raw.tolist()
    x_list = x_points.tolist()

    p_analytical = _compute_skill_analytical(prior_list, x_list, opts.points_to_win)
    sim_res = _simulate_skill_games(
        prior_list, x_list, opts.points_to_win, opts.number_of_simulated_games, opts.seed
    )
    hpd_bounds = (
        _compute_cumulative_hpd(sim_res["cum_wins_a"], len(prior_list), opts.seed)
        if opts.ci
        else None
    )

    report = jasp.Report()
    rows = [
        {
            "players": chr(65 + i),
            "prior": float(prior_list[i]),
            "points": int(x_list[i]),
            "pA": float(p_analytical[i]),
            "pS": float(sim_res["p_sim"][i]),
        }
        for i in range(len(prior_list))
    ]
    report.table(
        "summaryTable",
        title="Summary Table",
        columns=[
            jasp.TableColumn(key="players", label="Players", type="string"),
            jasp.TableColumn(key="prior", label="Prior Skill", type="number"),
            jasp.TableColumn(key="points", label="Points Gained", type="int"),
            jasp.TableColumn(key="pA", label="Analytical", overtitle="p(win the game)", type="number"),
            jasp.TableColumn(key="pS", label="Simulated", overtitle="p(win the game)", type="number"),
        ],
        rows=rows,
    )
    report.plot(
        "ciPlot",
        "Probability of Player A Winning",
        _build_win_prob_plot(p_analytical[0], sim_res["cum_p_a"], hpd_bounds),
    )
    return report
