"""
Does lineup / player information improve the match-outcome model?  An honest, walk-forward test.

    python -m src.lineup_experiment                    # writes lineup_results.csv (+ lineup_results_paired.csv)

Models, all scored on exactly the same validation matches:

  LR_31 (2015 history)   the current production model: 31 features, trained from 2015-16.
  LR_31                  the same 31 features, but trained on the SAME window as the lineup models
                         (2016-17 onward, matches with player rows). The fair baseline.
  LR_31+A                31 + expected-XI features (built only from information available 24 hours
                         before kickoff). This is the candidate production model.
  LR_31+B (oracle)       31 + the XI that actually started the match. UPPER BOUND ONLY: real lineups
                         are public ~75 minutes before kickoff, so this can never be used in the
                         24-hour pick path. It measures what knowing the lineup would be worth.
  XGB_31+A               gradient boosting on 31 + A, for reference.
  LR_31+placebo          31 + the A columns shuffled across matches within each season. Shows what
                         merely adding 11 uninformative columns costs the logistic model.
  Bookmaker (opening)   de-vigged non-closing "Avg"/"B365" pre-match prices (src/odds.py, read-only).
                         The fairer yardstick for a pick made a day ahead.
  Bookmaker (closing)   de-vigged "AvgC"/"B365C" closing prices. They already contain lineups,
                         injuries and late money, so they are a demanding benchmark for the 24h model.

Nothing here is tuned on the validation seasons: every lineup setting is a constant fixed in
advance in src/lineup_features.py, and every variant that was run is reported.
"""

import argparse
import pathlib

import numpy as np
import pandas as pd

from src.backtest import evaluate_model_performance, walk_forward_backtest
from src.benchmark import (MATCH_KEYS, PROB_COLUMNS, odds_for_results, paired_comparison, per_match_brier,
                           per_match_log_loss)
from src.data_loader import load_epl_data, load_epl_odds
from src.data_validator import canonicalize_team_names
from src.features import FEATURE_COLUMNS, build_feature_table
from src.lineup_features import (LINEUP_FEATURE_COLUMNS, VARIANT_ACTUAL, VARIANT_EXPECTED, build_lineup_features)
from src.models import LogisticRegressionModel, XGBoostModel
from src.player_data import load_player_data, match_coverage

START_SEASON = 2015
END_SEASON = 2026
FIRST_LINEUP_SEASON = 2016   # 2015-16 has no player data
VALIDATION_SEASONS = [2021, 2022, 2023, 2024, 2025, 2026]  # same as `python main.py benchmark`

OPENING_SOURCES = ("Avg", "B365")
CLOSING_SOURCES = ("AvgC", "B365C")

A_SUFFIX, B_SUFFIX, PLACEBO_SUFFIX = "", "_actualxi", "_placebo"
A_COLUMNS = list(LINEUP_FEATURE_COLUMNS)
B_COLUMNS = [c + B_SUFFIX for c in LINEUP_FEATURE_COLUMNS]
PLACEBO_COLUMNS = [c + PLACEBO_SUFFIX for c in LINEUP_FEATURE_COLUMNS]

BASE_FULL = "LR_31 (2015 history)"
BASE = "LR_31"
MODEL_A = "LR_31+A (expected XI)"
MODEL_B = "LR_31+B (actual XI, ORACLE)"
MODEL_XGB = "XGB_31+A (expected XI)"
MODEL_PLACEBO = "LR_31+placebo (shuffled A)"
BOOK_OPEN = "Bookmaker (opening)"
BOOK_CLOSE = "Bookmaker (closing)"
MODEL_ORDER = [BASE_FULL, BASE, MODEL_A, MODEL_B, MODEL_XGB, MODEL_PLACEBO, BOOK_OPEN, BOOK_CLOSE]

PLACEBO_SEED = 12345


# ---------------------------------------------------------------------------
# Building the table
# ---------------------------------------------------------------------------

def attach_lineup_features(feature_table: pd.DataFrame, expected: pd.DataFrame, actual: pd.DataFrame,
                           coverage: pd.DataFrame, placebo_seed: int = PLACEBO_SEED) -> pd.DataFrame:
    """
    Add the A columns, the B columns (suffixed), the placebo columns and a `covered` flag to the
    31-feature table. Existing columns and their values are untouched.
    """
    keys = ["Date", "HomeTeam", "AwayTeam"]
    table = feature_table.merge(expected[keys + A_COLUMNS], on=keys, how="left", validate="one_to_one")
    b = actual[keys + LINEUP_FEATURE_COLUMNS].rename(columns=dict(zip(LINEUP_FEATURE_COLUMNS, B_COLUMNS)))
    table = table.merge(b, on=keys, how="left", validate="one_to_one")
    flags = coverage.rename(columns={"match_date": "Date"})[keys + ["covered"]]
    table = table.merge(flags, on=keys, how="left", validate="one_to_one")
    table["covered"] = table["covered"].fillna(False).astype(bool)

    rng = np.random.default_rng(placebo_seed)
    placebo = pd.DataFrame(index=table.index, columns=PLACEBO_COLUMNS, dtype=float)
    for _, season_rows in table.groupby("Season").groups.items():
        order = rng.permutation(len(season_rows))
        placebo.loc[season_rows, PLACEBO_COLUMNS] = table.loc[season_rows, A_COLUMNS].to_numpy()[order]
    table[PLACEBO_COLUMNS] = placebo
    return table


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def _aligned(frame: pd.DataFrame, model: str) -> tuple:
    rows = frame[frame["model"] == model].sort_values(MATCH_KEYS)
    return rows[PROB_COLUMNS].to_numpy(dtype=float), rows["actual_result"].to_numpy(dtype=int)


def _book_rows(matches: pd.DataFrame, prefix: str, name: str) -> pd.DataFrame:
    rows = matches[MATCH_KEYS + ["season", "actual_result"]].copy()
    rows["model"] = name
    rows[PROB_COLUMNS] = matches[[f"{prefix}_home", f"{prefix}_draw", f"{prefix}_away"]].to_numpy()
    rows["predicted_result"] = np.argmax(rows[PROB_COLUMNS].to_numpy(), axis=1)
    return rows


def run_experiment(start_season=START_SEASON, end_season=END_SEASON, validation_seasons=VALIDATION_SEASONS,
                   raw_dir="data/raw", player_dir="data/players", n_boot=10_000, include_xgboost=True) -> dict:
    results_df = canonicalize_team_names(load_epl_data(start_season, end_season, raw_dir))
    players = load_player_data(FIRST_LINEUP_SEASON, end_season, player_dir)
    feature_table = build_feature_table(results_df)

    expected = build_lineup_features(results_df, players, VARIANT_EXPECTED)
    actual = build_lineup_features(results_df, players, VARIANT_ACTUAL)
    _, per_match = match_coverage(players, results_df)
    table = attach_lineup_features(feature_table, expected, actual, per_match)

    # ---- which matches can be used -------------------------------------------------
    lineup_window = table[(table["Season"] >= FIRST_LINEUP_SEASON) & table["covered"]]
    total_by_season = table[table["Season"] >= FIRST_LINEUP_SEASON].groupby("Season").size()
    covered_by_season = lineup_window.groupby("Season").size()
    uncovered = (total_by_season - covered_by_season.reindex(total_by_season.index).fillna(0)).astype(int)
    uncovered = uncovered[uncovered > 0].to_dict()

    # ---- walk-forward predictions ------------------------------------------------
    full_models = {BASE_FULL: LogisticRegressionModel(FEATURE_COLUMNS)}
    window_models = {
        BASE: LogisticRegressionModel(FEATURE_COLUMNS),
        MODEL_A: LogisticRegressionModel(FEATURE_COLUMNS + A_COLUMNS),
        MODEL_B: LogisticRegressionModel(FEATURE_COLUMNS + B_COLUMNS),
        MODEL_PLACEBO: LogisticRegressionModel(FEATURE_COLUMNS + PLACEBO_COLUMNS),
    }
    if include_xgboost:
        window_models[MODEL_XGB] = XGBoostModel(FEATURE_COLUMNS + A_COLUMNS)
    predictions = pd.concat([
        walk_forward_backtest(table, full_models, validation_seasons),
        walk_forward_backtest(lineup_window, window_models, validation_seasons),
    ], ignore_index=True)

    # ---- bookmaker benchmarks, joined after the models have predicted ---------------
    matches = predictions[predictions["model"] == BASE][MATCH_KEYS + ["season", "actual_result"]].copy()
    odds_df = canonicalize_team_names(load_epl_odds(start_season, end_season, raw_dir))
    opening = odds_for_results(matches, odds_df, sources=OPENING_SOURCES)
    closing = odds_for_results(matches, odds_df, sources=CLOSING_SOURCES)
    for name in ("home", "draw", "away"):
        matches[f"open_{name}"] = opening[f"book_{name}"].to_numpy()
        matches[f"close_{name}"] = closing[f"book_{name}"].to_numpy()
    matches["open_source"] = opening["book_source"].to_numpy()
    matches["close_source"] = closing["book_source"].to_numpy()
    has_odds = matches[[f"{p}_{o}" for p in ("open", "close") for o in ("home", "draw", "away")]].notna().all(axis=1)
    used = matches[has_odds]
    no_odds_by_season = matches[~has_odds].groupby("season").size().to_dict()

    keep = predictions.merge(used[MATCH_KEYS], on=MATCH_KEYS, how="inner")
    frame = pd.concat([keep, _book_rows(used, "open", BOOK_OPEN), _book_rows(used, "close", BOOK_CLOSE)],
                      ignore_index=True)
    names = [n for n in MODEL_ORDER if n in set(frame["model"])]

    metrics = pd.DataFrame([evaluate_model_performance(frame, n) for n in names])
    scores = {}
    for n in names:
        probs, actual_result = _aligned(frame, n)
        scores[n] = {"log_loss": per_match_log_loss(probs, actual_result), "brier": per_match_brier(probs, actual_result)}

    def compare(a, b, metric="log_loss"):
        if a not in scores or b not in scores:
            return None
        label = "brier_score" if metric == "brier" else metric
        return paired_comparison(a, scores[a][metric], b, scores[b][metric], label, n_boot=n_boot)

    pairs = [
        (MODEL_A, BASE), (MODEL_A, BASE_FULL), (BASE, BASE_FULL), (MODEL_PLACEBO, BASE),
        (MODEL_B, MODEL_A), (MODEL_B, BASE),
        (MODEL_XGB, MODEL_A),
        (MODEL_A, BOOK_OPEN), (BASE, BOOK_OPEN), (MODEL_B, BOOK_OPEN),
        (MODEL_A, BOOK_CLOSE), (MODEL_B, BOOK_CLOSE), (BOOK_OPEN, BOOK_CLOSE),
    ]
    paired = [row for a, b in pairs for metric in ("log_loss", "brier") if (row := compare(a, b, metric))]

    ordered = frame[frame["model"] == BASE].sort_values(MATCH_KEYS)
    by_season = pd.DataFrame({"season": ordered["season"].to_numpy(),
                              **{n: scores[n]["log_loss"] for n in names}}).groupby("season").agg(
        matches=(names[0], "size"), **{n: (n, "mean") for n in names})

    return {
        "metrics": metrics, "paired": pd.DataFrame(paired), "by_season": by_season,
        "matches_used": int(len(used)), "validation_matches": int(len(matches)),
        "no_odds_by_season": no_odds_by_season, "uncovered_by_season": uncovered,
        "training_matches": int(len(lineup_window)), "n_boot": n_boot,
        "open_sources": used["open_source"].value_counts().to_dict(),
        "close_sources": used["close_source"].value_counts().to_dict(),
        "expected_xi_incomplete": int(((expected["home_xi_size"] < 11) | (expected["away_xi_size"] < 11)).sum()),
        "table": table,
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def print_experiment(out: dict) -> None:
    print("\n" + "=" * 100)
    print("LINEUP EXPERIMENT: does player / lineup information improve the model? (walk-forward)")
    print("=" * 100)
    print(f"Validation matches scored: {out['matches_used']} of {out['validation_matches']} "
          f"(seasons {VALIDATION_SEASONS[0]}-{VALIDATION_SEASONS[-1]}); every model and both bookmaker "
          f"columns are scored on exactly these.")
    if out["no_odds_by_season"] or out["uncovered_by_season"]:
        print(f"Dropped for no player rows (all seasons 2016+): {out['uncovered_by_season'] or 'none'}; "
              f"dropped for missing odds, by season: {out['no_odds_by_season'] or 'none'}.")
    print(f"Lineup-model training pool: {out['training_matches']} matches from 2016-17 onward (all seasons, before the "
          f"walk-forward cut). Matches where a team's expected XI had fewer than 11 identifiable players "
          f"(season openers, newly promoted teams, first matchdays of the data): {out['expected_xi_incomplete']} of the whole table.")
    print(f"Opening-odds sources: {out['open_sources']}; closing-odds sources: {out['close_sources']}.")
    print("LR_31+B uses the lineup that actually started: matchday information, an UPPER BOUND, never usable 24 hours ahead.")

    print("\n" + out["metrics"][["model", "matches", "log_loss", "brier_score", "accuracy", "macro_f1"]]
          .to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nLog loss by season:")
    print(out["by_season"].to_string(float_format=lambda x: f"{x:.4f}"))
    print(f"\nPaired differences a - b (negative = a better), {out['n_boot']:,}-resample bootstrap 95% CI over matches:")
    for row in out["paired"].itertuples():
        print(f"  {row.comparison:<62} {row.metric:<12} {row.mean_difference:+.4f}  "
              f"[{row.ci_low:+.4f}, {row.ci_high:+.4f}]  -> {row.verdict}")
    print("Intervals treat matches as independent (slightly generous); treat borderline results as unproven.")


def save_experiment(out: dict, path="lineup_results.csv") -> tuple:
    path = pathlib.Path(path)
    paired_path = path.with_name(f"{path.stem}_paired{path.suffix}")
    metrics = out["metrics"].copy()
    metrics["note"] = metrics["model"].map({
        BASE_FULL: "production baseline, trained from 2015-16",
        BASE: "same features, trained on the lineup-model window (2016-17+, covered matches)",
        MODEL_A: "candidate: expected XI, 24h-safe",
        MODEL_B: "ORACLE upper bound: real XI, matchday info, not usable 24h ahead",
        MODEL_XGB: "reference: boosted trees on 31 + A",
        MODEL_PLACEBO: "31 + shuffled A columns (cost of 11 noise columns)",
        BOOK_OPEN: "de-vigged opening (non-closing Avg/B365) odds",
        BOOK_CLOSE: "de-vigged closing odds (include lineups/injuries)",
    })
    metrics["matches_scored"] = out["matches_used"]
    metrics.to_csv(path, index=False)
    out["paired"].to_csv(paired_path, index=False)
    return path, paired_path


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Walk-forward test of lineup features (see module docstring).")
    parser.add_argument("--bootstrap", type=int, default=10_000, help="Bootstrap resamples (default 10000)")
    parser.add_argument("--no-xgboost", action="store_true", help="Skip the XGBoost reference model")
    parser.add_argument("--output", default="lineup_results.csv", help="Metrics CSV path (default lineup_results.csv)")
    args = parser.parse_args(argv)
    out = run_experiment(n_boot=args.bootstrap, include_xgboost=not args.no_xgboost)
    print_experiment(out)
    paths = save_experiment(out, args.output)
    print(f"\nSaved {paths[0]} and {paths[1]}")


if __name__ == "__main__":
    main()
