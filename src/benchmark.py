"""
Walk-forward benchmark: our model against de-vigged bookmaker odds, the Elo
baseline and the majority-class baseline, all scored on exactly the same matches.

The odds are only ever scored as a competing forecaster. They are joined onto the
walk-forward predictions AFTER the models have been trained and have predicted, and
they never reach the feature table (see src/odds.py).
"""

import pathlib

import numpy as np
import pandas as pd

from src.backtest import evaluate_model_performance, print_model_comparison_table, walk_forward_backtest
from src.data_loader import load_epl_data, load_epl_odds
from src.data_validator import canonicalize_team_names
from src.features import build_feature_table
from src.models import N_CLASSES, EloModel, LogisticRegressionModel, MajorityBaseline
from src.odds import (BOOK_MARGIN_COLUMN, BOOK_PROB_COLUMNS, BOOK_SOURCE_COLUMN, DEFAULT_SOURCES,
                      SOURCE_GROUPS, bookmaker_probabilities)

BOOK_EXTRA = BOOK_PROB_COLUMNS + [BOOK_SOURCE_COLUMN, BOOK_MARGIN_COLUMN]

MODEL_NAME = "LogisticRegression"
BOOKMAKER = "Bookmaker"
MATCH_KEYS = ["date", "home_team", "away_team"]
PROB_COLUMNS = ["p_home", "p_draw", "p_away"]
CALIBRATION_BINS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
PROB_FLOOR = 1e-15  # same clipping the tracker uses; keeps log(0) finite for the majority baseline


class ClassFrequencyBaseline(MajorityBaseline):
    """
    The majority baseline with honest probabilities. It picks the same class as
    MajorityBaseline (so accuracy and F1 are identical), but predicts the training class
    frequencies instead of 1/0/0. A forecast of exactly 0 for outcomes that then happen
    makes log loss meaningless (about 20), and no clipping fixes that: the penalty is
    still ~35 per miss. models.MajorityBaseline is unchanged.
    """

    def fit(self, df_train):
        super().fit(df_train)
        counts = np.bincount(df_train["Result"].to_numpy(dtype=int), minlength=N_CLASSES) + 1  # Laplace smoothing
        self.frequencies = counts / counts.sum()
        return self

    def predict_proba(self, df_query):
        return np.tile(self.frequencies, (len(df_query), 1))


# ---------------------------------------------------------------------------
# Per-match scores and statistics
# ---------------------------------------------------------------------------

def per_match_log_loss(probs: np.ndarray, actual: np.ndarray) -> np.ndarray:
    probs = np.asarray(probs, dtype=float)
    probs = probs / probs.sum(axis=1, keepdims=True)
    return -np.log(np.clip(probs[np.arange(len(actual)), actual], PROB_FLOOR, 1.0))


def per_match_brier(probs: np.ndarray, actual: np.ndarray) -> np.ndarray:
    probs = np.asarray(probs, dtype=float)
    probs = probs / probs.sum(axis=1, keepdims=True)
    return ((probs - np.eye(3)[actual]) ** 2).sum(axis=1)


def bootstrap_mean_ci(values, n_boot: int = 10_000, level: float = 0.95, seed: int = 0, chunk: int = 500):
    """Percentile bootstrap CI for the mean of `values`, resampling matches. Returns (mean, low, high)."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = []
    for start in range(0, n_boot, chunk):
        size = min(chunk, n_boot - start)
        sample = rng.integers(0, len(values), size=(size, len(values)))
        means.append(values[sample].mean(axis=1))
    means = np.concatenate(means)
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(means, [tail, 100 - tail])
    return float(values.mean()), float(low), float(high)


def paired_comparison(name_a: str, loss_a, name_b: str, loss_b, metric: str, **bootstrap_args) -> dict:
    """
    Per-match score difference a - b (lower is better for log loss and Brier, so a
    negative difference means `a` is better), with a bootstrap CI over matches.
    """
    diff = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    mean, low, high = bootstrap_mean_ci(diff, **bootstrap_args)
    if low > 0:
        verdict = f"{name_a} is worse than {name_b}"
    elif high < 0:
        verdict = f"{name_a} is better than {name_b}"
    else:
        verdict = "no clear difference"
    return {
        "comparison": f"{name_a} - {name_b}", "metric": metric, "matches": len(diff),
        "mean_difference": mean, "ci_low": low, "ci_high": high,
        "share_a_better": float((diff < 0).mean()), "verdict": verdict,
    }


def calibration_table(probs: np.ndarray, actual: np.ndarray, bins=CALIBRATION_BINS) -> pd.DataFrame:
    """
    Reliability table pooled over the three outcomes: every (match, outcome) pair
    contributes its predicted probability and whether that outcome happened. In a
    well-calibrated forecaster, mean_predicted is close to observed_rate in every bin.
    """
    predicted = np.asarray(probs, dtype=float).ravel()
    happened = np.eye(3)[actual].ravel()
    bucket = np.clip(np.digitize(predicted, bins[1:-1], right=False), 0, len(bins) - 2)
    rows = []
    for b in range(len(bins) - 1):
        in_bin = bucket == b
        if in_bin.any():
            rows.append({
                "bin": f"{bins[b]:.1f}-{bins[b + 1]:.1f}", "n": int(in_bin.sum()),
                "mean_predicted": float(predicted[in_bin].mean()), "observed_rate": float(happened[in_bin].mean()),
            })
    return pd.DataFrame(rows)


def expected_calibration_error(table: pd.DataFrame) -> float:
    """Average |predicted - observed| across bins, weighted by bin size."""
    weights = table["n"] / table["n"].sum()
    return float((weights * (table["mean_predicted"] - table["observed_rate"]).abs()).sum())


def outcome_calibration(probs: np.ndarray, actual: np.ndarray) -> pd.DataFrame:
    """Mean predicted probability against the observed frequency for each of home / draw / away."""
    probs = np.asarray(probs, dtype=float)
    return pd.DataFrame({
        "outcome": ["Home", "Draw", "Away"],
        "mean_predicted": probs.mean(axis=0),
        "observed_rate": np.eye(3)[actual].mean(axis=0),
    })


# ---------------------------------------------------------------------------
# Joining odds onto walk-forward predictions
# ---------------------------------------------------------------------------

def odds_for_results(results: pd.DataFrame, odds_df: pd.DataFrame, method="proportional",
                     sources=DEFAULT_SOURCES) -> pd.DataFrame:
    """
    `results` with book_home/draw/away and book_source columns added by match
    (date, home, away). Matches with no usable odds get NaN. Row count and order
    are unchanged.
    """
    book = bookmaker_probabilities(odds_df, method=method, sources=sources)
    lookup = pd.DataFrame({
        "date": odds_df["Date"], "home_team": odds_df["HomeTeam"], "away_team": odds_df["AwayTeam"],
        **{c: book[c] for c in BOOK_EXTRA},
    })
    merged = results.merge(lookup, on=MATCH_KEYS, how="left", validate="many_to_one")
    if len(merged) != len(results):
        raise RuntimeError("Joining odds changed the number of predictions. Check for duplicate matches.")
    return merged


def comparison_frame(results: pd.DataFrame, model_name: str) -> pd.DataFrame:
    """
    Walk-forward predictions restricted to matches that have odds, plus a "Bookmaker"
    forecaster whose probabilities are the de-vigged odds. `results` must already have
    the book_* columns (see odds_for_results). Every model ends up with the same matches.
    """
    has_odds = results[BOOK_PROB_COLUMNS].notna().all(axis=1)
    kept = results[has_odds]
    book = kept[kept["model"] == model_name].copy()
    book["model"] = BOOKMAKER
    book[PROB_COLUMNS] = book[BOOK_PROB_COLUMNS].to_numpy()
    book["predicted_result"] = np.argmax(book[PROB_COLUMNS].to_numpy(), axis=1)
    return pd.concat([kept.drop(columns=BOOK_EXTRA), book.drop(columns=BOOK_EXTRA)], ignore_index=True)


def _aligned(frame: pd.DataFrame, model: str) -> tuple:
    """(probs, actual) for one model, ordered by match so models line up row for row."""
    rows = frame[frame["model"] == model].sort_values(MATCH_KEYS)
    return rows[PROB_COLUMNS].to_numpy(dtype=float), rows["actual_result"].to_numpy(dtype=int)


def odds_set_comparison(results: pd.DataFrame, odds_df: pd.DataFrame, model_name: str = MODEL_NAME,
                        method: str = "proportional", groups=None, n_boot: int = 10_000) -> pd.DataFrame:
    """
    Model vs bookmaker for each odds group (default: closing and opening prices) on the
    SAME matches, namely those that have usable odds in every group. `results` is the raw
    walk-forward output (no book columns). One row per group, with paired bootstrap CIs
    for the log loss and Brier differences (model - bookmaker; positive = model worse).
    """
    groups = groups or SOURCE_GROUPS
    joined = {name: odds_for_results(results, odds_df, method, sources) for name, sources in groups.items()}
    usable = None
    for frame in joined.values():
        has = frame[frame["model"] == model_name].set_index(MATCH_KEYS)[BOOK_PROB_COLUMNS].notna().all(axis=1)
        usable = has if usable is None else usable & has
    common = usable[usable].index.to_frame(index=False)

    rows = []
    for name, frame in joined.items():
        frame = comparison_frame(frame, model_name).merge(common, on=MATCH_KEYS)
        model_probs, actual = _aligned(frame, model_name)
        book_probs, _ = _aligned(frame, BOOKMAKER)
        elo_probs, _ = _aligned(frame, "Elo")
        model_ll, book_ll = per_match_log_loss(model_probs, actual), per_match_log_loss(book_probs, actual)
        log_loss_row = paired_comparison(model_name, model_ll, BOOKMAKER, book_ll, "log_loss", n_boot=n_boot)
        brier_row = paired_comparison(model_name, per_match_brier(model_probs, actual), BOOKMAKER,
                                      per_match_brier(book_probs, actual), "brier_score", n_boot=n_boot)
        rows.append({
            "odds_set": name, "sources": ",".join(groups[name]), "matches": len(actual),
            "model_log_loss": model_ll.mean(), "bookmaker_log_loss": book_ll.mean(),
            "elo_log_loss": per_match_log_loss(elo_probs, actual).mean(),
            "model_accuracy": float((model_probs.argmax(axis=1) == actual).mean()),
            "bookmaker_accuracy": float((book_probs.argmax(axis=1) == actual).mean()),
            "log_loss_diff": log_loss_row["mean_difference"],
            "log_loss_ci_low": log_loss_row["ci_low"], "log_loss_ci_high": log_loss_row["ci_high"],
            "brier_diff": brier_row["mean_difference"],
            "brier_ci_low": brier_row["ci_low"], "brier_ci_high": brier_row["ci_high"],
            "verdict": log_loss_row["verdict"],
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def run_benchmark(start_season, end_season, validation_seasons, method="proportional",
                  sources=DEFAULT_SOURCES, raw_dir="data/raw", n_boot=10_000, compare_sets=True) -> dict:
    """
    Run the walk-forward comparison the way `main.py run` does (train on earlier seasons,
    score each validation season), without saving any model. Returns a dict with the
    metrics table, paired comparisons and bookkeeping; printing is done by print_benchmark.
    "Our model" is the default LogisticRegression.
    """
    model_name = MODEL_NAME
    df = canonicalize_team_names(load_epl_data(start_season, end_season, raw_dir))
    feature_table = build_feature_table(df)  # no odds in here, by construction

    models = {"Majority": ClassFrequencyBaseline(), "Elo": EloModel(), model_name: LogisticRegressionModel()}
    results = walk_forward_backtest(feature_table, models, validation_seasons)

    odds_df = canonicalize_team_names(load_epl_odds(start_season, end_season, raw_dir))
    walk_forward = results
    results = odds_for_results(results, odds_df, method, sources)

    one_model = results[results["model"] == model_name]
    total = len(one_model)
    with_odds = one_model[BOOK_PROB_COLUMNS].notna().all(axis=1)
    dropped = one_model[~with_odds].groupby("season").size().to_dict()
    source_counts = one_model.loc[with_odds, BOOK_SOURCE_COLUMN].value_counts().to_dict()
    mean_margin = float(one_model.loc[with_odds, BOOK_MARGIN_COLUMN].mean())

    frame = comparison_frame(results, model_name)
    order = [model_name, BOOKMAKER, "Elo", "Majority"]
    metrics = []
    for name in order:
        probs, actual = _aligned(frame, name)
        row = evaluate_model_performance(frame, name)
        row["calibration_error"] = expected_calibration_error(calibration_table(probs, actual))
        metrics.append(row)

    scores = {}
    for name in order:
        probs, actual = _aligned(frame, name)
        scores[name] = {"log_loss": per_match_log_loss(probs, actual), "brier": per_match_brier(probs, actual)}
    boot = {"n_boot": n_boot}
    paired = [
        paired_comparison(model_name, scores[model_name]["log_loss"], BOOKMAKER, scores[BOOKMAKER]["log_loss"],
                          "log_loss", **boot),
        paired_comparison(model_name, scores[model_name]["brier"], BOOKMAKER, scores[BOOKMAKER]["brier"],
                          "brier_score", **boot),
        paired_comparison(model_name, scores[model_name]["log_loss"], "Elo", scores["Elo"]["log_loss"],
                          "log_loss", **boot),
        paired_comparison(BOOKMAKER, scores[BOOKMAKER]["log_loss"], "Elo", scores["Elo"]["log_loss"],
                          "log_loss", **boot),
    ]

    seasons = frame[frame["model"] == model_name].sort_values(MATCH_KEYS)["season"].to_numpy()
    by_season = pd.DataFrame({
        "season": seasons,
        model_name: scores[model_name]["log_loss"],
        BOOKMAKER: scores[BOOKMAKER]["log_loss"],
        "Elo": scores["Elo"]["log_loss"],
    }).groupby("season").agg(matches=(model_name, "size"), **{n: (n, "mean") for n in (model_name, BOOKMAKER, "Elo")})

    calibration = {name: calibration_table(*_aligned(frame, name)) for name in (model_name, BOOKMAKER)}
    outcome_cal = {name: outcome_calibration(*_aligned(frame, name)) for name in (model_name, BOOKMAKER)}
    return {
        "model_name": model_name, "method": method, "sources": tuple(sources),
        "metrics": pd.DataFrame(metrics), "paired": pd.DataFrame(paired), "by_season": by_season,
        "calibration": calibration, "outcome_calibration": outcome_cal,
        "total_matches": total, "matches_used": int(with_odds.sum()), "dropped_by_season": dropped,
        "odds_sets": (odds_set_comparison(walk_forward, odds_df, model_name, method, n_boot=n_boot)
                      if compare_sets else None),
        "source_counts": source_counts, "mean_margin": mean_margin, "n_boot": n_boot,
    }


def _indent(text: str) -> str:
    return "\n".join("    " + line for line in text.splitlines())


def print_odds_sets(sets: pd.DataFrame, method: str, n_boot: int) -> None:
    print("\n" + "-" * 80)
    print(f"MODEL vs CLOSING vs OPENING ODDS (same {sets['matches'].iloc[0]} matches in each row)")
    print("-" * 80)
    print("Closing prices absorb lineup news and late money, so they are the toughest yardstick. Opening is the "
          "pre-match price taken earlier in the week, a fairer comparison for a pick made a day or more ahead.")
    table = sets[["odds_set", "matches", "model_log_loss", "bookmaker_log_loss", "elo_log_loss",
                  "model_accuracy", "bookmaker_accuracy"]]
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"Model minus bookmaker, {n_boot:,}-resample bootstrap 95% CI (positive = model worse):")
    for row in sets.itertuples():
        print(f"  {row.odds_set:<8} log loss {row.log_loss_diff:+.4f} [{row.log_loss_ci_low:+.4f}, {row.log_loss_ci_high:+.4f}]"
              f"   Brier {row.brier_diff:+.4f} [{row.brier_ci_low:+.4f}, {row.brier_ci_high:+.4f}]  -> {row.verdict}")


def print_benchmark(out: dict) -> None:
    model_name = out["model_name"]
    used, total = out["matches_used"], out["total_matches"]
    print("\n" + "=" * 80)
    print("BENCHMARK: model vs bookmaker odds (walk-forward validation seasons)")
    print("=" * 80)
    print(f"Matches scored: {used} of {total} validation matches.")
    if out["dropped_by_season"]:
        detail = ", ".join(f"{season}: {n}" for season, n in sorted(out["dropped_by_season"].items()))
        print(f"Dropped for missing odds: {total - used} ({detail}). Every forecaster below is scored on the same {used}.")
    else:
        print("No matches were dropped for missing odds.")
    mix = ", ".join(f"{name}: {n}" for name, n in out["source_counts"].items())
    print(f"Odds source per match (in order of preference {', '.join(out['sources'])}): {mix}. "
          f"Average margin removed: {out['mean_margin']:.1%} (method: {out['method']}).")
    if any(name.endswith("C") for name in out["source_counts"]):
        print("Closing prices include team news and late money that arrive after our model would "
              "have to commit, so they are a demanding yardstick.")

    metrics = out["metrics"].copy()
    metrics["model"] = metrics["model"].replace({model_name: f"{model_name} (ours)"})
    print_model_comparison_table(metrics.to_dict("records"))
    print(metrics[["model", "calibration_error"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("calibration_error: average gap between predicted and observed frequency (0 is perfect).")
    print("Majority picks the most common training result (same accuracy and F1 as before) but is scored with "
          "the training class frequencies as probabilities;\n1/0/0 probabilities would give a meaningless log loss of about 20.")

    print("\nLog loss by season (lower is better):")
    print(out["by_season"].to_string(float_format=lambda x: f"{x:.4f}"))

    print("\nCalibration (pooled over home/draw/away; predicted vs how often it happened):")
    for name, table in out["calibration"].items():
        print(f"  {name}")
        print(_indent(table.to_string(index=False, float_format=lambda x: f"{x:.3f}")))
    for name, table in out["outcome_calibration"].items():
        print(f"  {name}, by outcome")
        print(_indent(table.to_string(index=False, float_format=lambda x: f"{x:.3f}")))

    if out.get("odds_sets") is not None:
        print_odds_sets(out["odds_sets"], out["method"], out["n_boot"])

    print(f"\nPaired comparison, per-match difference a - b with a {out['n_boot']:,}-resample bootstrap "
          f"95% CI over matches (negative = a is better):")
    for row in out["paired"].itertuples():
        print(f"  {row.comparison:<32} {row.metric:<12} {row.mean_difference:+.4f}  "
              f"[{row.ci_low:+.4f}, {row.ci_high:+.4f}]  a better on {row.share_a_better:.0%} of matches  -> {row.verdict}")
    print("The interval treats matches as independent, which is a little generous; "
          "treat borderline results as unproven.")


def odds_sets_path(path="benchmark_results.csv") -> pathlib.Path:
    """Where the closing-vs-opening comparison is written, next to the main results file."""
    path = pathlib.Path(path)
    return path.with_name(f"{path.stem}_odds_sets{path.suffix}")


def save_benchmark(out: dict, path="benchmark_results.csv") -> tuple:
    """
    Write the metrics table to `path` (next to validation_results.csv) and the paired
    comparisons next to it as <name>_paired.csv. Returns both paths.
    """
    path = pathlib.Path(path)
    paired_path = path.with_name(f"{path.stem}_paired{path.suffix}")
    metrics = out["metrics"].assign(
        odds_method=out["method"], odds_sources=",".join(out["sources"]),
        matches_dropped_no_odds=out["total_matches"] - out["matches_used"], mean_margin_removed=out["mean_margin"],
    )
    metrics.to_csv(path, index=False)
    out["paired"].to_csv(paired_path, index=False)
    if out.get("odds_sets") is not None:
        out["odds_sets"].assign(odds_method=out["method"]).to_csv(odds_sets_path(path), index=False)
    return path, paired_path
