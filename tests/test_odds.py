"""Tests for the bookmaker-odds benchmark. No network: everything uses small made-up tables."""

import numpy as np
import pandas as pd
import pytest

from src import benchmark, odds
from src.features import FEATURE_COLUMNS


def test_proportional_devig_removes_the_margin():
    probs = odds.devig([[2.0, 4.0, 4.0]])  # implied 0.5 + 0.25 + 0.25 = 1.0, no margin
    assert probs[0] == pytest.approx([0.5, 0.25, 0.25])

    margin = odds.devig([[1.8, 3.6, 5.0]])  # implied sums to more than 1
    assert margin.sum() == pytest.approx(1.0)
    assert margin[0] == pytest.approx(odds.implied_probabilities([[1.8, 3.6, 5.0]])[0] / 1.0333333, rel=1e-4)


@pytest.mark.parametrize("method", odds.DEVIG_METHODS)
def test_every_devig_method_returns_probabilities_that_sum_to_one(method):
    table = np.array([[1.2, 7.0, 13.0], [2.5, 3.3, 2.9], [1.8, 3.6, 5.0], [10.0, 5.0, 1.3]])
    probs = odds.devig(table, method)
    assert probs.shape == (4, 3)
    assert probs.sum(axis=1) == pytest.approx(np.ones(4))
    assert ((probs > 0) & (probs < 1)).all()
    # The margin comes off every price, so each fair probability is below its implied one.
    assert (probs < odds.implied_probabilities(table)).all()


def test_power_and_shin_take_relatively_more_margin_off_long_shots():
    table = np.array([[1.2, 7.0, 13.0]])
    proportional, power, shin = (odds.devig(table, m)[0] for m in odds.DEVIG_METHODS)
    assert power[2] < proportional[2] and shin[2] < proportional[2]
    assert power[0] > proportional[0] and shin[0] > proportional[0]


def test_unknown_devig_method_is_an_error():
    with pytest.raises(ValueError, match="de-vig"):
        odds.devig([[2.0, 3.0, 4.0]], "magic")


def test_a_row_with_no_margin_does_not_break_power_or_shin():
    for method in ("power", "shin"):
        assert odds.devig([[2.0, 4.0, 4.0]], method)[0] == pytest.approx([0.5, 0.25, 0.25])


def test_fallback_chain_prefers_average_closing_then_average_then_bet365():
    df = pd.DataFrame({
        "AvgCH": [2.0, np.nan, np.nan, np.nan], "AvgCD": [4.0, np.nan, np.nan, np.nan], "AvgCA": [4.0, np.nan, np.nan, np.nan],
        "AvgH": [3.0, 2.5, np.nan, np.nan], "AvgD": [3.0, 3.3, np.nan, np.nan], "AvgA": [3.0, 2.9, np.nan, np.nan],
        "B365H": [9.0, 9.0, 1.8, np.nan], "B365D": [9.0, 9.0, 3.6, np.nan], "B365A": [9.0, 9.0, 5.0, np.nan],
    })
    book = odds.bookmaker_probabilities(df)
    assert list(book["book_source"][:3]) == ["AvgC", "Avg", "B365"]
    assert pd.isna(book["book_source"].iloc[3]) and book.iloc[3][odds.BOOK_PROB_COLUMNS].isna().all()
    assert book.iloc[0][odds.BOOK_PROB_COLUMNS].tolist() == pytest.approx([0.5, 0.25, 0.25])
    assert book["book_margin"].iloc[0] == pytest.approx(0.0)


def test_missing_columns_and_bad_prices_are_skipped_not_fatal():
    only_bet365 = pd.DataFrame({"B365H": [2.0], "B365D": [4.0], "B365A": [4.0]})
    assert odds.bookmaker_probabilities(only_bet365)["book_source"].iloc[0] == "B365"

    bad = pd.DataFrame({"B365H": [0.9, "x"], "B365D": [4.0, 4.0], "B365A": [4.0, 4.0]})
    assert odds.bookmaker_probabilities(bad)["book_home"].isna().all()

    assert odds.bookmaker_probabilities(pd.DataFrame({"Other": [1, 2]}))["book_source"].isna().all()
    assert odds.bookmaker_probabilities(pd.DataFrame({"B365H": []})).empty


def test_a_single_source_can_be_forced():
    df = pd.DataFrame({"AvgH": [2.0], "AvgD": [4.0], "AvgA": [4.0], "B365H": [3.0], "B365D": [3.0], "B365A": [3.0]})
    assert odds.bookmaker_probabilities(df, sources=("B365",))["book_source"].iloc[0] == "B365"
    with pytest.raises(ValueError, match="source"):
        odds.bookmaker_probabilities(df, sources=("Nope",))


def test_odds_never_become_model_inputs():
    from src import data_loader

    assert not set(odds.odds_columns()) & set(FEATURE_COLUMNS)
    assert not set(odds.odds_columns()) & set(data_loader.RAW_COLUMNS)
    assert not [c for c in FEATURE_COLUMNS if c.startswith(("book_", "B365", "Avg"))]


def test_odds_loader_reads_odds_without_touching_the_training_loader(tmp_path):
    from src import data_loader

    csv = (
        "Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,FTR,HS,AS,HST,AST,HF,AF,HC,AC,HY,AY,HR,AR,Referee,B365H,B365D,B365A\n"
        "E0,15/08/2026,Arsenal,Chelsea,2,1,H,10,8,5,3,9,10,6,4,1,2,0,0,X,2.0,4.0,4.0\n"
        "E0,16/08/2026,Everton,Fulham,0,0,D,10,8,5,3,9,10,6,4,1,2,0,0,X,,,\n"
    )
    (tmp_path / "E0_2026_2027.csv").write_text(csv)
    training = data_loader.load_epl_data(2026, 2026, raw_dir=str(tmp_path))
    assert not set(odds.odds_columns()) & set(training.columns)  # unchanged behaviour: no odds leak in

    with_odds = data_loader.load_epl_odds(2026, 2026, raw_dir=str(tmp_path))
    assert list(with_odds["HomeTeam"]) == ["Arsenal", "Everton"]
    book = odds.bookmaker_probabilities(with_odds)
    assert book["book_source"].iloc[0] == "B365" and pd.isna(book["book_source"].iloc[1])


# --- benchmark statistics -------------------------------------------------

def test_log_loss_and_brier_per_match():
    probs = np.array([[0.5, 0.3, 0.2], [0.1, 0.2, 0.7]])
    actual = np.array([0, 2])
    assert benchmark.per_match_log_loss(probs, actual) == pytest.approx(-np.log([0.5, 0.7]))
    assert benchmark.per_match_brier(probs, actual) == pytest.approx([0.25 + 0.09 + 0.04, 0.01 + 0.04 + 0.09])


def test_bootstrap_interval_contains_the_mean_and_is_reproducible():
    values = np.random.default_rng(1).normal(0.03, 0.2, size=500)
    mean, low, high = benchmark.bootstrap_mean_ci(values, n_boot=2000, seed=3)
    assert low < mean < high
    assert (mean, low, high) == benchmark.bootstrap_mean_ci(values, n_boot=2000, seed=3)
    assert high - low == pytest.approx(2 * 1.96 * 0.2 / np.sqrt(500), rel=0.2)


def test_paired_comparison_calls_a_clear_difference_and_ignores_noise():
    rng = np.random.default_rng(0)
    base = rng.uniform(0.5, 1.5, size=1000)
    worse = benchmark.paired_comparison("A", base + 0.05 + rng.normal(0, 0.05, 1000), "B", base, "log_loss", n_boot=1000)
    assert worse["verdict"] == "A is worse than B" and worse["ci_low"] > 0

    noise = benchmark.paired_comparison("A", base + rng.normal(0, 0.3, 1000), "B", base, "log_loss", n_boot=1000)
    assert noise["verdict"] == "no clear difference"


def test_calibration_of_perfectly_calibrated_forecasts_is_near_zero():
    rng = np.random.default_rng(0)
    probs = rng.dirichlet([2, 2, 2], size=20000)
    actual = np.array([rng.choice(3, p=p) for p in probs])
    table = benchmark.calibration_table(probs, actual)
    assert table["n"].sum() == 3 * len(probs)
    assert benchmark.expected_calibration_error(table) < 0.02

    overconfident = benchmark.calibration_table(np.tile([0.9, 0.05, 0.05], (1000, 1)), np.array([0, 1] * 500))
    assert benchmark.expected_calibration_error(overconfident) > 0.2


def _results(rows):
    return pd.DataFrame(rows, columns=["date", "season", "home_team", "away_team", "model",
                                       "p_home", "p_draw", "p_away", "predicted_result", "actual_result"])


def test_every_forecaster_is_scored_on_the_same_matches_and_missing_odds_are_dropped():
    day1, day2 = pd.Timestamp("2026-08-15"), pd.Timestamp("2026-08-16")
    results = _results([
        (day1, 2026, "Arsenal", "Chelsea", "LogisticRegression", 0.5, 0.3, 0.2, 0, 0),
        (day2, 2026, "Everton", "Fulham", "LogisticRegression", 0.4, 0.3, 0.3, 0, 1),
        (day1, 2026, "Arsenal", "Chelsea", "Elo", 0.4, 0.25, 0.35, 0, 0),
        (day2, 2026, "Everton", "Fulham", "Elo", 0.4, 0.25, 0.35, 0, 1),
    ])
    odds_df = pd.DataFrame({
        "Date": [day1], "HomeTeam": ["Arsenal"], "AwayTeam": ["Chelsea"],
        "AvgCH": [2.0], "AvgCD": [4.0], "AvgCA": [4.0],
    })
    joined = benchmark.odds_for_results(results, odds_df)
    assert len(joined) == len(results)
    assert joined["book_source"].notna().tolist() == [True, False, True, False]
    assert set(joined["book_source"].dropna()) == {"AvgC"}

    frame = benchmark.comparison_frame(joined, "LogisticRegression")
    counts = frame.groupby("model").size().to_dict()
    assert counts == {"LogisticRegression": 1, "Elo": 1, "Bookmaker": 1}
    book = frame[frame["model"] == "Bookmaker"].iloc[0]
    assert (book["p_home"], book["p_draw"], book["p_away"]) == pytest.approx((0.5, 0.25, 0.25))
    assert book["predicted_result"] == 0


# --- closing vs opening, and the class-frequency baseline ------------------

def test_source_groups_cover_closing_and_opening_prices():
    assert odds.SOURCE_GROUPS["closing"] == ("AvgC", "B365C")
    assert odds.SOURCE_GROUPS["opening"] == ("Avg", "B365")
    assert set(odds.SOURCE_GROUPS["closing"] + odds.SOURCE_GROUPS["opening"]) <= set(odds.ODDS_SOURCES)


def test_majority_baseline_keeps_its_pick_but_gets_real_probabilities():
    train = pd.DataFrame({"Result": [0] * 5 + [1] * 2 + [2] * 3})
    plain = benchmark.MajorityBaseline().fit(train)
    smooth = benchmark.ClassFrequencyBaseline().fit(train)
    query = pd.DataFrame({"x": [1, 2]})
    assert smooth.predict_proba(query).argmax(axis=1).tolist() == plain.predict_proba(query).argmax(axis=1).tolist() == [0, 0]
    probs = smooth.predict_proba(query)
    assert probs.sum(axis=1) == pytest.approx([1, 1]) and (probs > 0).all()
    assert plain.predict_proba(query)[0].tolist() == [1.0, 0.0, 0.0]  # models.py is unchanged


def test_closing_and_opening_comparisons_use_the_same_matches():
    rng = np.random.default_rng(0)
    n = 60
    dates = pd.date_range("2026-08-01", periods=n)
    rows = []
    for model in ("LogisticRegression", "Elo"):
        for i in range(n):
            p = rng.dirichlet([3, 2, 2])
            rows.append((dates[i], 2026, f"H{i}", f"A{i}", model, *p, int(p.argmax()), i % 3))
    results = _results(rows)
    odds_df = pd.DataFrame({
        "Date": dates, "HomeTeam": [f"H{i}" for i in range(n)], "AwayTeam": [f"A{i}" for i in range(n)],
        "AvgCH": 2.0, "AvgCD": 3.5, "AvgCA": 4.0, "AvgH": 2.1, "AvgD": 3.4, "AvgA": 3.9,
    })
    odds_df.loc[:9, ["AvgCH", "AvgCD", "AvgCA"]] = np.nan  # ten matches lack closing odds
    odds_df.loc[10:14, ["AvgH", "AvgD", "AvgA"]] = np.nan  # five more lack opening odds
    out = benchmark.odds_set_comparison(results, odds_df, n_boot=200)
    assert out["odds_set"].tolist() == ["closing", "opening"]
    assert out["matches"].tolist() == [n - 15, n - 15]  # only matches with both, so the rows are comparable
    assert out["model_log_loss"].nunique() == 1
    assert (out["bookmaker_log_loss"].nunique() == 2)
    assert {"log_loss_ci_low", "log_loss_ci_high", "brier_ci_low", "brier_ci_high"} <= set(out.columns)
