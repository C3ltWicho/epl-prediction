"""
Leakage and consistency tests for src/lineup_features.py.

The key promises for variant A (the "expected XI" production variant):
  * a match's features ignore every player row and result dated on or after the match date,
  * the expected XI is chosen from strictly earlier matches only (and is the same XI that
    player_data.expected_xi picks),
  * the vectorised training table equals the live single-fixture path.
Variant B (actual XI) is an oracle and is DEFINED to read the match's own rows; a control test
checks that it does react to them, so the leakage tests for A are not vacuous.
"""

import numpy as np
import pandas as pd
import pytest

from src.features import FEATURE_COLUMNS
from src.lineup_features import (
    LINEUP_FEATURE_COLUMNS, MIN_POSITION_MINUTES, PRIOR_MINUTES, PlayerRatings, _team_side_rows,
    build_lineup_features, lineup_features_for_match,
)
from src.player_data import expected_xi

TEAMS = ["Arsenal", "Brentford", "Chelsea", "Everton", "Fulham", "Liverpool"]
SQUAD = ["GK", "GK", "DEF", "DEF", "DEF", "DEF", "DEF", "MID", "MID", "MID", "MID", "MID", "FWD", "FWD", "FWD"]
STARTING_SHAPE = {"GK": 1, "DEF": 4, "MID": 4, "FWD": 2}


def _toy_players_and_results():
    """Two seasons of 6 teams, weekly rounds, rotating XIs, a mid-season transfer and some bench appearances."""
    rng = np.random.default_rng(7)
    player_rows, result_rows = [], []
    base_id = {team: 1000 * (i + 1) for i, team in enumerate(TEAMS)}
    transfer_id = base_id["Chelsea"] + 6  # a Chelsea defender who moves to Everton in season 2

    for season in (2021, 2022):
        for date in pd.date_range(f"{season}-08-07", periods=14, freq="7D"):
            order = rng.permutation(TEAMS)
            for home, away in zip(order[::2], order[1::2]):
                result_rows.append({"Date": date, "Season": season, "HomeTeam": str(home), "AwayTeam": str(away),
                                    "HomeGoals": int(rng.integers(0, 4)), "AwayGoals": int(rng.integers(0, 4))})
                for team, opponent, was_home in ((home, away, True), (away, home, False)):
                    squad = [(base_id[team] + k, position) for k, position in enumerate(SQUAD)]
                    if season == 2022 and team == "Everton":
                        squad.append((transfer_id, "DEF"))
                    if season == 2022 and team == "Chelsea":
                        squad = [s for s in squad if s[0] != transfer_id]
                    chosen = set()
                    for position, n in STARTING_SHAPE.items():
                        pool = [pid for pid, pos in squad if pos == position]
                        chosen |= set(rng.choice(pool, size=min(n, len(pool)), replace=False).tolist())
                    for pid, position in squad:
                        started = pid in chosen
                        minutes = int(rng.integers(60, 91)) if started else int(rng.choice([0, 0, 0, 12, 25]))
                        player_rows.append({
                            "player_id": pid, "name": f"p{pid}", "position": position, "team": str(team),
                            "opponent": str(opponent), "match_date": date, "season": season, "was_home": was_home,
                            "minutes": minutes, "started": started, "started_exact": True,
                            "bps": int(rng.integers(0, 40)) if minutes else 0,
                            "total_points": int(rng.integers(0, 12)) if minutes else 0,
                            "ict_index": float(rng.uniform(0, 15)) if minutes else 0.0,
                            "home_team": str(home), "away_team": str(away),
                        })
    return pd.DataFrame(player_rows), pd.DataFrame(result_rows)


def _rewrite_players_from(players, cutoff):
    """Replace every player row on or after `cutoff` with wildly different values."""
    changed = players.copy()
    mask = changed["match_date"] >= cutoff
    changed.loc[mask, "bps"] = 99
    changed.loc[mask, "total_points"] = 20
    changed.loc[mask, "ict_index"] = 50.0
    changed.loc[mask, "minutes"] = 90 - changed.loc[mask, "minutes"]
    changed.loc[mask, "started"] = ~changed.loc[mask, "started"]
    return changed


def _rewrite_results_from(results, cutoff):
    changed = results.copy()
    mask = changed["Date"] >= cutoff
    changed.loc[mask, ["HomeGoals", "AwayGoals"]] = [0, 9]
    return changed


@pytest.fixture(scope="module")
def toy():
    return _toy_players_and_results()


@pytest.fixture(scope="module")
def players(toy):
    return toy[0]


@pytest.fixture(scope="module")
def results(toy):
    return toy[1]


@pytest.fixture(scope="module")
def cutoff(results):
    return results["Date"].unique()[16]  # partway through the second season


@pytest.fixture(scope="module")
def expected_table(results, players):
    return build_lineup_features(results, players, "expected")


@pytest.fixture(scope="module")
def actual_table(results, players):
    return build_lineup_features(results, players, "actual")


# ---------------------------------------------------------------------------
# Column bookkeeping
# ---------------------------------------------------------------------------

def test_existing_feature_columns_untouched_and_new_ones_do_not_collide():
    assert len(FEATURE_COLUMNS) == 31
    assert not set(LINEUP_FEATURE_COLUMNS) & set(FEATURE_COLUMNS)
    assert 10 <= len(LINEUP_FEATURE_COLUMNS) <= 14


def test_unknown_variant_is_rejected(results, players):
    with pytest.raises(ValueError):
        build_lineup_features(results, players, "oracle")
    with pytest.raises(ValueError):
        lineup_features_for_match(players, "Arsenal", "Chelsea", "2022-10-01", variant="oracle")


# ---------------------------------------------------------------------------
# Leakage: variant A
# ---------------------------------------------------------------------------

def test_expected_features_ignore_player_rows_and_results_on_or_after_the_match_date(
        results, players, expected_table, cutoff):
    changed_players = _rewrite_players_from(players, cutoff)
    changed_results = _rewrite_results_from(results, cutoff)
    changed = build_lineup_features(changed_results, changed_players, "expected")
    # `cutoff` itself is included: same-day rows must not leak either.
    up_to_cutoff = expected_table["Date"] <= cutoff
    assert up_to_cutoff.sum() > 20
    pd.testing.assert_frame_equal(
        expected_table.loc[up_to_cutoff].reset_index(drop=True),
        changed.loc[up_to_cutoff].reset_index(drop=True))


def test_control_actual_variant_does_react_to_same_day_rows(results, players, actual_table, cutoff):
    """The oracle is supposed to read the match's own rows, so the test above has teeth."""
    changed = build_lineup_features(results, _rewrite_players_from(players, cutoff), "actual")
    on_cutoff = actual_table["Date"] == cutoff
    assert not np.allclose(actual_table.loc[on_cutoff, LINEUP_FEATURE_COLUMNS].to_numpy(),
                           changed.loc[on_cutoff, LINEUP_FEATURE_COLUMNS].to_numpy())


def test_expected_features_change_when_earlier_rows_change(results, players, expected_table, cutoff):
    """And variant A does use the past: rewriting rows BEFORE the date changes later features."""
    earlier = players["match_date"].unique()[3]
    changed = build_lineup_features(results, _rewrite_players_from(players, earlier), "expected")
    after = expected_table["Date"] > earlier
    assert not np.allclose(expected_table.loc[after, LINEUP_FEATURE_COLUMNS].to_numpy(),
                           changed.loc[after, LINEUP_FEATURE_COLUMNS].to_numpy())


@pytest.mark.parametrize("position", [0.35, 0.6, 0.9])
def test_live_expected_features_ignore_rows_on_or_after_the_date(results, players, position):
    row = results.iloc[int(len(results) * position)]
    original = lineup_features_for_match(players, row.HomeTeam, row.AwayTeam, row.Date)
    changed = lineup_features_for_match(_rewrite_players_from(players, row.Date), row.HomeTeam, row.AwayTeam, row.Date)
    assert original == changed


def test_expected_xi_is_chosen_from_strictly_earlier_matches_and_equals_player_data_rule(players, cutoff):
    dates = np.sort(players["match_date"].unique())
    changed_players = _rewrite_players_from(players, cutoff)
    checked = 0
    for team in TEAMS:
        team_rows = players[players["team"] == team]
        changed_rows = changed_players[changed_players["team"] == team]
        xi, _ = _team_side_rows(team_rows, dates, "expected")
        xi_changed, _ = _team_side_rows(changed_rows, dates, "expected")
        for date in dates:
            mine = xi[xi["match_date"] == date]
            reference = expected_xi(players, team, date)
            assert set(zip(mine["player_id"], mine["position"])) == set(zip(reference["player_id"], reference["position"]))
            if date <= cutoff:  # rewriting rows >= cutoff cannot change an XI picked for date <= cutoff
                same = xi_changed[xi_changed["match_date"] == date]
                assert set(mine["player_id"]) == set(same["player_id"])
                assert set(mine["position"]) == set(same["position"])
            checked += 1
    assert checked == len(TEAMS) * len(dates)


def test_expected_xi_never_includes_players_with_no_earlier_rows(players):
    first_date = players["match_date"].min()
    xi, _ = _team_side_rows(players[players["team"] == "Arsenal"], [first_date], "expected")
    assert xi.empty


# ---------------------------------------------------------------------------
# Rating
# ---------------------------------------------------------------------------

def test_rating_uses_only_appearances_strictly_before_the_date(players, cutoff):
    pid = 1000 + 7  # an Arsenal midfielder
    ratings = PlayerRatings(players)
    changed = PlayerRatings(_rewrite_players_from(players, cutoff))
    for date in (cutoff - pd.Timedelta(days=7), cutoff):
        assert ratings.relative_rating([pid], [date], ["MID"]) == pytest.approx(
            changed.relative_rating([pid], [date], ["MID"]))
    later = cutoff + pd.Timedelta(days=7)
    assert ratings.relative_rating([pid], [later], ["MID"]) != pytest.approx(
        changed.relative_rating([pid], [later], ["MID"]))


def test_player_with_no_history_is_exactly_average_and_history_moves_him_gradually(players):
    ratings = PlayerRatings(players)
    date = pd.Timestamp("2022-01-01")
    assert ratings.relative_rating([987654], [date], ["DEF"])[0] == pytest.approx(1.0)

    big_game_date = pd.Timestamp("2021-12-01")  # inside the toy data, so position means are known
    one_big_game = pd.DataFrame([{
        "player_id": 42, "name": "x", "position": "MID", "team": "Arsenal", "opponent": "Chelsea",
        "match_date": big_game_date, "season": 2021, "was_home": True, "minutes": 90, "started": True,
        "started_exact": True, "bps": 120, "total_points": 30, "ict_index": 80.0, "home_team": "Arsenal",
        "away_team": "Chelsea"}])
    both = PlayerRatings(pd.concat([players, one_big_game], ignore_index=True))
    day_after = big_game_date + pd.Timedelta(days=1)
    after_one_game = both.relative_rating([42], [day_after], ["MID"])[0]
    mu = both._means.asof(np.array(["MID"]), np.array([day_after], dtype="datetime64[ns]"))[0]
    unshrunk = np.mean(np.array([120, 30, 80.0]) / mu)  # the raw one-match rate relative to the position mean
    assert unshrunk > 1.0
    # one match is a fifth of the prior weight: above average, but nowhere near taking the raw rate at face value
    assert 1.0 < after_one_game < 1.0 + (unshrunk - 1.0) * 90 / (90 + PRIOR_MINUTES) * 1.0001


def test_position_mean_is_unknown_before_enough_minutes_exist(players):
    ratings = PlayerRatings(players)
    first = players["match_date"].min()
    assert ratings.relative_rating([1000], [first], ["GK"])[0] == pytest.approx(1.0)
    assert MIN_POSITION_MINUTES > 0


# ---------------------------------------------------------------------------
# Training path == live path
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("variant", ["expected", "actual"])
def test_training_and_live_features_match(results, players, expected_table, actual_table, variant):
    table = expected_table if variant == "expected" else actual_table
    mismatches = []
    for row in table.itertuples(index=False):
        live = lineup_features_for_match(players, row.HomeTeam, row.AwayTeam, row.Date, variant=variant)
        mismatches += [(str(row.Date.date()), row.HomeTeam, key, getattr(row, key), value)
                       for key, value in live.items() if not np.isclose(getattr(row, key), value, atol=1e-9)]
    assert not mismatches, f"{len(mismatches)} mismatches, first few: {mismatches[:5]}"


def test_live_path_honours_the_unavailable_hook(results, players):
    row = results.iloc[60]
    base = lineup_features_for_match(players, row.HomeTeam, row.AwayTeam, row.Date)
    xi = expected_xi(players[players["match_date"] < row.Date], row.HomeTeam, row.Date)
    out = lineup_features_for_match(players, row.HomeTeam, row.AwayTeam, row.Date,
                                    unavailable=xi["player_id"].head(3).tolist())
    assert out != base
    assert out["home_xi_size"] == 11  # the next-best players fill the XI


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

def test_missing_information_is_neutral_not_nan(expected_table, results):
    first_day = expected_table["Date"] == expected_table["Date"].min()
    assert (expected_table.loc[first_day, LINEUP_FEATURE_COLUMNS] == 0).all().all()
    assert (expected_table.loc[first_day, ["home_xi_size", "away_xi_size"]] == 0).all().all()
    assert not expected_table[LINEUP_FEATURE_COLUMNS].isna().any().any()
    assert len(expected_table) == len(results)


def test_actual_variant_identifies_the_real_starters(players, actual_table):
    row = actual_table.iloc[40]
    xi, _ = _team_side_rows(players[players["team"] == row.HomeTeam], [row.Date], "actual")
    starters = players[(players["team"] == row.HomeTeam) & (players["match_date"] == row.Date) & players["started"]]
    assert set(xi["player_id"]) == set(starters["player_id"])
    assert row.home_xi_size == 11
