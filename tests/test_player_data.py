"""Offline tests for src/player_data.py (synthetic frames only; no network)."""

import pathlib

import numpy as np
import pandas as pd
import pytest

from src import player_data
from src.player_data import (
    PLAYER_COLUMNS, PlayerDataDownloadError, UnmappedTeamError, canonical_team,
    download_player_season, expected_xi, match_coverage, normalise_player_season,
    report_player_data_quality, team_actual_xi,
)

# ------------------------------------------------------------------------------------------
# Synthetic raw FPL data
# ------------------------------------------------------------------------------------------

TEAMS_DF = pd.DataFrame({"id": [1, 2, 3, 4], "name": ["Arsenal", "Man City", "Spurs", "Wolves"]})


def _roster(n_per_team=13):
    """players_raw stand-in: element ids 1..; team t has elements t*100+1 .. t*100+n."""
    rows = []
    for t in (1, 2, 3, 4):
        for i in range(1, n_per_team + 1):
            el = t * 100 + i
            rows.append({"id": el, "code": 900000 + el, "element_type": 1 if i == 1 else 3})
    return pd.DataFrame(rows)


def _raw_rows(fixture, home_id, away_id, kickoff, gw, n_per_team=13, minutes_fn=None, schema="old"):
    """All squad rows of one fixture. Players 1..11 start (90'), 12 is a late sub (20'), 13 unused."""
    rows = []
    for team_id, was_home, opp in ((home_id, True, away_id), (away_id, False, home_id)):
        for i in range(1, n_per_team + 1):
            el = team_id * 100 + i
            minutes = 90 if i <= 11 else (20 if i == 12 else 0)
            if minutes_fn:
                minutes = minutes_fn(i, minutes)
            row = {
                "name": f"Aaron_Mooy_{el}", "element": el, "fixture": fixture, "kickoff_time": kickoff,
                "opponent_team": opp, "was_home": was_home, "minutes": minutes, "bps": 10,
                "ict_index": 1.5, "total_points": 2, "goals_scored": 0, "assists": 0,
                "clean_sheets": 0, "yellow_cards": 0, "red_cards": 0, "GW": gw,
            }
            if schema == "new":
                names = TEAMS_DF.set_index("id")["name"]
                row.update({
                    "team": names[team_id], "position": "GKP" if i == 1 else "MID",
                    "starts": int(minutes > 0 and i <= 11), "expected_goals": 0.25,
                    "expected_assists": 0.125,
                })
            rows.append(row)
    return pd.DataFrame(rows)


def _old_raw():
    return pd.concat([
        _raw_rows(1, 1, 2, "2020-09-12T11:30:00Z", 1),
        _raw_rows(2, 3, 4, "2020-09-12T23:30:00Z", 1),
    ], ignore_index=True)


# ------------------------------------------------------------------------------------------
# Normalisation
# ------------------------------------------------------------------------------------------

def test_old_schema_normalisation():
    out = normalise_player_season(_old_raw(), 2020, TEAMS_DF, _roster())
    assert list(out.columns) == PLAYER_COLUMNS
    assert len(out) == 52
    assert set(out["team"]) == {"Arsenal", "Manchester City", "Tottenham Hotspur", "Wolverhampton Wanderers"}
    ars = out[(out["team"] == "Arsenal") & (out["player_id"] == 900101)].iloc[0]
    assert (ars["opponent"], ars["home_team"], ars["away_team"], bool(ars["was_home"])) == (
        "Manchester City", "Arsenal", "Manchester City", True)
    assert ars["position"] == "GK"                      # from players_raw element_type
    assert out.loc[out["player_id"] == 900102, "position"].iloc[0] == "MID"
    assert set(out["name"]) == {"Aaron Mooy"}             # underscores and element suffix cleaned
    # started proxy: minutes >= 60 -> 11 starters per side, the 20' substitute doesn't count
    assert (out.groupby(["fixture_id", "team"])["started"].sum() == 11).all()
    assert not out["started_exact"].any()
    assert out[["xG", "xA"]].isna().all().all()
    # match_date is the UTC date of kickoff, including a 23:30Z kickoff
    assert set(out["match_date"]) == {pd.Timestamp("2020-09-12")}
    assert out["season"].eq(2020).all()


def test_new_schema_uses_starts_xg_and_file_team():
    raw = pd.concat([_raw_rows(1, 1, 2, "2022-08-06T14:00:00Z", 1, schema="new")])
    out = normalise_player_season(raw, 2022, TEAMS_DF, _roster())
    assert out["started_exact"].all()
    assert (out.groupby("team")["started"].sum() == 11).all()
    assert out["xG"].eq(0.25).all() and out["xA"].eq(0.125).all()
    assert set(out["position"]) == {"GK", "MID"}         # "GKP" normalised to GK


def test_untrustworthy_starts_fall_back_to_minutes_proxy():
    """In 2022-23 `starts` is all zero for early gameweeks: the proxy must take over."""
    raw = _raw_rows(1, 1, 2, "2022-08-06T14:00:00Z", 1, schema="new")
    raw["starts"] = 0
    out = normalise_player_season(raw, 2022, TEAMS_DF, _roster())
    assert not out["started_exact"].any()
    assert (out.groupby("team")["started"].sum() == 11).all()


def test_double_gameweek_keeps_one_row_per_player_per_match():
    gw = pd.concat([
        _raw_rows(1, 1, 2, "2020-09-12T11:30:00Z", 5),
        _raw_rows(2, 3, 1, "2020-09-16T19:00:00Z", 5),     # Arsenal play again, same gameweek
    ], ignore_index=True)
    dup = gw[gw["fixture"] == 1].head(3)                      # exact repeats of existing rows
    out = normalise_player_season(pd.concat([gw, dup], ignore_index=True), 2020, TEAMS_DF, _roster())

    ars = out[(out["team"] == "Arsenal") & (out["player_id"] == 900101)]
    assert len(ars) == 2
    assert sorted(ars["match_date"]) == [pd.Timestamp("2020-09-12"), pd.Timestamp("2020-09-16")]
    assert set(ars["opponent"]) == {"Manchester City", "Tottenham Hotspur"}
    assert set(ars["gameweek"]) == {5}
    # the repeated rows were collapsed, nothing else lost: 2 x 26 rows
    assert len(out) == 52
    assert not out.duplicated(["player_id", "fixture_id"]).any()
    assert out.attrs["normalise_notes"]["duplicate_rows_dropped"] == 3
    # a player whose team had a single fixture is untouched
    assert len(out[out["player_id"] == 900301]) == 1


def test_postponed_fixture_keeps_only_the_date_it_was_played():
    """The same fixture id under its original (0 minutes) and rescheduled kickoff -> one match."""
    played = _raw_rows(1, 1, 2, "2020-06-17T19:15:00Z", 39)
    phantom = _raw_rows(1, 1, 2, "2020-03-11T19:30:00Z", 29, minutes_fn=lambda i, m: 0)
    out = normalise_player_season(pd.concat([phantom, played], ignore_index=True), 2020, TEAMS_DF, _roster())
    assert len(out) == 26 and set(out["match_date"]) == {pd.Timestamp("2020-06-17")}
    assert (out.groupby("team")["started"].sum() == 11).all()
    assert out.attrs["normalise_notes"]["postponed_phantom_rows_dropped"] == 26


def test_team_column_must_agree_with_fixture():
    raw = _raw_rows(1, 1, 2, "2022-08-06T14:00:00Z", 1, schema="new")
    raw.loc[raw["element"] == 101, "team"] = "Wolves"
    with pytest.raises(ValueError, match="differs"):
        normalise_player_season(raw, 2022, TEAMS_DF, _roster())


def test_manager_rows_dropped():
    raw = _raw_rows(1, 1, 2, "2024-08-17T14:00:00Z", 1, schema="new")
    mgr = raw.iloc[[0]].copy()
    mgr["position"], mgr["element"], mgr["minutes"], mgr["starts"] = "AM", 777, 0, 0
    out = normalise_player_season(pd.concat([raw, mgr], ignore_index=True), 2024, TEAMS_DF, _roster())
    assert len(out) == len(raw) and out.attrs["normalise_notes"]["manager_rows_dropped"] == 1


# ------------------------------------------------------------------------------------------
# Team-name mapping
# ------------------------------------------------------------------------------------------

def test_canonical_team_mapping():
    assert canonical_team("Man Utd") == "Manchester United"
    assert canonical_team("Spurs") == "Tottenham Hotspur"
    assert canonical_team("Nott'm Forest") == "Nottingham Forest"
    assert canonical_team("Coventry City") == "Coventry"      # football-data spelling
    assert canonical_team("Arsenal") == "Arsenal"


def test_unknown_team_fails_loudly():
    with pytest.raises(UnmappedTeamError, match="Atlantis FC"):
        canonical_team("Atlantis FC")
    teams = TEAMS_DF.copy()
    teams.loc[3, "name"] = "Atlantis FC"
    with pytest.raises(UnmappedTeamError, match="Atlantis FC"):
        normalise_player_season(_old_raw(), 2020, teams, _roster())
    # a team id the season's table doesn't know is also an error, not a silent NaN
    with pytest.raises(UnmappedTeamError):
        normalise_player_season(_old_raw(), 2020, TEAMS_DF.iloc[:3], _roster())


# ------------------------------------------------------------------------------------------
# expected_xi / team_actual_xi
# ------------------------------------------------------------------------------------------

def _team_history():
    """Arsenal, 7 matches a week apart. Players 1-11 regulars; 12 starts only the last 2."""
    rows = []
    dates = pd.date_range("2023-08-12", periods=7, freq="7D")
    for m, date in enumerate(dates):
        for pid in range(1, 14):
            starter = (pid <= 10) or (pid == 11 and m < 5) or (pid == 12 and m >= 5)
            rows.append({
                "player_id": pid, "name": f"P{pid}", "position": "GK" if pid == 1 else "MID",
                "team": "Arsenal", "opponent": f"Opp{m}", "match_date": date, "season": 2023,
                "started": starter, "minutes": 90 if starter else (15 if pid == 13 else 0),
            })
    # another club's players must never leak in
    rows.append({"player_id": 99, "name": "Other", "position": "FWD", "team": "Chelsea",
                 "opponent": "Opp0", "match_date": dates[0], "season": 2023, "started": True,
                 "minutes": 90})
    return pd.DataFrame(rows)


def test_expected_xi_ranking_and_shares():
    df = _team_history()
    d = pd.Timestamp("2023-08-12") + pd.Timedelta(days=7 * 7)       # after all 7 matches
    xi = expected_xi(df, "Arsenal", d, n_recent=5)
    assert len(xi) == 11 and xi.attrs["n_matches"] == 5
    # last 5 matches (m=2..6): P1-10 start 5/5; P11 starts m=2,3,4 (3); P12 starts m=5,6 (2)
    assert list(xi["player_id"][:10]) == list(range(1, 11))
    assert xi["player_id"].iloc[10] == 11 and 12 not in set(xi["player_id"])
    assert xi.loc[xi["player_id"] == 1, "start_share"].iloc[0] == 1.0
    assert xi.loc[xi["player_id"] == 11, "minutes_share"].iloc[0] == pytest.approx(3 * 90 / (5 * 90))
    assert xi["position"].iloc[0] == "GK"
    assert 99 not in set(xi["player_id"])
    # tie on starts is broken by minutes
    tie = df.copy()
    tie.loc[(tie["player_id"] == 12) & (tie["match_date"] < d - pd.Timedelta(days=14)), "started"] = True
    tie.loc[(tie["player_id"] == 12), "minutes"] = 90
    xi2 = expected_xi(tie[tie["player_id"] != 11], "Arsenal", d, n_recent=5)
    assert 12 in set(xi2["player_id"])


def test_expected_xi_window_follows_n_recent():
    df = _team_history()
    d = pd.Timestamp("2023-12-01")
    assert expected_xi(df, "Arsenal", d, n_recent=2).attrs["n_matches"] == 2
    assert 12 in set(expected_xi(df, "Arsenal", d, n_recent=2)["player_id"])    # started both
    assert 12 not in set(expected_xi(df, "Arsenal", d, n_recent=7)["player_id"])


def test_expected_xi_uses_only_strictly_earlier_rows():
    """Rewriting every row on or after match_date must not change the expected XI."""
    df = _team_history()
    cutoff = pd.Timestamp("2023-09-23")                         # the 6th match's date
    base = expected_xi(df, "Arsenal", cutoff, n_recent=5)

    changed = df.copy()
    late = changed["match_date"] >= cutoff
    changed.loc[late, "started"] = ~changed.loc[late, "started"]
    changed.loc[late, "minutes"] = 90 - changed.loc[late, "minutes"]
    extra = changed[late & (changed["team"] == "Arsenal")].head(4).copy()
    extra["player_id"] = [500, 501, 502, 503]                   # brand-new players, post-cutoff
    extra["started"], extra["minutes"] = True, 90
    changed = pd.concat([changed, extra], ignore_index=True)

    after = expected_xi(changed, "Arsenal", cutoff, n_recent=5)
    pd.testing.assert_frame_equal(base, after)
    # ... and rows strictly before the cutoff do matter (guards against a vacuous test)
    early = df.copy()
    early.loc[(early["player_id"] == 1) & (early["match_date"] < cutoff), "started"] = False
    assert not expected_xi(early, "Arsenal", cutoff, n_recent=5).equals(base)


def test_expected_xi_excludes_the_match_date_itself():
    df = _team_history()
    d = pd.Timestamp("2023-08-19")                              # the 2nd match's own date
    assert expected_xi(df, "Arsenal", d).attrs["n_matches"] == 1


def test_expected_xi_availability_hook_and_empty_history():
    df = _team_history()
    d = pd.Timestamp("2023-12-01")
    xi = expected_xi(df, "Arsenal", d, n_recent=5, unavailable={1, 2})
    assert not {1, 2} & set(xi["player_id"]) and len(xi) == 11
    assert len(expected_xi(df, "Arsenal", "2023-08-12")) == 0    # nothing before the first match
    assert len(expected_xi(df, "Nobody FC", d)) == 0
    assert list(expected_xi(df, "Nobody FC", d).columns) == player_data.XI_COLUMNS


def test_expected_xi_ignores_old_club_games_of_transferred_player():
    df = _team_history()
    moved = df[(df["player_id"] == 1)].copy()
    moved["team"] = "Chelsea"                                    # same player id, other club
    xi = expected_xi(pd.concat([df[df["player_id"] != 1], moved]), "Arsenal", pd.Timestamp("2023-12-01"))
    assert 1 not in set(xi["player_id"])


def test_team_actual_xi_is_exactly_that_match():
    df = _team_history()
    xi = team_actual_xi(df, "Arsenal", "2023-08-12")
    assert len(xi) == 11 and set(xi["player_id"]) == set(range(1, 12))
    xi_late = team_actual_xi(df, "Arsenal", pd.Timestamp("2023-09-23"))     # m=6: P12 starts, P11 not
    assert 12 in set(xi_late["player_id"]) and 11 not in set(xi_late["player_id"])
    assert team_actual_xi(df, "Arsenal", "2030-01-01").empty


# ------------------------------------------------------------------------------------------
# Join to results, report
# ------------------------------------------------------------------------------------------

def test_match_coverage_and_report(capsys):
    out = normalise_player_season(_old_raw(), 2020, TEAMS_DF, _roster())
    results = pd.DataFrame({
        "Date": pd.to_datetime(["2020-09-12", "2020-09-12", "2020-09-19", "2020-09-13"]),
        "Season": 2020,
        "HomeTeam": ["Arsenal", "Spurs", "Arsenal", "Wolves"],
        "AwayTeam": ["Man City", "Wolves", "Spurs", "Arsenal"],
    })
    by_season, per_match = match_coverage(out, results)
    assert per_match["covered"].tolist() == [True, True, False, False]
    assert by_season.loc[2020, "matches"] == 4 and by_season.loc[2020, "covered"] == 2
    assert by_season.loc[2020, "coverage"] == pytest.approx(0.5)
    assert per_match["full_xi"].tolist() == [True, True, False, False]

    linked = player_data.link_to_results(out, results)
    assert linked["in_results"].all()

    report_player_data_quality(out, results)
    text = capsys.readouterr().out
    assert "PLAYER DATA QUALITY REPORT" in text and "Coverage of results matches" in text


def test_date_mismatch_is_flagged():
    out = normalise_player_season(_old_raw(), 2020, TEAMS_DF, _roster())
    results = pd.DataFrame({"Date": pd.to_datetime(["2020-09-13"]), "Season": 2020,
                            "HomeTeam": ["Tottenham Hotspur"], "AwayTeam": ["Wolves"]})
    _, per_match = match_coverage(out, results)
    assert not per_match["covered"].iloc[0] and per_match["date_mismatch"].iloc[0]


# ------------------------------------------------------------------------------------------
# Download cache validation (network mocked)
# ------------------------------------------------------------------------------------------

class _Resp:
    def __init__(self, content, status=200):
        self.content, self.status_code = content, status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise player_data.requests.HTTPError(f"{self.status_code}")


def _merged_csv(n_rows, drop_col=None):
    df = pd.concat([_raw_rows(1, 1, 2, "2020-09-12T11:30:00Z", 1)] * (n_rows // 26 + 1), ignore_index=True)
    df = df.head(n_rows)
    if drop_col:
        df = df.drop(columns=drop_col)
    return df.to_csv(index=False).encode()


def test_bad_response_never_overwrites_good_cache(tmp_path, monkeypatch):
    url_content = {}

    def fake_get(url, timeout=None):
        for key, content in url_content.items():
            if url.endswith(key):
                return _Resp(content)
        raise AssertionError(url)

    monkeypatch.setattr(player_data.requests, "get", fake_get)
    good = _merged_csv(600)
    pr = _roster().to_csv(index=False).encode()
    url_content.update({"gws/merged_gw.csv": good, "players_raw.csv": pr * 1, "teams.csv": TEAMS_DF.to_csv(index=False).encode()})

    # players_raw needs >= 100 rows and teams >= 15: use a bigger roster / skip teams by using 2016
    big_roster = pd.concat([_roster()] * 3, ignore_index=True).to_csv(index=False).encode()
    url_content["players_raw.csv"] = big_roster
    path = download_player_season(2016, str(tmp_path))
    assert path.read_bytes() == good

    # an HTTP 200 carrying an HTML error page, a CSV missing columns, and a truncated CSV
    for bad in (b"<html><body>Not Found</body></html>", _merged_csv(600, drop_col="minutes"), _merged_csv(520)[:900]):
        url_content["gws/merged_gw.csv"] = bad
        with pytest.raises(PlayerDataDownloadError):
            download_player_season(2016, str(tmp_path), force=True)
        assert path.read_bytes() == good

    # a refresh that shrank by >5% is rejected; a refresh that grew is accepted
    url_content["gws/merged_gw.csv"] = _merged_csv(520)
    with pytest.raises(PlayerDataDownloadError, match="keeping the cache"):
        download_player_season(2016, str(tmp_path), force=True)
    assert path.read_bytes() == good
    bigger = _merged_csv(700)
    url_content["gws/merged_gw.csv"] = bigger
    download_player_season(2016, str(tmp_path), force=True)
    assert path.read_bytes() == bigger


def test_cached_file_is_not_refetched(tmp_path, monkeypatch):
    for kind in ("merged_gw", "players_raw"):
        (tmp_path / f"{kind}_2016_2017.csv").write_text("x")
    monkeypatch.setattr(player_data.requests, "get", lambda *a, **k: pytest.fail("network used"))
    assert download_player_season(2016, str(tmp_path)) == pathlib.Path(tmp_path) / "merged_gw_2016_2017.csv"
