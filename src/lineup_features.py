"""
Lineup / player features for EPL match prediction.

Two variants share all of the rating code and differ ONLY in which eleven players
they look at:

  (A) "expected"  PRODUCTION VARIANT. The XI is picked from matches strictly BEFORE the
                  match date (the same rule as ``player_data.expected_xi``: the players
                  with the most starts in the team's last 5 matches). Everything it uses
                  is public 24 hours before kickoff, so this is what the pick email can
                  actually use.
  (B) "actual"    ORACLE / UPPER BOUND. The XI that really started the match. Real lineups
                  are only published about 75 minutes before kickoff, so this variant
                  needs matchday information and must NEVER be used in the 24-hour
                  prediction path. It exists only to measure what knowing the real
                  lineup would be worth.

In both variants a player's rating is computed from that player's matches strictly before
the match date, so a match's features never contain its own result or anything later.

Player rating (leak-free, "relative form")
------------------------------------------
For each stat in RATING_STATS (FPL bonus-points system score, FPL points, ICT index; all
available in every season) take the player's last RATING_WINDOW appearances (minutes > 0)
before the match date and form the minutes-weighted per-90 rate. That rate is shrunk toward
the mean per-90 rate of the player's position (all players of that position, all matches
before the match date) as if the player had PRIOR_MINUTES extra minutes of average play:

    rel_stat = (90 * S / mu_position + K) / (M + K)

where S is the player's stat total over the window, M his minutes, K = PRIOR_MINUTES and
mu_position the position's per-90 mean. A player with no history gets exactly 1.0, i.e. the
average player of his position; a 450-minute prior is five full matches, so a new signing
moves away from 1.0 only as evidence accumulates. The rating is the mean of the three
rel_stat values (1.0 = average for the position). Dividing by the position mean puts goal-
keepers, defenders, midfielders and forwards on one scale even though FPL scores them
differently. Features are reported as (rating - 1), so 0 means "average" and the neutral
fill for missing information is 0.

These settings (window 10, prior 450 minutes, XI from last 5 matches, minutes window 10,
contributor window 20) were fixed in advance and are NOT tuned on validation data.

Team features per side (home and away), then combined into LINEUP_FEATURE_COLUMNS:

  strength       mean rating of the XI, minus 1
  gk/def/mid/fwd same, within each position group (0 if the XI has nobody in that group)
  missing_share  1 - (share of the team's minutes over its last MINUTES_WINDOW matches that
                 were played by the XI). For variant A this is "recent minutes by players
                 not in the expected XI" (rotation, injuries, departures that already show
                 up in the minutes); for B it is the same quantity for the real XI. We have
                 no injury or transfer feed, so a player who is out but still among the
                 most-used starters is NOT detectable at 24 hours; see ``unavailable``.
  top3_present   how many of the team's three leading point-scorers over its last
                 CONTRIBUTOR_WINDOW matches are in the XI (0-3)
  stability      how many of the XI started the team's previous match (0-11)

Two code paths produce the same numbers (tests/test_lineup_features.py asserts it):
``build_lineup_features`` is vectorised and used for training/backtests;
``lineup_features_for_match`` computes one future fixture from player + results history and
is the function the production predictor will call (not wired in yet).
"""

import numpy as np
import pandas as pd

from src.data_validator import canonicalize_team_names
from src.player_data import expected_xi

POSITIONS = ("GK", "DEF", "MID", "FWD")
POSITION_CODE = {name: i for i, name in enumerate(POSITIONS)}
RATING_STATS = ("bps", "total_points", "ict_index")

RATING_WINDOW = 10        # player's last N appearances
PRIOR_MINUTES = 450.0     # shrinkage strength (five full matches)
MIN_POSITION_MINUTES = 1000.0   # below this the position mean is considered unknown (first matchday only)
XI_RECENT_MATCHES = 5     # same default as player_data.expected_xi
XI_SIZE = 11
MINUTES_WINDOW = 10
CONTRIBUTOR_WINDOW = 20
TOP_CONTRIBUTORS = 3

VARIANT_EXPECTED = "expected"
VARIANT_ACTUAL = "actual"
VARIANTS = (VARIANT_EXPECTED, VARIANT_ACTUAL)

LINEUP_FEATURE_COLUMNS = [
    "lu_xi_strength_diff", "lu_gk_diff", "lu_def_diff", "lu_mid_diff", "lu_fwd_diff",
    "lu_home_missing_share", "lu_away_missing_share",
    "lu_top3_diff", "lu_stability_diff",
    "lu_home_xi_strength", "lu_away_xi_strength",
]
DIAGNOSTIC_COLUMNS = ["home_xi_size", "away_xi_size"]
SIDE_KEYS = ("strength", "gk", "def", "mid", "fwd", "missing", "top3", "stability")


def _ns(values) -> np.ndarray:
    return pd.DatetimeIndex(values).to_numpy(dtype="datetime64[ns]")


def _check_variant(variant: str) -> None:
    if variant not in VARIANTS:
        raise ValueError(f"Unknown lineup variant '{variant}'. Choose from {VARIANTS}.")


# ---------------------------------------------------------------------------
# Player ratings (shared by both variants and both code paths)
# ---------------------------------------------------------------------------

class PositionMeans:
    """Expanding per-90 mean of each rating stat for each position, as of any date (strictly before)."""

    def __init__(self, appearances: pd.DataFrame):
        daily = appearances.groupby(["position", "match_date"])[["minutes", *RATING_STATS]].sum()
        self._dates, self._cumulative = {}, {}
        for position, group in daily.groupby(level="position"):
            group = group.droplevel("position").sort_index()
            self._dates[position] = _ns(group.index)
            self._cumulative[position] = group.cumsum().to_numpy(dtype=float)

    def asof(self, positions: np.ndarray, dates: np.ndarray) -> np.ndarray:
        """(n, len(RATING_STATS)) per-90 means from rows dated strictly before each date; NaN if unknown."""
        out = np.full((len(dates), len(RATING_STATS)), np.nan)
        positions = np.asarray(positions)
        for position, known_dates in self._dates.items():
            rows = np.flatnonzero(positions == position)
            if rows.size == 0:
                continue
            last_before = np.searchsorted(known_dates, dates[rows], side="left") - 1
            has_history = last_before >= 0
            rows, last_before = rows[has_history], last_before[has_history]
            totals = self._cumulative[position][last_before]
            enough = totals[:, 0] >= MIN_POSITION_MINUTES
            rows, totals = rows[enough], totals[enough]
            out[rows] = totals[:, 1:] * 90.0 / totals[:, [0]]
        return out


class PlayerRatings:
    """
    Leak-free per-player relative form. Built from ``players_df`` once; ``relative_rating``
    then answers "what was this player's rating going into this date" using only appearances
    strictly before that date. Windows are cumulative differences along each player's own
    time-ordered appearances, so a row's state depends on that row and earlier ones only.
    """

    def __init__(self, players_df: pd.DataFrame):
        played = players_df.loc[players_df["minutes"] > 0,
                                ["player_id", "match_date", "position", "minutes", *RATING_STATS]]
        played = played.sort_values(["player_id", "match_date"]).reset_index(drop=True)
        grouped = played.groupby("player_id")
        state = {"player_id": played["player_id"], "match_date": played["match_date"].astype("datetime64[ns]")}
        for column in ("minutes", *RATING_STATS):
            cumulative = grouped[column].cumsum()
            lagged = cumulative.groupby(played["player_id"]).shift(RATING_WINDOW).fillna(0.0)
            state["w_" + column] = cumulative - lagged  # sum over the last RATING_WINDOW appearances, inclusive
        self._state = pd.DataFrame(state).sort_values("match_date", kind="stable").reset_index(drop=True)
        self._means = PositionMeans(played)

    def relative_rating(self, player_ids, dates, positions) -> np.ndarray:
        """Rating (1.0 = average for the position) of each player going into each date."""
        n = len(player_ids)
        if n == 0:
            return np.empty(0)
        targets = pd.DataFrame({
            "player_id": np.asarray(player_ids), "match_date": _ns(dates), "_row": np.arange(n),
        }).sort_values("match_date", kind="stable")
        merged = pd.merge_asof(targets, self._state, on="match_date", by="player_id",
                               allow_exact_matches=False, direction="backward")
        merged = merged.sort_values("_row")
        minutes = merged["w_minutes"].fillna(0.0).to_numpy()
        means = self._means.asof(np.asarray(positions), _ns(dates))
        rel = np.ones((n, len(RATING_STATS)))
        for k, stat in enumerate(RATING_STATS):
            total = merged["w_" + stat].fillna(0.0).to_numpy()
            mu = means[:, k]
            usable = np.isfinite(mu) & (mu > 0)
            rel[usable, k] = (90.0 * total[usable] / mu[usable] + PRIOR_MINUTES) / (minutes[usable] + PRIOR_MINUTES)
        return rel.mean(axis=1)


# ---------------------------------------------------------------------------
# Combining home and away sides (one definition for both code paths)
# ---------------------------------------------------------------------------

def _assemble(home: dict, away: dict) -> dict:
    """Home / away side values -> LINEUP_FEATURE_COLUMNS. Works on scalars and on arrays alike."""
    return {
        "lu_xi_strength_diff": home["strength"] - away["strength"],
        "lu_gk_diff": home["gk"] - away["gk"],
        "lu_def_diff": home["def"] - away["def"],
        "lu_mid_diff": home["mid"] - away["mid"],
        "lu_fwd_diff": home["fwd"] - away["fwd"],
        "lu_home_missing_share": home["missing"],
        "lu_away_missing_share": away["missing"],
        "lu_top3_diff": home["top3"] - away["top3"],
        "lu_stability_diff": home["stability"] - away["stability"],
        "lu_home_xi_strength": home["strength"],
        "lu_away_xi_strength": away["strength"],
    }


def _strength_by_group(xi_positions: np.ndarray, xi_ratings: np.ndarray) -> dict:
    """Centred mean rating of the XI, overall and per position group (0 = neutral when empty)."""
    out = {"strength": float(xi_ratings.mean() - 1.0) if len(xi_ratings) else 0.0}
    for name in POSITIONS:
        in_group = xi_positions == name
        out[name.lower()] = float(xi_ratings[in_group].mean() - 1.0) if in_group.any() else 0.0
    return out


# ---------------------------------------------------------------------------
# Vectorised training path
# ---------------------------------------------------------------------------

def _window_sum(cumulative: np.ndarray, i: int, width: int) -> np.ndarray:
    return cumulative[:, i] - cumulative[:, max(0, i - width)]


def _team_side_rows(team_rows: pd.DataFrame, dates, variant: str):
    """
    For one team and each target date: the XI (player ids + positions) and the XI-independent
    side metrics (missing minutes, top-3 presence, stability). ``team_rows`` holds this team's
    player rows. Per-team matrices (players x team matches) with cumulative sums make every
    window a difference of two columns.
    """
    matches = (team_rows[["match_date", "opponent"]].drop_duplicates()
               .sort_values(["match_date", "opponent"]).reset_index(drop=True))
    match_dates = _ns(matches["match_date"])
    rows = team_rows.merge(matches.reset_index(names="mi"), on=["match_date", "opponent"])
    player_ids = np.sort(rows["player_id"].unique())
    p = np.searchsorted(player_ids, rows["player_id"].to_numpy())
    m = rows["mi"].to_numpy()
    n_players, n_matches = len(player_ids), len(matches)

    def matrix(values, dtype=float):
        out = np.zeros((n_players, n_matches), dtype=dtype)
        np.add.at(out, (p, m), np.asarray(values, dtype=dtype))
        return out

    starts = matrix(rows["started"])
    minutes = matrix(rows["minutes"])
    points = matrix(rows["total_points"])
    present = matrix(np.ones(len(rows)))
    position_code = np.full((n_players, n_matches), -1)
    position_code[p, m] = rows["position"].map(POSITION_CODE).to_numpy()
    last_seen = np.maximum.accumulate(np.where(position_code >= 0, np.arange(n_matches), -1), axis=1)

    def cumulative(a):
        return np.concatenate([np.zeros((n_players, 1)), np.cumsum(a, axis=1)], axis=1)

    c_starts, c_minutes, c_points, c_present = map(cumulative, (starts, minutes, points, present))

    xi_rows, side_rows = [], []
    for date in dates:
        i = int(np.searchsorted(match_dates, np.datetime64(date, "ns"), side="left"))  # team matches strictly before
        xi = np.empty(0, dtype=int)
        if variant == VARIANT_EXPECTED:
            if i > 0:
                lo = max(0, i - XI_RECENT_MATCHES)
                in_window = (c_present[:, i] - c_present[:, lo]) > 0
                candidates = np.flatnonzero(in_window)
                order = np.lexsort((player_ids[candidates],
                                    -(c_minutes[candidates, i] - c_minutes[candidates, lo]),
                                    -(c_starts[candidates, i] - c_starts[candidates, lo])))
                xi = candidates[order][:XI_SIZE]
        else:
            if i < n_matches and match_dates[i] == np.datetime64(date, "ns"):
                on_pitch = np.flatnonzero(present[:, i] > 0)
                started = on_pitch[starts[on_pitch, i] > 0]
                if len(started) == XI_SIZE:
                    xi = started
                else:  # starters not identified exactly: the eleven with the most minutes in that match
                    order = np.lexsort((player_ids[on_pitch], -starts[on_pitch, i], -minutes[on_pitch, i]))
                    xi = on_pitch[order][:XI_SIZE]

        if i > 0:
            recent_minutes = _window_sum(c_minutes, i, MINUTES_WINDOW)
            total = recent_minutes.sum()
            missing = 1.0 - recent_minutes[xi].sum() / total if total > 0 else 0.0
            points_window = _window_sum(c_points, i, CONTRIBUTOR_WINDOW)
            seen = np.flatnonzero(_window_sum(c_present, i, CONTRIBUTOR_WINDOW) > 0)
            leaders = seen[np.lexsort((player_ids[seen], -points_window[seen]))][:TOP_CONTRIBUTORS]
            top3 = float(np.isin(leaders, xi).sum())
            stability = float((starts[xi, i - 1] > 0).sum())
        else:
            missing, top3, stability = 0.0, 0.0, 0.0

        if len(xi):
            last_row = last_seen[xi, i - 1] if i > 0 else last_seen[xi, i]
            codes = position_code[xi, last_row] if variant == VARIANT_EXPECTED else position_code[xi, i]
            xi_rows.append(pd.DataFrame({
                "match_date": date, "player_id": player_ids[xi], "position": np.array(POSITIONS)[codes]}))
        side_rows.append({"match_date": date, "missing": missing, "top3": top3, "stability": stability})
    xi_frame = pd.concat(xi_rows, ignore_index=True) if xi_rows else pd.DataFrame(
        columns=["match_date", "player_id", "position"])
    return xi_frame, pd.DataFrame(side_rows)


def _side_table(players_df: pd.DataFrame, targets: pd.DataFrame, variant: str, ratings: PlayerRatings) -> pd.DataFrame:
    """One row per (team, match_date) target with every SIDE_KEYS value plus ``xi_size``."""
    xi_parts, side_parts = [], []
    for team, group in targets.groupby("team"):
        team_rows = players_df[players_df["team"] == team]
        dates = np.sort(group["match_date"].unique())
        if team_rows.empty:
            side_parts.append(pd.DataFrame({"team": team, "match_date": dates, "missing": 0.0, "top3": 0.0,
                                            "stability": 0.0}))
            continue
        xi, side = _team_side_rows(team_rows, dates, variant)
        xi.insert(0, "team", team)
        side.insert(0, "team", team)
        xi_parts.append(xi)
        side_parts.append(side)
    side = pd.concat(side_parts, ignore_index=True)
    xi = pd.concat(xi_parts, ignore_index=True) if xi_parts else pd.DataFrame(
        columns=["team", "match_date", "player_id", "position"])

    xi["rating"] = ratings.relative_rating(xi["player_id"].to_numpy(), xi["match_date"], xi["position"].to_numpy())
    pieces = {"xi_size": xi.groupby(["team", "match_date"]).size().rename("xi_size")}
    pieces["strength"] = (xi.groupby(["team", "match_date"])["rating"].mean() - 1.0).rename("strength")
    for name in POSITIONS:
        sub = xi[xi["position"] == name]
        pieces[name.lower()] = (sub.groupby(["team", "match_date"])["rating"].mean() - 1.0).rename(name.lower())
    out = side.set_index(["team", "match_date"]).join(list(pieces.values()), how="left").reset_index()
    out["xi_size"] = out["xi_size"].fillna(0).astype(int)
    out[["strength", "gk", "def", "mid", "fwd"]] = out[["strength", "gk", "def", "mid", "fwd"]].fillna(0.0)
    return out


def build_lineup_features(results_df: pd.DataFrame, players_df: pd.DataFrame, variant: str) -> pd.DataFrame:
    """
    Lineup features for every match in ``results_df`` (Date, HomeTeam, AwayTeam), for one variant.

    Returns one row per match with Date, HomeTeam, AwayTeam, LINEUP_FEATURE_COLUMNS and the
    diagnostics ``home_xi_size`` / ``away_xi_size`` (players actually identified in the XI;
    0 when the team has no earlier matches in the player data, e.g. a newly promoted team's
    first matches, or, for variant B, when the match has no player rows). Missing information
    yields the neutral value 0 rather than NaN, in both code paths.

    Variant A ("expected") looks only at player rows dated before each match. Variant B
    ("actual") is the matchday ORACLE; see the module docstring. Matches without player rows
    still get a row, so callers must restrict to covered matches themselves.
    """
    _check_variant(variant)
    res = canonicalize_team_names(results_df)[["Date", "HomeTeam", "AwayTeam"]].reset_index(drop=True)
    targets = pd.concat([
        res[["HomeTeam", "Date"]].set_axis(["team", "match_date"], axis=1),
        res[["AwayTeam", "Date"]].set_axis(["team", "match_date"], axis=1),
    ]).drop_duplicates()
    ratings = PlayerRatings(players_df)
    side = _side_table(players_df, targets, variant, ratings)
    side["match_date"] = side["match_date"].astype(res["Date"].dtype)

    def pick(team_column):
        keyed = res[[team_column, "Date"]].rename(columns={team_column: "team", "Date": "match_date"})
        merged = keyed.merge(side, on=["team", "match_date"], how="left")
        return {key: merged[key].to_numpy(dtype=float) for key in SIDE_KEYS}, merged["xi_size"].to_numpy()

    home, home_size = pick("HomeTeam")
    away, away_size = pick("AwayTeam")
    out = res.copy()
    for name, values in _assemble(home, away).items():
        out[name] = values
    out["home_xi_size"], out["away_xi_size"] = home_size, away_size
    return out


# ---------------------------------------------------------------------------
# Live path: one future fixture
# ---------------------------------------------------------------------------

def _live_side(players_df: pd.DataFrame, hist: pd.DataFrame, ratings: PlayerRatings, team: str, date,
               variant: str, unavailable) -> tuple:
    """Side values for one team; ``hist`` holds the player rows strictly before ``date``."""
    team_hist = hist[hist["team"] == team]
    matches = (team_hist[["match_date", "opponent"]].drop_duplicates()
               .sort_values(["match_date", "opponent"]))

    if variant == VARIANT_EXPECTED:
        xi = expected_xi(hist, team, date, n_recent=XI_RECENT_MATCHES, n_players=XI_SIZE,
                         unavailable=unavailable)[["player_id", "position"]]
    else:
        day = players_df[(players_df["team"] == team) & (players_df["match_date"] == date)]
        started = day[day["started"]]
        if len(started) != XI_SIZE:
            started = day.sort_values(["minutes", "started", "player_id"], ascending=[False, False, True]).head(XI_SIZE)
        xi = started[["player_id", "position"]]
    xi = xi.reset_index(drop=True)

    values = _strength_by_group(xi["position"].to_numpy(),
                                ratings.relative_rating(xi["player_id"].to_numpy(), [date] * len(xi),
                                                        xi["position"].to_numpy()))
    values.update(missing=0.0, top3=0.0, stability=0.0)
    if not matches.empty:
        xi_ids = set(xi["player_id"])
        recent = team_hist.merge(matches.tail(MINUTES_WINDOW), on=["match_date", "opponent"])
        total = recent["minutes"].sum()
        if total > 0:
            values["missing"] = 1.0 - recent.loc[recent["player_id"].isin(xi_ids), "minutes"].sum() / total
        window = team_hist.merge(matches.tail(CONTRIBUTOR_WINDOW), on=["match_date", "opponent"])
        points = window.groupby("player_id")["total_points"].sum().reset_index()
        leaders = points.sort_values(["total_points", "player_id"], ascending=[False, True]).head(TOP_CONTRIBUTORS)
        values["top3"] = float(leaders["player_id"].isin(xi_ids).sum())
        last = matches.iloc[-1]
        previous = team_hist[(team_hist["match_date"] == last["match_date"]) & (team_hist["opponent"] == last["opponent"])
                             & team_hist["started"]]
        values["stability"] = float(previous["player_id"].isin(xi_ids).sum())
    return values, len(xi)


def lineup_features_for_match(players_df: pd.DataFrame, home_team: str, away_team: str, match_date,
                              variant: str = VARIANT_EXPECTED, unavailable=None) -> dict:
    """
    LINEUP_FEATURE_COLUMNS for one hypothetical match, from player rows dated strictly
    before ``match_date`` only (for the default "expected" variant nothing on or after that
    date is read, so it is safe for a fixture 24 hours away).

    ``unavailable``: optional iterable of player_ids known to be out (injured, suspended,
    gone). They are removed before the expected XI is picked, exactly as in
    ``player_data.expected_xi``; no injury feed exists yet, so callers pass nothing today.
    Variant "actual" (the oracle) additionally reads the match date's own starters and is
    only meant for tests and the upper-bound experiment.
    """
    _check_variant(variant)
    date = pd.Timestamp(match_date).normalize()
    hist = players_df[players_df["match_date"] < date]
    ratings = PlayerRatings(hist)
    home, home_size = _live_side(players_df, hist, ratings, home_team, date, variant, unavailable)
    away, away_size = _live_side(players_df, hist, ratings, away_team, date, variant, unavailable)
    features = _assemble(home, away)
    features["home_xi_size"], features["away_xi_size"] = home_size, away_size
    return features
