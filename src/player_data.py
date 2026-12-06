"""
Player-level data layer: per-player, per-match appearance data for the EPL.

Source: the vaastav/Fantasy-Premier-League GitHub dataset (``gws/merged_gw.csv`` per season,
plus ``teams.csv`` and ``players_raw.csv`` for the seasons whose merged file lacks team /
position information). Every season is normalised to one schema (see ``PLAYER_COLUMNS``), with
one row per player per *match* (double gameweeks therefore give two rows for that gameweek).

This module only provides data access and the "who plays" queries (``expected_xi``,
``team_actual_xi``). It deliberately builds no model features. Strict no-leakage rule: every
query function uses only rows with ``match_date`` strictly before the match being predicted.

Facts about the raw data that the normaliser has to deal with (verified against the files):
  * ``opponent_team`` is a numeric, per-season FPL team id -- not a name.
  * 2016-17 to 2020-21 merged files have no ``team`` column (and 2016-17 .. 2019-20 have no
    ``position`` either). The player's team is derived from the fixture (the opponent of the
    players on the other side of the same ``fixture`` id); positions come from ``players_raw.csv``.
  * ``teams.csv`` doesn't exist for 2016-17..2018-19; team ids there are the alphabetical order
    of the 20 clubs (see ``_FALLBACK_TEAM_ORDER``). Mistakes in these lists surface as
    near-zero match coverage in ``match_coverage``.
  * ``starts`` / ``expected_goals`` / ``expected_assists`` exist only from 2022-23. Before that a
    start is approximated as ``minutes >= 60`` (substitutes who play 60+ minutes are counted as
    starters; starters subbed off before 60' are not) and xG / xA are NaN.
  * ``element`` ids are only unique within a season; ``player_id`` is the stable FPL/Opta
    ``code`` from ``players_raw.csv``.
"""

import io
import os
import pathlib
import re
import time
from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd
import requests

from src.data_validator import TEAM_NAME_MAP, canonicalize_team_names

BASE_URL = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data/{label}/{path}"
FIRST_SEASON = 2016  # 2016-17: earliest season in the dataset with per-gameweek player data.

PLAYER_COLUMNS = [
    "player_id", "name", "position", "team", "opponent", "match_date", "season", "was_home",
    "minutes", "started", "started_exact", "bps", "ict_index", "total_points", "goals", "assists", "xG", "xA",
    "clean_sheets", "yellow_cards", "red_cards",
    # Convenience / join columns.
    "home_team", "away_team", "gameweek", "fixture_id", "element",
]

# Columns a raw merged_gw.csv must have for us to use it at all.
REQUIRED_RAW_COLUMNS = [
    "name", "element", "fixture", "kickoff_time", "opponent_team", "was_home", "minutes", "bps",
    "ict_index", "total_points", "goals_scored", "assists", "clean_sheets", "yellow_cards",
    "red_cards",
]

# FPL's 2024-25 "assistant manager" rows (position "AM": managers, always 0 minutes) aren't players.
NON_PLAYER_POSITIONS = {"AM", "MNG", "MGR"}
POSITION_MAP = {"GK": "GK", "GKP": "GK", "DEF": "DEF", "MID": "MID", "FWD": "FWD"}
ELEMENT_TYPE_POSITION = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}

# ---------------------------------------------------------------------------------------------
# Team-name mapping
# ---------------------------------------------------------------------------------------------

# Every spelling of a club that appears in the FPL dataset (2016-17 .. 2026-27). Anything outside
# this set is an error: we'd rather stop than silently join the wrong teams.
KNOWN_FPL_TEAM_NAMES = {
    "Arsenal", "Aston Villa", "Bournemouth", "Brentford", "Brighton", "Burnley", "Cardiff",
    "Chelsea", "Coventry City", "Crystal Palace", "Everton", "Fulham", "Huddersfield", "Hull",
    "Hull City", "Ipswich", "Ipswich Town", "Leeds", "Leicester", "Liverpool", "Luton", "Man City", "Man Utd",
    "Middlesbrough", "Newcastle", "Norwich", "Nott'm Forest", "Sheffield Utd", "Southampton",
    "Spurs", "Stoke", "Sunderland", "Swansea", "Watford", "West Brom", "West Ham", "Wolves",
}

# FPL spellings that ``src.data_validator.TEAM_NAME_MAP`` doesn't cover. The targets are the names
# ``canonicalize_team_names`` leaves in the football-data.co.uk results (e.g. "Coventry", not
# "Coventry City"), so player rows and results join on identical strings.
_EXTRA_TEAM_NAMES = {
    "Coventry City": "Coventry",
    "Ipswich Town": "Ipswich",
    "Hull City": "Hull City",
}
PLAYER_TEAM_NAME_MAP = {**TEAM_NAME_MAP, **_EXTRA_TEAM_NAMES}


class UnmappedTeamError(ValueError):
    """An FPL team name has no known canonical equivalent."""


class PlayerDataDownloadError(ValueError):
    """A downloaded player-data file failed validation (the cache is left untouched)."""


def canonical_team(fpl_name: str) -> str:
    """FPL team name -> canonical name used in the results data. Raises UnmappedTeamError."""
    if fpl_name not in KNOWN_FPL_TEAM_NAMES:
        raise UnmappedTeamError(
            f"Unmapped FPL team name {fpl_name!r}; add it to KNOWN_FPL_TEAM_NAMES (and to "
            f"_EXTRA_TEAM_NAMES if its canonical spelling differs) in src/player_data.py"
        )
    return PLAYER_TEAM_NAME_MAP.get(fpl_name, fpl_name)


# FPL team ids for seasons without a teams.csv: alphabetical by full club name (id 1..20).
_FALLBACK_TEAM_ORDER = {
    2016: ["Arsenal", "Bournemouth", "Burnley", "Chelsea", "Crystal Palace", "Everton", "Hull",
           "Leicester", "Liverpool", "Man City", "Man Utd", "Middlesbrough", "Southampton", "Stoke",
           "Sunderland", "Swansea", "Spurs", "Watford", "West Brom", "West Ham"],
    2017: ["Arsenal", "Bournemouth", "Brighton", "Burnley", "Chelsea", "Crystal Palace", "Everton",
           "Huddersfield", "Leicester", "Liverpool", "Man City", "Man Utd", "Newcastle",
           "Southampton", "Stoke", "Swansea", "Spurs", "Watford", "West Brom", "West Ham"],
    2018: ["Arsenal", "Bournemouth", "Brighton", "Burnley", "Cardiff", "Chelsea", "Crystal Palace",
           "Everton", "Fulham", "Huddersfield", "Leicester", "Liverpool", "Man City", "Man Utd",
           "Newcastle", "Southampton", "Spurs", "Watford", "West Ham", "Wolves"],
}
_TEAMS_CSV_FIRST_SEASON = 2019


# ---------------------------------------------------------------------------------------------
# Download + cache
# ---------------------------------------------------------------------------------------------

def _season_label(season_start_year: int) -> str:
    """2021 -> '2021-22'."""
    return f"{season_start_year}-{(season_start_year + 1) % 100:02d}"


def _cache_path(kind: str, season_start_year: int, raw_dir: pathlib.Path) -> pathlib.Path:
    return raw_dir / f"{kind}_{season_start_year}_{season_start_year + 1}.csv"


def _read_csv_bytes(content: bytes) -> pd.DataFrame:
    """Parse CSV bytes; the files are usually UTF-8 but some seasons are latin-1."""
    try:
        return pd.read_csv(io.BytesIO(content), encoding="utf-8")
    except UnicodeDecodeError:
        return pd.read_csv(io.BytesIO(content), encoding="latin-1")


def _read_csv_file(path: pathlib.Path) -> pd.DataFrame:
    return _read_csv_bytes(path.read_bytes())


def _validate_csv(df: pd.DataFrame, required: Iterable[str], min_rows: int, what: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise PlayerDataDownloadError(f"{what}: missing columns {missing}")
    if len(df) < min_rows:
        raise PlayerDataDownloadError(f"{what}: only {len(df)} rows (expected >= {min_rows})")


def _fetch_and_cache(url: str, dest: pathlib.Path, required: Iterable[str], min_rows: int,
                     what: str, force: bool, max_age_days: Optional[float]) -> pathlib.Path:
    """
    Download ``url`` to ``dest`` unless a valid cache exists. A response only replaces the cache
    after it parses, has the required columns / enough rows, and (when replacing) has not shrunk
    by more than 5% -- so a truncated or garbage HTTP 200 can never clobber good data.
    """
    exists = dest.exists()
    stale = (
        exists and max_age_days is not None
        and (time.time() - dest.stat().st_mtime) > max_age_days * 86400
    )
    if exists and not force and not stale:
        return dest

    try:
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        new_df = _read_csv_bytes(response.content)
        _validate_csv(new_df, required, min_rows, what)
        if exists:
            try:
                old_rows = len(_read_csv_file(dest))
            except Exception:
                old_rows = 0  # unreadable cache: anything valid beats it
            if len(new_df) < 0.95 * old_rows:
                raise PlayerDataDownloadError(
                    f"{what}: new download has {len(new_df)} rows but cache has {old_rows}; "
                    f"keeping the cache ({url})"
                )
    except (requests.RequestException, PlayerDataDownloadError, pd.errors.ParserError,
            pd.errors.EmptyDataError) as exc:
        if exists and stale and not force:
            print(f"  WARNING: could not refresh {what} ({exc}); using the cached copy")
            return dest
        if isinstance(exc, PlayerDataDownloadError):
            raise
        raise PlayerDataDownloadError(f"{what}: download/parse failed ({exc}) <{url}>") from exc

    tmp = dest.with_name(dest.name + ".tmp")
    tmp.write_bytes(response.content)
    os.replace(tmp, dest)
    return dest


def download_player_season(season_start_year: int, raw_dir: str = "data/players",
                           force: bool = False,
                           max_age_days: Optional[float] = None) -> pathlib.Path:
    """
    Download one season's ``merged_gw.csv`` (plus ``teams.csv`` and ``players_raw.csv``) to disk
    if not already cached. Returns the local path of the merged gameweek file.

    ``force=True`` re-downloads; ``max_age_days`` re-downloads only when the cache is older than
    that (use it for the in-progress season; a failed refresh falls back to the cache with a
    warning). In every case the old cache survives unless the new file validates.
    """
    raw_dir = pathlib.Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    label = _season_label(season_start_year)

    merged = _fetch_and_cache(
        BASE_URL.format(label=label, path="gws/merged_gw.csv"),
        _cache_path("merged_gw", season_start_year, raw_dir),
        REQUIRED_RAW_COLUMNS, 500, f"merged_gw {label}", force, max_age_days,
    )
    _fetch_and_cache(
        BASE_URL.format(label=label, path="players_raw.csv"),
        _cache_path("players_raw", season_start_year, raw_dir),
        ["id", "code", "element_type"], 100, f"players_raw {label}", force, max_age_days,
    )
    if season_start_year >= _TEAMS_CSV_FIRST_SEASON:
        _fetch_and_cache(
            BASE_URL.format(label=label, path="teams.csv"),
            _cache_path("teams", season_start_year, raw_dir),
            ["id", "name"], 15, f"teams {label}", force, max_age_days,
        )
    return merged


# ---------------------------------------------------------------------------------------------
# Normalisation (pure functions; unit-tested on synthetic frames)
# ---------------------------------------------------------------------------------------------

def _clean_name(name: str) -> str:
    """'Aaron_Mooy_516' -> 'Aaron Mooy' (older seasons use underscores and an element suffix)."""
    return re.sub(r"_\d+$", "", str(name)).replace("_", " ").strip()


def _team_id_names(season_start_year: int, teams_df: Optional[pd.DataFrame]) -> Dict[int, str]:
    if teams_df is not None:
        return {int(i): str(n) for i, n in zip(teams_df["id"], teams_df["name"])}
    if season_start_year in _FALLBACK_TEAM_ORDER:
        return {i + 1: n for i, n in enumerate(_FALLBACK_TEAM_ORDER[season_start_year])}
    raise ValueError(f"No team id -> name table for season {season_start_year}")


def normalise_player_season(merged: pd.DataFrame, season_start_year: int,
                            teams_df: Optional[pd.DataFrame] = None,
                            players_raw: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """
    Convert one raw ``merged_gw`` frame to the normalised schema (``PLAYER_COLUMNS``), one row per
    player per match. ``teams_df`` (id, name) is needed from 2019-20 on; ``players_raw`` supplies
    stable player ids (``code``) and, when the merged file has no ``position``, positions.
    Raises ``UnmappedTeamError`` for any team name we can't map.
    """
    missing = [c for c in REQUIRED_RAW_COLUMNS if c not in merged.columns]
    if missing:
        raise ValueError(f"Season {season_start_year} merged_gw is missing columns: {missing}")

    df = merged.reset_index(drop=True)
    raw_team = df["team"].copy() if "team" in df.columns else None
    df["kickoff_time"] = pd.to_datetime(df["kickoff_time"], utc=True, errors="coerce")
    n_no_kickoff = int(df["kickoff_time"].isna().sum())
    df = df.dropna(subset=["kickoff_time", "fixture"]).copy()
    df["match_date"] = df["kickoff_time"].dt.tz_localize(None).dt.normalize()
    df["fixture"] = df["fixture"].astype(int)
    df["opponent_team"] = df["opponent_team"].astype(int)
    df["element"] = df["element"].astype(int)
    if df["was_home"].dtype == object:
        df["was_home"] = df["was_home"].astype(str).str.strip().str.lower() == "true"
    df["was_home"] = df["was_home"].astype(bool)

    # Team ids of each fixture: home players' opponent is the away team and vice versa.
    home_id = df[~df["was_home"]].groupby("fixture")["opponent_team"].agg(["nunique", "first"])
    away_id = df[df["was_home"]].groupby("fixture")["opponent_team"].agg(["nunique", "first"])
    for side, tab in (("home", home_id), ("away", away_id)):
        if (tab["nunique"] > 1).any():
            raise ValueError(
                f"Season {season_start_year}: fixtures with inconsistent {side} team ids: "
                f"{tab.index[tab['nunique'] > 1].tolist()[:10]}"
            )
    df["_home_id"] = df["fixture"].map(home_id["first"])
    df["_away_id"] = df["fixture"].map(away_id["first"])
    n_one_sided = int((df["_home_id"].isna() | df["_away_id"].isna()).sum())
    df = df.dropna(subset=["_home_id", "_away_id"]).copy()  # only one side of the match present
    df["_home_id"] = df["_home_id"].astype(int)
    df["_away_id"] = df["_away_id"].astype(int)

    id_names = _team_id_names(season_start_year, teams_df)
    unknown_ids = (set(df["_home_id"]) | set(df["_away_id"])) - set(id_names)
    if unknown_ids:
        raise UnmappedTeamError(f"Season {season_start_year}: team ids {sorted(unknown_ids)} have no name")
    id_canon = {i: canonical_team(n) for i, n in id_names.items()
                if i in set(df["_home_id"]) | set(df["_away_id"])}

    df["home_team"] = df["_home_id"].map(id_canon)
    df["away_team"] = df["_away_id"].map(id_canon)
    df["team"] = np.where(df["was_home"], df["home_team"], df["away_team"])
    df["opponent"] = np.where(df["was_home"], df["away_team"], df["home_team"])

    # Where the raw file names the player's team, it must agree with the fixture-derived one.
    if raw_team is not None:
        raw_team = raw_team.loc[df.index]
        raw_canon = raw_team.map(lambda n: canonical_team(n) if isinstance(n, str) else np.nan)
        bad = raw_canon.notna() & (raw_canon != df["team"])
        if bad.any():
            ex = df.loc[bad, ["name", "fixture", "team"]].assign(raw=raw_team[bad]).head(5)
            raise ValueError(
                f"Season {season_start_year}: {int(bad.sum())} rows where the file's team differs "
                f"from the fixture-derived team, e.g.\n{ex.to_string()}"
            )

    # Stable player id and position (players_raw is keyed by the season-specific element id).
    roster = None
    if players_raw is not None:
        roster = players_raw.drop_duplicates("id").set_index("id")
    code = df["element"].map(roster["code"]) if roster is not None else pd.Series(np.nan, index=df.index)
    # Players absent from players_raw get a negative, season-specific id (not stable across seasons).
    df["player_id"] = np.where(code.notna(), code, -(season_start_year * 10000 + df["element"]))
    df["player_id"] = df["player_id"].astype("int64")

    n_managers = 0
    if "position" in df.columns and df["position"].notna().any():
        pos = df["position"].astype("string").str.strip().str.upper()
        is_manager = pos.isin(NON_PLAYER_POSITIONS).fillna(False).astype(bool)
        n_managers = int(is_manager.sum())
        df, pos = df[~is_manager].copy(), pos[~is_manager]
        unknown = set(pos.dropna()) - set(POSITION_MAP)
        if unknown:
            raise ValueError(f"Season {season_start_year}: unknown positions {sorted(unknown)}")
        df["position"] = pos.map(POSITION_MAP)
    else:
        df["position"] = np.nan
    if roster is not None:
        from_roster = df["element"].map(roster["element_type"]).map(ELEMENT_TYPE_POSITION)
        df["position"] = df["position"].where(df["position"].notna(), from_roster)

    for col in ("minutes", "bps", "ict_index", "total_points", "goals_scored", "assists",
                "clean_sheets", "yellow_cards", "red_cards"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.rename(columns={"goals_scored": "goals", "fixture": "fixture_id"})

    # A postponed fixture can appear under both its original and its rescheduled kickoff (e.g. the
    # 2019-20 Arsenal v Man City game: 11 Mar -> 17 Jun, original-date rows have 0 minutes). Only
    # the date on which the match was actually played counts: keep, per fixture, the kickoff date
    # with the most minutes (latest date on ties) and drop the phantom rows.
    day_minutes = (df.groupby(["fixture_id", "match_date"])["minutes"].sum().reset_index()
                     .sort_values(["fixture_id", "minutes", "match_date"]))
    played_date = day_minutes.groupby("fixture_id")["match_date"].last()
    phantom = df["match_date"] != df["fixture_id"].map(played_date)
    n_phantom = int(phantom.sum())
    df = df[~phantom].copy()

    # One row per player per match. Double gameweeks give two rows (different fixture ids and
    # kickoff dates); the only duplicates collapsed here are repeats of the same (player, fixture),
    # of which we keep the row with the most minutes.
    n_before = len(df)
    df = (df.sort_values(["minutes"], ascending=False, kind="stable")
            .drop_duplicates(["element", "fixture_id"], keep="first").copy())
    n_dupes = n_before - len(df)

    # started: proxy = minutes >= 60. The file's `starts` column replaces the proxy only for team
    # sides whose `starts` add up to exactly 11 in that match -- in 2022-23 `starts` is all zeros
    # until GW16, and trusting it blindly would erase every starter there.
    df["started"] = df["minutes"].fillna(0) >= 60
    df["started_exact"] = False
    if "starts" in df.columns:
        starts = pd.to_numeric(df["starts"], errors="coerce")
        side_total = starts.fillna(0).groupby([df["fixture_id"], df["was_home"]]).transform("sum")
        trusted = side_total == 11
        df["started"] = np.where(trusted, starts.fillna(0) >= 1, df["started"])
        df["started_exact"] = trusted
    df["started"] = df["started"].astype(bool)

    df["xG"] = pd.to_numeric(df["expected_goals"], errors="coerce") if "expected_goals" in df.columns else np.nan
    df["xA"] = pd.to_numeric(df["expected_assists"], errors="coerce") if "expected_assists" in df.columns else np.nan

    df["name"] = df["name"].map(_clean_name)
    df["season"] = season_start_year
    df["gameweek"] = pd.to_numeric(df["GW"] if "GW" in df.columns else df.get("round"), errors="coerce")


    out = df[PLAYER_COLUMNS].sort_values(["match_date", "team", "player_id"]).reset_index(drop=True)
    out.attrs["normalise_notes"] = {
        "dropped_no_kickoff": n_no_kickoff, "dropped_one_sided_fixture": n_one_sided,
        "duplicate_rows_dropped": n_dupes,
        "manager_rows_dropped": n_managers, "postponed_phantom_rows_dropped": n_phantom,
    }
    return out


def _load_one_player_season(season_start_year: int, raw_dir: str, max_age_days: Optional[float]) -> pd.DataFrame:
    path = download_player_season(season_start_year, raw_dir, max_age_days=max_age_days)
    raw = pathlib.Path(raw_dir)
    merged = _read_csv_file(path)
    players_raw = _read_csv_file(_cache_path("players_raw", season_start_year, raw))
    teams_df = None
    if season_start_year >= _TEAMS_CSV_FIRST_SEASON:
        teams_df = _read_csv_file(_cache_path("teams", season_start_year, raw))
    return normalise_player_season(merged, season_start_year, teams_df, players_raw)


def load_player_data(start_season: int = FIRST_SEASON, end_season: int = 2026,
                     raw_dir: str = "data/players",
                     max_age_days: Optional[float] = None) -> pd.DataFrame:
    """
    Load normalised player-match data for seasons [start_season, end_season] (inclusive, by
    season start year). Seasons that cannot be downloaded/validated are skipped with a warning
    (as in ``load_epl_data``); mapping or schema errors are *not* swallowed.

    Returns one row per player per match with ``PLAYER_COLUMNS``; ``match_date`` is the UTC
    kickoff date, ``team`` / ``opponent`` / ``home_team`` / ``away_team`` use the canonical names
    of ``canonicalize_team_names``. Pass ``max_age_days`` to refresh stale caches (e.g. the
    in-progress season).
    """
    frames = []
    for year in range(start_season, end_season + 1):
        if year < FIRST_SEASON:
            print(f"  WARNING: no player data before {FIRST_SEASON}-{(FIRST_SEASON + 1) % 100:02d}; skipping {year}")
            continue
        try:
            frames.append(_load_one_player_season(year, raw_dir, max_age_days))
        except (requests.RequestException, PlayerDataDownloadError) as exc:
            print(f"  WARNING: could not load player data for {year}-{year + 1}: {exc}")

    if not frames:
        raise RuntimeError("No player seasons could be loaded.")

    df = pd.concat(frames, ignore_index=True)
    return df.sort_values(["match_date", "team", "player_id"]).reset_index(drop=True)


# ---------------------------------------------------------------------------------------------
# Join to the match results
# ---------------------------------------------------------------------------------------------

def match_coverage(players_df: pd.DataFrame, results_df: pd.DataFrame, min_starters: int = 11):
    """
    Join player rows to the results by (match_date, home team, away team) and report coverage.

    ``results_df`` is the output of ``load_epl_data`` (``Date``, ``HomeTeam``, ``AwayTeam``,
    ``Season``); names are canonicalised here. Returns ``(by_season, per_match)``:
      * ``per_match``: one row per result match with ``has_home_rows`` / ``has_away_rows`` /
        ``home_starters`` / ``away_starters`` / ``covered`` (rows for both sides) / ``full_xi``
        (>= ``min_starters`` starters for both sides) / ``date_mismatch`` (no exact-date join but
        the same (season, home, away) pairing exists in the player data, i.e. a kickoff-date
        offset such as a late kickoff across midnight UTC).
      * ``by_season``: matches, covered, full_xi, coverage fractions, date mismatches.
    """
    res = canonicalize_team_names(results_df)[["Date", "Season", "HomeTeam", "AwayTeam"]].copy()
    res = res.rename(columns={"Date": "match_date"}).reset_index(drop=True)

    per_team = (players_df.groupby(["match_date", "home_team", "away_team", "team"])
                .agg(rows=("player_id", "size"), starters=("started", "sum")).reset_index())
    home = per_team[per_team["team"] == per_team["home_team"]].rename(
        columns={"rows": "home_rows", "starters": "home_starters"})
    away = per_team[per_team["team"] == per_team["away_team"]].rename(
        columns={"rows": "away_rows", "starters": "away_starters"})
    keys = ["match_date", "home_team", "away_team"]
    home = home[keys + ["home_rows", "home_starters"]]
    away = away[keys + ["away_rows", "away_starters"]]

    m = res.merge(home, how="left", left_on=["match_date", "HomeTeam", "AwayTeam"], right_on=keys,
                  suffixes=("", "_h")).drop(columns=["home_team", "away_team"])
    m = m.merge(away, how="left", left_on=["match_date", "HomeTeam", "AwayTeam"], right_on=keys,
                suffixes=("", "_a")).drop(columns=["home_team", "away_team"])
    m["home_rows"] = m["home_rows"].fillna(0).astype(int)
    m["away_rows"] = m["away_rows"].fillna(0).astype(int)
    m["home_starters"] = m["home_starters"].fillna(0).astype(int)
    m["away_starters"] = m["away_starters"].fillna(0).astype(int)
    m["covered"] = (m["home_rows"] > 0) & (m["away_rows"] > 0)
    m["full_xi"] = (m["home_starters"] >= min_starters) & (m["away_starters"] >= min_starters)

    pairs = players_df.drop_duplicates(["season", "home_team", "away_team"])[["season", "home_team", "away_team"]]
    pairs = pairs.rename(columns={"season": "Season", "home_team": "HomeTeam", "away_team": "AwayTeam"})
    pairs["_pair_present"] = True
    m = m.merge(pairs, how="left", on=["Season", "HomeTeam", "AwayTeam"])
    m["date_mismatch"] = (~m["covered"]) & m["_pair_present"].fillna(False).astype(bool)
    m = m.drop(columns="_pair_present")

    by_season = m.groupby("Season").agg(
        matches=("covered", "size"), covered=("covered", "sum"), full_xi=("full_xi", "sum"),
        date_mismatch=("date_mismatch", "sum"),
    )
    by_season["coverage"] = by_season["covered"] / by_season["matches"]
    by_season["full_xi_share"] = by_season["full_xi"] / by_season["matches"]
    return by_season, m


def link_to_results(players_df: pd.DataFrame, results_df: pd.DataFrame) -> pd.DataFrame:
    """Add boolean ``in_results``: does the (match_date, home_team, away_team) of each player row
    exist in the results data? (Player rows for matches not in the results can't be used for
    training/validation.)"""
    res = canonicalize_team_names(results_df)
    keys = set(zip(res["Date"], res["HomeTeam"], res["AwayTeam"]))
    out = players_df.copy()
    out["in_results"] = [k in keys for k in zip(out["match_date"], out["home_team"], out["away_team"])]
    return out


# ---------------------------------------------------------------------------------------------
# "Who plays" queries -- strictly before the match date
# ---------------------------------------------------------------------------------------------

XI_COLUMNS = ["player_id", "name", "position", "starts", "minutes", "start_share", "minutes_share"]


def expected_xi(players_df: pd.DataFrame, team: str, match_date, n_recent: int = 5,
                n_players: int = 11, unavailable: Optional[Iterable[int]] = None) -> pd.DataFrame:
    """
    The ``n_players`` (11) most likely starters for ``team`` in a match on ``match_date``.

    Uses only rows with ``match_date`` strictly before the given date (no leakage). Looks at the
    team's last ``n_recent`` matches before that date (across season boundaries; double gameweeks
    count as two matches), ranks players by starts in them, breaking ties by minutes, then by
    player_id for determinism. Only rows where the player's ``team`` is ``team`` count, so a
    transferred player's old-club games don't make him a starter for the new club.

    ``unavailable``: availability-filter hook. An optional iterable of ``player_id``s (injured,
    suspended, ...) that are removed *before* ranking, so the next-best players fill the XI.
    No live injury data is fetched anywhere yet; the caller supplies the set.

    Returns a DataFrame (<= ``n_players`` rows; fewer if the team has fewer candidates, empty if
    it has no earlier matches) with columns ``XI_COLUMNS``:
      starts / minutes  -- the player's starts and minutes in the recent matches
      start_share       -- starts / matches considered
      minutes_share     -- minutes / (matches considered * 90): the share of the available
                           recent minutes the player covers (an XI of regulars sums to ~11 x ...).
    ``result.attrs['n_matches']`` is the number of recent matches actually found.
    """
    cutoff = pd.Timestamp(match_date).normalize()
    hist = players_df[(players_df["team"] == team) & (players_df["match_date"] < cutoff)]
    out = pd.DataFrame(columns=XI_COLUMNS)
    if hist.empty:
        out.attrs["n_matches"] = 0
        return out

    matches = (hist[["match_date", "opponent"]].drop_duplicates()
               .sort_values(["match_date", "opponent"]).tail(n_recent))
    recent = hist.merge(matches, on=["match_date", "opponent"])
    n_matches = len(matches)

    if unavailable is not None:
        recent = recent[~recent["player_id"].isin(set(unavailable))]

    latest = recent.sort_values("match_date").groupby("player_id").tail(1).set_index("player_id")
    agg = recent.groupby("player_id").agg(starts=("started", "sum"), minutes=("minutes", "sum"))
    agg["name"] = latest["name"]
    agg["position"] = latest["position"]
    agg = agg.reset_index().sort_values(["starts", "minutes", "player_id"],
                                        ascending=[False, False, True]).head(n_players)
    agg["start_share"] = agg["starts"] / n_matches
    agg["minutes_share"] = agg["minutes"] / (n_matches * 90.0)
    out = agg[XI_COLUMNS].reset_index(drop=True)
    out["starts"] = out["starts"].astype(int)
    out.attrs["n_matches"] = n_matches
    return out


def team_actual_xi(players_df: pd.DataFrame, team: str, match_date) -> pd.DataFrame:
    """
    The players who actually started ``team``'s match on ``match_date`` (exactly that date, not
    before it): the input for an "oracle" upper-bound model that knows the real lineup. Not usable
    for genuine pre-match prediction. Columns: player_id, name, position, minutes. Normally 11
    rows; fewer/more indicates a data oddity (see ``report_player_data_quality``).
    """
    day = pd.Timestamp(match_date).normalize()
    rows = players_df[(players_df["team"] == team) & (players_df["match_date"] == day)
                      & (players_df["started"])]
    return (rows[["player_id", "name", "position", "minutes"]]
            .sort_values(["position", "player_id"]).reset_index(drop=True))


# ---------------------------------------------------------------------------------------------
# Data-quality report
# ---------------------------------------------------------------------------------------------

def report_player_data_quality(players_df: pd.DataFrame, results_df: Optional[pd.DataFrame] = None) -> None:
    """Print a summary of the player dataset's size, coverage, missingness and oddities."""
    df = players_df
    print("=" * 60)
    print("PLAYER DATA QUALITY REPORT")
    print("=" * 60)
    print(f"Player-match rows: {len(df)}")
    print(f"Players:           {df['player_id'].nunique()}")
    print(f"Seasons:           {df['season'].nunique()} ({df['season'].min()}-{df['season'].max()})")
    print(f"Teams:             {df['team'].nunique()}")
    print(f"Date range:        {df['match_date'].min().date()} to {df['match_date'].max().date()}")

    print("\nMissing values per column:")
    missing = df.isna().sum()
    missing = missing[missing > 0]
    if missing.empty:
        print("  none")
    else:
        for col, count in missing.items():
            print(f"  {col}: {count}")

    print("\nPositions:", df["position"].value_counts(dropna=False).to_dict())
    print(f"Unstable (negative) player ids: {int((df['player_id'] < 0).sum())} rows")

    team_match = df.groupby(["season", "match_date", "team"]).agg(
        rows=("player_id", "size"), starters=("started", "sum"), minutes=("minutes", "sum"))
    print("\nPer team-match (season: matches, starters!=11, starters<11, team minutes outside [900,1500]):")
    for season, g in team_match.groupby(level="season"):
        print(f"  {season}: {len(g)}, {int((g['starters'] != 11).sum())}, "
              f"{int((g['starters'] < 11).sum())}, {int(((g['minutes'] < 900) | (g['minutes'] > 1500)).sum())}")
    print(f"\nRows with minutes > 125: {int((df['minutes'] > 125).sum())}; "
          f"minutes < 0: {int((df['minutes'] < 0).sum())}")
    print(f"Players with >1 row on one date: "
          f"{int(df.duplicated(['player_id', 'match_date'], keep=False).sum())} rows")
    print(f"xG available: {df['xG'].notna().mean():.1%} of rows "
          f"(seasons: {sorted(df.loc[df['xG'].notna(), 'season'].unique().tolist())})")

    print("\nRows per season:")
    print(df.groupby("season").size().to_string())

    if results_df is not None:
        by_season, _ = match_coverage(df, results_df)
        print("\nCoverage of results matches (rows for both sides / >=11 starters both sides):")
        print(by_season.to_string(float_format=lambda x: f"{x:.3f}"))
        total = by_season["matches"].sum()
        print(f"Overall: {by_season['covered'].sum() / total:.1%} matches covered, "
              f"{by_season['full_xi'].sum() / total:.1%} with full XI both sides")
    print("=" * 60)
