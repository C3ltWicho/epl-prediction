"""
Live track record: save predictions before kickoff, email the picks ahead of
each match, score them once results are published, and email a weekly summary.

The ledger only ever gains predictions for matches that have not kicked off, and
a saved prediction is never recalculated.
"""

import io
import json
import os
import pathlib
import plistlib
import smtplib
import sys
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

from src.data_loader import download_season, load_epl_data
from src.data_validator import canonicalize_team_names
from src.features import season_for_date
from src.odds import BOOK_PROB_COLUMNS, BOOK_SOURCE_COLUMN, bookmaker_probabilities, odds_columns
from src.predict import DEFAULT_MODEL_PATH, RESULT_NAMES, Predictor

FIXTURES_URL = "https://www.football-data.co.uk/fixtures.csv"
UK_TIME = ZoneInfo("Europe/London")  # the timezone of football-data.co.uk kickoff times
FIRST_SEASON = 2015

TRACKING_DIR = pathlib.Path("tracking")
LEDGER_PATH = TRACKING_DIR / "predictions.csv"
STATE_PATH = TRACKING_DIR / "state.json"
ENV_PATH = pathlib.Path(".env")
SCHEDULE_LABEL = "local.epl-prediction.tracker"

# The job runs at least every 13 hours, so a 24-hour window reaches every match before kickoff.
PICKS_WINDOW = timedelta(hours=24)
REPORT_WEEKDAY = 1  # Tuesday (Monday = 0), after weekend and Monday night matches

PROB_COLUMNS = ["p_home", "p_draw", "p_away"]
# Bookmaker probabilities (margin removed) from the fixtures feed, and Google's percentages as typed.
# Both are for comparison only; they never feed the model.
GOOGLE_COLUMNS = ["google_home", "google_draw", "google_away"]
LEDGER_COLUMNS = [
    "match_date", "kickoff_uk", "home", "away", "logged_at_utc", "model_version", "data_through",
    *PROB_COLUMNS, "predicted", "actual", "score", "reported_at_utc", "picks_sent_at_utc",
    *BOOK_PROB_COLUMNS, BOOK_SOURCE_COLUMN, *GOOGLE_COLUMNS,
]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_fresh_history(now: datetime) -> pd.DataFrame:
    """Re-download the current season, then load all history. Fails rather than use a stale cache."""
    season = season_for_date(now.astimezone(UK_TIME).date())
    download_season(season, force=True)
    return canonicalize_team_names(load_epl_data(FIRST_SEASON, season))


def parse_fixtures(csv_text: str) -> pd.DataFrame:
    """EPL rows of the fixtures feed, with canonical team names and a timezone-aware kickoff."""
    raw = pd.read_csv(io.StringIO(csv_text.lstrip("﻿")))
    raw = raw[raw["Div"] == "E0"].dropna(subset=["Date", "Time", "HomeTeam", "AwayTeam"])
    keep = ["Date", "Time", "HomeTeam", "AwayTeam"]
    fixtures = canonicalize_team_names(raw[keep + [c for c in odds_columns() if c in raw.columns]])
    # De-vigged bookmaker probabilities (empty when the feed has no usable odds for a match).
    book = bookmaker_probabilities(fixtures)
    fixtures = fixtures[keep].join(book[BOOK_PROB_COLUMNS + [BOOK_SOURCE_COLUMN]])
    fixtures["Kickoff"] = [
        datetime.strptime(f"{d} {t}", "%d/%m/%Y %H:%M").replace(tzinfo=UK_TIME)
        for d, t in zip(fixtures["Date"], fixtures["Time"])
    ]
    return fixtures


def fetch_fixtures() -> pd.DataFrame:
    response = requests.get(FIXTURES_URL, timeout=30)
    response.raise_for_status()
    return parse_fixtures(response.content.decode("utf-8-sig", errors="replace"))


def load_ledger(path=LEDGER_PATH) -> pd.DataFrame:
    if not pathlib.Path(path).exists():
        return pd.DataFrame(columns=LEDGER_COLUMNS)
    ledger = pd.read_csv(path, dtype=str, keep_default_na=False)
    ledger = ledger.reindex(columns=LEDGER_COLUMNS, fill_value="")  # adds columns older files lack
    ledger[PROB_COLUMNS] = ledger[PROB_COLUMNS].astype(float)
    for column in BOOK_PROB_COLUMNS + GOOGLE_COLUMNS:
        ledger[column] = pd.to_numeric(ledger[column], errors="coerce")  # blank -> NaN
    return ledger


def save_ledger(ledger: pd.DataFrame, path=LEDGER_PATH) -> None:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    ledger.to_csv(temp, index=False)
    temp.replace(path)  # atomic, so an interrupted run can't truncate the record


# ---------------------------------------------------------------------------
# Log and score
# ---------------------------------------------------------------------------

def _book_fields(fixture) -> dict:
    """Bookmaker columns for a ledger row, from a fixtures row (empty when it had no odds)."""
    source = getattr(fixture, BOOK_SOURCE_COLUMN, None)
    return {
        **{column: getattr(fixture, column, np.nan) for column in BOOK_PROB_COLUMNS},
        BOOK_SOURCE_COLUMN: source if isinstance(source, str) else "",
    }


def backfill_book_odds(ledger, fixtures, now: datetime):
    """
    Saved predictions made before this feature (or when the feed had no odds yet) get
    bookmaker odds from the current feed, but only while the match is still to be played.
    The model's prediction is never touched. These prices come from a later moment than
    the prediction, which if anything favours the bookmaker. Returns (ledger, number filled).
    """
    ledger = ledger.copy()
    odds = {
        (f.Kickoff.date().isoformat(), f.HomeTeam, f.AwayTeam): f
        for f in fixtures.itertuples(index=False) if f.Kickoff > now
    }
    filled = 0
    for i, row in ledger[ledger["book_home"].isna() & (ledger["actual"] == "")].iterrows():
        fixture = odds.get((row["match_date"], row["home"], row["away"]))
        if fixture is None or not _kickoff(row) > now:
            continue
        fields = _book_fields(fixture)
        if pd.notna(fields["book_home"]):
            for column, value in fields.items():
                ledger.loc[i, column] = value
            filled += 1
    return ledger, filled


def log_predictions(ledger, fixtures, predictor, now: datetime):
    """Add predictions for fixtures that haven't kicked off. Returns (ledger, number added)."""
    logged = set(zip(ledger["match_date"], ledger["home"], ledger["away"]))
    data_through = str(predictor.history_df["Date"].max().date())
    known_teams = set(predictor.history_df["HomeTeam"]) | set(predictor.history_df["AwayTeam"])
    rows = []

    for fixture in fixtures.itertuples(index=False):
        match_date = fixture.Kickoff.date().isoformat()
        if fixture.Kickoff <= now or (match_date, fixture.HomeTeam, fixture.AwayTeam) in logged:
            continue
        unknown = {fixture.HomeTeam, fixture.AwayTeam} - known_teams
        if unknown:
            # Usually a new spelling that belongs in TEAM_NAME_MAP.
            print(f"WARNING: skipping fixture with unrecognised team name(s): {sorted(unknown)}")
            continue
        result = predictor.predict_match(fixture.HomeTeam, fixture.AwayTeam, match_date)
        rows.append({
            "match_date": match_date,
            "kickoff_uk": fixture.Kickoff.strftime("%H:%M"),
            "home": fixture.HomeTeam,
            "away": fixture.AwayTeam,
            "logged_at_utc": now.astimezone(timezone.utc).isoformat(timespec="seconds"),
            "model_version": result["model_version"],
            "data_through": data_through,
            "p_home": result["home_win_prob"],
            "p_draw": result["draw_prob"],
            "p_away": result["away_win_prob"],
            "predicted": result["predicted_result"],
            "actual": "", "score": "", "reported_at_utc": "", "picks_sent_at_utc": "",
            **_book_fields(fixture),
        })

    if rows:
        added = pd.DataFrame(rows, columns=LEDGER_COLUMNS)
        ledger = added if ledger.empty else pd.concat([ledger, added], ignore_index=True)
    return ledger, len(rows)


def score_predictions(ledger, history):
    """Fill in results for pending predictions. Returns (ledger, number newly scored)."""
    ledger = ledger.copy()
    scored = 0
    for i, row in ledger[ledger["actual"] == ""].iterrows():
        # Allow one day of drift. A postponed match stays pending rather than matching its replay.
        gap = (history["Date"] - pd.Timestamp(row["match_date"])).abs()
        match = history[
            (history["HomeTeam"] == row["home"]) & (history["AwayTeam"] == row["away"])
            & (gap <= pd.Timedelta(days=1))
        ]
        if match.empty:
            continue
        result = match.iloc[0]
        ledger.loc[i, "actual"] = RESULT_NAMES[int(result["Result"])]
        ledger.loc[i, "score"] = f"{int(result['HomeGoals'])}-{int(result['AwayGoals'])}"
        scored += 1
    return ledger, scored


def parse_google(text: str) -> tuple:
    """'55,25,20' (home, draw, away percent; commas, slashes or spaces) -> (55.0, 25.0, 20.0)."""
    parts = [part for part in text.replace("/", ",").replace("%", "").replace(" ", ",").split(",") if part]
    try:
        values = tuple(float(part) for part in parts)
    except ValueError:
        values = ()
    if len(values) != 3 or any(not 0 <= v <= 100 for v in values):
        raise RuntimeError(f"Couldn't read '{text}'. Give three percentages: home,draw,away (for example 55,25,20).")
    if not 95 <= sum(values) <= 105:
        raise RuntimeError(f"Google's three numbers add up to {sum(values):g}, not about 100. "
                           "Check them (home, draw, away percent).")
    return values


def record_google(home, away, google_text, match_date=None, force=False, now=None, path=LEDGER_PATH) -> str:
    """
    Store Google's win probabilities (percent, as typed) against a saved prediction.
    Refuses matches that already have a result, and matches already kicked off unless
    `force`, because Google's card changes in play and a number seen after kickoff is
    not a prediction. Typing new numbers replaces earlier ones. Returns a message.
    """
    now = now or datetime.now(timezone.utc)
    values = parse_google(google_text)
    ledger = load_ledger(path)
    rows = ledger[(ledger["home"].str.lower() == home.lower()) & (ledger["away"].str.lower() == away.lower())]
    if match_date:
        rows = rows[rows["match_date"] == match_date]
    if rows.empty:
        known = sorted(set(ledger["home"]) | set(ledger["away"]))
        raise RuntimeError(f"No saved prediction for {home} vs {away}"
                           f"{' on ' + match_date if match_date else ''}. Teams in the ledger: {known}")
    if len(rows) > 1:
        pending = rows[rows["actual"] == ""]
        rows = pending if len(pending) == 1 else rows
    if len(rows) > 1:
        raise RuntimeError(f"{home} vs {away} is saved {len(rows)} times ({', '.join(rows['match_date'])}). "
                           "Add --date YYYY-MM-DD.")
    index, row = rows.index[0], rows.iloc[0]
    if row["actual"]:
        raise RuntimeError(f"{home} vs {away} on {row['match_date']} already has a result ({row['score']}). "
                           "Google's numbers only count if recorded before the match.")
    if _kickoff(row) <= now and not force:
        raise RuntimeError(f"{home} vs {away} kicked off at {row['kickoff_uk']} UK time on {row['match_date']}. "
                           "Google's card changes during a match, so use --force only for numbers you saw before kickoff.")

    replaced = ledger.loc[index, GOOGLE_COLUMNS].notna().all()
    ledger.loc[index, GOOGLE_COLUMNS] = values
    save_ledger(ledger, path)
    return (f"{'Replaced' if replaced else 'Saved'} Google's numbers for {row['home']} vs {row['away']} "
            f"({row['match_date']}): {values[0]:g}% / {values[1]:g}% / {values[2]:g}% (home / draw / away).")


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _actual_index(scored: pd.DataFrame) -> np.ndarray:
    return scored["actual"].map({name: i for i, name in RESULT_NAMES.items()}).to_numpy(dtype=int)


def summarize(scored: pd.DataFrame) -> dict:
    actual_index = _actual_index(scored)
    probs = scored[PROB_COLUMNS].to_numpy(dtype=float)
    chosen = np.clip(probs[np.arange(len(scored)), actual_index], 1e-15, 1)
    return {
        "matches": len(scored),
        "correct": int((scored["predicted"] == scored["actual"]).sum()),
        "log_loss": float(-np.log(chosen).mean()),
        "home_wins": int((scored["actual"] == "HOME_WIN").sum()),
    }


def _pick_label(row, outcome: str) -> str:
    return {"HOME_WIN": row["home"], "DRAW": "Draw", "AWAY_WIN": row["away"]}[outcome]


def _summary_lines(title: str, stats: dict) -> list:
    n = stats["matches"]
    return [
        title,
        f"  Correct:  {stats['correct']}/{n} ({stats['correct'] / n:.1%})",
        f"  Always picking the home team: {stats['home_wins']}/{n} ({stats['home_wins'] / n:.1%})",
        f"  Log loss: {stats['log_loss']:.3f} (lower is better; equal odds on all three = 1.099)",
    ]


def _comparison_line(name: str, probs: np.ndarray, actual: np.ndarray) -> str:
    chosen = np.clip(probs[np.arange(len(actual)), actual], 1e-15, 1)
    correct = int((probs.argmax(axis=1) == actual).sum())
    return f"  {name:<10} correct {correct}/{len(actual)} ({correct / len(actual):.1%})   log loss {-np.log(chosen).mean():.3f}"


def comparison_lines(scored: pd.DataFrame) -> list:
    """
    Model vs bookmaker (and Google, where entered) on the scored matches that have those
    numbers. Every forecaster in a block is scored on the same matches. The counts are
    small, so the block says that instead of suggesting a winner.
    """
    with_book = scored[scored[BOOK_PROB_COLUMNS].notna().all(axis=1)]
    with_google = scored[scored[GOOGLE_COLUMNS].notna().all(axis=1)]
    lines = ["COMPARISON WITH OTHER FORECASTERS (same matches for each; lower log loss is better)"]

    if with_book.empty:
        lines.append("  No scored match has bookmaker odds saved yet.")
    else:
        actual = _actual_index(with_book)
        lines += [f"Model vs bookmaker odds, {len(with_book)} match(es):",
                  _comparison_line("Model", with_book[PROB_COLUMNS].to_numpy(float), actual),
                  _comparison_line("Bookmaker", with_book[BOOK_PROB_COLUMNS].to_numpy(float), actual)]

    if with_google.empty:
        lines.append("  No Google numbers entered for scored matches (`python main.py track google --help`).")
    else:
        actual = _actual_index(with_google)
        google = with_google[GOOGLE_COLUMNS].to_numpy(float)
        lines += [f"Model vs Google{' vs bookmaker' if with_google[BOOK_PROB_COLUMNS].notna().all().all() else ''}"
                  f", {len(with_google)} match(es) where you entered Google's numbers:",
                  _comparison_line("Model", with_google[PROB_COLUMNS].to_numpy(float), actual),
                  _comparison_line("Google", google / google.sum(axis=1, keepdims=True), actual)]
        if with_google[BOOK_PROB_COLUMNS].notna().all().all():
            lines.append(_comparison_line("Bookmaker", with_google[BOOK_PROB_COLUMNS].to_numpy(float), actual))

    counts = [len(group) for group in (with_book, with_google) if len(group)]
    if counts:
        lines.append(f"  Treat these as anecdotes: {min(counts)} match(es) cannot separate skill from luck "
                     "(even a 380-match season barely can). For the long-run comparison run `python main.py benchmark`.")
    return lines


def build_report(ledger: pd.DataFrame, history: pd.DataFrame, now: datetime):
    """Returns (subject, body, index of the newly scored rows this report covers)."""
    scored = ledger[ledger["actual"] != ""]
    new = scored[scored["reported_at_utc"] == ""].sort_values(["match_date", "home"])
    pending = ledger[ledger["actual"] == ""]
    lines = []

    if new.empty:
        subject = "EPL model: no new results this week"
        lines.append("No newly scored predictions since the last report.")
    else:
        week = summarize(new)
        subject = f"EPL model: {week['correct']}/{week['matches']} correct"
        lines += _summary_lines("NEW RESULTS", week) + [""]
        for _, row in new.iterrows():
            mark = "HIT " if row["predicted"] == row["actual"] else "MISS"
            prob = max(row[column] for column in PROB_COLUMNS)
            lines.append(
                f"  {mark}  {row['match_date']}  {row['home']} {row['score']} {row['away']}"
                f"  |  picked {_pick_label(row, row['predicted'])} ({prob:.0%})"
            )

    if not scored.empty:
        lines.append("")
        for version, group in scored.groupby("model_version"):
            lines += _summary_lines(f"ALL TRACKED RESULTS ({version})", summarize(group))
        if len(scored) < 100:
            lines.append(f"  Only {len(scored)} matches so far: too few to judge the model reliably.")
        lines += [""] + comparison_lines(scored)

    if not ledger.empty:
        first_logged = pd.Timestamp(ledger["logged_at_utc"].min()).tz_localize(None).normalize()
        played = history[history["Date"] > first_logged]
        covered = set(zip(ledger["home"], ledger["away"]))
        missed = sum((h, a) not in covered for h, a in zip(played["HomeTeam"], played["AwayTeam"]))
        if missed:
            lines += ["", f"Not tracked: {missed} match(es) played since tracking began have no saved prediction."]

    lines += [
        "",
        f"Waiting for results: {len(pending)}",
        f"Latest result in the data: {history['Date'].max().date()}",
        f"Report generated: {now.astimezone(timezone.utc):%Y-%m-%d %H:%M} UTC",
    ]
    return subject, "\n".join(lines), new.index


# ---------------------------------------------------------------------------
# Email
# ---------------------------------------------------------------------------

def load_email_config(env_path=ENV_PATH) -> dict:
    values = {}
    if pathlib.Path(env_path).exists():
        for line in pathlib.Path(env_path).read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip().strip("\"'")
    keys = ("EPL_SMTP_USER", "EPL_SMTP_APP_PASSWORD", "EPL_REPORT_TO")
    config = {key: os.environ.get(key) or values.get(key, "") for key in keys}
    missing = [key for key, value in config.items() if not value]
    if missing:
        raise RuntimeError(f"Email isn't set up. Add {', '.join(missing)} to .env (see .env.example).")
    return config


def send_email(subject: str, body: str, config: dict) -> None:
    message = EmailMessage()
    message["Subject"] = subject
    message["From"] = config["EPL_SMTP_USER"]
    message["To"] = config["EPL_REPORT_TO"]
    message.set_content(body)
    with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=30) as smtp:
        # Google shows app passwords in groups separated by spaces.
        smtp.login(config["EPL_SMTP_USER"], config["EPL_SMTP_APP_PASSWORD"].replace(" ", ""))
        smtp.send_message(message)


def report_is_due(state: dict, now: datetime) -> bool:
    """Once per week, on REPORT_WEEKDAY or the first run after it if that day was missed."""
    today = now.astimezone()
    year, week, _ = today.isocalendar()
    return today.weekday() >= REPORT_WEEKDAY and state.get("last_report_week") != f"{year}-{week}"


def _load_state() -> dict:
    return json.loads(STATE_PATH.read_text()) if STATE_PATH.exists() else {}


def send_report(ledger, history, now: datetime, sender=send_email, config=None):
    """Send, then mark rows reported. If sending fails, nothing is marked and it is retried later."""
    subject, body, covered = build_report(ledger, history, now)
    sender(subject, body, config or load_email_config())
    ledger = ledger.copy()
    ledger.loc[covered, "reported_at_utc"] = now.astimezone(timezone.utc).isoformat(timespec="seconds")
    return ledger


# ---------------------------------------------------------------------------
# Matchday picks
# ---------------------------------------------------------------------------

def _kickoff(row) -> datetime:
    return datetime.fromisoformat(f"{row['match_date']}T{row['kickoff_uk']}").replace(tzinfo=UK_TIME)


def build_picks(ledger: pd.DataFrame, now: datetime):
    """
    Unsent picks for matches kicking off within PICKS_WINDOW, using the saved
    predictions (the same ones that get scored). Returns (subject, body, index),
    or None if there is nothing to send.
    """
    due = [
        (_kickoff(row), i, row) for i, row in ledger.iterrows()
        if not row["picks_sent_at_utc"] and now < _kickoff(row) <= now + PICKS_WINDOW
    ]
    if not due:
        return None

    lines = ["Model picks, made before kickoff. Times are your computer's local time."]
    for kickoff, _, row in sorted(due, key=lambda item: item[:2]):
        local = kickoff.astimezone()
        predicted = row["predicted"]
        pick = "Draw" if predicted == "DRAW" else f"{_pick_label(row, predicted)} to win"
        lines += [
            "",
            f"{local:%a %b} {local.day}, {local:%I:%M %p}: {row['home']} vs {row['away']}",
            f"  Pick: {pick}",
            f"  {row['home']} {row['p_home']:.0%} | Draw {row['p_draw']:.0%} | {row['away']} {row['p_away']:.0%}",
            f"  Based on results through {row['data_through']}",
        ]
    lines += ["", "These are estimates. The model doesn't know about injuries or lineups, and it is often wrong."]
    count = len(due)
    subject = f"EPL picks: {count} upcoming match{'es' if count != 1 else ''}"
    return subject, "\n".join(lines), [i for _, i, _ in due]


def send_picks(ledger, now: datetime, sender=send_email, config=None):
    """Email any due picks and mark them sent. Returns (ledger, number sent)."""
    picks = build_picks(ledger, now)
    if picks is None:
        return ledger, 0
    subject, body, covered = picks
    sender(subject, body, config or load_email_config())
    ledger = ledger.copy()
    ledger.loc[covered, "picks_sent_at_utc"] = now.astimezone(timezone.utc).isoformat(timespec="seconds")
    return ledger, len(covered)


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def run(action: str, send: bool = False, model_path: str = DEFAULT_MODEL_PATH) -> None:
    """action: 'update' (log + score), 'picks', 'report', or 'daily' (update, then email what's due)."""
    now = datetime.now(timezone.utc)
    print(f"[{now:%Y-%m-%d %H:%M} UTC] track {action}")
    history = load_fresh_history(now)
    ledger, scored = score_predictions(load_ledger(), history)
    print(f"Scored {scored} new result(s). Data through {history['Date'].max().date()}.")

    if action in ("update", "daily", "picks"):
        save_ledger(ledger)  # keep new scores even if the fixtures feed fails below
        fixtures = fetch_fixtures()
        ledger, filled = backfill_book_odds(ledger, fixtures, now)
        if filled:
            print(f"Added bookmaker odds to {filled} saved prediction(s) that were missing them.")
        ledger, added = log_predictions(ledger, fixtures, Predictor(model_path, history), now)
        print(f"Saved {added} new prediction(s). {(ledger['actual'] == '').sum()} waiting for results.")
    save_ledger(ledger)

    if action == "daily" or (action == "picks" and send):
        ledger, count = send_picks(ledger, now)
        save_ledger(ledger)
        print(f"Emailed picks for {count} match(es)." if count else "No new picks due.")

    if action == "picks" and not send:
        picks = build_picks(ledger, now)
        print(f"\nPREVIEW (not sent)\nSubject: {picks[0]}\n\n{picks[1]}" if picks
              else "\nNo unsent picks for the next 24 hours.")
        return

    if action == "report" and not send:
        subject, body, _ = build_report(ledger, history, now)
        print(f"\nPREVIEW (not sent)\nSubject: {subject}\n\n{body}")
        return

    state = _load_state()
    due = action == "daily" and not ledger.empty and report_is_due(state, now)
    if (action == "report" and send) or due:
        save_ledger(send_report(ledger, history, now))
        year, week, _ = now.astimezone().isocalendar()
        STATE_PATH.write_text(json.dumps({**state, "last_report_week": f"{year}-{week}"}))
        print("Report emailed.")


def install_schedule() -> pathlib.Path:
    """Write a macOS launchd job that runs `track daily` at 09:00 and 20:00 local time."""
    if sys.platform != "darwin":
        raise RuntimeError("Scheduling is only set up for macOS. Use cron to run `python main.py track daily`.")
    project = pathlib.Path(__file__).resolve().parent.parent
    log_path = str(project / TRACKING_DIR / "schedule.log")
    (project / TRACKING_DIR).mkdir(exist_ok=True)
    plist_path = pathlib.Path.home() / "Library/LaunchAgents" / f"{SCHEDULE_LABEL}.plist"
    plist_path.parent.mkdir(parents=True, exist_ok=True)
    plist_path.write_bytes(plistlib.dumps({
        "Label": SCHEDULE_LABEL,
        "ProgramArguments": [sys.executable, str(project / "main.py"), "track", "daily"],
        "WorkingDirectory": str(project),
        "StartCalendarInterval": [{"Hour": 9, "Minute": 0}, {"Hour": 20, "Minute": 0}],
        "StandardOutPath": log_path,
        "StandardErrorPath": log_path,
    }))
    return plist_path
