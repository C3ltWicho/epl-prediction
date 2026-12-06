"""Tests for the live track record. No network or email is used."""

import math
from datetime import datetime, timezone

import pandas as pd
import pytest

from src import tracker

FIXTURES_CSV = """﻿Div,Date,Time,HomeTeam,AwayTeam,Referee
E0,05/12/2026,15:00,Man United,Spurs,A Ref
E0,05/12/2026,17:30,Arsenal,Chelsea,B Ref
E1,05/12/2026,15:00,Other,League,C Ref
"""

# Between the two kickoffs (15:00 and 17:30 UK, which is UTC in December).
NOW = datetime(2026, 12, 5, 16, 0, tzinfo=timezone.utc)
BEFORE_BOTH = datetime(2026, 12, 4, 9, 0, tzinfo=timezone.utc)


class FakePredictor:
    def __init__(self, home_prob=0.6):
        self.home_prob = home_prob
        teams = ["Manchester United", "Tottenham Hotspur", "Arsenal", "Chelsea"]
        self.history_df = pd.DataFrame({
            "Date": [pd.Timestamp("2026-11-28")] * 4, "HomeTeam": teams, "AwayTeam": teams[::-1],
        })

    def predict_match(self, home, away, match_date):
        return {
            "model_version": "fake_v1", "home_win_prob": self.home_prob, "draw_prob": 0.3,
            "away_win_prob": 0.7 - self.home_prob, "predicted_result": "HOME_WIN",
        }


def _results(*rows):
    return pd.DataFrame(
        [{"Date": pd.Timestamp(d), "HomeTeam": h, "AwayTeam": a, "HomeGoals": hg, "AwayGoals": ag,
          "Result": 0 if hg > ag else (2 if ag > hg else 1)} for d, h, a, hg, ag in rows]
    )


def _logged(now=BEFORE_BOTH):
    empty = pd.DataFrame(columns=tracker.LEDGER_COLUMNS)
    ledger, _ = tracker.log_predictions(empty, tracker.parse_fixtures(FIXTURES_CSV), FakePredictor(), now)
    return ledger


RESULTS = _results(
    ("2026-12-05", "Manchester United", "Tottenham Hotspur", 2, 0),
    ("2026-12-05", "Arsenal", "Chelsea", 0, 1),
)


def test_fixtures_are_epl_only_with_canonical_names():
    fixtures = tracker.parse_fixtures(FIXTURES_CSV)
    assert list(fixtures["HomeTeam"]) == ["Manchester United", "Arsenal"]
    assert fixtures["AwayTeam"].iloc[0] == "Tottenham Hotspur"


def test_matches_already_kicked_off_are_never_logged():
    assert list(_logged(NOW)["home"]) == ["Arsenal"]


def test_saved_predictions_are_never_overwritten():
    ledger = _logged()
    again, added = tracker.log_predictions(
        ledger, tracker.parse_fixtures(FIXTURES_CSV), FakePredictor(home_prob=0.1), BEFORE_BOTH
    )
    assert added == 0
    assert list(again["p_home"]) == [0.6, 0.6]


def test_scoring_and_summary():
    ledger, scored = tracker.score_predictions(_logged(), RESULTS)
    assert scored == 2
    assert list(ledger["actual"]) == ["HOME_WIN", "AWAY_WIN"]
    assert list(ledger["score"]) == ["2-0", "0-1"]
    stats = tracker.summarize(ledger)
    assert (stats["correct"], stats["matches"], stats["home_wins"]) == (1, 2, 1)
    assert stats["log_loss"] == pytest.approx(-(math.log(0.6) + math.log(0.1)) / 2)


def test_postponed_match_stays_pending():
    replay = _results(("2027-02-10", "Arsenal", "Chelsea", 1, 0))
    ledger, scored = tracker.score_predictions(_logged(), replay)
    assert scored == 0
    assert (ledger["actual"] == "").all()


def test_ledger_survives_saving_and_loading(tmp_path):
    path = tmp_path / "predictions.csv"
    tracker.save_ledger(_logged(), path)
    ledger, scored = tracker.score_predictions(tracker.load_ledger(path), RESULTS)
    assert scored == 2
    assert tracker.summarize(ledger)["correct"] == 1


def test_results_are_reported_once():
    ledger, _ = tracker.score_predictions(_logged(), RESULTS)
    sent = []
    ledger = tracker.send_report(ledger, RESULTS, NOW, sender=lambda *a: sent.append(a), config={"x": "y"})
    assert sent[0][0] == "EPL model: 1/2 correct"
    assert "MISS" in sent[0][1]
    assert tracker.build_report(ledger, RESULTS, NOW)[0] == "EPL model: no new results this week"


def test_failed_email_leaves_results_unreported():
    ledger, _ = tracker.score_predictions(_logged(), RESULTS)

    def broken_sender(*args):
        raise OSError("no connection")

    with pytest.raises(OSError):
        tracker.send_report(ledger, RESULTS, NOW, sender=broken_sender, config={"x": "y"})
    assert (ledger["reported_at_utc"] == "").all()


def test_report_is_due_once_a_week_from_tuesday():
    monday, tuesday, friday = (datetime(2026, 12, d, 18, 0, tzinfo=timezone.utc) for d in (7, 8, 11))
    assert not tracker.report_is_due({}, monday)
    assert tracker.report_is_due({}, tuesday)
    assert tracker.report_is_due({}, friday)  # catches up if Tuesday was missed
    year, week, _ = tuesday.isocalendar()
    assert not tracker.report_is_due({"last_report_week": f"{year}-{week}"}, friday)


def test_missing_email_settings_give_a_clear_error(tmp_path, monkeypatch):
    for key in ("EPL_SMTP_USER", "EPL_SMTP_APP_PASSWORD", "EPL_REPORT_TO"):
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(RuntimeError, match="EPL_SMTP_APP_PASSWORD"):
        tracker.load_email_config(tmp_path / ".env")


def test_picks_cover_the_next_24_hours_and_send_once():
    sent = []
    sender = lambda *args: sent.append(args)
    ledger, count = tracker.send_picks(_logged(), BEFORE_BOTH, sender=sender, config={"x": "y"})
    assert count == 0 and not sent  # both kickoffs are more than 24 hours away

    evening_before = datetime(2026, 12, 4, 20, 0, tzinfo=timezone.utc)
    ledger, count = tracker.send_picks(ledger, evening_before, sender=sender, config={"x": "y"})
    assert count == 2
    assert "Pick: Manchester United to win" in sent[0][1]

    _, count = tracker.send_picks(ledger, evening_before, sender=sender, config={"x": "y"})
    assert count == 0 and len(sent) == 1


def test_picks_are_never_sent_after_kickoff():
    _, _, covered = tracker.build_picks(_logged(), NOW)
    assert len(covered) == 1  # only the later match is still to be played


def test_failed_picks_email_is_retried():
    def broken_sender(*args):
        raise OSError("no connection")

    ledger = _logged()
    with pytest.raises(OSError):
        tracker.send_picks(ledger, NOW, sender=broken_sender, config={"x": "y"})
    assert tracker.build_picks(ledger, NOW) is not None


def test_older_ledger_files_gain_new_columns(tmp_path):
    path = tmp_path / "predictions.csv"
    _logged().drop(columns="picks_sent_at_utc").to_csv(path, index=False)
    assert (tracker.load_ledger(path)["picks_sent_at_utc"] == "").all()


# ---------------------------------------------------------------------------
# Bookmaker odds and Google's numbers
# ---------------------------------------------------------------------------

ODDS_FIXTURES_CSV = """﻿Div,Date,Time,HomeTeam,AwayTeam,B365H,B365D,B365A,AvgH,AvgD,AvgA
E0,05/12/2026,15:00,Man United,Spurs,2.0,4.0,4.0,2.0,4.0,4.0
E0,05/12/2026,17:30,Arsenal,Chelsea,1.8,3.6,5.0,,,
"""


def _logged_with_odds(now=BEFORE_BOTH):
    empty = pd.DataFrame(columns=tracker.LEDGER_COLUMNS)
    ledger, _ = tracker.log_predictions(empty, tracker.parse_fixtures(ODDS_FIXTURES_CSV), FakePredictor(), now)
    return ledger


def test_fixture_odds_become_devigged_probabilities_with_their_source():
    fixtures = tracker.parse_fixtures(ODDS_FIXTURES_CSV)
    first, second = fixtures.iloc[0], fixtures.iloc[1]
    assert first["book_source"] == "Avg"  # preferred over B365
    assert (first["book_home"], first["book_draw"], first["book_away"]) == pytest.approx((0.5, 0.25, 0.25))
    assert second["book_source"] == "B365"  # Avg is blank for this match
    assert second[["book_home", "book_draw", "book_away"]].sum() == pytest.approx(1.0)


def test_fixtures_without_odds_still_parse_and_log_blank_bookmaker_columns():
    ledger = _logged()
    assert ledger["book_home"].isna().all()
    assert (ledger["book_source"] == "").all()


def test_ledger_records_bookmaker_probabilities_at_prediction_time():
    ledger = _logged_with_odds()
    assert list(ledger["book_source"]) == ["Avg", "B365"]
    assert ledger["book_home"].iloc[0] == pytest.approx(0.5)


def test_bookmaker_and_google_columns_survive_saving_and_loading(tmp_path):
    path = tmp_path / "predictions.csv"
    ledger = _logged_with_odds()
    ledger.loc[0, tracker.GOOGLE_COLUMNS] = [55.0, 25.0, 20.0]
    tracker.save_ledger(ledger, path)
    loaded = tracker.load_ledger(path)
    assert loaded["book_home"].iloc[0] == pytest.approx(0.5)
    assert list(loaded.loc[0, tracker.GOOGLE_COLUMNS]) == [55.0, 25.0, 20.0]
    assert loaded.loc[1, tracker.GOOGLE_COLUMNS].isna().all()


def test_older_ledgers_gain_bookmaker_and_google_columns(tmp_path):
    path = tmp_path / "predictions.csv"
    old_columns = [c for c in tracker.LEDGER_COLUMNS if not c.startswith(("book_", "google_"))]
    _logged()[old_columns].to_csv(path, index=False)
    ledger = tracker.load_ledger(path)
    assert ledger[["book_home", "book_draw", "book_away", "google_home", "google_draw", "google_away"]].isna().all().all()
    assert (ledger["book_source"] == "").all()
    assert list(ledger["p_home"]) == [0.6, 0.6]


def test_backfill_adds_odds_only_before_kickoff_and_keeps_predictions():
    ledger = _logged()  # saved without odds
    fixtures = tracker.parse_fixtures(ODDS_FIXTURES_CSV)
    filled, count = tracker.backfill_book_odds(ledger, fixtures, NOW)  # NOW is between the kickoffs
    assert count == 1
    assert filled["book_home"].isna().tolist() == [True, False]  # 15:00 match has started, 17:30 has not
    assert list(filled["p_home"]) == list(ledger["p_home"])


@pytest.mark.parametrize("text, expected", [
    ("55,25,20", (55, 25, 20)), ("55 / 25 / 20", (55, 25, 20)), ("55% 25% 20%", (55, 25, 20)),
    ("54.5, 25.5, 20", (54.5, 25.5, 20)),
])
def test_google_numbers_are_parsed(text, expected):
    assert tracker.parse_google(text) == expected


@pytest.mark.parametrize("text", ["55,25", "a,b,c", "50,50,50", "120,-10,-10", ""])
def test_bad_google_numbers_are_rejected(text):
    with pytest.raises(RuntimeError):
        tracker.parse_google(text)


def test_google_numbers_are_recorded_against_the_saved_prediction(tmp_path):
    path = tmp_path / "predictions.csv"
    tracker.save_ledger(_logged(), path)
    message = tracker.record_google("Arsenal", "Chelsea", "55,25,20", now=BEFORE_BOTH, path=path)
    assert "Saved" in message
    ledger = tracker.load_ledger(path)
    arsenal = ledger[ledger["home"] == "Arsenal"].iloc[0]
    assert (arsenal["google_home"], arsenal["google_draw"], arsenal["google_away"]) == (55, 25, 20)
    assert ledger[ledger["home"] == "Manchester United"][tracker.GOOGLE_COLUMNS].isna().all().all()
    assert "Replaced" in tracker.record_google("arsenal", "chelsea", "50,30,20", now=BEFORE_BOTH, path=path)


def test_google_numbers_are_refused_after_kickoff_or_result(tmp_path):
    path = tmp_path / "predictions.csv"
    tracker.save_ledger(_logged(), path)
    with pytest.raises(RuntimeError, match="kicked off"):
        tracker.record_google("Manchester United", "Tottenham Hotspur", "55,25,20", now=NOW, path=path)
    tracker.record_google("Manchester United", "Tottenham Hotspur", "55,25,20", now=NOW, path=path, force=True)

    scored, _ = tracker.score_predictions(tracker.load_ledger(path), RESULTS)
    tracker.save_ledger(scored, path)
    with pytest.raises(RuntimeError, match="already has a result"):
        tracker.record_google("Arsenal", "Chelsea", "55,25,20", now=BEFORE_BOTH, path=path)


def test_google_for_an_unknown_match_lists_what_is_saved(tmp_path):
    path = tmp_path / "predictions.csv"
    tracker.save_ledger(_logged(), path)
    with pytest.raises(RuntimeError, match="No saved prediction"):
        tracker.record_google("Everton", "Chelsea", "55,25,20", now=BEFORE_BOTH, path=path)


def _scored_with_everything():
    ledger = _logged_with_odds()
    ledger.loc[:, tracker.GOOGLE_COLUMNS] = [[70.0, 20.0, 10.0], [20.0, 20.0, 60.0]]
    ledger, _ = tracker.score_predictions(ledger, RESULTS)
    return ledger


def test_report_compares_model_bookmaker_and_google_on_the_same_matches():
    ledger = _scored_with_everything()
    body = tracker.build_report(ledger, RESULTS, NOW)[1]
    assert "Model vs bookmaker odds, 2 match(es)" in body
    assert "Model vs Google vs bookmaker, 2 match(es)" in body
    assert "Google" in body and "Bookmaker" in body
    assert "cannot separate skill from luck" in body

    lines = tracker.comparison_lines(ledger)
    model_line = next(line for line in lines if line.strip().startswith("Model") and "correct" in line)
    expected = -(math.log(0.6) + math.log(0.1)) / 2  # home win at 0.6, away win at 0.1 (see test_scoring_and_summary)
    assert f"{expected:.3f}" in model_line


def test_report_comparison_only_counts_matches_that_have_the_numbers():
    ledger = _scored_with_everything()
    ledger.loc[1, tracker.GOOGLE_COLUMNS] = float("nan")
    body = "\n".join(tracker.comparison_lines(ledger))
    assert "Model vs bookmaker odds, 2 match(es)" in body
    assert "Model vs Google vs bookmaker, 1 match(es)" in body
    assert "Treat these as anecdotes: 1 match(es)" in body


def test_report_without_bookmaker_or_google_numbers_says_so():
    ledger, _ = tracker.score_predictions(_logged(), RESULTS)
    body = tracker.build_report(ledger, RESULTS, NOW)[1]
    assert "No scored match has bookmaker odds saved yet." in body
    assert "No Google numbers entered" in body
