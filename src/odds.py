"""
Bookmaker odds as a BENCHMARK, never as a model input.

Decimal odds are converted to implied probabilities, the bookmaker's margin
("vig" or overround) is removed, and the result is a home/draw/away probability
triple that can be scored exactly like the model's own predictions.

Nothing in here is imported by src/features.py or src/models.py, and the odds
columns are not part of FEATURE_COLUMNS. Keep it that way: a model that sees the
odds is no longer an independent opinion to compare against them.
"""

import numpy as np
import pandas as pd

# Preference order, per match. The first source whose three prices are all valid
# (decimal odds > 1) is used, and its name is recorded. Closing prices come first
# because they are the sharpest; the live fixtures feed only has pre-match prices,
# so it falls through to "Avg" or "B365".
#   name: (home column, draw column, away column)
ODDS_SOURCES = {
    "AvgC": ("AvgCH", "AvgCD", "AvgCA"),
    "Avg": ("AvgH", "AvgD", "AvgA"),
    "B365C": ("B365CH", "B365CD", "B365CA"),
    "B365": ("B365H", "B365D", "B365A"),
}
DEFAULT_SOURCES = tuple(ODDS_SOURCES)
# Closing prices are set just before kickoff and absorb lineup, injury and late-money information.
# The other ("opening") prices are the pre-match snapshot football-data.co.uk takes earlier in the
# week, which is the fairer yardstick for a pick made a day or more ahead.
SOURCE_GROUPS = {"closing": ("AvgC", "B365C"), "opening": ("Avg", "B365")}
DEVIG_METHODS = ("proportional", "power", "shin")

# Output column names (also used in the tracker ledger).
BOOK_PROB_COLUMNS = ["book_home", "book_draw", "book_away"]
BOOK_SOURCE_COLUMN = "book_source"
BOOK_MARGIN_COLUMN = "book_margin"


def odds_columns(sources=DEFAULT_SOURCES) -> list:
    """Every raw column name the given sources can read."""
    return [column for name in sources for column in ODDS_SOURCES[name]]


# ---------------------------------------------------------------------------
# Odds -> probabilities
# ---------------------------------------------------------------------------

def implied_probabilities(odds) -> np.ndarray:
    """Raw implied probabilities 1/odds, shape (n, 3). They sum to more than 1 (the overround)."""
    return 1.0 / np.asarray(odds, dtype=float)


def _bisect(function, low, high, size, iterations=60):
    """Row-wise root of a decreasing function: function(x) > 0 below the root, < 0 above it."""
    low = np.full(size, float(low))
    high = np.full(size, float(high))
    for _ in range(iterations):
        middle = (low + high) / 2
        positive = function(middle) > 0
        low = np.where(positive, middle, low)
        high = np.where(positive, high, middle)
    return (low + high) / 2


def devig(odds, method: str = "proportional") -> np.ndarray:
    """
    Remove the bookmaker margin from decimal odds (n, 3) -> probabilities (n, 3) summing to 1.

    proportional  Divide each implied probability by their sum. Simple, and the default.
                  It takes the margin off every outcome equally, so it slightly overrates
                  long shots.
    power         Raise each implied probability to a power k > 1 so they sum to 1. Takes
                  proportionally more margin off long shots.
    shin          Shin's model: the margin is explained by a share z of insider money.
                  Also takes more off long shots. z is solved numerically.

    Rows whose margin is not positive (data errors) fall back to proportional.
    """
    if method not in DEVIG_METHODS:
        raise ValueError(f"Unknown de-vig method '{method}'. Choose from {DEVIG_METHODS}.")
    q = implied_probabilities(odds)
    total = q.sum(axis=1)
    proportional = q / total[:, None]
    if method == "proportional":
        return proportional

    positive_margin = total > 1.0 + 1e-12
    result = proportional.copy()
    rows = np.flatnonzero(positive_margin)
    if rows.size == 0:
        return result
    q_rows, total_rows = q[rows], total[rows]

    if method == "power":
        # sum(q ** k) is decreasing in k; it is `total` > 1 at k = 1 and approaches 0 as k grows.
        k = _bisect(lambda k: (q_rows ** k[:, None]).sum(axis=1) - 1.0, 1.0, 64.0, rows.size)
        solved = q_rows ** k[:, None]
    else:
        def shin_probs(z):
            z = z[:, None]
            root = np.sqrt(z ** 2 + 4 * (1 - z) * q_rows ** 2 / total_rows[:, None])
            return (root - z) / (2 * (1 - z))

        z = _bisect(lambda z: shin_probs(z).sum(axis=1) - 1.0, 0.0, 1.0 - 1e-9, rows.size)
        solved = shin_probs(z)

    result[rows] = solved / solved.sum(axis=1, keepdims=True)
    return result


# ---------------------------------------------------------------------------
# Per-match bookmaker probabilities from a results or fixtures table
# ---------------------------------------------------------------------------

def bookmaker_probabilities(df: pd.DataFrame, method: str = "proportional",
                            sources=DEFAULT_SOURCES) -> pd.DataFrame:
    """
    De-vigged home/draw/away probabilities for every row of `df`, using the first
    usable source in `sources` for each match. Missing columns, blanks and prices
    of 1.0 or below are skipped, never an error.

    Returns a DataFrame with df's index and the columns book_home, book_draw,
    book_away, book_source (NaN when no source had usable odds) and book_margin
    (the overround that was removed, e.g. 0.05 for a 5% margin).
    """
    unknown = [name for name in sources if name not in ODDS_SOURCES]
    if unknown:
        raise ValueError(f"Unknown odds source(s) {unknown}. Choose from {list(ODDS_SOURCES)}.")

    n = len(df)
    probs = np.full((n, 3), np.nan)
    margin = np.full(n, np.nan)
    source = np.full(n, None, dtype=object)
    open_rows = np.ones(n, dtype=bool)

    for name in sources:
        columns = ODDS_SOURCES[name]
        if not open_rows.any() or any(column not in df.columns for column in columns):
            continue
        odds = df[list(columns)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        usable = open_rows & np.isfinite(odds).all(axis=1) & (odds > 1.0).all(axis=1)
        if not usable.any():
            continue
        probs[usable] = devig(odds[usable], method)
        margin[usable] = implied_probabilities(odds[usable]).sum(axis=1) - 1.0
        source[usable] = name
        open_rows &= ~usable

    out = pd.DataFrame(probs, columns=BOOK_PROB_COLUMNS, index=df.index)
    out[BOOK_SOURCE_COLUMN] = source
    out[BOOK_MARGIN_COLUMN] = margin
    return out
