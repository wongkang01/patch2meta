"""Fearless draft flags, inferred from the drafts.

In Fearless draft a champion picked in one game of a series cannot be picked again in that series.
Leaguepedia has no format field, so the format is inferred per tournament from three series tests:
  hard   no champion is picked twice across the series, by either team;
  reset  the hard test on every game except the series' last one (Fearless with a reset decider,
         where game 3 of a Bo3 or game 5 of a Bo5 resets the draft or is blind pick);
  soft   no team picks the same champion twice in the series (Leaguepedia also calls this Fearless).
A tournament is Fearless if at least 90% of its tested series pass any one test. The reset test needs
at least 3 series with 3 or more games, and the soft test at least 5 multi-game series.
Tournaments with only single-game series count as standard. Every game takes its tournament's flag.
"""

import pandas as pd

THRESHOLD = 0.9
MIN_RESET_SERIES = 3
MIN_SOFT_SERIES = 5


def _multi_game(games: pd.DataFrame) -> pd.DataFrame:
    n_games = games.groupby("match_id")["game_id"].transform("size")
    return games[n_games >= 2]


def series_fearless(games: pd.DataFrame) -> pd.Series:
    """Hard test: 1.0 or 0.0 per multi-game series (match_id); series with one game are left out."""
    m = _multi_game(games)
    picks = pd.Series([list(b) + list(r) for b, r in zip(m["picks_blue"], m["picks_red"])], index=m.index)
    long = pd.DataFrame({"match_id": m["match_id"], "pick": picks}).explode("pick")
    max_repeat = long.groupby(["match_id", "pick"]).size().groupby(level="match_id").max()
    return (max_repeat <= 1).astype(float).rename("series_fearless")


def series_reset(games: pd.DataFrame) -> pd.Series:
    """Reset test: the hard test after removing each series' last game (series of 3+ games only)."""
    order = games.sort_values(["match_id", "datetime_utc", "game_id"])
    last = order.groupby("match_id")["game_id"].transform("last")
    return series_fearless(order[order["game_id"] != last]).rename("series_reset")


def series_soft(games: pd.DataFrame) -> pd.Series:
    """Soft test: 1.0 when no team picks the same champion twice in the series."""
    m = _multi_game(games)
    sides = [
        m[["match_id", f"team_{s}", f"picks_{s}"]].set_axis(["match_id", "team", "pick"], axis=1)
        for s in ("blue", "red")
    ]
    long = pd.concat(sides).explode("pick")
    max_repeat = long.groupby(["match_id", "team", "pick"]).size().groupby(level="match_id").max()
    return (max_repeat <= 1).astype(float).rename("series_soft")


def tournament_formats(games: pd.DataFrame) -> pd.DataFrame:
    """Per tournament: share and number of series passing each test, and the resulting format.

    `format` is "hard", "reset", "soft" (the first test that passes, in that order) or "standard".
    """
    tour_of = games.drop_duplicates("match_id").set_index("match_id")["tournament"]
    cols = {}
    for name, s in (
        ("hard", series_fearless(games)),
        ("reset", series_reset(games)),
        ("soft", series_soft(games)),
    ):
        by_tour = s.groupby(tour_of.reindex(s.index))
        cols[name] = by_tour.mean()
        cols[f"n_{name}"] = by_tour.size()
    t = pd.DataFrame(cols).reindex(tour_of.unique())
    t[["n_hard", "n_reset", "n_soft"]] = t[["n_hard", "n_reset", "n_soft"]].fillna(0).astype(int)
    passes = {
        "hard": t["hard"].ge(THRESHOLD),
        "reset": t["reset"].ge(THRESHOLD) & t["n_reset"].ge(MIN_RESET_SERIES),
        "soft": t["soft"].ge(THRESHOLD) & t["n_soft"].ge(MIN_SOFT_SERIES),
    }
    t["format"] = "standard"
    for name in ("soft", "reset", "hard"):  # reverse order so the first passing test wins
        t.loc[passes[name], "format"] = name
    return t


def tournament_fearless(games: pd.DataFrame) -> pd.Series:
    """Share of hard-test Fearless series per tournament (NaN when it has no multi-game series)."""
    return tournament_formats(games)["hard"].rename("fearless_share")


def game_fearless(games: pd.DataFrame) -> pd.Series:
    """True for games in a Fearless tournament (any of the three tests), aligned with `games.index`."""
    fmt = tournament_formats(games)["format"]
    return games["tournament"].map(fmt).fillna("standard").ne("standard").rename("fearless")
