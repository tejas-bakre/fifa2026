"""
Loads results.csv, computes rolling team stats, and builds the
training dataset + inference row for a given matchup.

Each training row = one real H2H match.
Features = rolling stats for each team using only matches played BEFORE that date.
Label = actual result of that match (0=team_a wins, 1=draw, 2=team_b wins).
"""

import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)

FEATURE_COLS = [
    "a_win_rate", "a_draw_rate", "a_goals_scored", "a_goals_conceded",
    "a_goal_diff", "a_clean_sheet_rate", "a_form_5", "a_form_10",
    "b_win_rate", "b_draw_rate", "b_goals_scored", "b_goals_conceded",
    "b_goal_diff", "b_clean_sheet_rate", "b_form_5", "b_form_10",
    "a_is_home",
]


def load_results(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, parse_dates=["date"])
    df = df.dropna(subset=["home_score", "away_score"])
    df["home_score"] = df["home_score"].astype(int)
    df["away_score"] = df["away_score"].astype(int)
    return df.sort_values("date").reset_index(drop=True)


def team_perspective(df: pd.DataFrame, team: str) -> pd.DataFrame:
    home = df[df["home_team"] == team].copy()
    home["focal_goals"] = home["home_score"]
    home["opp_goals"]   = home["away_score"]
    home["is_home"]     = 1

    away = df[df["away_team"] == team].copy()
    away["focal_goals"] = away["away_score"]
    away["opp_goals"]   = away["home_score"]
    away["is_home"]     = 0

    combined = pd.concat([home, away]).sort_values("date").reset_index(drop=True)

    def result(row):
        if row["focal_goals"] > row["opp_goals"]: return "W"
        if row["focal_goals"] < row["opp_goals"]: return "L"
        return "D"

    combined["result"] = combined.apply(result, axis=1)
    return combined


def compute_stats(team_df: pd.DataFrame) -> dict:
    if team_df.empty:
        return {k: 0.0 for k in ["win_rate","draw_rate","goals_scored",
                                   "goals_conceded","goal_diff",
                                   "clean_sheet_rate","form_5","form_10"]}
    n = len(team_df)
    wins  = (team_df["result"] == "W").sum()
    draws = (team_df["result"] == "D").sum()
    tail5  = team_df.tail(5)
    tail10 = team_df.tail(10)
    return {
        "win_rate":         wins / n,
        "draw_rate":        draws / n,
        "goals_scored":     team_df["focal_goals"].mean(),
        "goals_conceded":   team_df["opp_goals"].mean(),
        "goal_diff":        team_df["focal_goals"].mean() - team_df["opp_goals"].mean(),
        "clean_sheet_rate": (team_df["opp_goals"] == 0).sum() / n,
        "form_5":           (tail5["result"]  == "W").sum() / len(tail5),
        "form_10":          (tail10["result"] == "W").sum() / len(tail10),
    }


def build_training_data(df: pd.DataFrame, team_a: str, team_b: str):
    team_a_all = team_perspective(df, team_a)
    team_b_all = team_perspective(df, team_b)

    # H2H matches only
    h2h = df[
        ((df["home_team"] == team_a) & (df["away_team"] == team_b)) |
        ((df["home_team"] == team_b) & (df["away_team"] == team_a))
    ].copy()

    rows, labels = [], []

    for _, match in h2h.iterrows():
        date = match["date"]

        # everything before this match
        a_prior = team_a_all[team_a_all["date"] < date]
        b_prior = team_b_all[team_b_all["date"] < date]

        # need at least 10 prior matches per team for meaningful stats
        if len(a_prior) < 10 or len(b_prior) < 10:
            continue

        a_stats = compute_stats(a_prior)
        b_stats = compute_stats(b_prior)

        # actual outcome from team_a's perspective
        a_is_home = int(match["home_team"] == team_a)
        a_goals   = match["home_score"] if a_is_home else match["away_score"]
        b_goals   = match["away_score"] if a_is_home else match["home_score"]

        label = 0 if a_goals > b_goals else (2 if a_goals < b_goals else 1)

        row = {f"a_{k}": v for k, v in a_stats.items()}
        row.update({f"b_{k}": v for k, v in b_stats.items()})
        row["a_is_home"] = a_is_home
        rows.append(row)
        labels.append(label)

    X = pd.DataFrame(rows)[FEATURE_COLS]
    y = np.array(labels)
    logger.info(f"{team_a} vs {team_b}: {len(X)} training rows, label dist: {np.bincount(y)}")
    return X, y


def build_inference_row(df: pd.DataFrame, team_a: str, team_b: str) -> pd.DataFrame:
    a_stats = compute_stats(team_perspective(df, team_a))
    b_stats = compute_stats(team_perspective(df, team_b))
    row = {f"a_{k}": v for k, v in a_stats.items()}
    row.update({f"b_{k}": v for k, v in b_stats.items()})
    row["a_is_home"] = 0   # neutral venue (FIFA 2026 knockout)
    return pd.DataFrame([row])[FEATURE_COLS]
