"""
FIFA 2026 Match Outcome Predictor

Usage:
  python run.py                        # run both matchups
  python run.py --matchup arg_bra      # Argentina vs Brazil only
  python run.py --matchup eng_fra      # England vs France only
  python run.py --cached               # skip retraining, load saved models
"""

import argparse
import logging
import numpy as np
from features import load_results, build_training_data, build_inference_row, compute_stats, team_perspective
import model as model_module

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

DATA_PATH = "data/results.csv"

MATCHUPS = {
    "arg_bra": {
        "team_a": "Argentina",
        "team_b": "Brazil",
        "label":  "Argentina vs Brazil — FIFA 2026",
        "note":   "South America's defining rivalry.",
    },
    "eng_fra": {
        "team_a": "England",
        "team_b": "France",
        "label":  "England vs France — FIFA 2026",
        "note":   "Europe's most anticipated potential knockout clash.",
    },
}


def run_matchup(key: str, df, use_cached: bool):
    cfg = MATCHUPS[key]
    team_a, team_b = cfg["team_a"], cfg["team_b"]

    print(f"\n{'='*58}")
    print(f"  {cfg['label']}")
    print(f"  {cfg['note']}")
    print(f"{'='*58}")

    # Team history summary 
    a_df = team_perspective(df, team_a)
    b_df = team_perspective(df, team_b)
    h2h  = df[
        ((df["home_team"] == team_a) & (df["away_team"] == team_b)) |
        ((df["home_team"] == team_b) & (df["away_team"] == team_a))
    ]
    print(f"\n  {team_a}: {len(a_df)} matches in dataset")
    print(f"  {team_b}: {len(b_df)} matches in dataset")
    print(f"  Head-to-head meetings: {len(h2h)}")

    # Train or load 
    model_exists = (
        __import__("os").path.exists(f"models/{key}_model.pkl") and
        __import__("os").path.exists(f"models/{key}_scaler.pkl")
    )

    if use_cached and model_exists:
        logging.info(f"Loading cached model for '{key}'")
        trained_model, scaler = model_module.load(key)
    else:
        X, y = build_training_data(df, team_a, team_b)
        if len(X) == 0:
            print("  ERROR: not enough H2H data to train.")
            return
        print(f"  Training rows (real H2H matches): {len(X)}")
        print(f"  Label distribution — {team_a} wins: {(y==0).sum()}, "
              f"Draws: {(y==1).sum()}, {team_b} wins: {(y==2).sum()}")
        trained_model, scaler = model_module.train(X, y, key)

    # Current stats 
    a_stats = compute_stats(a_df)
    b_stats = compute_stats(b_df)

    print(f"\n  Current Stats (full history):")
    print(f"  {'Metric':<22}  {team_a:>12}  {team_b:>12}")
    print(f"  {'-'*50}")
    for stat in ["win_rate", "draw_rate", "goals_scored", "goals_conceded",
                 "goal_diff", "clean_sheet_rate", "form_5", "form_10"]:
        print(f"  {stat:<22}  {a_stats[stat]:>12.3f}  {b_stats[stat]:>12.3f}")

    # Predict 
    inference_row = build_inference_row(df, team_a, team_b)
    result = model_module.predict(trained_model, scaler, inference_row, team_a, team_b)

    print(f"\n  {'='*50}")
    print(f"  PREDICTION: {result['predicted_outcome'].upper()}")
    print(f"  Confidence: {result['confidence']:.1%}")
    print(f"\n  Outcome Probabilities:")
    for outcome, prob in result["probabilities"].items():
        bar = "█" * int(prob * 35)
        print(f"    {outcome:<20}  {prob:>5.1%}  {bar}")
    print(f"  {'='*50}\n")

    return result


def main():
    parser = argparse.ArgumentParser(description="FIFA 2026 Match Predictor")
    parser.add_argument("--matchup", choices=list(MATCHUPS.keys()), default=None,
                        help="Which matchup to run (default: both)")
    parser.add_argument("--cached", action="store_true",
                        help="Load saved models instead of retraining")
    args = parser.parse_args()

    print("\nLoading match data...")
    df = load_results(DATA_PATH)
    print(f"Loaded {len(df):,} international matches ({df['date'].min().year}–{df['date'].max().year})")

    targets = [args.matchup] if args.matchup else list(MATCHUPS.keys())
    for key in targets:
        run_matchup(key, df, use_cached=args.cached)


if __name__ == "__main__":
    main()
