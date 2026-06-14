# FIFA 2026 Match Predictor

Predicts outcomes for two of football's greatest rivalries at FIFA 2026 — Argentina vs Brazil and England vs France — using 150 years of real international match data.

No synthetic data, no APIs, no guessing. Every training label is a real result.

---

## The matchups

**Argentina vs Brazil** — 110 head-to-head meetings in the dataset. The richest H2H in international football.

**England vs France** — 34 meetings. Includes the 2022 World Cup quarter-final and decades of tournament history.

---

## How it works

1. Loads `data/results.csv` — 49,000+ international matches from 1872 to 2026
2. For each historical H2H match, computes each team's rolling stats using only matches played *before* that date
3. Labels each row with the actual result of that H2H game
4. Trains an XGBoost classifier on those real labeled rows
5. Computes current stats from each team's full history and predicts the outcome

The rolling-feature approach is the key bit — the model learns from real patterns (what form, goal rate, and defensive record actually predicts a win) rather than anything invented.

---

## Project structure

```
fifa2026/
├── data/
│   └── results.csv          # 49k+ international match results
├── models/                  # saved model artifacts after training (gitignored)
├── features.py              # loads data, computes stats, builds training + inference rows
├── model.py                 # XGBoost training, calibration, save/load, predict
├── run.py                   # entry point — runs one or both predictions
└── requirements.txt
```

---

## Setup

```bash
git clone https://github.com/your-username/fifa2026-predictor.git
cd fifa2026-predictor

python -m venv venv
source venv/bin/activate     # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

---

## Running it

```bash
# Both matchups
python run.py

# One at a time
python run.py --matchup arg_bra
python run.py --matchup eng_fra

# Skip retraining (reuse saved models from last run)
python run.py --cached
```

---

## Features used

Each training row has 17 features — 8 per team computed from rolling history, plus a home/away flag:

| Feature | Description |
|---|---|
| `win_rate` | Overall win percentage |
| `draw_rate` | Draw percentage |
| `goals_scored` | Average goals scored per match |
| `goals_conceded` | Average goals conceded per match |
| `goal_diff` | Average goal difference |
| `clean_sheet_rate` | Fraction of games with zero goals conceded |
| `form_5` | Win rate over last 5 matches |
| `form_10` | Win rate over last 10 matches |
| `a_is_home` | 1 if team A is the home side, 0 otherwise |

---

## Sample output

```
Argentina vs Brazil — FIFA 2026
Training rows (real H2H matches): 106
Label distribution — Argentina wins: 39, Draws: 25, Brazil wins: 42

  Metric                 Argentina       Brazil
  win_rate                   0.554        0.635
  goals_scored               1.897        2.177
  form_5                     1.000        0.600

  PREDICTION: ARGENTINA WIN
  Confidence: 45.3%

  Argentina Win    45.3%  ███████████████
  Draw             12.1%  ████
  Brazil Win       42.6%  ██████████████
```

---

## Data source

Match results from [martj42/international-football-results](https://github.com/martj42/international-football-results) — a community-maintained dataset of international football results going back to 1872.
