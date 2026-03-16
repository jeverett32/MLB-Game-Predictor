# MLB-Game-Predictor
A machine learning pipeline for predicting daily MLB games based on constantly updated data

# MLB Game Prediction Pipeline — Gameplan

An end-to-end automated system that runs on a Proxmox homelab, predicts MLB game outcomes daily, places bets on Kalshi automatically, and sends email updates with predictions and accuracy recaps.

---

## System Architecture Overview

```
Data Sources → Feature Engineering → ML Model → Evaluation
                                                      ↓
                              Proxmox Homelab (daily cron)
                         ┌────────────────────────────────────┐
                         │  Data Fetch → Predict → Bet Engine │
                         └────────────────────────────────────┘
                                          ↓
                    Email Digest    Performance Log    Kalshi Orders
                                          ↓
                              (accuracy feedback loop)
```

---

## Phase 1 — ML Pipeline (Manual)

### Data Sources

| Source | What It Provides | Cost |
|---|---|---|
| MLB Stats API (official) | Game logs, lineups, pitching splits, schedules | Free |
| Retrosheet | Deep historical game-by-game data | Free |
| The Odds API / Pinnacle | Market odds (closing line) | Free tier / paid |
| OpenWeatherMap | Wind, temperature at outdoor parks | Free tier |

### Feature Engineering

- **Rolling performance:** Win% over last 7/14/30 days (team and opponent)
- **Starting pitcher:** ERA, WHIP, FIP, recent pitch count load
- **Bullpen fatigue:** Days of rest, recent leverage appearances
- **Park factors:** Home/away splits, run environment adjustments
- **Head-to-head:** Recent record between the two teams
- **Market implied probability:** Derived from odds — this encodes information your model might miss and is one of the strongest features

> **Key rule:** Always use a temporal train/test split. Never leak future game results into training features.

### Model

**Recommended:** LightGBM or XGBoost

- Output: probability of home team win (`p_home`)
- Calibrate outputs using **Platt scaling** or **isotonic regression** so that `p=0.65` actually means a 65% win rate in-sample

### Evaluation Metrics

| Metric | Purpose |
|---|---|
| Brier score | Calibration quality |
| Log-loss | Probability accuracy |
| ROI vs. closing line | Real-world betting performance |

ROI against the closing line (CLV — closing line value) is the most important long-run signal.

---

## Phase 2 — Proxmox Automation

### Infrastructure

Run the pipeline in a **Proxmox LXC container** (not a full VM — unnecessary overhead). Use `systemd timers` (preferred) or `cron` to trigger jobs.

**Recommended container setup:**
- Debian/Ubuntu LXC
- Python 3.11+ environment
- SQLite for logging and feature storage
- `.env` file for secrets (API keys, email credentials)

### Daily Job Sequence

#### Morning job (run ~8–9 AM, before first pitch)

```
1. Fetch today's scheduled games from MLB Stats API
2. Resolve starting lineups and pull updated pitcher stats
3. Fetch current odds snapshot from The Odds API
4. Run feature engineering on today's matchups
5. Run model inference → output predictions JSON
6. Calculate Kelly bet sizes
7. Place bets on Kalshi (if confidence threshold met)
8. Send morning email digest
```

#### Post-game job (run ~midnight after final scores are in)

```
1. Fetch final scores from MLB Stats API
2. Score yesterday's predictions (Brier, accuracy, ROI)
3. Append results to performance log (SQLite)
4. Send accuracy recap email
```

### Example Prediction Output Schema

```json
{
  "game_id": "MLB-2025-06-15-NYY-BOS",
  "home_team": "BOS",
  "away_team": "NYY",
  "home_win_prob": 0.61,
  "market_implied_prob": 0.54,
  "edge": 0.07,
  "kelly_fraction": 0.152,
  "bet_size_usd": 12.50,
  "confidence_tier": "medium",
  "bet_placed": true
}
```

---

## Phase 3 — Kalshi Integration

### How Kalshi Markets Work

- Each game has a binary market: e.g. "New York Yankees to win" (yes/no)
- Prices represent implied probability (e.g. $0.55 yes = 55% implied prob)
- You place orders via REST API specifying market ticker, side (yes/no), and quantity

### API Setup

- **Base URL:** `https://trading-api.kalshi.com/trade-api/v2`
- **Auth:** Bearer token in request headers
- **Store credentials in:** `.env` file on your Proxmox container — never hardcode

```python
headers = {
    "Authorization": f"Bearer {os.getenv('KALSHI_API_KEY')}",
    "Content-Type": "application/json"
}
```

### Bet Sizing — Fractional Kelly Criterion

```python
def kelly_bet_size(your_prob, market_prob, bankroll, kelly_fraction=0.25, max_pct=0.02):
    edge = your_prob - market_prob
    if edge <= 0:
        return 0  # no edge, no bet
    full_kelly = edge / (1 - market_prob)
    fractional_kelly = full_kelly * kelly_fraction  # use quarter-Kelly
    max_bet = bankroll * max_pct  # hard cap at 2% of bankroll
    return min(bankroll * fractional_kelly, max_bet)
```

**Key parameters:**
- Use **quarter-Kelly** (0.25×) to reduce variance — full Kelly is theoretically optimal but practically brutal
- **Hard cap** each bet at 2% of bankroll regardless of Kelly output
- **Confidence gate:** Only place a bet when `|your_prob - market_implied_prob| > 0.04` to avoid trading noise

### Critical Safeguard — Dry-Run Mode

```python
DRY_RUN = True  # set to False only after pipeline is verified end-to-end

if not DRY_RUN:
    place_kalshi_order(game_id, side, quantity)
else:
    log.info(f"[DRY RUN] Would have bet {quantity} on {game_id} ({side})")
```

Run in dry-run mode for at least 2 full weeks before going live with real money.

---

## Phase 4 — Email Notifications

Use Python's `smtplib` with a Gmail app password, or a transactional service like **Mailgun** for reliability.

### Morning Digest (sent ~9 AM)

Sent before first pitch. Includes:

- Table of today's games:
  - Home team | Away team | Your prob | Market prob | Edge | Bet placed (y/n) | Bet size
- Running bankroll balance
- Current P&L (season to date)

### Evening Recap (sent ~midnight)

Sent after all scores are final. Includes:

- Yesterday's predictions vs. actual results
- Accuracy metrics:
  - Overall hit rate
  - Hit rate by confidence tier (high/medium/low)
  - Brier score for the day
  - Daily ROI
- Cumulative ROI chart as embedded PNG (generated with matplotlib)

### Example Email Setup

```python
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.image import MIMEImage

def send_email(subject, html_body, image_path=None):
    msg = MIMEMultipart("related")
    msg["Subject"] = subject
    msg["From"] = os.getenv("EMAIL_FROM")
    msg["To"] = os.getenv("EMAIL_TO")
    msg.attach(MIMEText(html_body, "html"))
    if image_path:
        with open(image_path, "rb") as f:
            img = MIMEImage(f.read())
            img.add_header("Content-ID", "<roi_chart>")
            msg.attach(img)
    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(os.getenv("EMAIL_USER"), os.getenv("EMAIL_APP_PASSWORD"))
        server.send_message(msg)
```

---

## Tech Stack Summary

| Layer | Tool |
|---|---|
| Data fetching | Python + `requests`, `pybaseball` |
| Feature store | SQLite or Parquet files |
| Model training | LightGBM, `scikit-learn` calibration |
| Scheduler | `systemd` timer on Proxmox LXC |
| Bet engine | Python + Kalshi REST API |
| Notifications | `smtplib` / Mailgun |
| Logging & results | SQLite + rotating log files |
| Visualization | matplotlib (ROI charts in emails) |

---

## Project Directory Structure

```
mlb-pipeline/
├── data/
│   ├── raw/              # downloaded game logs, odds snapshots
│   ├── features/         # engineered feature files (Parquet)
│   └── predictions/      # daily prediction JSON outputs
├── models/
│   ├── train.py          # model training script (run manually)
│   ├── calibrate.py      # probability calibration
│   └── model.pkl         # serialized trained model
├── pipeline/
│   ├── fetch_data.py     # pulls today's games, lineups, odds
│   ├── run_predictions.py# loads model, outputs predictions JSON
│   ├── bet_engine.py     # Kelly sizing + Kalshi order placement
│   └── score_results.py  # post-game accuracy scoring
├── notifications/
│   ├── morning_digest.py # builds and sends AM email
│   └── evening_recap.py  # builds and sends PM recap email
├── db/
│   └── performance.db    # SQLite: predictions, results, P&L log
├── logs/                 # rotating pipeline logs
├── .env                  # secrets (never commit to git)
├── requirements.txt
└── README.md
```

---

## Build Sequence

Build and validate strictly in this order to avoid costly mistakes:

1. **Data pipeline** — get clean, reliable data flowing before touching the model
2. **Feature engineering + model** — train and evaluate offline on historical data
3. **Backtested bet sizing** — simulate Kelly betting on historical predictions, verify ROI
4. **Dry-run automation** — full pipeline running on Proxmox, logging bets without placing them
5. **Email notifications** — verify both digests look correct with real data
6. **Live** — flip `DRY_RUN = False` only after 2+ weeks of clean dry-run operation

> The most expensive bugs are the ones that place the wrong bet at 1 AM. Treat the dry-run phase seriously.

---

## Edge Cases to Handle

- **Postponed games:** MLB Stats API marks postponed games — skip them, don't bet
- **Doubleheaders:** Two game IDs on the same day for the same teams — treat independently
- **Missing lineup data:** Starting pitchers sometimes aren't announced until close to game time; set a cutoff time (e.g. 2 hours before first pitch) and skip if data is incomplete
- **Kalshi market not open:** Check market status before placing order; some games may not have active markets
- **Model staleness:** Retrain the model periodically (e.g. monthly) as the season progresses and distribution shifts

---

*Generated as a gameplan — all components are meant to be adapted to your specific data sources, model choices, and risk tolerance.*
