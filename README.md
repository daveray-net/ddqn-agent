# ddqn-agent

Pure-Java Reinforcement Learning engine for intraday futures trading, supporting single-stream DDQN, Dueling, Noisy Dueling, and Rainbow Implicit Quantile Networks (IQN) with CVaR tail-risk control, a 19-feature observation tensor with anti-cascade cooldown state, and Topstep-style risk guardrails.

> **Disclaimer:** Experimental trading software. Use at your own risk.

## Execution Modes (`--mode`)

* **`calibrate` / `walkforward`**: Runs two-stage expanding chronological walk-forward validation followed by a full-dataset refit.
* **`refit`**: Runs standalone full-dataset refit training (`WalkForwardRefitRunner`) up to a target gradient update count ($S^*$) without re-running Stage 1 fold validation.
* **`backtest`**: Trains and evaluates the agent on static historical CSV data in `data/`.
* **`eval` / `evaluate`**: Runs deterministic, zero-noise multi-episode evaluation against a saved `.bin` checkpoint without updating weights.
* **`live`** *(default)*: Connects to a real-time feed (`projectx` or `yfinance`) and runs live inference/walk-forward execution.

## Runtime Arguments (`Main.java`)

### Core & Feed Options
* `--mode` *(default: `live`)* — Execution mode (`calibrate`, `refit`, `backtest`, `eval`, `live`).
* `--source` *(default: `projectx`)* — Live market adapter (`projectx` or `yfinance`).
* `--symbol` *(default: `CON.F.US.MNQ.Z26`)* — Contract or ticker symbol (e.g., `CON.F.US.MNQ.H27`, `NQ=F`).
* `--timeframe` *(default: `5`)* — Primary macro candle interval in minutes.
* `--poll` *(default: `10`)* — Live feed polling interval in seconds.
* `--append-history` *(default: `false`)* — Appends session metrics to existing history logs when `true`.

### Risk & Contract Sizing (CLI or Env Var)
* `--contracts` *(default: `1`, env: `CONTRACTS`)* — Position size in contracts.
* `--multiplier` *(default: `20.0`, env: `CONTRACT_MULTIPLIER`)* — Point value (`20.0` for NQ, `2.0` for MNQ).
* `--stop-loss` *(default: `15.0`, env: `STOP_LOSS`)* — Hard stop distance in points.
* `--take-profit` *(default: `45.0`, env: `TAKE_PROFIT`)* — Profit target distance in points.
* `--slippage` *(default: `0.50`, env: `SLIPPAGE`)* — Simulated execution drag in points.
* `--profit-target` *(default: `4000.0`, env: `PROFIT_TARGET`)* — Account profit target threshold.
* `--max-drawdown` *(default: `1000.0`, env: `MAX_DRAWDOWN`)* — Maximum trailing drawdown limit.

### Network & Checkpoints
* `--arch` *(default: `single`, env: `NETWORK_ARCH`)* — Policy network (`single`, `dueling`, `noisy_dueling`, `rainbow_iqn`).
* `--hidden-dim` *(default: `64`)* — Hidden layer width.
* `--lr` *(default: `0.001`)* — Adam optimizer learning rate.
* `--n-step` *(default: `3`)* — Multi-step return horizon.
* `--num-quantiles` *(default: `32`)* — Quantile sample count for `rainbow_iqn`.
* `--cvar-alpha` *(default: `0.25`)* — Left-tail CVaR risk sensitivity (`1.0` = risk-neutral, `0.25` = conservative).
* `--weights` / `--best-weights` — Paths to active and best `.bin` weight checkpoints.

### Calibration, Refit & Evaluation Options
* `--eval-episodes` *(default: `25`)* — Random evaluation windows in `eval` mode.
* `--folds` *(default: `2`)* — Expanding validation folds in `calibrate` mode (minimum `2`).
* `--max-updates` *(default: `40000`)* — Maximum training gradient updates per fold or standalone `refit` run (minimum `2500`).
* `--milestone-step` *(default: `2500`)* — Validation checkpoint interval during calibration (minimum `500`).
* `--max-ep-steps` *(default: `400`)* — Maximum steps per episode (minimum `50`).
* `--min-val-trades` *(default: `5`)* — Minimum trades required for a valid validation checkpoint.

## State Representation & Guardrails (`stateDim = 19`)

* **19-Feature Observation Vector:** `16` normalized macro OHLC features (`4` lookback bars × `4` OHLC) + `currentPosition` (`-1`, `0`, `+1`) + `activeCooldownSide` (`-1`, `0`, `+1`) + normalized `cooldownMacroBarsRemaining` (`[0.0, 1.0]`).
* **Anti-Cascade Cooldown:** Locks same-side entries for `6` macro bars (`30` minutes on 5m timeframe) after `2` consecutive stop-losses on the same side.
* **Session EOD Guardrails:** Blocks fresh entries at `15:45 ET`, auto-flattens open positions at `15:50 ET` prior to MOC, and resumes at the `18:00 ET` Globex reopen.

## Quick Start Examples

Build the fat JAR with Maven:
```bash
mvn clean package -DskipTests
```

Run two-stage walk-forward calibration for Rainbow IQN on MNQ:
```bash
java -jar target/ddqn-agent-0.0.1-SNAPSHOT-jar-with-dependencies.jar \
  --mode calibrate --arch rainbow_iqn --n-step 6 --num-quantiles 32 \
  --cvar-alpha 0.25 --contracts 2 --multiplier 2.0 \
  --stop-loss 25.0 --take-profit 50.0 --slippage 0.25
```

Run standalone full-dataset refit (`WalkForwardRefitRunner`):
```bash
java -jar target/ddqn-agent-0.0.1-SNAPSHOT-jar-with-dependencies.jar \
  --mode refit --arch rainbow_iqn --n-step 6 --num-quantiles 32 \
  --cvar-alpha 0.25 --max-updates 20000 --contracts 2 --multiplier 2.0 \
  --stop-loss 25.0 --take-profit 50.0 --slippage 0.25
```

Evaluate a saved checkpoint across 25 episodes:
```bash
java -jar target/ddqn-agent-0.0.1-SNAPSHOT-jar-with-dependencies.jar \
  --mode eval --arch rainbow_iqn --cvar-alpha 0.25 \
  --weights data/nq_rainbow_iqn_weights_best.bin --eval-episodes 25
```

Start via Docker Compose (uses `entrypoint.sh` and `compose.yaml`; helper runners are stored in `bin/`):
```bash
docker compose up --build
```

   <br/>

        
---
Author: daveray@daveray.net <br/>
Date: 2026-12-27 <br/>
License: [ Apache 2.0 ](https://www.apache.org/licenses/LICENSE-2.0) <br/>
- Not Financial Advice! This is Experimental Software. <i><b>Use At Your Own Risk!</b></i>

--- 
```
   Copyright 2026 David Ray Reizes <daveray@daveray.net>

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

     http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
```
--- 
--- 
