# deep-trading-bot

A Deep Q-Network (DQN) agent, written in TensorFlow 1.x, that learns to buy, sell or hold Bitcoin on historical price data.

Status: Archived learning project from December 2018. Not maintained. Not financial advice.

## What it does

- Trains a DQN agent on Bitcoin price data loaded from a local CSV file (`test.csv`, not included in this repository).
- Resamples the data to 1-hour candles in the `_a1` and `_a2` variants. The base version uses the rows of the CSV as they are.
- Adds technical indicators to the price data: RSI(14) and simple moving averages over 5, 20 and 60 steps.
- Simulates a cash and Bitcoin portfolio with a trading fee. The reward is the change in portfolio value over one step.
- Includes a data-exploration notebook (`data_mining.ipynb`) with early price-prediction experiments using Keras.

## How it works

- `crypto_env.py` is the trading environment. It reads the CSV, computes the indicators, scales each observation window with `MinMaxScaler`, and applies the actions `buy`, `sell` and `hold` to a simulated portfolio.
- `DQN_modified.py` is the agent. It has an evaluation network and a target network. Each network applies two convolution layers, two stacked GRU layers and three dense layers. It uses an epsilon-greedy policy and experience replay.
- `run_crypto.py` is the training loop. It creates the environment and the agent, stores transitions, and calls `learn()` after the first 300 steps.
- `crypto_env_a1.py`, `DQN_modified_a1.py` and `run_crypto_a1.py` are an experiment with nine actions (buy or sell 10, 25, 50 or 100 percent of cash or holdings, plus hold) and hourly candles. The `_a2` files are a further variant of the same experiment.
- `RL_brain.py`, `maze_env.py` and `run_this.py` are the DQN maze example by Morvan Zhou that the agent code started from (the header of `DQN_modified.py` refers to his tutorial).
- `save/checkpoint` is a TensorFlow checkpoint index file. The weight files it points to are not in the repository.

## Limits

- The code does not connect to BitMEX or any other exchange. There is no live trading code.
- The code does not model futures: it has no leverage, no liquidation price and no short positions. The BitMEX Bitcoin futures setting (XBTUSD), the long and short agents, the stop loss and the Bollinger Bands features are described in the write-up below, but they are not in the code in this repository.
- No trained model, price data or evaluation results are included.
- The write-up reports one result: on training data from 2014 to 2018, the long agent grew from 2.5 to 5.01 BTC and the short agent from 2.5 to 7.79 BTC. The write-up gives these as results on the training set, so it is a backtest and not an out-of-sample test. This repository does not contain the code or data that produced it.

## How to run

The repository has no requirements file and no data file. You need Python with TensorFlow 1.x (the code uses `tf.placeholder` and `tf.layers`), NumPy, pandas, scikit-learn and TA-Lib, plus a `test.csv` file with the columns `Timestamp` (Unix seconds), `Open`, `High`, `Low`, `Close` and `Volume_(Currency)`. The column names match the Bitstamp historical data format.

```
python run_crypto.py       # base version
python run_crypto_a1.py    # nine-action, hourly-candle variant
python run_crypto_a2.py    # further variant
```

These scripts were not re-run when this README was written in December 2026.

## Links

- Write-up (March 2019): https://jk7g14.vercel.app/archive/deep-trading-agent/
