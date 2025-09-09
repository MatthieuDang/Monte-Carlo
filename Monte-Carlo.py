import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

# --- Inputs ---
assets_input = input(
    "Which assets do you want? (comma-separated, e.g. AAPL,MSFT,GOOG): ")
assets = [a.strip().upper() for a in assets_input.split(",")]
start_date = input("Where do we start from? (format is yyyy-mm-dd): ")

# --- Download Data ---
raw_data = yf.download(assets, start=start_date,
                       group_by='ticker', auto_adjust=False)

# Extract Adjusted Close prices safely
adj_close = pd.concat([raw_data[ticker]['Adj Close'].rename(ticker)
                      for ticker in assets], axis=1).dropna()

# --- Compute Daily Returns ---
daily_ret = adj_close.pct_change().dropna()

# --- Equal-Weighted Portfolio ---
n_assets = len(assets)
equal_weights = np.repeat(1 / n_assets, n_assets)
port_ret_equal = daily_ret.dot(equal_weights)
port_cum_equal = (1 + port_ret_equal).cumprod()

# --- Value-Weighted Portfolio ---
market_caps = {}
for ticker in assets:
    try:
        info = yf.Ticker(ticker).info
        market_caps[ticker] = info.get('marketCap', np.nan)
    except:
        market_caps[ticker] = np.nan

market_caps = pd.Series(market_caps).dropna()
weights = market_caps / market_caps.sum()
weights = weights.reindex(daily_ret.columns).dropna()

value_weighted_return = (daily_ret[weights.index] * weights).sum(axis=1)
cum_ret_vw = (1 + value_weighted_return).cumprod()

# --- Step 4: Performance Metrics ---
rf_annual = 0.05
rf_daily = rf_annual / 252

ann_ret_vw = (1 + value_weighted_return.mean()) ** 252 - 1
ann_vol_vw = value_weighted_return.std() * np.sqrt(252)
sharpe_vw = (value_weighted_return.mean() - rf_daily) / \
    value_weighted_return.std() * np.sqrt(252)

running_max = cum_ret_vw.cummax()
drawdown = cum_ret_vw / running_max - 1
max_dd = drawdown.min()

# --- Output ---
print("\n--- Value-Weighted Portfolio Performance ---")
print(f"Annualized Return:    {ann_ret_vw:.2%}")
print(f"Annualized Volatility:{ann_vol_vw:.2%}")
print(f"Sharpe Ratio:         {sharpe_vw:.2f}")
print(f"Max Drawdown:         {max_dd:.2%}")

# --- Plot cumulative returns ---
plt.figure(figsize=(10, 5))
plt.plot(cum_ret_vw, label="Value-Weighted Portfolio")
plt.plot(port_cum_equal, label="Equal-Weighted Portfolio", linestyle='--')
plt.title("Cumulative Return of Portfolios")
plt.xlabel("Date")
plt.ylabel("Cumulative Return")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# --- Monte Carlo Simulation ---
n_portfolios = 10000
results = np.zeros((3, n_portfolios))
weights_record = []

for i in range(n_portfolios):
    w = np.random.random(n_assets)
    w /= np.sum(w)
    weights_record.append(w)
    port_ret = np.sum(daily_ret.mean() * w) * 252
    port_vol = np.sqrt(np.dot(w.T, np.dot(daily_ret.cov() * 252, w)))
    port_sharpe = (port_ret - rf_annual) / port_vol
    results[0, i] = port_ret
    results[1, i] = port_vol
    results[2, i] = port_sharpe

# --- Find Optimal Portfolios ---
max_sharpe_idx = np.argmax(results[2])
min_vol_idx = np.argmin(results[1])
best_weights = weights_record[max_sharpe_idx]
min_vol_weights = weights_record[min_vol_idx]

# --- Plot Efficient Frontier ---
plt.figure(figsize=(10, 6))
plt.scatter(results[1, :], results[0, :],
            c=results[2, :], cmap='viridis', alpha=0.6)
plt.colorbar(label='Sharpe Ratio')
plt.scatter(results[1, max_sharpe_idx], results[0,
            max_sharpe_idx], c='red', s=50, label='Max Sharpe')
plt.scatter(results[1, min_vol_idx], results[0, min_vol_idx],
            c='blue', s=50, label='Min Volatility')
plt.xlabel('Annualized Volatility')
plt.ylabel('Annualized Return')
plt.title('Monte Carlo Efficient Frontier')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# --- Optimization: Max Sharpe ---


def neg_sharpe(w):
    port_ret = np.sum(daily_ret.mean() * w) * 252
    port_vol = np.sqrt(np.dot(w.T, np.dot(daily_ret.cov() * 252, w)))
    return -((port_ret - rf_annual) / port_vol)


def check_sum(w):
    return np.sum(w) - 1


bounds = [(0, 1) for _ in range(n_assets)]
init_guess = np.repeat(1 / n_assets, n_assets)
opt_sharpe = minimize(neg_sharpe, init_guess, bounds=bounds,
                      constraints={'type': 'eq', 'fun': check_sum})

# --- Optimization: Min Vol ---


def portfolio_vol(w):
    return np.sqrt(np.dot(w.T, np.dot(daily_ret.cov() * 252, w)))


opt_vol = minimize(portfolio_vol, init_guess, bounds=bounds,
                   constraints={'type': 'eq', 'fun': check_sum})

# --- Output Optimized Weights ---
print("\n--- Optimized Portfolios ---")
print("Max Sharpe Portfolio Weights:")
print(dict(zip(assets, np.round(opt_sharpe.x, 3))))
print("\nMin Volatility Portfolio Weights:")
print(dict(zip(assets, np.round(opt_vol.x, 3))))
