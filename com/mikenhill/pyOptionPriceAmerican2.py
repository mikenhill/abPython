import numpy as np
import pandas as pd
from math import log, sqrt, exp, erf

def norm_cdf(x):
    """Cumulative standard normal distribution"""
    return (1.0 + erf(x / sqrt(2.0))) / 2.0

def phi(s, t, gamma, h, i, r, a, v):
    """Intermediate function used in Bjerksund-Stensland approximation"""
    if t <= 0 or v <= 0:
        return 1.0 if s > h else 0.0
    lambda1 = (-r + gamma * a + 0.5 * gamma * (gamma - 1) * v ** 2) * t
    d = -(log(s / h) + (a + (gamma - 0.5) * v ** 2) * t) / (v * sqrt(t))
    kappa = 2 * a / (v ** 2) + (2 * gamma - 1)
    try:
        return exp(lambda1) * (s ** gamma) * (norm_cdf(d) - (i / s) ** kappa * norm_cdf(d - 2 * log(i / s) / (v * sqrt(t))))
    except:
        return exp(lambda1) * (s ** gamma) * norm_cdf(d)

def bjerksund_stensland_call(S, K, T, r, sigma):
    """American call price using Bjerksund-Stensland 1993 approximation (assumes dividend yield = 0)"""
    div = 1e-8  # Small value to approximate q=0 and avoid numerical issues
    drift = r - div
    dt = sigma * sqrt(T)
    v2 = sigma ** 2
    beta = (0.5 - drift / v2) + sqrt((drift / v2 - 0.5)**2 + 2 * r / v2)
    B_infinity = beta / (beta - 1) * K
    B0 = max(K, r / (r - drift + div) * K)  # Adjusted to avoid div-by-zero
    h = -(drift * T + 2 * dt) * B0 / (B_infinity - B0)
    I = B0 + (B_infinity - B0) * (1 - exp(h))
    alpha = (I - K) * I ** (-beta)

    if S >= I:
        return S - K

    return (alpha * S ** beta -
            alpha * phi(S, T, beta, I, I, r, drift, sigma) +
            phi(S, T, 1, I, I, r, drift, sigma) -
            phi(S, T, 1, K, I, r, drift, sigma) -
            K * phi(S, T, 0, I, I, r, drift, sigma) +
            K * phi(S, T, 0, K, I, r, drift, sigma))

def bjerksund_stensland_put(S, K, T, r, sigma):
    """American put price using Bjerksund-Stensland 1993 approximation (assumes dividend yield = 0)"""
    # Use put-call transformation (swap S/K and adjust parameters)
    swapped_S = K
    swapped_K = S
    div = 1e-8
    drift = r - div
    dt = sigma * sqrt(T)
    v2 = sigma ** 2
    beta = (0.5 - drift / v2) - sqrt((drift / v2 - 0.5)**2 + 2 * div / v2)  # Adjusted for put
    B_infinity = beta / (beta - 1) * swapped_K
    B0 = max(swapped_K, div / (div - (r - div)) * swapped_K)
    h = -( -drift * T + 2 * dt) * B0 / (B_infinity - B0)  # Sign adjustments for put
    I = B0 + (B_infinity - B0) * (1 - exp(h))
    alpha = (I - swapped_K) * I ** (-beta)

    if swapped_S >= I:
        return swapped_K - S  # Intrinsic for put after swap

    price = (alpha * swapped_S ** beta -
             alpha * phi(swapped_S, T, beta, I, I, div, -drift, sigma) +
             phi(swapped_S, T, 1, I, I, div, -drift, sigma) -
             phi(swapped_S, T, 1, swapped_K, I, div, -drift, sigma) -
             swapped_K * phi(swapped_S, T, 0, I, I, div, -drift, sigma) +
             swapped_K * phi(swapped_S, T, 0, swapped_K, I, div, -drift, sigma))
    return price

def calculate_historical_volatility(closing_prices):
    """Calculate annualized historical volatility from daily closing prices (assumes ~252 trading days/year)"""
    prices = np.array(closing_prices)
    if len(prices) < 2:
        return 0.0
    log_returns = np.log(prices[1:] / prices[:-1])
    daily_vol = np.std(log_returns)
    annualized_vol = daily_vol * np.sqrt(252)
    return annualized_vol


def calculate_hv_rank(hv_series, lookback=252):
    hv = pd.Series(hv_series)

    if len(hv) > lookback:
        hv = hv.iloc[-lookback:]

    if len(hv) < 2:
        return 0.0

    current_hv = hv.iloc[-1]
    min_hv = hv.min()
    max_hv = hv.max()

    if max_hv == min_hv:
        hv_rank = 50.0
    else:
        hv_rank = (current_hv - min_hv) / (max_hv - min_hv) * 100

    return hv_rank


def calculate_hv_percentile(hv_series, lookback=252):
    hv = pd.Series(hv_series)

    if len(hv) > lookback:
        hv = hv.iloc[-lookback:]

    if len(hv) < 2:
        return 0.0

    hv_percentile = hv.rank(pct=True).iloc[-1] * 100

    return hv_percentile


def calculate_expected_move(closing_price, historical_volatility, time_to_expiry_days):
    sqrt_factor = sqrt(time_to_expiry_days / 365.0)
    expected_move = closing_price * historical_volatility * sqrt_factor
    return expected_move

# Example usage (replace with your actual data)
closing_prices = [142.16, 136.84, 134.75, 132.41, 128.02, 130.96, 129.96, 130.5, 120.03, 121.02, 118.3, 121.61, 124.55, 124.64, 125.1, 125.49, 126, 124.96, 126.43, 129.92, 128.15, 126.89, 129.85, 130.46, 130.53, 127.59, 124.9, 125.37, 123.81, 124.62, 123.81, 123.41, 123.05, 122.55, 120.37, 121.66, 123.2, 125.47, 127.04, 125.44, 123.5, 123.08, 121.75, 123.7, 122.92, 121.42, 122.32, 121.49, 120.22, 120.35, 119.85, 119.99, 120.15, 118.19, 118.86, 122.89, 124.26, 122.89, 125.91, 127.21, 128.56, 127.5, 127.35, 127.99, 129.07, 128.01, 126.48, 126.34, 126.54, 126.8, 122.35, 122.5, 120.53, 120.88, 120.2, 122.53, 121.69, 121.19, 122.02, 117.6, 115.42, 114.44, 111.54, 114.26, 114.41, 118.56, 116.74, 116.99, 118.8, 118.5, 120.13, 120.82, 124.32, 122.01, 125.39, 127.57, 128, 128.39, 131.81, 131.5]
hv = calculate_historical_volatility(closing_prices)
S = closing_prices[-1]  # Current underlying price
K = 130.0               # Strike price (example)
T = 31/365                # Time to expiry in years (e.g., 3 months = 0.25)
r = 0.0354                # Risk-free rate (e.g., current 90-day T-bill rate as decimal; check treasury.gov for latest)

S = 102
K = 105
T = 37/365
hv = iv = .164
american_call = bjerksund_stensland_call(S, K, T, r, hv)
american_put = bjerksund_stensland_put(S, K, T, r, hv)

print(f"Annualized Historical Volatility: {hv:.2%}")
print(f"Theoretical American Call Price: {american_call:.2f}")
print(f"Theoretical American Put Price: {american_put:.2f}")