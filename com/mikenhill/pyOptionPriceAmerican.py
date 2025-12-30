# import AmiPy
import numpy as np
import pandas as pd
from scipy.stats import norm
import sys
import math
from math import erf, sqrt, log, exp
from scipy.optimize import brentq


def norm_cdf(x):
    return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0


def phi(s, t, gamma, h, i, r, a, v):
    if t <= 0 or v <= 0:
        return 1.0 if s > h else 0.0  # Limit case (deterministic)

    lambda1 = (-r + gamma * a + 0.5 * gamma * (gamma - 1) * v ** 2) * t
    dd = -(math.log(s / h) + (a + (gamma - 0.5) * v ** 2) * t) / (v * math.sqrt(t))
    k = 2 * a / (v ** 2) + (2 * gamma - 1)
    d2 = dd - 2 * math.log(i / s) / (v * math.sqrt(t))

    try:
        return math.exp(lambda1) * s ** gamma * (norm_cdf(dd) - (i / s) ** k * norm_cdf(d2))
    except (OverflowError, ZeroDivisionError, ValueError):
        # Numerical instability: ignore the second (often small) term
        return math.exp(lambda1) * s ** gamma * norm_cdf(dd)


def bjerksund_stensland_call(S, K, T, r, v, q=0.0):
    """Bjerksund-Stensland 1993 approximation for American call option"""
    if T <= 0 or v <= 0:
        return max(S - K, 0)

    b = r - q  # cost of carry
    if b >= r:  # Never optimal to exercise early if no dividend cost
        # Falls back to European-like, but model handles
        pass

    beta = (0.5 - b / v ** 2) + sqrt(((b / v ** 2 - 0.5) ** 2) + 2 * r / v ** 2)

    # Fixed: Handle case where q (r-b) is zero to prevent ZeroDivisionError
    if abs(r - b) < 1e-9:  # If q is effectively zero
        B0 = K  # For non-dividend paying American calls, B0 is often K
    else:
        B0 = max(K, (r / (r - b)) * K)

    binf = beta / (beta - 1 + 1e-12) * K  # Added epsilon
    h = -(b * T + 2 * v * sqrt(T)) * B0 / (binf - B0)
    I = B0 + (binf - B0) * (1 - exp(h))

    alpha = (I - K) * I ** (-beta)

    if S >= I:
        return S - K

    return (alpha * S ** beta -
            alpha * phi(S, T, beta, I, I, r, b, v) +
            phi(S, T, 1, I, I, r, b, v) -
            phi(S, T, 1, K, I, r, b, v) -
            K * phi(S, T, 0, I, I, r, b, v) +
            K * phi(S, T, 0, K, I, r, b, v))


def bjerksund_stensland_put(S, K, T, r, v, q=0.0):
    """Bjerksund-Stensland 1993 for American put via put-call transformation"""
    # Use symmetry: American put(S, K, ...) ≈ K * American call(K, S, ..., r' = q, q' = r)
    return bjerksund_stensland_call(K, S, T, q, v, r)  # Swapped r and q, S and K


def implied_volatility(is_call: bool, market_price, underlying_price, exercise_price, time_in_years, risk_free_rate,
                       dividend_yield=0.0):
    """Calculate implied volatility using Bjerksund-Stensland (1993 approximation)"""
    if time_in_years <= 0 or market_price <= 0:
        return 0.0

    intrinsic = max(underlying_price - exercise_price, 0) if is_call else max(exercise_price - underlying_price, 0)
    if market_price <= intrinsic + 1e-6:  # No time value → IV ≈ 0
        return 0.0

    def objective(vol):
        try:
            if is_call:
                model_price = bjerksund_stensland_call(underlying_price, exercise_price, time_in_years, risk_free_rate,
                                                       vol, dividend_yield)
            else:
                model_price = bjerksund_stensland_put(underlying_price, exercise_price, time_in_years, risk_free_rate,
                                                      vol, dividend_yield)
            return model_price - market_price
        except Exception:
            return -1e6  # Force higher volatility search if numerical error

    try:
        # Raised lower bound to 0.001 (0.1%) to avoid numerical instability at very low vols
        iv = brentq(objective, 0.001, 10.0)
        return iv
    except ValueError:
        # No convergence (e.g., arbitrage or extreme price)
        return None


def american_option_price(is_call, S, K, T, r, v, q=0.0):
    """Price an American option using Bjerksund-Stensland 1993 approximation and given volatility (e.g., implied vol)"""
    if is_call:
        return bjerksund_stensland_call(S, K, T, r, v, q)
    else:
        return bjerksund_stensland_put(S, K, T, r, v, q)


# Example usage
# S = 131  # underlying price
# K = 130  # strike
# T = 31/365  # time to expiration in years
# r = 0.0354  # risk-free rate
# market_call_price = 5.5#
#
# iv_call = implied_volatility(True, market_call_price, S, K, T, r)
# print(f"Implied Volatility (call): {iv_call:.4%}" if iv_call else "No convergence")

# Example: Round-trip test - compute IV from a market price, then price back using that IV
# Inputs
S = 131.5  # Underlying price
K = 130.0  # Strike
T = 31 / 365  # Time to expiration (years)
r = 0.0354  # Risk-free rate
q = 0.0  # Dividend yield
market_price = 5.50  # Observed market price for the call


# First, compute implied volatility (from previous code, simplified here for call)
def call_objective(v):
    return bjerksund_stensland_call(S, K, T, r, v, q) - market_price


try:
    iv = brentq(call_objective, 0.001, 5.0)
except ValueError:
    iv = None

if iv is not None:
    theoretical_price = american_option_price(True, S, K, T, r, iv, q)
    print(f"Implied Volatility: {iv:.4%}")
    print(f"Theoretical American Call Price using IV: {theoretical_price:.4f}")
    print(f"Original Market Price: {market_price:.4f}")
    print(f"Difference: {abs(theoretical_price - market_price):.6f} (should be near zero)")
else:
    print("IV convergence failed")