#import AmiPy
import numpy as np
import pandas as pd
from scipy.stats import norm
import sys
import math
from scipy.optimize import brentq

def implied_volatility(close_arr):
    global df


    df = pd.DataFrame()
    #AmiPy.Print( "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx!\n" )
    print("yyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyy!\n")
    df['volatility'] = calculate_volatility(close_arr)

    return df['volatility'].to_numpy()

def getFromPython(colName):
    #AmiPy.Print("colName\n")
    return df[colName].to_numpy()


def calculate_volatility(closing_prices, window=90, annualize=True):
    # Convert to numpy array if not already
    prices = np.array(closing_prices)
    n = len(prices)

    if n <= window:
        return np.zeros(n)

    # Create pandas series for easy rolling calculation
    price_series = pd.Series(prices)

    # Compute log returns
    log_returns = np.log(price_series).diff().dropna()

    # Rolling standard deviation over (window - 1) returns
    ret_window = window - 1
    factor = np.sqrt(252) if annualize else 1.0
    rolling_vol = log_returns.rolling(window=ret_window, min_periods=ret_window).std() * factor

    # Create output array
    output = np.zeros(n)

    # Assign rolling vols starting from index 'window'
    # This corresponds to the first full window excluding the very first price, but matches "first window zeros"
    output[window:] = rolling_vol.loc[window:].values

    return output

# Example usage:
prices = [100, 102, 101, 105, 103]  # Length 5 < 100, so all zeros
output = calculate_volatility(prices)
print(f"Output: {output}")

# Example with longer array
# Fixed: Ensure prices are strictly positive to avoid log(0) RuntimeWarning
long_prices = list(range(1, 201)) + [i * 1.11 for i in range(201, 301)]  # Length 200, last 100 for vol
output_long = calculate_volatility(long_prices)
print(f"Output (first 5 and last 5): {output_long[:5]} ... {output_long[-5:]}")

def black_scholes_call(S, K, T, r, sigma):
    """
    Calculates the price of a European call option using the Black-Scholes formula.

    Parameters:
    S (float): Current stock price (spot price)
    K (float): Strike price
    T (float): Time to maturity (in years)
    r (float): Risk-free interest rate (annualized)
    sigma (float): Volatility of the underlying asset (annualized)

    Returns:
    float: Call option price
    """

    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    call_price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return call_price





# Example Usage:
# Let's assume some values:
r = 0.0354                # Risk-free rate (e.g., current 90-day T-bill rate as decimal; check treasury.gov for latest)
S = 103.6
K = 105
T = 37/365
v = .309
#
call_option_price = black_scholes_call(S, K, T, r, v)
print(f"The Black-Scholes Call Option Price is: {call_option_price:.2f}")