from numpy import log, polyfit, sqrt, std, subtract
import numpy as np
import pandas as pd
from pandas_datareader import data as pdr
from statsmodels.tsa.stattools import bds


# Efficiency Testing Libraries
# "Whether a market tends to trend, mean revert, or is just random is valuable information for a trader. While the 
# Hurst exponent isn't an entry signal in and of itself, it can serve as a filter on top of a system. Given that market regimes can 
# shift over time to favor one approach or the other, overlaying your model with a Hurst filter could help prevent your algorithm from 
# buying a breakout in a mean reverting market or shorting ahead of a pullback when the market is moving to new highs.
# " - Find Your Best Market to Trade With the Hurst Exponent (referenced below)
# 
# If Hurst = 0.5, then the market is random.
# 
# If Hurst > 0.5, then there is evidence of a trending market.
# 
# If Hurst < 0.5, then there is evidence of a mean reverting market.
def hurst(ts, min_lag=1, max_lag=100):
        
    lags = range(min_lag, max_lag)
    tau = [sqrt(std(subtract(ts[lag:], ts[:-lag]))) for lag in lags]
    poly = polyfit(log(lags), log(tau), 1)
    return poly[0] * 2.0

def hurst2(price, min_lag=2, max_lag=100):
      lags = np.arange(min_lag, max_lag + 1)
      tau = [sqrt(np.std(np.subtract(price[lag:], price[:-lag]))) for lag in lags]
      m = np.polyfit(np.log10(lags), np.log10(tau), 1)
      return m[0] * 2.0

def bds_wrapper(close):
    df = pd.DataFrame({'Close': close})
    returns = df["Returns"] = df["Close"] / df["Close"].shift(1) - 1
    df.head(3)
    bds_test = bds(returns[-500:], distance=2)
    bds_stat = float(bds_test[0])
    pvalue = float(bds_test[1])
    print("BDS Test Statistic: ", round(bds_stat, 3))
    print("BDS P-Value: ", round(pvalue, 3))
    print("Not Random") if pvalue < 0.05 else print("Random")
    return pvalue 