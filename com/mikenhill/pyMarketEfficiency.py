import matplotlib.pyplot as plt
from numpy import cumsum, log, polyfit, sqrt, std, subtract
import numpy as np
import pandas
from pandas_datareader import data as pdr
import scipy.stats as sps
import sklearn.mixture as mix
from statsmodels.sandbox.stats.runs import runstest_1samp
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.stattools import bds
import yfinance as yfin


yfin.pdr_override()


# Efficiency Testing Libraries

global df  # each on own line
df = pandas.DataFrame()


def Quotes(Oarr, Harr, Larr, Carr, Varr):
    global df
    
    print(Carr.size)
    
    # quotes[OHLCV]
    df['Open'] = Oarr
    df['High'] = Harr
    df['Low'] = Larr
    df['Close'] = Carr
    df['Volume'] = Varr
    print("Quotes to DataFrame success\n")
    
    df["Returns"] = df["Close"] / df["Close"].shift(1) - 1
    # df.dropna(inplace=True)
    df.head(3)
    
    returns = df["Returns"].values.astype(float)
    returns_binary = [ 1 if x >= 0 else 0 for x in returns]
    
    (z_stat, p_value) = runstest_1samp(returns_binary[:10], correction=False)
    z_stat = round(z_stat, 3)
    p_value = round(p_value, 3)
    is_reject_runs = True if p_value < 0.05 else False
    print(f"Z-Statistic: {z_stat}")
    print(f"P-Value: {p_value}")
    print(f"Reject Null: {is_reject_runs}")
    print(f"Observable Runs Exceeds Excpected Runs by: {z_stat} Standard Deviations")
    print("Not Random") if is_reject_runs else print("Random")
    
    return df["Returns"].to_numpy()

# Data Extraction
# start_date = "2019-12-31"
# end_date = "2022-06-30"
# df = pdr.get_data_yahoo('ETH-USD', start=start_date, end=end_date)
# df["Returns"] = df["Close"] / df["Close"].shift(1) - 1
# df.dropna(inplace=True)
# print(df.head(3))
# x = Quotes(df["Open"],df["High"],df["Low"],df["Close"],df["Volume"])
# print(x.size)

