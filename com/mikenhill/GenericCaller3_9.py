import com.mikenhill.Hurst as hst
import com.mikenhill.pyHMM3_9 as hmm
import pandas as pd
import numpy as np
import sklearn.mixture as mix
from pandas_datareader.data import DataReader
import matplotlib.pyplot as plt
import yfinance as yf

import sys
print(sys.version)

start_date = "2019-12-31"
end_date = "2022-06-30"
symbol = "ETH-USD"
df = yf.download(symbol, start=start_date, end=end_date)
df = df[["Open", "High", "Low", "Close", "Volume"]]
df.head(3)

df["Returns"] = df["Close"] / df["Close"].shift(1) - 1
df.dropna(inplace=True)
#print(df.head(3))
#hst.bds_wrapper(df["Close"].values)
#labels_0,labels_1,labels_2,labels_3 = hmm.hmm(df)
print(len(df['Open'].values))
hmm.getDataFromAmibroker(df['Open'].values, df['High'].values, df['Low'].values, df['Close'].values)

print(hmm.getFromPython('hidden_states'))

# prices = df["Close"].values
# hurst_res = hst.hurst(prices)
# hurst_res2 = hst.hurst2(prices)
# print(hurst_res)
