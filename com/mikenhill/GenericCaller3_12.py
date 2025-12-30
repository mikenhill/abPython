from pandas_datareader import data as pdr
import com.mikenhill.pyHMM3_12 as hmm
import numpy as np
import ccxt as cc
import pandas as pd
from datetime import datetime
import time
#from hmmlearn.hmm import GaussianHMM #0.3.2
from statsmodels.graphics.tests.test_functional import labels
import sys
print(sys.version)

start_date = datetime(2014, 9, 17)
since = 1410998400000 #int(start_date.timestamp() * 1000)  # Convert to ms
limit = 4013  # Adjust based on exchange limits
k = cc.kraken()
symbol = 'BTC/USD'
timeframe = '1d'

#Retrieve OHLC market data. The last entry in the OHLC array is for the current, not-yet-committed timeframe, and will always be present, regardless of the value of since. Returns up to 720 of the most recent entries (older data cannot be retrieved, regardless of the value of since).

data = k.fetch_ohlcv(symbol, timeframe, since, limit)
print(f"Fetched {len(data)} candles from {k.iso8601(data[0][0])} to {k.iso8601(data[-1][0])}")
data.head()
# Define column names based on CCXT's OHLCV structure
column_names = ['Timestamp', 'Open', 'High', 'Low', 'Close', 'Volume']

# Convert to DataFrame
df = pd.DataFrame(data, columns=column_names)
# Print column names
print(df.columns.tolist())

hmm.getDataFromAmibroker(df['High'].values, df['Low'].values, df['Close'].values)
arr = hmm.getFromPython('hidden_states')

with np.printoptions(threshold=np.inf):
    print(arr)



