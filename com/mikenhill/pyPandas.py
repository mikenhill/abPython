import numpy as np
import pandas as pd
from pandas_datareader.data import DataReader
import yfinance as yf


yf.pdr_override()

start_date = '2018-01-01'
end_date = '2022-06-01'
symbol = 'ETH-USD'
 
df = DataReader(symbol, start_date, end_date)
print(df)
