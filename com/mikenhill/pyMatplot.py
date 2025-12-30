import matplotlib.pyplot as plt
import pandas
from pandas_datareader import data as pdr
import yfinance as yfin


yfin.pdr_override()

# Data extraction
start_date = "2017-01-01"
end_date = "2022-06-01"
df = pdr.get_data_yahoo('SPY', start=start_date, end=end_date)
df.head(3)

df["MA_12"] = df["Adj Close"].rolling(window=12).mean()
print(df)

df.plot.line(y="MA_12")