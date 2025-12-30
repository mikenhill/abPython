from pandas_datareader import data as pdr
import com.mikenhill.pyHMM3_11 as hmm
import yfinance as yf
import numpy as np
#from hmmlearn.hmm import GaussianHMM #0.3.2
from statsmodels.graphics.tests.test_functional import labels
import sys
print(sys.version)

ticker = yf.Ticker("BTC-USD")
try:
    print(ticker.info)  # Check if metadata loads
except Exception as e:
    print(f"Error fetching ticker info: {e}")

# Data Extraction
start_date = "2017-01-01"
end_date = "2022-06-01"
#df = pdr.get_data_yahoo('ETH-USD', start=start_date, end=end_date)
data = yf.download('BTC-USD', start=start_date, end=end_date)
data = data [["Open", "High","Low", "Adj Close","Volume"]]
print(data.head(3))

hmm.getDataFromAmibroker(data['High'].values, data['Low'].values, data['Adj Close'].values)
arr = hmm.getFromPython('hidden_states')

with np.printoptions(threshold=np.inf):
    print(arr)



