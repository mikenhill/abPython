from pandas_datareader import data as pdr
import com.mikenhill.pyHMM3_12 as hmm
#import com.mikenhill.HmmBasic as hmmBasic
import com.mikenhill.HmmBasicRsi as hmmBasicRsi
import numpy as np
import ccxt as cc
import pandas as pd
#from hmmlearn.hmm import GaussianHMM #0.3.2
from statsmodels.graphics.tests.test_functional import labels
import sys
print(sys.version)

df = pd.read_csv("btcusd.csv", header=0)

#hmm.getDataFromAmibroker(df['High'].values, df['Low'].values, df['Close'].values)
#arr = hmm.getFromPython('hidden_states')

#arr = hmmBasic.getDataFromAmibroker(df['High'].values, df['Low'].values, df['Close'].values)
arr = hmmBasicRsi.getDataFromAmibrokerRsi(df['High'].values, df['Low'].values, df['Close'].values, df['Close'].values)
#arr = hmmBasic.getFromPython('hidden_states')

with np.printoptions(threshold=np.inf):
    print(arr)



