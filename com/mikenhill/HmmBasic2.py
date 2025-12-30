import numpy as np
import pandas as pd
#import AmiPy
from hmmlearn.hmm import GaussianHMM
from statsmodels.graphics.tests.test_functional import labels

def getDataFromAmibroker(high_arr, low_arr, close_arr):

    #AmiPy.Print( "\n..getDataFromAmibroker Enter with size of array = ", len(close_arr))

    df = pd.DataFrame()
    
    df['High'] = high_arr
    df['Low'] = low_arr
    df['Close'] = close_arr
    df["Log"] = np.log(df["Close"])
    df["Returns"] = df["Log"].pct_change()
    df["Range"] = (df["High"] / df["Low"]) - 1
   # df.dropna(inplace=True)
    

    df = hmm(df[["Returns", "Range"]], "range")    
    return df["range"].to_numpy()

def getDataFromAmibrokerRsi(high_arr, low_arr, close_arr, rsi_arr):

    #AmiPy.Print( "\n..getDataFromAmibroker Enter with size of array = ", len(close_arr))
 
    df = pd.DataFrame()
    
    df['High'] = high_arr
    df['Low'] = low_arr
    df['Close'] = close_arr
    df['Rsi'] = rsi_arr
    #df.dropna(inplace=True)
    
    df = hmm(df[["Rsi"]], "rsi")    
    
    #AmiPy.Print( "..getDataFromAmibroker Exit \n" )
    return df["rsi"].to_numpy()

#def getFromPython(colName):
#    return df[colName].to_numpy()

def hmm(data, name):
    
    X_train = data    
    hmm_model = GaussianHMM(n_components=3, covariance_type="full", n_iter=100, random_state=7).fit(X_train)
    hidden_states = hmm_model.predict(X_train)
        
#    prices = df["Close"].values.astype(float)
#    print("Correct Number of rows: ", len(prices) == len(hidden_states))
    df = pd.DataFrame()
    df[name] = hidden_states
    
    #AmiPy.Print( "..hmm Exit \n" )
    return df    
        