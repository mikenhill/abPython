import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from statsmodels.graphics.tests.test_functional import labels

def getDataFromAmibroker(high_arr, low_arr, close_arr):

    global df
    global df1
    global labels_0
    global labels_1
    global labels_2
    global labels_3

    df = pd.DataFrame()
    
    df['High'] = high_arr
    df['Low'] = low_arr
    df['Close'] = close_arr

    df["Log"] = np.log(df["Close"])
    df["Returns"] = df["Log"].pct_change()
    df["Range"] = (df["High"] / df["Low"]) - 1
    df.dropna(inplace=True)
    df.head()
   

    #df["Returns"] = df["Close"] / df["Close"].shift(1) - 1
    #df.dropna(inplace=True)

    df = hmm(df)
    df['hidden_states'] = df['Close']
    #labels_0 = df['Open'].to_numpy()

def getFromPython(colName):
    return df[colName].to_numpy()

def hmm(data):

    #Create a copy
    df = data.copy()
    df["Log"] = np.log(df["Close"])
    df["Returns"] = df["Log"].pct_change()
    df["Returns"][0] = 0;
    df["Range"] = (df["High"] / df["Low"]) - 1
    df.dropna(inplace=True)
    print(df.head())
    
    
    X_train = df[["Returns", "Range"]].iloc[:500]
    print(X_train.head())
    
    X_test = df[["Returns", "Range"]].iloc[500:]
    print(X_test.head())
    
    # Fit Model
    #hmm_model = GaussianHMM(n_components=3, covariance_type="full", n_iter=100).fit(X_train)
    hmm_model = GaussianHMM(n_components=3, covariance_type="full", n_iter=100, random_state=7).fit(X_train)
    print("Model Score:", hmm_model.score(X_train))
    hidden_states = hmm_model.predict(X_train)
    
    i = 0
    labels_0 = []
    labels_1 = []
    labels_2 = []
    labels_3 = []
    prices = df["Close"].values.astype(float)
    print("Correct Number of rows: ", len(prices) == len(hidden_states))
    for s in hidden_states:
        if s == 0:
            labels_0.append(prices[i])
            labels_1.append(float(0))
            labels_2.append(float(0))
            labels_3.append(float(0))
        if s == 1:
            labels_0.append(float(0))
            labels_1.append(prices[i])
            labels_2.append(float(0))
            labels_3.append(float(0))
        if s == 2:
            labels_0.append(float(0))
            labels_1.append(float(0))
            labels_2.append(prices[i])
            labels_3.append(float(0))
        if s == 3:
            labels_0.append(float(0))
            labels_1.append(float(0))
            labels_2.append(float(0))
            labels_3.append(prices[i])
        i += 1
        
    df['labels_0'] = labels_0
    df['labels_1'] = labels_1
    df['labels_2'] = labels_2
    df['labels_3'] = labels_3
    df['hidden_states'] = hidden_states
    return df    
        