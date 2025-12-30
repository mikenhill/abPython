import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from statsmodels.graphics.tests.test_functional import labels
import AmiPy

def getFromPython(close_arr):

    AmiPy.Print( "This message was sent from Python!\n" )   

    df = pd.DataFrame()
    df['Close'] = close_arr
    df_doubled = df * 3
    
    return df_doubled['Close'].values

