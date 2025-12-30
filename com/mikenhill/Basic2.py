import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from statsmodels.graphics.tests.test_functional import labels

def getFromPython(close_arr):

    df = pd.DataFrame()
    df['Close'] = close_arr
    
    return df['Close'].values

