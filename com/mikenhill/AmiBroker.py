'''
https://www.relataly.com/feature-engineering-for-multivariate-time-series-models-with-python/1813/
https://www.relataly.com/stock-market-prediction-using-multivariate-time-series-in-python/1815/
https://www.relataly.com/time-series-forecasting-changing-prediction-horizon/169/

https://github.com/thushv89/datacamp_tutorials/blob/master/tensorboard_tutorial/Tensorboard%20Tutorial.ipynb
https://github.com/ninja3697/Stocks-Price-Prediction-using-Multivariate-Analysis/blob/master/Multivatiate-LSTM/Multivariate-3-LSTM.ipynb
https://www.thepythoncode.com/article/stock-price-prediction-in-python-using-tensorflow-2-and-keras
'''

import sys
sys.path.append('C:/Users/miken/AppData/Local/Programs/Python/Python312/site-packages')
sys.path.append('C:/Users/miken/AppData/Local/Programs/Python/Python312/Lib/site-packages')

import tensorflow as tf
import math
import numpy as np
import pandas as pd
from datetime import date, timedelta, datetime
from pandas.plotting import register_matplotlib_converters
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.metrics import mean_absolute_error, mean_squared_error
from keras.models import Sequential
#from tensorflow.keras.models import *
import keras

from keras.layers import LSTM, Dense, Dropout
from keras.callbacks import EarlyStopping
from sklearn.preprocessing import RobustScaler, MinMaxScaler
import seaborn as sns
from joblib import dump, load
import random
import amipy

'''
# set seed, so we can get the same results after rerunning several times
np.random.seed(314)
tf.random.set_seed(314)
random.seed(314)
'''

def getDataFromAmibroker(year_arr, month_arr, day_arr, hour_arr, minute_arr, second_arr,
    open_arr, high_arr, low_arr, close_arr, volume_arr,ema20_arr,
    bbandtop_arr, bbandbot_arr, rsi_arr,
    startdate, enddate, fut, sl, tf):

    global df
    global df1
    global sequence_length
    global trainfactor
    global mask
    global nfut

    start_date = startdate
    end_date = enddate

    df = pd.DataFrame()
    data_filtered = pd.DataFrame()

    df['Year'] = year_arr.astype(int)
    df['Month'] = month_arr.astype(int)
    df['Day'] = day_arr.astype(int)
    df['Hour'] = hour_arr.astype(int)
    df['Minute'] = minute_arr.astype(int)
    df['Second'] = second_arr.astype(int)
    df['Date'] = pd.to_datetime(df[['Month', 'Day', 'Year']], format='%m%d%Y')
    df['Datetime'] = pd.to_datetime(df[['Year', 'Month', 'Day', 'Hour', 'Minute','Second']])

    df['Open'] = open_arr
    df['High'] = high_arr
    df['Low'] = low_arr
    df['Close'] = close_arr
    df['Volume'] = volume_arr
    df['EMA20'] = ema20_arr
    #df['EMA100'] = ema100_arr
    df['Bollinger_Upper'] = bbandtop_arr
    df['Bollinger_Lower'] = bbandbot_arr
    df['RSI'] = rsi_arr
    df['Predict'] = close_arr # fill with data array to overwrite later
    df['Forecast'] = close_arr # fill with data array to overwrite later
    sequence_length = int(sl)
    trainfactor = tf
    nfut = int(fut)

    mask = (df['Date'] >= start_date) & (df['Date'] <= end_date)
    df1 = df.loc[mask]

    df['Predict'] = 0.0
    df1['Predict'] = 0.0
    df['Forecast'] = 0.0
    df1['Forecast'] = 0.0

def getListWithFeatures():

    # List of considered Features
    FEATURES = [
    #              'High',
    #              'Low',
    #              'Open',
                  'Close',
    #              'Volume',
                  'EMA20',
    #              'EMA100',
    #             'Date',
    #             'Day',
    #             'Month',
    #             'Year',
    #             'Adj Close',
    #             'close_shift-1',
    #             'close_shift-2',
    #             'MACD',
    #             'RSI',
    #             'MA200',
    #             'MA200_high',
    #             'MA200_low',
                 'Bollinger_Upper',
                 'Bollinger_Lower',
    #             'MA100',
    #             'MA50',
    #             'MA26',
    #             'MA14_low',
    #             'MA14_high',
    #             'MA12',
    #             'EMA20',
    #             'EMA100',
    #             'EMA200',
    #             'DIFF-MA200-MA50',
    #             'DIFF-MA200-MA10',
    #             'DIFF-MA200-CLOSE',
    #             'DIFF-MA100-CLOSE',
    #             'DIFF-MA50-CLOSE'
               ]
    return FEATURES

def trainModelUsingPython():

    # Indexing Batches
    train_df1 = df1.sort_values(by=['Datetime']).copy()
    # AmiPy.Print(str(train_df1) +'\n')

    # We safe a copy of the dates index, before we need to reset it to numbers
    date_index = train_df1.index

    # We reset the index, so we can convert the date-index to a number-index
    train_df1 = train_df1.reset_index(drop=True).copy()

    FEATURES = getListWithFeatures()
    dump(FEATURES, 'FEATURES.joblib') # save features list to disk

    # Create the dataset with features and filter the data to the list of FEATURES
    data = pd.DataFrame(train_df1)
    data_filtered = data[FEATURES]

    # We add a prediction column and set dummy values to prepare the data for scaling
    data_filtered_ext = data_filtered.copy()

    # Get the number of rows in the data
    nrows = data_filtered.shape[0]

    # Convert the data to numpy values
    np_data_unscaled = np.array(data_filtered)
    # np_data_unscaled = np.reshape(np_data_unscaled, (nrows, -1))

    # Transform the data by scaling each feature to a range between 0 and 1
    scaler = MinMaxScaler(feature_range=(0, 1))
    np_data_scaled = scaler.fit_transform(np_data_unscaled)
    dump(scaler, 'scaler.joblib') # save scale to disk

    # Creating a separate scaler that works on a single column for scaling predictions
    scaler_pred = MinMaxScaler()
    df1_Close = pd.DataFrame(data_filtered_ext['Close'])

    np_Close_scaled = scaler_pred.fit_transform(df1_Close)
    dump(scaler_pred, 'scaler_pred.joblib') # save scaler to disk

    # Prediction Index
    index_Close = data_filtered.columns.get_loc("Close")

    # Split the training data into train and train data sets
    # As a first step, we get the number of rows to train the model on 80% of the data
    train_data_len = math.ceil(np_data_scaled.shape[0] * trainfactor)

    # Create the training and test data
    train_data = np_data_scaled[0:train_data_len, :]
    test_data = np_data_scaled[train_data_len - sequence_length:, :]

    # The RNN needs data with the format of [samples, time steps, features]
    # Here, we create N samples, sequence_length time steps per sample, and 6 features
    def partition_dataset(sequence_length, data):
        x, y = [], []
        data_len = data.shape[0]
        for i in range(sequence_length, data_len - nfut + 1):
            x.append(data[i-sequence_length:i,:]) #contains sequence_length values 0-sequence_length * columsn
            y.append(data[i + nfut - 1, index_Close]) #contains the prediction values for validation,  for single-step prediction

        # Convert the x and y to numpy arrays
        x = np.array(x)
        y = np.array(y)
        return x, y

    # Generate training data and test data
    x_train, y_train = partition_dataset(sequence_length, train_data)
    x_test, y_test = partition_dataset(sequence_length, test_data)
    # AmiPy.Print(str(train_data.shape) +'\n')
    # AmiPy.Print(str(test_data.shape) +'\n')

    # Configure the neural network model
    model = Sequential()

    # Model with n_neurons = inputshape Timestamps, each with x_train.shape[2] variables
    # AmiPy.Print(str(x_train.shape[0]) +'\n') # total length of training data
    # AmiPy.Print(str(x_train.shape[1]) +'\n') # sequence length
    # AmiPy.Print(str(x_train.shape[2]) +'\n') # number of features
    n_neurons = x_train.shape[1] * x_train.shape[2]
    #AmiPy.Print(str(n_neurons) +'\n')
    model.add(LSTM(n_neurons, return_sequences=True, input_shape=(x_train.shape[1], x_train.shape[2])))
    #model.add(Dropout(0.2))
    model.add(LSTM(n_neurons, return_sequences=True))
    #model.add(Dropout(0.2))
    #model.add(LSTM(n_neurons, return_sequences=True))
    #model.add(Dropout(0.2))
    model.add(LSTM(n_neurons))
    #model.add(Dropout(0.2))
    #model.add(Dense(5))
    #model.add(Dense(25, activation="sigmoid"))
    model.add(Dense(1))

    # Compile the model
    model.compile(optimizer='adam', loss='mse')

    # Training the model
    epochs = 100
    batch_size = 32
    early_stop = EarlyStopping(monitor='loss', patience=5, verbose=0)
    history = model.fit(x_train, y_train,
                        batch_size=batch_size,
                        epochs=epochs,
                        validation_data=(x_test, y_test),
                        callbacks = [early_stop],
                        verbose=0
                       )

    # Get the predicted values
    y_pred_scaled = model.predict(x_test)

    # Unscale the predicted values
    y_pred = scaler_pred.inverse_transform(y_pred_scaled)
    y_test_unscaled = scaler_pred.inverse_transform(y_test.reshape(-1, 1))
    # AmiPy.Print(str(len(y_pred)) +'\n')

    '''
    plt.plot(y_pred, 'gp-',)
    plt.plot(y_test_unscaled,'bo-' )
    plt.show()
    '''

    # store prediction
    offset1 = df1.index[0]
    # AmiPy.Print(str(train_data_len + offset1) +'\n')
    # AmiPy.Print(str(df1['Predict'].size + offset1 - nfut) +'\n')
    df1.at[train_data_len + offset1:df1['Predict'].size + offset1 - nfut,'Predict'] = y_pred
    df['Predict'].loc[mask] = df1['Predict']
    # save the model to disk
    model.save('myModel.h5')

def calculateForecastUsingPython():

    scaler = load('scaler.joblib')
    scaler_pred = load('scaler_pred.joblib')
    saved_model = keras.saving.load_model('myModel.h5')
    # FEATURES = getListWithFeatures()
    FEATURES = load('FEATURES.joblib')
    offset1 = df1.index[0]

    df1_temp = df1[-sequence_length:]
    new_df1 = df1_temp.filter(FEATURES)

    # Get the last N day closing price values and scale the data to be values between 0 and 1
    last_N_days = new_df1[-sequence_length:].values
    last_N_days_scaled = scaler.transform(last_N_days)

    # Create an empty list and Append past N days
    X_test_new = []
    X_test_new.append(last_N_days_scaled)

    # Convert the X_test data set to a numpy array and reshape the data
    pred_price_scaled = saved_model.predict(np.array(X_test_new))
    pred_price_unscaled = scaler_pred.inverse_transform(pred_price_scaled.reshape(-1, 1))

    # Print last price and predicted price for the next day
    predicted_price = pred_price_unscaled.ravel()[0]

    sz = df1['Forecast'].size + offset1
    df1.loc[sz-1,'Forecast'] = predicted_price
    df['Forecast'].loc[mask] = df1['Forecast']

def getPredictionFromPython():
    return df['Predict'].to_numpy()

def getForecastFromPython():
    return df['Forecast'].to_numpy()