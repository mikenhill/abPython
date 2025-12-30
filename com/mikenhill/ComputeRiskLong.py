from datetime import datetime
import math
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pandas_datareader import data as pdr
import random 
from scipy import stats
import time
import warnings
import yfinance as yfin


warnings.simplefilter(action='ignore', category=FutureWarning)

yfin.pdr_override()

accuracy_tolerance = 0.005;

issue = "spy";
start_date = "2017-01-01"
end_date = "2022-06-01"
df = pdr.get_data_yahoo("SPY", start=start_date, end=end_date)

hold_days = 5;  # Param("Hold Days", 5, 1, 20, 1);
system_accuracy = 0.63;  # Param("System Accuracy", 0.75, 0, 1, 0.01);
DD95_limit = 0.2;  # Param("95 percentile DrawDown limit", 0.20, 0, 1, 0.01);
initial_equity = 100000;  # Param("Initial Equity", 100000, 10000, 1000000, 10000);
fraction = 0.4;
forecast_horizon = 1362;  # Param("Forecast Horizon (trading days)", 504, 25, 1500, 1);
number_forecasts = 300;  # Param("Number of simulated forecasts", 10, 1, 1000, 1);

print("New simulation run  Testing profit potential for Long positions");
print("Issue: " + issue);
print("Dates: " + start_date);
print("to: " + end_date);
# print("Hold Days: " + hold_days);
# print("System Accuracy: " + system_accuracy);
# print("DD 95 limit: " + DD95_limit);
# print("Forecast Horizon: " + forecast_horizon);
# print("Number Forecasts: " + number_forecasts);
# print("Initial Equity: " + initial_equity);

nrows = df.shape[0];

print ("Number Rows " + str(nrows))

qtC = df.Close

number_trades = int(forecast_horizon / hold_days)
number_days = int(number_trades * hold_days)

print("Number Days: " + str(number_days));
print("Number Trades: " + str(number_trades));

al = int(number_days + 1)
account_balance = np.zeros(al)

pltx = np.zeros(al)
plty = np.zeros(al)

max_IT_DD = np.zeros(al)  # Maximum Intra-Trade drawdown
max_IT_Eq = np.zeros(al)  # Maximum Intra-Trade equity

FC_max_IT_DD = np.zeros(number_forecasts)  # Max intra-trade drawdown
FC_tr_eq = np.zeros(number_forecasts)  # Trade equity (TWR)

gainer = np.zeros(nrows)
loser = np.zeros(nrows)

i_gainer = 0
i_loser = 0

for i in range(0, nrows - hold_days):
    if(qtC[i + hold_days] > qtC[i]):
        gainer[i_gainer] = i;
        i_gainer = i_gainer + 1;    
    else:
        loser[i_loser] = i;
        i_loser = i_loser + 1;

number_gainers = i_gainer;
number_losers = i_loser;

print("Number Gainers: " + str(number_gainers));
print("Number Losers: " + str(number_losers));

# ////////////////////////////////////////////////////
# //  Solve for fraction
fraction = 1.00
done = False

while not done:
    done = True
    # print "Using fraction: %.3f " % fraction
    # ////////////////////////////////////////////////
    # //  Beginning a new forecast run
    for i_forecast in range(number_forecasts):
        # Initialize for trade sequence
        i_day = 0;  # i_day counts to end of forecast
        # Daily arrays, so running history can be plotted
        # Starting account balance
        account_balance[0] = initial_equity
        # Maximum intra-trade equity
        max_IT_Eq[0] = account_balance[0]
        max_IT_DD[0] = 0
        
        # for each trade
        for i_trade in range (0, int(number_trades)):
            # Select the trade and retrieve its index
            # into the price array
            # gainer or loser?
            # Uniform for win/loss
            gainer_loser_random = np.random.random()
            # pick a trade accordingly
            # for long positions, test is "<"
            # for short positions, test is ">"
            if gainer_loser_random < system_accuracy:
            # choose a gaining trade
                gainer_index = int(np.random.randint(0, number_gainers))
                entry_index = int(gainer[gainer_index])
            else:
            # choose a losing trade
                loser_index = int(np.random.randint(0, number_losers))
                entry_index = int(loser[loser_index])
            
            # Process the trade, day by day
            for i_day_in_trade in range(0, hold_days + 1):
                if i_day_in_trade == 0:
                    buy_price = qtC[entry_index]
                    number_shares = (account_balance[i_day] * fraction) / buy_price
                    share_dollars = number_shares * buy_price
                    cash = account_balance[i_day] - share_dollars
                
                else:
                
                    i_day = i_day + 1
                    j = entry_index + i_day_in_trade
                    profit = number_shares * (qtC[j] - buy_price)
                    MTM_equity = cash + share_dollars + profit
                    IT_DD = (max_IT_Eq[i_day - 1] - MTM_equity) / max_IT_Eq[i_day - 1]
                    max_IT_DD[i_day] = max(max_IT_DD[i_day - 1], IT_DD)
                    max_IT_Eq[i_day] = max(max_IT_Eq[i_day - 1], MTM_equity)
                    account_balance[i_day] = MTM_equity;
                
                if i_day_in_trade == hold_days:
                
                    sell_price = qtC[j]
                    if i_day >= number_days:
                    
                        FC_max_IT_DD[i_forecast] = max_IT_DD[i_day]
                        FC_tr_eq[i_forecast] = MTM_equity
    
    # sorted_FC_max_IT_DD = Sort(FC_max_IT_DD, 0, number_forecasts);
    DD_95 = stats.scoreatpercentile(FC_max_IT_DD, 95)
    print("DD95: " + str(DD_95));
    
    if (abs(DD95_limit - DD_95) < accuracy_tolerance):
    
        done = True;
    
    else:
    
        fraction = (fraction * DD95_limit) / DD_95
        done = False
    
# Report
IT_DD_95 = stats.scoreatpercentile(FC_max_IT_DD, 95)
print("DD95: " + str(IT_DD_95));

years_in_forecast = forecast_horizon / 252.0;

TWR_25 = stats.scoreatpercentile(FC_tr_eq, 25)
CAR_25 = 100 * (((TWR_25 / initial_equity) ** (1.0 / years_in_forecast)) - 1.0);

TWR_50 = stats.scoreatpercentile(FC_tr_eq, 50)
CAR_50 = 100 * (((TWR_50 / initial_equity) ** (1.0 / years_in_forecast)) - 1.0);

TWR_75 = stats.scoreatpercentile(FC_tr_eq, 75)
CAR_75 = 100 * (((TWR_75 / initial_equity) ** (1.0 / years_in_forecast)) - 1.0);

print ("CAR25: %.2f " % CAR_25)
print ("CAR50: %.2f " % CAR_50)
print ("CAR75: %.2f " % CAR_75)
print ("safe-f: %.2f " % fraction)
# for i in range(al):
#     pltx[i]=1
#     plty[i]=max_IT_DD[i]
# plt.plot(pltx)
