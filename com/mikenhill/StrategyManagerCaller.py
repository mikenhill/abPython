import com.mikenhill.StrategyManager as sm
import matplotlib.pyplot as plt
import sklearn.mixture as mix
import numpy as np

start_date = "2017-01-1"
end_date = "2022-06-01"
symbol = "SPY"
strat_mgr = sm.StrategyManager(symbol, start_date, end_date)

df_strat_mgr = strat_mgr.df
df_strat_mgr.tail()

strat_df, sharpe_b, sharpe_s = strat_mgr.backtest_ma_crossover(12, 21, "long", drop_cols=["High", "Low", "Volume"])
strat_df

# Review equity curve and metrics
print("Sharpe Ratio Base Strategy Benchmark: ", sharpe_b)
print("Sharpe Ratio Base Strategy: ", sharpe_s)

fig = plt.figure(figsize = (18,10))
plt.plot(strat_df["Bench_C_Rets"])
plt.plot(strat_df["Strat_C_Rets"])
#plt.show()

# Structure Data
X_train_2 = strat_df[["Returns", "Range"]].iloc[:500] # Train Test Split here
X_test = strat_df[["Returns", "Range"]].iloc[500:1000]
X_train_2.head()
df_strat_mgr_test = strat_df.copy()
len(X_train_2)
X_test

# Fit Model
hmm_model = mix.GaussianMixture(n_components=4, covariance_type="full", n_init=100, random_state=7).fit(X_train_2)

# Predict Market Regimes
hidden_states_preds = hmm_model.predict(X_test)
hidden_states_preds[:10]
len(hidden_states_preds)
#with np.printoptions(threshold=np.inf):
#    print(hidden_states_preds)
    
# Set Favourable States - !!!!!!!!! ADJUST BASED ON HMM RESULTS AND TEST OUTCOME !!!!!!!!!!!!!!!!!!!!
favourable_states = [1]

# Write Strategy
state_signals = []
for s in hidden_states_preds:
    if s in favourable_states:
        state_signals.append(1)
    else:
        state_signals.append(0)
print("States: ", state_signals[:1000])
print("Lengh of States: ", len(state_signals))

# Replace Strategy Dataframe
df_strat_mgr_test = df_strat_mgr_test.tail(len(X_test))
df_strat_mgr_test["PSignal"] = state_signals
strat_mgr.change_df(df_strat_mgr_test)
strat_mgr.df.head()

strat_df_2, sharpe_b_2, sharpe_s_2 = strat_mgr.backtest_ma_crossover(12, 21, "long")
strat_df_2

# Review equity curve
print("Sharpe Ratio Benchmark: ", sharpe_b_2)
print("Sharpe Ratio Regime Strategy with MA Cross: ", sharpe_s_2)
print("--- ---")
print(f"Returns Benchmark: {round(strat_df_2['Bench_C_Rets'].values[-1] * 100, 2)}%")
print(f"Returns Regime Strategy with MA Cross: {round(strat_df_2['Strat_C_Rets'].values[-1] * 100, 2)}%")

fig = plt.figure(figsize = (18, 10))
plt.plot(strat_df_2["Bench_C_Rets"])
plt.plot(strat_df_2["Strat_C_Rets"])
plt.show()    