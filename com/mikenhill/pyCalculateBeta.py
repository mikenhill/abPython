import numpy as np


def calculate_betas(stock_prices, benchmark_prices):
    """
    Calculates beta(s) for one or more stocks against a benchmark (e.g., SPY)
    and returns a constant array (horizontal line) matching the input size.

    Parameters:
        stock_prices: 1D array-like (single stock closing prices) or
                      2D array-like (time x stocks closing prices).
                      Prices must be in chronological order (oldest first).
        benchmark_prices: 1D array-like (benchmark closing prices, same length
                          and aligned dates as stock_prices).

    Returns:
        Array of same shape as stock_prices:
        - If stock_prices is 1D (n_time,), returns 1D array (n_time,) with constant beta.
        - If stock_prices is 2D (n_time, n_stocks), returns 2D array with each column constant beta.
        Beta rounded to 3 decimals; NaN if insufficient data or zero variance.

    Notes:
        - Uses all provided data points to compute a single beta per stock/column.
        - Output size matches input to avoid AmiBroker "size of AFL array" errors.
        - Assumes clean data (positive prices, no missing values).
    """
    stock_prices = np.asarray(stock_prices, dtype=float)
    benchmark_prices = np.asarray(benchmark_prices, dtype=float)

    # Validate inputs
    if benchmark_prices.ndim != 1:
        raise ValueError("benchmark_prices must be 1D.")

    if stock_prices.shape[0] != benchmark_prices.shape[0]:
        raise ValueError("stock_prices and benchmark_prices must have the same length (number of bars).")

    n_time = stock_prices.shape[0]
    if n_time < 2:
        # Return array of NaN matching shape
        return np.full_like(stock_prices, np.nan)

    # Handle 1D vs 2D stock_prices uniformly
    if stock_prices.ndim == 1:
        stock_prices = stock_prices.reshape(-1, 1)
        is_single = True
    elif stock_prices.ndim == 2:
        is_single = False
    else:
        raise ValueError("stock_prices must be 1D (single stock) or 2D (multiple stocks).")

    n_stocks = stock_prices.shape[1]

    # Simple returns (n_time-1 returns)
    stock_returns = np.diff(stock_prices, axis=0) / stock_prices[:-1]
    bench_returns = np.diff(benchmark_prices) / benchmark_prices[:-1]

    n_returns = len(bench_returns)
    if n_returns < 2:
        betas = np.full(n_stocks, np.nan)
    else:
        # Vectorized covariance and variance (population - ratio same as sample for large n)
        mean_stock = np.mean(stock_returns, axis=0)
        mean_bench = np.mean(bench_returns)

        covs = np.mean(stock_returns * bench_returns[:, np.newaxis], axis=0) - mean_stock * mean_bench
        var_bench = np.mean(bench_returns ** 2) - mean_bench ** 2

        if var_bench == 0:
            betas = np.full(n_stocks, np.nan)
        else:
            betas = covs / var_bench

        betas = np.round(betas, 3)

    # Broadcast constant beta(s) to full time length
    out = np.repeat(betas[np.newaxis, :], n_time, axis=0)

    # If input was 1D, return 1D
    if is_single:
        out = out[:, 0]

    return out


# Example / test (comment out or remove when using in AmiBroker)
if __name__ == "__main__":
    np.random.seed(42)
    time_steps = 1000
    benchmark = np.cumprod(1 + np.random.normal(0.0004, 0.01, time_steps)) * 100

    stock1 = np.cumprod(1 + np.random.normal(0.0005, 0.015, time_steps)) * 100
    stock2 = np.cumprod(1 + np.random.normal(0.0003, 0.008, time_steps)) * 100

    # Single stock
    beta_single = calculate_betas(stock1, benchmark)
    print("Single stock beta (constant array, first/last values):", beta_single[0], beta_single[-1])
    print("Shape:", beta_single.shape)

    # Multiple stocks
    stocks_2d = np.column_stack((stock1, stock2))
    betas_multi = calculate_betas(stocks_2d, benchmark)
    print("Multi betas (column constants):", betas_multi[0], betas_multi[-1])
    print("Shape:", betas_multi.shape)