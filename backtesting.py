from fredapi import Fred
from stockdex import Ticker
import pandas as pd
import numpy as np
from numba import njit
from datetime import datetime
import pytz

from itertools import product
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

# Set up FRED API Key (replace 'YOUR_FRED_API_KEY' with your actual key)
FRED_API_KEY = 'f1d40b27af448b3dd9e7612144d60b6a'
fred = Fred(api_key=FRED_API_KEY)

def get_historical_stock_price(ticker, year_range='15y', data_granularity='1d'):
    ticker_data = Ticker(ticker=ticker)
    df = ticker_data.yahoo_api_price(range=year_range, dataGranularity=data_granularity)
    df['date'] = pd.to_datetime(df['timestamp'].dt.date)

    return df

def retrieve_from_FRED(series_name, name, index_to_match):
    # 10y
    df = fred.get_series(series_name)
    df.index = pd.to_datetime(df.index)
    df.name = name
    df = df[df.index.isin(index_to_match)]

    return df


"Assumption: US Stock Exchange"
"Assumption: NO fractional shares"
class IBKR_Commission:
    def get_fee(self, stock, quantity, price):
        ...
class IBKR_Commission_Tiered(IBKR_Commission):
    def get_fee(self, stock, quantity, price):
        fee_per_share = 0.0035
        if 3_000_000 >= quantity > 300_000:
            fee_per_share = 0.0020
        elif 20_000_000 >= quantity > 3_000_000:
            fee_per_share = 0.0015
        elif 100_000_000 >= quantity > 20_000_000:
            fee_per_share = 0.0010
        else:
            fee_per_share = 0.0005

        min_per_order = 0.35
        max_per_order = 0.01 * quantity * price

        commission = fee_per_share * quantity
        commission = max(commission, min_per_order)
        commission = min(commission, max_per_order)

        return commission
        
            
class IBKR_Commission_Fixed(IBKR_Commission):
    def get_fee(self, stock, quantity, price):
        fee_per_share = 0.005

        min_per_order = 1
        max_per_order = 0.01 * quantity * price

        commission = fee_per_share * quantity
        commission = max(commission, min_per_order)
        commission = min(commission, max_per_order)

        return commission

class Free(IBKR_Commission):
    def get_fee(self, stock, quantity, price):
        return 0


def backtest_with_commission(df, n, buy_signal, sell_signal, commission_model):
    """
    Backtest a strategy where we buy `n` shares on a bullish regime (1) 
    and sell all holdings on a bearish regime (0), incorporating IBKR commissions.

    Parameters:
        df (pd.DataFrame): Must contain 'close' and 'Regime' columns.
        n (int): Number of shares to buy each time a buy signal is triggered.
        commission_model (IBKR_Commission): Either IBKR_Commission_Tiered() or IBKR_Commission_Fixed().

    Returns:
        pd.Series: Cumulative returns including commissions.
    """
    # df = df.copy()

    position = 0  # Number of shares held
    cash = 100000  # Cash balance
    equity_curve = [1]  # Start with 1 as base capital
    
    for i in range(1, len(df)):
        price = df.loc[df.index[i], 'close']

        if buy_signal.iloc[i] > 0:  # Buy n shares
            # cost = n * price
            # fee = commission_model.get_fee('Stock', n, price)
            # cash -= cost + fee
            # cash -= cost
            position += cash / price
            cash = -commission_model.get_fee('Stock', position, price)

        elif sell_signal.iloc[i] > 0 and position > 0:  # Sell all shares
            proceeds = position * price
            fee = commission_model.get_fee('Stock', position, price)
            cash += proceeds - fee
            position = 0

        portfolio_value = cash + (position * price)
        # print(portfolio_value)
        equity_curve.append(portfolio_value / 100000)  # Normalize to start at 1

    return pd.Series(equity_curve, index=df.index)

def calc_stats_exact(returns: pd.Series, risk_free_rate=0.02, periods_within_year=252, verbose=True):
    """
    Calculate and print key performance metrics for a backtested strategy.

    :param returns: A Pandas Series of strategy daily returns - in terms of (0.02, 0.03, ...).
    :param risk_free_rate: The annual risk-free rate (default 2%).
    :param trading_days: Number of trading days in a year (default 252).
    """
    # Cumulative Returns
    cumulative_returns = (1 + returns).cumprod()
    
    # CAGR (Compound Annual Growth Rate)
    total_return = cumulative_returns.iloc[-1]
    years = len(returns) / periods_within_year
    cagr = total_return ** (1 / years) - 1 if total_return > 0 else np.nan

    # Sharpe Ratio
    excess_returns = returns - (risk_free_rate / periods_within_year)
    sharpe_ratio = np.mean(excess_returns) / np.std(returns) * np.sqrt(periods_within_year) if np.std(returns) > 0 else np.nan

    # Max Drawdown
    peak = cumulative_returns.cummax()
    drawdown = (cumulative_returns - peak) / peak
    max_drawdown = drawdown.min()

    # Calmar Ratio
    calmar_ratio = cagr / abs(max_drawdown) if max_drawdown < 0 else np.nan

    # Win Rate
    win_rate = (returns > 0).sum() / len(returns)

    # Profit Factor (Total gains / Total losses)
    total_gains = returns[returns > 0].sum()
    total_losses = abs(returns[returns < 0].sum())
    profit_factor = total_gains / total_losses if total_losses > 0 else np.nan

    # Average Trade Return
    avg_trade_return = returns.mean()

    if verbose:
    # Print Statistics
        print(f"CAGR: {cagr:.2%}")
        print(f"Sharpe Ratio: {sharpe_ratio:.2f}")
        print(f"Max Drawdown: {max_drawdown:.2%}")
        print(f"Calmar Ratio: {calmar_ratio:.2f}")
        print(f"Win Rate: {win_rate:.2%}")
        print(f"Profit Factor: {profit_factor:.2f}")
        print(f"Average Trade Return: {avg_trade_return:.4%}")

    return cagr, sharpe_ratio, max_drawdown, win_rate, profit_factor, avg_trade_return

def calc_stats(returns: pd.Series, risk_free_rate=0.02, periods_within_year=252, verbose=True):
    """
    Calculate and print key performance metrics for a backtested strategy.

    :param returns: A Pandas Series of strategy daily returns - in terms of (0.02, 0.03, ...).
    :param risk_free_rate: The annual risk-free rate (default 2%).
    :param trading_days: Number of trading days in a year (default 252).
    """
    # Cumulative Returns
    cumulative_returns = (1 + returns).cumprod()
    
    # CAGR (Compound Annual Growth Rate)
    total_return = cumulative_returns.iloc[-1]
    years = len(returns) / periods_within_year
    cagr = total_return ** (1 / years) - 1 if total_return > 0 else np.nan

    # Sharpe Ratio
    excess_returns = returns - (risk_free_rate / periods_within_year)
    sharpe_ratio = np.mean(excess_returns) / np.std(returns) * np.sqrt(periods_within_year) if np.std(returns) > 0 else np.nan

    # Max Drawdown
    peak = cumulative_returns.cummax()
    drawdown = (cumulative_returns - peak) / peak
    max_drawdown = drawdown.min()

    # Calmar Ratio
    calmar_ratio = cagr / abs(max_drawdown) if max_drawdown < 0 else np.nan

    # Win Rate
    win_rate = (returns > 0).sum() / len(returns)

    # Profit Factor (Total gains / Total losses)
    total_gains = returns[returns > 0].sum()
    total_losses = abs(returns[returns < 0].sum())
    profit_factor = total_gains / total_losses if total_losses > 0 else np.nan

    # Average Trade Return
    avg_trade_return = returns.mean()

    if verbose:
    # Print Statistics
        print(f"CAGR: {cagr:.2%}")
        print(f"Sharpe Ratio: {sharpe_ratio:.2f}")
        print(f"Max Drawdown: {max_drawdown:.2%}")
        print(f"Calmar Ratio: {calmar_ratio:.2f}")
        print(f"Win Rate: {win_rate:.2%}")
        print(f"Profit Factor: {profit_factor:.2f}")
        print(f"Average Trade Return: {avg_trade_return:.4%}")

    return cagr, sharpe_ratio, max_drawdown, win_rate, profit_factor, avg_trade_return



def calc_technical_indicators(df, indicators_params):
    """
    Computes selected technical indicators and generates buy/sell signals for each.

    :param df: Pandas DataFrame with 'close', 'high', 'low', 'volume' columns.
    :param indicators_params: Dict with indicator names as keys and parameter values as values.
    :return: DataFrame with indicators and signals.
    """
    df = df.copy()

    for indicator, params in indicators_params.items():
        if indicator == "SMA":
            period = params.get("period", 20)
            df[f"SMA_{period}"] = df["open"].rolling(window=period).mean()
            df["SMA_buy_signal"] = np.where(df["open"] > df[f"SMA_{period}"], 1, 0)
            df["SMA_sell_signal"] = np.where(df["open"] < df[f"SMA_{period}"], 1, 0)

        elif indicator == "EMA":
            period = params.get("period", 20)
            df[f"EMA_{period}"] = df["open"].ewm(span=period, adjust=False).mean()
            df["EMA_buy_signal"] = np.where(df["open"] > df[f"EMA_{period}"], 1, 0)
            df["EMA_sell_signal"] = np.where(df["open"] < df[f"EMA_{period}"], 1, 0)

        elif indicator == "EMA_filtered":
            period = params.get("period", 20)
            start_hour = params.get("start_hour", 9)
            start_minute = params.get("start_minute", 30)
            end_hour = params.get("end_hour", 16)
            end_minute = params.get("end_minute", 00)
            
            start_time = df['time'].dt.time >= pd.Timestamp(f"{start_hour}:{start_minute}").time()
            end_time = df['time'].dt.time <= pd.Timestamp(f"{end_hour}:{end_minute}").time()

            df_filtered = df.loc[start_time & end_time].copy()
            df_filtered[f'EMA_{period}'] = df_filtered['open'].ewm(span=period, adjust=False).mean()
            df_filtered['EMA_filtered_buy_signal'] = np.where(df_filtered["open"] > df_filtered[f"EMA_{period}"], 1, 0)
            df_filtered['EMA_filtered_sell_signal'] = np.where(df_filtered["open"] < df_filtered[f"EMA_{period}"], 1, 0)

            if 'EMA_filtered_buy_signal' in df.columns:
                df.drop(['EMA_filtered_buy_signal', 'EMA_filtered_sell_signal', f'EMA_{period}'], axis=1, inplace=True)
                
            df = df.merge(df_filtered[['EMA_filtered_buy_signal', 'EMA_filtered_sell_signal', f'EMA_{period}', 'time']], left_on='time', right_on='time', how='left')
            df['EMA_signal'] = df[f'EMA_{period}'].ffill()
            df['EMA_filtered_buy_signal'] = df['EMA_filtered_buy_signal'].fillna(0)
            df['EMA_filtered_sell_signal'] = df['EMA_filtered_sell_signal'].fillna(0)

        elif indicator == "EMA_daily":
            period = params.get("period", 20)

            df[f'EMA_daily_{period}'] = df.groupby("date")["open"].transform(lambda x: x.ewm(span=period, adjust=False).mean())
            df['EMA_daily_buy_signal'] = np.where(df["open"] > df[f"EMA_daily_{period}"], 1, 0)
            df['EMA_daily_sell_signal'] = np.where(df["open"] < df[f"EMA_daily_{period}"], 1, 0)

        elif indicator == "EMA_cross":
            short_period = params.get("short_period", 9)
            long_period = params.get("long_period", 26)
            df[f"EMA_short_{short_period}"] = df["open"].ewm(span=short_period, adjust=False).mean()
            df[f"EMA_long_{long_period}"] = df["open"].ewm(span=long_period, adjust=False).mean()
            df["EMA_cross_buy_signal"] = np.where(df[f"EMA_short_{short_period}"] > df[f"EMA_long_{long_period}"], 1, 0)
            df["EMA_cross_sell_signal"] = np.where(df[f"EMA_short_{short_period}"] <= df[f"EMA_long_{long_period}"], 1, 0)
            # df["EMA_sell_signal"] = np.where(df["open"] < df[f"EMA_{period}"], 1, 0)

        elif indicator == "RSI":
            period = params.get("period", 14)
            overbought = params.get("overbought", 70)
            oversold = params.get("oversold", 30)
            
            delta = df["open"].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
            rs = gain / loss
            df[f"RSI_{period}"] = 100 - (100 / (1 + rs))
            
            df["RSI_buy_signal"] = np.where(df[f"RSI_{period}"] < oversold, 1, 0)
            df["RSI_sell_signal"] = np.where(df[f"RSI_{period}"] > overbought, 1, 0)

        elif indicator == "MACD":
            short_period = params.get("short_period", 12)
            long_period = params.get("long_period", 26)
            signal_period = params.get("signal_period", 9)
            
            df["MACD"] = df["open"].ewm(span=short_period, adjust=False).mean() - df["open"].ewm(span=long_period, adjust=False).mean()
            df[f"MACD_Signal_{signal_period}"] = df["MACD"].ewm(span=signal_period, adjust=False).mean()

            df["MACD_buy_signal"] = np.where(df["MACD"] > df[f"MACD_Signal_{signal_period}"], 1, 0)
            df["MACD_sell_signal"] = np.where(df["MACD"] < df[f"MACD_Signal_{signal_period}"], 1, 0)

    return df

def optimize_technical_parameters(df, indicator, param_grid):
    """
    Optimizes technical indicator parameters using a given strategy performance function.

    :param df: Pandas DataFrame with price data.
    :param indicator: The technical indicator to optimize.
    :param param_grid: Dictionary of parameter ranges to test.
    :param stats_func: Function to compute strategy statistics.
    :return: Best parameter combination based on the selected statistic.
    """
    best_params = None
    best_stat = float("-inf")

    param_combinations = list(product(*param_grid.values()))

    for params in param_combinations:
        # Map parameters to dictionary
        param_dict = dict(zip(param_grid.keys(), params))

        # Compute indicators & signals for current parameters
        df_indicators = calc_technical_indicators(df, {indicator: param_dict})

        # Generate strategy returns based on buy/sell signals
        commission_model = IBKR_Commission_Tiered()
        df_indicators["Returns"] = backtest_with_commission(df, n=100000, buy_signal=df_indicators[f'{indicator}_buy_signal'], sell_signal = df_indicators[f'{indicator}_sell_signal'], commission_model=commission_model)

        # Compute performance statistic
        stats = calc_stats(df_indicators["Returns"].pct_change(), periods_within_year=78*252, verbose=False)

        # Store best parameters
        if stats[1] > best_stat:
            best_stat = stats[1]
            best_params = param_dict

    print(f"Best {indicator} Parameters: {best_params}, Best Stat Value: {best_stat:.2f}")
    return best_params

def train_xgb_on_indicators(df, indicators_params, indicators_to_include=None, target_period=1):
    # Select only the features corresponding to the indicators that the user wants to include
    if indicators_to_include is None:
        indicators_to_include = ["SMA", "EMA", "RSI", "MACD"]  # Default to all indicators

    # Features for XGBoost model (technical indicators and their signals)
    feature_columns = []
    for indicator in indicators_params:
        if indicator == "SMA":
            period = indicators_params.get("SMA", {}).get("period", 20)
            feature_columns.extend([f"SMA_{period}", "SMA_buy_signal", "SMA_sell_signal"])
        elif indicator == "EMA":
            period = indicators_params.get("EMA", {}).get("period", 20)
            feature_columns.extend([f"EMA_{period}", "EMA_buy_signal", "EMA_sell_signal"])
        elif indicator == "RSI":
            period = indicators_params.get("RSI", {}).get("period", 14)
            feature_columns.extend([f"RSI_{period}", "RSI_buy_signal", "RSI_sell_signal"])
        elif indicator == "MACD":
            signal_period = indicators_params.get("MACD", {}).get("signal_period", 9)
            feature_columns.extend([f"MACD", f"MACD_Signal_{signal_period}", "MACD_buy_signal", "MACD_sell_signal"])

    X = df[feature_columns].iloc[:-1, :]
    # Calculate the target variable: future returns
    df['future_return'] = df['open'].shift(-target_period) / df['open'] - 1
    y = df['future_return'].iloc[:-1]

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.7, shuffle=False)

    # Train XGBoost model
    model = xgb.XGBRegressor(objective='reg:squarederror', n_estimators=300, max_depth=2)
    model.fit(X_train, y_train)

    # Predict returns
    predicted_return = model.predict(X)
    predicted_return = np.append(predicted_return, model.predict(df[feature_columns].iloc[-1, :].values.reshape(1,len(feature_columns))))
    df['predicted_return'] = predicted_return
    df['XGB_buy_signal'] = df['predicted_return'] > 0
    df['XGB_sell_signal'] = df['predicted_return'] < 0

    # Calculate and print the performance (optional)
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    print(f"RMSE on test data: {rmse}")

    return model, df

def limit_trades_between(df: pd.DataFrame, indicator_name: str, time_column: str, 
                         start_hour: int = 9, start_minute: int = 30, 
                         end_hour: int = 16, end_minute: int = 0) -> pd.DataFrame:
    """
    Limits trade signals between the specified time range.
    
    Args:
        df (pd.DataFrame): DataFrame containing trade signals.
        indicator_name (str): Prefix for buy/sell signals.
        time_column (str): Column containing timestamps.
        start_hour (int, optional): Start hour (default 9).
        start_minute (int, optional): Start minute (default 30).
        end_hour (int, optional): End hour (default 16).
        end_minute (int, optional): End minute (default 0).

    Returns:
        pd.DataFrame: DataFrame with signals limited to the given time range.
    """
    df = df.copy()  # Avoid modifying the original DataFrame
    
    # Convert time_column to datetime if it isn't already
    df[time_column] = pd.to_datetime(df[time_column])

    # Define the start and end time filters
    start_time = df[time_column].dt.time >= pd.Timestamp(f"{start_hour}:{start_minute}").time()
    end_time = df[time_column].dt.time <= pd.Timestamp(f"{end_hour}:{end_minute}").time()

    # Apply the time filters to the buy and sell signals
    within_time_range = start_time & end_time
    df[f'{indicator_name}_buy_signal'] *= within_time_range.astype(int)
    df[f'{indicator_name}_sell_signal'] *= within_time_range.astype(int)

    return df

def backtest_with_kelly(df, initial_capital=10000, risk_free_rate=0.02):
    """
    Backtests a strategy using the Kelly Criterion for position sizing.

    :param df: DataFrame with 'buy_signal', 'sell_signal', and 'close' price.
    :param initial_capital: Starting capital for the strategy.
    :param risk_free_rate: Annual risk-free rate for Sharpe ratio calculation.
    :return: DataFrame with portfolio values and performance metrics.
    """
    df = df.copy()
    capital = initial_capital
    position = 0
    returns = []
    trade_pnls = []  # Stores PnLs to calculate Kelly fraction
    capital_over_time = []

    last_bought = None
    avg_holding_time = []
    kellys = []

    for i in range(len(df) - 1):
        price = df.loc[df.index[i], "close"]

        # Buy logic
        if df.loc[df.index[i], "buy_signal"] == 1 and position == 0:
            if len(trade_pnls) >= 10:  # Require some trade history for Kelly
                wins = [pnl for pnl in trade_pnls if pnl > 0]
                losses = [pnl for pnl in trade_pnls if pnl > 0]

                W = len(wins) / len(trade_pnls) if trade_pnls else 0
                L = len(loss) / len(trade_pnls) if trade_pnls else 0
                avg_gain = np.mean(wins) if wins else 0 - 1
                avg_loss = 1 - np.mean(losses) if losses else 0

                kelly_fraction = W / avg_loss - L / avg_gain
            else:
                kelly_fraction = 1  # Default 10% allocation if not enough history

            kellys.append(kelly_fraction)
            last_bought = df.loc[df.index[i], "time"]
            capital -= capital * kelly_fraction
            allocation = capital * kelly_fraction
            position = allocation / price

        # Sell logic
        elif df.loc[df.index[i], "sell_signal"] == 1 and position > 0:
            exit_price = df.loc[df.index[i], "close"]
            pnl = (exit_price - price) * position
            trade_pnls.append(pnl)  # Store actual PnL values
            avg_holding_time.append(df.loc[df.index[i], "time"] - last_bought)
            capital += pnl  # Update capital
            position = 0  # Reset position

        capital_over_time.append(capital + position * price)

    # Compute performance metrics
    df["capital"] = pd.Series(capital_over_time)
    df["returns"] = df["capital"].pct_change()
    df["cumulative_returns"] = (1 + df["returns"].fillna(0)).cumprod()

    # sharpe_ratio = (df["returns"].mean() - risk_free_rate / 252) / df["returns"].std() * np.sqrt(252)

    return df


TRADE_DTYPE = np.dtype([
    ('entry_time', np.int32),
    ('exit_time', np.int32),
    ('ticker_idx', np.int32),
    ('qty', np.float64),
    ('entry_price', np.float64),
    ('exit_price', np.float64),
    ('pnl', np.float64),
    ('direction', np.int8),  # 1 for long, -1 for short
])

@njit
def simulate_strategy(ohlcv, buy, close_buy, sell, close_sell, commissions, position_size):
    T, S = ohlcv.shape[0], ohlcv.shape[1]
    portfolio_value = np.zeros(T)
    cash = 100000.0
    positions = np.zeros((S,), dtype=np.float64)
    entry_prices = np.zeros((S,), dtype=np.float64)
    entry_times = np.full((S,), -1, dtype=np.int32)
    directions = np.zeros((S,), dtype=np.int8)  # 1 for long, -1 for short, 0 for none

    max_trades = T * S
    trades = np.empty(max_trades, dtype=TRADE_DTYPE)
    trade_count = 0

    for t in range(T):
        for s in range(S):
            close_price = ohlcv[t, s, 4]
            commission = commissions[t, s]

            # Close positions
            if positions[s] > 0 and close_buy[t, s]:
                proceeds = positions[s] * close_price - commission
                cash += proceeds
                pnl = (close_price - entry_prices[s]) * positions[s] - commission
                # trades[trade_count] = (entry_times[s], t, s, positions[s],
                #                        entry_prices[s], close_price, pnl, 1)
                trade = trades[trade_count]
                trade['entry_time'] = entry_times[s]
                trade['exit_time'] = ohlcv[t, s, 0]
                trade['ticker_idx'] = s
                trade['qty'] = positions[s]
                trade['entry_price'] = entry_prices[s]
                trade['exit_price'] = close_price
                trade['pnl'] = pnl
                trade['direction'] = 1
                trade_count += 1
                positions[s] = 0
                directions[s] = 0

            elif positions[s] < 0 and close_sell[t, s]:
                proceeds = -positions[s] * close_price - commission
                cash += proceeds
                pnl = (entry_prices[s] - close_price) * -positions[s] - commission
                # trades[trade_count] = (entry_times[s], t, s, positions[s],
                #                        entry_prices[s], close_price, pnl, -1)
                trade = trades[trade_count]
                trade['entry_time'] = entry_times[s]
                trade['exit_time'] = ohlcv[t, s, 0]
                trade['ticker_idx'] = s
                trade['qty'] = positions[s]
                trade['entry_price'] = entry_prices[s]
                trade['exit_price'] = close_price
                trade['pnl'] = pnl
                trade['direction'] = -1
                trade_count += 1
                positions[s] = 0
                directions[s] = 0

            # Open long
            if buy[t, s] and positions[s] == 0:
                cost = position_size * close_price + commission
                if cash >= cost:
                    cash -= cost
                    positions[s] = position_size
                    entry_prices[s] = close_price
                    entry_times[s] = ohlcv[t, s, 0]
                    directions[s] = 1

            # Open short
            elif sell[t, s] and positions[s] == 0:
                proceeds = position_size * close_price - commission
                cash += proceeds
                positions[s] = -position_size
                entry_prices[s] = close_price
                entry_times[s] = ohlcv[t, s, 0]
                directions[s] = -1

        # Mark-to-market
        portfolio_value[t] = cash
        for s in range(S):
            if positions[s] != 0:
                portfolio_value[t] += positions[s] * ohlcv[t, s, 4]

    return portfolio_value, trades[:trade_count]

def calculate_backtest_stats(portfolio_value, trades, trading_days=252*78):
    returns = np.diff(portfolio_value) / portfolio_value[:-1]
    cumulative_return = portfolio_value[-1] / portfolio_value[0] - 1
    annualized_return = (1 + cumulative_return) ** (trading_days / len(returns)) - 1

    volatility = np.std(returns) * np.sqrt(trading_days)
    sharpe = annualized_return / volatility if volatility != 0 else 0

    downside_returns = returns[returns < 0]
    downside_std = np.std(downside_returns) * np.sqrt(trading_days) if len(downside_returns) > 0 else 0
    sortino = annualized_return / downside_std if downside_std != 0 else 0

    peak = np.maximum.accumulate(portfolio_value)
    drawdown = (portfolio_value - peak) / peak
    max_drawdown = drawdown.min()
    calmar = annualized_return / abs(max_drawdown) if max_drawdown != 0 else 0

    if len(trades) == 0:
        win_rate = avg_gain = avg_loss = profit_factor = expectancy = 0
        avg_hold_duration = 0
    else:
        pnls = np.array([trade['pnl'] for trade in trades])
        durations = np.array([(trade['exit_time'] - trade['entry_time'])/60 for trade in trades]) # in minutes
        wins = pnls[pnls > 0]
        losses = pnls[pnls < 0]
        win_rate = len(wins) / len(pnls)
        avg_gain = wins.mean() if len(wins) > 0 else 0
        avg_loss = losses.mean() if len(losses) > 0 else 0
        profit_factor = wins.sum() / -losses.sum() if len(losses) > 0 else np.inf
        expectancy = (win_rate * avg_gain) + ((1 - win_rate) * avg_loss)
        avg_hold_duration = durations.mean() # in minutes

    return {
        'cumulative_return': cumulative_return,
        'annualized_return': annualized_return,
        'volatility': volatility,
        'sharpe_ratio': sharpe,
        'sortino_ratio': sortino,
        'max_drawdown': max_drawdown,
        'calmar_ratio': calmar,
        'win_rate': win_rate,
        'avg_gain': avg_gain,
        'avg_loss': avg_loss,
        'profit_factor': profit_factor,
        'expectancy': expectancy,
        'avg_hold_duration': avg_hold_duration,
        'total_trades': len(trades)
    }


def plot_trades_interactive(ohlcv, trades, ticker_idx, ticker_name="Ticker"):
    import pandas as pd
    
    # Extract OHLCV for this ticker
    price_data = ohlcv[:, ticker_idx, :]
    T = price_data.shape[0]

    # Create a DataFrame for plotting
    df = pd.DataFrame({
        "Open": price_data[:, 1],
        "High": price_data[:, 2],
        "Low": price_data[:, 3],
        "Close": price_data[:, 4],
    })

    df["Time"] = pd.RangeIndex(start=0, stop=T)
    
    # Filter trades for this ticker
    ticker_trades = [t for t in trades if t['ticker_idx'] == ticker_idx]

    entry_markers = []
    exit_markers = []

    for t in ticker_trades:
        entry_markers.append(dict(
            x=t['entry_time'],
            y=t['entry_price'],
            symbol="triangle-up" if t['direction'] == 1 else "triangle-down",
            color="green" if t['direction'] == 1 else "red",
            text=f"Entry<br>PnL: {t['pnl']:.2f}"
        ))
        exit_markers.append(dict(
            x=t['exit_time'],
            y=t['exit_price'],
            symbol="x",
            color="blue",
            text=f"Exit<br>PnL: {t['pnl']:.2f}"
        ))

    # Start plotting
    fig = go.Figure()

    # Candlestick chart
    fig.add_trace(go.Candlestick(
        x=df["Time"],
        open=df["Open"],
        high=df["High"],
        low=df["Low"],
        close=df["Close"],
        name="Price",
        increasing_line_color='green',
        decreasing_line_color='red'
    ))

    # Add entry markers
    for marker in entry_markers:
        fig.add_trace(go.Scatter(
            x=[marker["x"]],
            y=[marker["y"]],
            mode='markers+text',
            marker=dict(symbol=marker["symbol"], color=marker["color"], size=10),
            name="Entry",
            text=[marker["text"]],
            textposition="top center"
        ))

    # Add exit markers
    for marker in exit_markers:
        fig.add_trace(go.Scatter(
            x=[marker["x"]],
            y=[marker["y"]],
            mode='markers+text',
            marker=dict(symbol=marker["symbol"], color=marker["color"], size=10),
            name="Exit",
            text=[marker["text"]],
            textposition="bottom center"
        ))

    fig.update_layout(
        title=f"Trade Entries and Exits for {ticker_name}",
        xaxis_title="Time Index",
        yaxis_title="Price",
        height=700,
        width=1000
    )

    fig.show()

def plot_portfolio_vs_prices(portfolio_value, ohlcv, ticker_indices=None, ticker_names=None):
    T, S = ohlcv.shape[0], ohlcv.shape[1]
    # time = list(range(T))
    time = [datetime.datetime.fromtimestamp(timestamp) for timestamp in ohlcv[:, 0, 0]]

    if ticker_indices is None:
        ticker_indices = list(range(min(3, S)))  # default to first 3 tickers
    if ticker_names is None:
        ticker_names = [f"Ticker {i}" for i in ticker_indices]

    fig = go.Figure()

    # Add close prices of selected tickers to left y-axis
    for i, idx in enumerate(ticker_indices):
        close_prices = ohlcv[:, idx, 4]
        fig.add_trace(go.Scatter(
            x=time,
            y=close_prices,
            mode='lines',
            name=ticker_names[i],
            yaxis='y1'
        ))

    # Add portfolio value to right y-axis
    fig.add_trace(go.Scatter(
        x=time,
        y=portfolio_value,
        mode='lines',
        name='Portfolio Value',
        line=dict(color='black', width=2, dash='dash'),
        yaxis='y2'
    ))

    fig.update_layout(
        title="Portfolio Value vs Stock Close Prices",
        xaxis=dict(title='Time Index'),
        yaxis=dict(
            title='Stock Close Price',
            side='left'
        ),
        yaxis2=dict(
            title='Portfolio Value',
            overlaying='y',
            side='right',
            showgrid=False
        ),
        legend=dict(x=0, y=1.1, orientation="h"),
        height=600,
        width=1000
    )

    fig.show()

class Strategy:
    def __init__(self, ohlcv: np.ndarray, tickers: list[str], commission_fn,
                 buy_signal_fn, close_buy_signal_fn,
                 sell_signal_fn, close_sell_signal_fn,
                 position_size: int = 100):
        """
        ohlcv: shape (T, S, 5)
        tickers: list of S tickers
        commission_fn: (ticker, quantity, price) -> commission (float)
        signal_fns: functions (t, ohlcv) -> list of indices to act on
        """
        self.ohlcv = ohlcv
        self.tickers = tickers
        self.T, self.S = ohlcv.shape[:2]
        self.commission_fn = commission_fn
        self.position_size = position_size

        # Store signal functions
        self.buy_signal_fn = buy_signal_fn
        self.close_buy_signal_fn = close_buy_signal_fn
        self.sell_signal_fn = sell_signal_fn
        self.close_sell_signal_fn = close_sell_signal_fn

        # Outputs
        self.portfolio_values = None

    def generate_signals(self):
        """Precompute signal and commission arrays for Numba loop"""
        T, S = self.T, self.S
        ohlcv = self.ohlcv
        tickers = self.tickers
        qty = self.position_size

        buy = np.zeros((T, S), dtype=np.bool_)
        close_buy = np.zeros((T, S), dtype=np.bool_)
        sell = np.zeros((T, S), dtype=np.bool_)
        close_sell = np.zeros((T, S), dtype=np.bool_)
        commissions = np.zeros((T, S), dtype=np.float64)

        for t in range(T):
            for idx in self.buy_signal_fn(t, ohlcv):
                buy[t, idx] = True
            for idx in self.close_buy_signal_fn(t, ohlcv):
                close_buy[t, idx] = True
            for idx in self.sell_signal_fn(t, ohlcv):
                sell[t, idx] = True
            for idx in self.close_sell_signal_fn(t, ohlcv):
                close_sell[t, idx] = True

            for s in range(S):
                commissions[t, s] = self.commission_fn(tickers[s], qty, ohlcv[t, s, 3])

        return buy, close_buy, sell, close_sell, commissions

    def simulate(self):
        print('Generating Signals...')
        buy, close_buy, sell, close_sell, commissions = self.generate_signals()
        print('Simulating...')
        # print(self.ohlcv, buy, close_buy, sell, close_sell, commissions, self.position_size)
        self.portfolio_values = simulate_strategy(
            self.ohlcv, buy, close_buy, sell, close_sell, commissions, self.position_size
        )
        return self.portfolio_values

    def with_(self, other: "Strategy") -> "StrategyComposition":
        return StrategyComposition(self, other)

    @staticmethod
    def combine(strategies: list, weights: list = None) -> "StrategyPortfolio":
        return StrategyPortfolio(strategies, weights)

class StrategyPortfolio:
    def __init__(self, strategies: list, weights: list = None):
        self.strategies = strategies

        n = len(strategies)
        if weights is None:
            self.weights = np.ones(n) / n
        else:
            self.weights = np.array(weights, dtype=np.float64)
            self.weights /= self.weights.sum()  # normalize to sum to 1

        self.portfolio_values = self._simulate_combined_portfolio()

    def _simulate_combined_portfolio(self):
        combined = None
        for strategy, weight in zip(self.strategies, self.weights):
            if strategy.portfolio_values is None:
                strategy.simulate()
            scaled_values = strategy.portfolio_values * weight
            if combined is None:
                combined = scaled_values
            else:
                combined += scaled_values
        return combined

    def calculate_backtest_stats(self):
        return calculate_backtest_stats(self.portfolio_values)

class StrategyComposition:
    def __init__(self, strategy_a: Strategy, strategy_b: Strategy):
        self.strategy_a = strategy_a
        self.strategy_b = strategy_b

        if strategy_a.portfolio_values is None:
            strategy_a.simulate()
        if strategy_b.portfolio_values is None:
            strategy_b.simulate()

        self.portfolio_values = strategy_a.portfolio_values + strategy_b.portfolio_values

    def calculate_backtest_stats(self):
        return calculate_backtest_stats(self.portfolio_values)
# # Example usage
# df = pd.DataFrame({
#     "close": np.random.uniform(100, 200, 100),
#     "buy_signal": np.random.choice([0, 1], 100),
#     "sell_signal": np.random.choice([0, 1], 100)
# })

# df, final_capital, sharpe = backtest_with_kelly(df)
# print(f"Final Capital: {final_capital:.2f}, Sharpe Ratio: {sharpe:.2f}")