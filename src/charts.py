# import package
import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

#import pandas_ta as ta
import yfinance as yf
from matplotlib.ticker import FuncFormatter
from utils.logging import logger

def ticker_df(ticker, start, end):
    logger.info("---::",ticker,"::",start,"::",end)
    data = yf.Ticker(ticker) 
    ts = data.history(start=start, end=end)
    return pd.DataFrame(ts)


def rsi(df, start, end, periods = 14, ema = True):
    """
    Returns a pd.Series with the relative strength index.
    """

    df['Date'] = pd.to_datetime(df.index, unit='s')
    df['Date'] = df.index.astype('str')
    df[['Date_corr', 'Time']] = df['Date'].str.split(' ', expand=True)
    df.drop(['Date'], axis=1)
    df.rename(columns={"Date_corr": "Date"})
    close_delta = df['Close'].diff()
    close_delta = close_delta.dropna()
    logger.info(df.columns)
    # Make two series: one for lower closes and one for higher closes
    up = close_delta.clip(lower=0)
    down = -1 * close_delta.clip(upper=0)
    
    if ema == True:
        # Use exponential moving average
        ma_up = up.ewm(com = periods - 1, adjust=True, min_periods = periods).mean()
        ma_down = down.ewm(com = periods - 1, adjust=True, min_periods = periods).mean()
    else:
        # Use simple moving average
        ma_up = up.rolling(window = periods, adjust=False).mean()
        ma_down = down.rolling(window = periods, adjust=False).mean()
        
    rsi = ma_up / ma_down
    rsi = 100 - (100/(1 + rsi))
    rsi = rsi.dropna()
    df['RSI'] = rsi
    logger.info("-------------::",df['RSI'].min())

    return df

def moving_average(df):

    # create 200 days simple moving average column
    df['200_SMA'] = df['Close'].rolling(window=200, min_periods=1).mean()
    # create 50 days simple moving average column
    df['50_SMA'] = df['Close'].rolling(window=50, min_periods=1).mean()

    df['Date'] = pd.to_datetime(df.index, unit='s')
    df['Date'] = df.index.astype('str')
    df[['Date_corr', 'Time']] = df['Date'].str.split(' ', expand=True)
    df.drop(['Date', 'Time'], axis=1)
    df.rename(columns={"Date_corr": "Date"})
    return df

def bollinger_bands(df, window_size=20, num_std=3):
    # Extract stock prices from DataFrame
    stock_prices = df['Close'].values


    #Calculate rolling mean and standard deviation
    rolling_mean = np.convolve(stock_prices, np.ones(window_size)/window_size, mode='valid')
    rolling_std = np.std([stock_prices[i:i+window_size] for i in range(len(stock_prices)-window_size+1)], axis=1)

    #Calculate Bollinger Bands
    upper_band = rolling_mean + num_std * rolling_std
    lower_band = rolling_mean - num_std * rolling_std

    return rolling_mean, upper_band, lower_band



def draw_plots(
    df,
    symbol,
    upper_band,
    lower_band,
    stock_prices=None,
    rolling_mean=None,
    window_size=20
):

    # --------------------------------------------------
    # Create figure
    # --------------------------------------------------

    fig, axs = plt.subplots(
        2,
        2,
        figsize=(16, 10),
        constrained_layout=True
    )

    fig.suptitle(
        f"{symbol} — Technical Analysis",
        fontsize=20,
        fontweight="bold"
    )

    # --------------------------------------------------
    # Common formatting
    # --------------------------------------------------

    for ax in axs.flat:
        ax.grid(
            True,
            alpha=0.15,
            linestyle="--"
        )

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # --------------------------------------------------
    # 1. RSI
    # --------------------------------------------------

    ax = axs[0, 0]

    ax.plot(
        df["Date_corr"],
        df["RSI"],
        linewidth=2,
        label="RSI"
    )

    ax.axhline(
        70,
        linestyle="--",
        linewidth=1
    )

    ax.axhline(
        30,
        linestyle="--",
        linewidth=1
    )

    ax.fill_between(
        df["Date_corr"],
        30,
        70,
        alpha=0.05
    )

    latest_rsi = df["RSI"].iloc[-1]

    ax.set_title(
        f"RSI  |  Current: {latest_rsi:.1f}",
        fontsize=13,
        fontweight="bold"
    )

    ax.set_ylabel("RSI")

    ax.set_ylim(0, 100)

    # --------------------------------------------------
    # 2. Moving Averages
    # --------------------------------------------------

    ax = axs[0, 1]

    ax.plot(
        df["Date"],
        df["Close"],
        linewidth=2,
        label="Price"
    )

    ax.plot(
        df["Date"],
        df["200_SMA"],
        linewidth=2,
        label="200 SMA"
    )

    ax.plot(
        df["Date"],
        df["50_SMA"],
        linewidth=2,
        label="50 SMA"
    )

    latest_price = df["Close"].iloc[-1]
    sma50 = df["50_SMA"].iloc[-1]
    sma200 = df["200_SMA"].iloc[-1]

    ax.set_title(
        f"Moving Averages  |  Price: ${latest_price:.2f}",
        fontsize=13,
        fontweight="bold"
    )

    ax.set_xlabel("Date")
    ax.set_ylabel("Price")

    ax.legend(
        frameon=False,
        loc="best"
    )

    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda x, p: f"${x:,.0f}")
    )

    # --------------------------------------------------
    # 3. Bollinger Bands
    # --------------------------------------------------

    ax = axs[1, 0]

    stock_prices = np.asarray(stock_prices)
    rolling_mean = np.asarray(rolling_mean)
    upper_band = np.asarray(upper_band)
    lower_band = np.asarray(lower_band)

    min_len = min(
        len(stock_prices),
        len(rolling_mean),
        len(upper_band),
        len(lower_band)
    )

    prices = stock_prices[-min_len:]
    mean = rolling_mean[-min_len:]
    upper = upper_band[-min_len:]
    lower = lower_band[-min_len:]

    x = np.arange(min_len)

    ax.plot(
        x,
        prices,
        linewidth=2,
        label="Price"
    )

    ax.plot(
        x,
        mean,
        linewidth=2,
        label="20 SMA"
    )

    ax.plot(
        x,
        upper,
        linestyle="--",
        linewidth=1.5,
        label="Upper Band"
    )

    ax.plot(
        x,
        lower,
        linestyle="--",
        linewidth=1.5,
        label="Lower Band"
    )

    ax.fill_between(
        x,
        lower,
        upper,
        alpha=0.12
    )

    ax.set_title(
        "Bollinger Bands",
        fontsize=13,
        fontweight="bold"
    )

    ax.set_xlabel("Trading Days")
    ax.set_ylabel("Price")

    ax.legend(
        frameon=False,
        loc="best"
    )

    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda x, p: f"${x:,.0f}")
    )

    # --------------------------------------------------
    # 4. Add a summary panel
    # --------------------------------------------------

    ax = axs[1, 1]

    ax.axis("off")

    summary = (
        f"{symbol} SUMMARY\n\n"
        f"Current Price     ${latest_price:,.2f}\n\n"
        f"RSI               {latest_rsi:.1f}\n\n"
        f"50-Day SMA        ${sma50:,.2f}\n\n"
        f"200-Day SMA       ${sma200:,.2f}\n\n"
        f"Price vs 50 SMA   "
        f"{((latest_price / sma50) - 1) * 100:+.1f}%\n\n"
        f"Price vs 200 SMA  "
        f"{((latest_price / sma200) - 1) * 100:+.1f}%"
    )

    ax.text(
        0.05,
        0.95,
        summary,
        transform=ax.transAxes,
        fontsize=14,
        verticalalignment="top",
        linespacing=1.6
    )

    return fig

def create_charts(symbols):
    logger.info("Symbols-----------------------:",symbols,"::",type(symbols))
    today = datetime.datetime.now()

    end = today - datetime.timedelta(days=1)
    start = end.replace(year=end.year - 1)
    
    #for symbol in symbols:
    logger.info("---Symbol::", symbols)
    df = ticker_df(symbols, start, end)
    period = 14
    df = rsi(df,start, end, period)
    df = moving_average(df)
    #Numpy Implementation
    # Define parameters
    window_size = 20
    num_std = 3
    stock_prices = df['Close'].values
    rolling_mean, upper_band, lower_band = bollinger_bands(df, window_size, num_std)
    #df = bollinger_price_bands(df)
    return draw_plots(df, symbols, stock_prices, rolling_mean, upper_band, lower_band, window_size)



def plot_ev_heatmap(ev_sensitivity, ticker):

    plt.figure(figsize=(11, 7))

    sns.heatmap(
        ev_sensitivity.astype(float) / 1e9,
        annot=True,
        fmt=".2f",
        cmap="RdYlGn",
        linewidths=0.5,
        cbar_kws={
            "label": "Enterprise Value ($ Billions)"
        }
    )

    plt.title(
        f"{ticker} - Enterprise Value Sensitivity Analysis",
        fontsize=15
    )

    plt.xlabel("WACC")
    plt.ylabel("Terminal Growth Rate")

    plt.tight_layout()

    return plt.gcf()

    
if __name__ == "__main__":
    symbols = ['TGT']
    # set start and end dates
    start = datetime.datetime(2025, 5, 21)
    end = datetime.datetime(2026, 5, 21)
    
    for symbol in symbols:
        df = ticker_df(symbol, start, end)
        period = 14
        df = rsi(df,start, end, period)
        df = moving_average(df)
        #Numpy Implementation
        # Define parameters
        window_size = 20
        num_std = 3
        stock_prices = df['Close'].values
        rolling_mean, upper_band, lower_band = bollinger_bands(df, window_size, num_std)
        #logger.info("rm::",rolling_mean," ub::",len(upper_band)," lb::",len(lower_band))
        #df = bollinger_price_bands(df)
        draw_plots(df, symbol,upper_band, lower_band,stock_prices, rolling_mean,  window_size)
