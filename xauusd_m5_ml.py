import pandas as pd
import numpy as np

print("\n--------------------------------------------------------------")
print("Load the historical data into Python")
print("--------------------------------------------------------------\n")

# Load the dataset
data = pd.read_csv("XAUUSD_M5_clean.csv")

# Displays the first five observations.
print("First five observations")
print("----------------")
print(data.head())

# Shows column names, data types and missing values.
print("\nColumn names, data types and missing values")
print("-------------------------------------------")
print(data.info())

# Tells us the number of rows and columns.
print("\nRows and Columns")
print("----------------")
print(data.shape)

print("\n\n--------------------------------------------------------------")
print("Clean and validate the data")
print("--------------------------------------------------------------\n")

# Check missing values
print("Missing values")
print("--------------")
print(data.isnull().sum())

# Check duplicated rows
print("\nDuplicated rows")
print("---------------")
print(data.duplicated().sum())

# Check dataset dimensions
print("\nRows and Columns")
print("----------------")
print(data.shape)

# Verify that our OHLC values make sense
valid_ohlc = (
    (data["high"] >= data["open"]) &
    (data["high"] >= data["close"]) &
    (data["low"] <= data["open"]) &
    (data["low"] <= data["close"]) &
    (data["high"] >= data["low"])
)
print("\nInvalid OHLC rows")
print("-----------------")
print((~valid_ohlc).sum())

print("\n\n--------------------------------------------------------------")
print("Prepare the dataset for analysis")
print("--------------------------------------------------------------\n")

data.columns = data.columns.str.strip().str.lower()

data["datetime"] = pd.to_datetime(data["datetime"])

data = data.sort_values("datetime")

data = data.drop_duplicates(subset=["datetime"])

data = data.reset_index(drop=True)

print("First five observations")
print("----------------")
print(data.head())

print("\n\n--------------------------------------------------------------")
print("Candle return")
print("--------------------------------------------------------------\n")

data["return"] = (
    data["close"].pct_change() * 100
)

print(data[["datetime", "close", "return"]].head(10))

print("\n\n--------------------------------------------------------------")
print("Feature Engineering")
print("--------------------------------------------------------------\n")

def create_features(data):

    data = data.copy()

    # Candle anatomy
    data["body"] = (
        data["close"] - data["open"]
    ).abs()

    data["upper_wick"] = (
        data["high"] -
        data[["open", "close"]].max(axis=1)
    )

    data["lower_wick"] = (
        data[["open", "close"]].min(axis=1) -
        data["low"]
    )

    # Candle direction
    data["candle_direction"] = np.sign(
        data["close"] - data["open"]
    )

    # Returns
    data["return_1"] = (
        data["close"].pct_change(1) * 100
    )

    data["return_3"] = (
        data["close"].pct_change(3) * 100
    )

    data["return_5"] = (
        data["close"].pct_change(5) * 100
    )

    # RSI
    delta = data["close"].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1/14,
        adjust=False,
        min_periods=14
    ).mean()

    avg_loss = loss.ewm(
        alpha=1/14,
        adjust=False,
        min_periods=14
    ).mean()

    rs = avg_gain / avg_loss

    data["rsi_14"] = 100 - (100 / (1 + rs))

    # Handle RSI edge cases
    data.loc[
        (avg_loss == 0) & (avg_gain > 0),
        "rsi_14"
    ] = 100

    data.loc[
        (avg_loss == 0) & (avg_gain == 0),
        "rsi_14"
    ] = 50

    # ATR
    previous_close = data["close"].shift(1)

    tr = pd.concat([
        data["high"] - data["low"],
        (data["high"] - previous_close).abs(),
        (data["low"] - previous_close).abs()
    ], axis=1).max(axis=1)

    data["atr_14"] = tr.ewm(
        alpha=1/14,
        adjust=False,
        min_periods=14
    ).mean()

    # Moving averages
    data["ema_20"] = data["close"].ewm(
        span=20,
        adjust=False
    ).mean()

    data["ema_50"] = data["close"].ewm(
        span=50,
        adjust=False
    ).mean()

    data["ema_20_distance"] = (
        (data["close"] - data["ema_20"])
        / data["ema_20"]
    ) * 100

    data["ema_relationship"] = (
        data["ema_20"] > data["ema_50"]
    ).astype(int)

    # Rolling volatility
    data["volatility_10"] = (
        data["return_1"].rolling(10).std()
    )

    return data

data = create_features(data)

print(data.tail())

print("\n\n--------------------------------------------------------------")
print("Creating the target")
print("--------------------------------------------------------------\n")

# Create a future return
horizon = 5

data["future_return"] = (
    (data["close"].shift(-horizon) - data["close"])
    / data["close"]
) * 100

# For an initial experiment, we can use illustrative thresholds
upper_threshold = 0.05
lower_threshold = -0.05

data["target"] = np.select(
    [
        data["future_return"] > upper_threshold,
        data["future_return"] < lower_threshold
    ],
    [
        2,  # Bullish
        0   # Bearish
    ],
    default=1  # Sideways
)

# Remove rows with missing features or targets
data = data.dropna().reset_index(drop=True)

# Define our inputs
feature_columns = [
    "rsi_14",
    "atr_14",
    "ema_20_distance",
    "ema_relationship",
    "body",
    "upper_wick",
    "lower_wick",
    "candle_direction",
    "return_1",
    "return_3",
    "return_5",
    "volatility_10"
]

X = data[feature_columns]
y = data["target"]