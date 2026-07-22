import talib


def build_features(df):
    df["close"] = df["close"].astype(float)
    df["high"] = df["high"].astype(float)
    df["low"] = df["low"].astype(float)
    df["open"] = df["open"].astype(float)
    df["volume"] = df["volume"].astype(float)

    df["rsi"] = talib.RSI(df["close"], timeperiod=14)
    df["ema20"] = talib.EMA(df["close"], timeperiod=20)
    df["ema60"] = talib.EMA(df["close"], timeperiod=60)
    df["atr"] = talib.ATR(df["high"], df["low"], df["close"], timeperiod=14)
    df["vol_ma"] = df["volume"].rolling(20).mean()
    df["trend_strength"] = df["ema20"] - df["ema60"]
    for f in ["feature7", "feature8", "feature9", "feature10", "feature11", "feature12", "feature13"]:
        if f not in df.columns:
            df[f] = 0.0
    df = df.bfill()
    return df
