# first calculate today's one-day return (today's close divided by yesterday's close, minus one)
# Then multiply that by today's turnover ratio (volume divided by open interest)
# Finally average that combined value over the past backlook days

def get_factor2(df_trend, backlook):
    df_trend["ret"] = df_trend.groupby("id")["close"].transform(lambda x: x / x.shift(1) - 1)
    df_trend["turnover"] = df_trend["volume"] / df_trend["open_interest"]
    df_trend["raw"] = df_trend["ret"] * df_trend["turnover"]
    df_trend["signal"] = df_trend.groupby("id")["raw"].transform(
                            lambda x: x.rolling(backlook).mean())
    df_trend = df_trend[["signal", "close"]]
    return df_trend