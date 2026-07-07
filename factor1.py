# today's closing price divided by the average closing price over the past backlook days minus one.

def get_factor1(df_trend, backlook):
    df_trend["signal"] = (df_trend.groupby("id")["close"]
                          .transform(lambda x: x / x.rolling(backlook).mean() - 1))
    df_trend = df_trend[["signal", "close"]]
    return df_trend