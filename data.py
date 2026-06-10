import pandas as pd
import numpy as np
from concurrent.futures import ProcessPoolExecutor


df_trend = pd.read_csv("df_hangqing.csv", index_col=["datetime", "id"])
df_trend.index = df_trend.index.set_levels(pd.to_datetime(df_trend.index.levels[0]), level=0)

def get_factor(df_trend, backlook):
    df_trend["signal"] = (df_trend.groupby("id")["close"]
                          .transform(lambda x: x / x.rolling(backlook).mean() - 1))
    df_trend = df_trend[["signal", "close"]]
    return df_trend

def calculate_sharpe(df_trend, backlook, is_dimension=True, is_rank=True):
    df_factor = get_factor(df_trend, backlook)
    dict_summary = {}

    if is_dimension:
        df_factor["signal"] = (
            df_factor.groupby("id")["signal"]
            .transform(lambda x: (x - x.rolling(60).mean()) / x.rolling(60).std()))

    if is_rank:
        df_factor["up_percent"] = (
            df_factor.groupby("datetime")["signal"].transform(lambda x: np.nanquantile(x, q=0.7)))
        df_factor["down_percent"] = (
            df_factor.groupby("datetime")["signal"].transform(lambda x: np.nanquantile(x, q=0.3)))

        df_factor["signal"] = (
            np.where(df_factor["signal"] > df_factor["up_percent"], 1, 0)
            + np.where(df_factor["signal"] < df_factor["down_percent"], -1, 0))

    df_factor["gain"] = (df_factor.groupby("id")["close"].transform(lambda x: x.shift(-1) / x - 1))    
    df_factor["return"] = df_factor["signal"] * df_factor["gain"]

    df_daily = df_factor["return"].groupby("datetime").sum()

    total_sharpe = df_daily.mean() / df_daily.std() * np.sqrt(240)
    dict_summary["total_sharpe"] = total_sharpe

    for year, group in df_daily.groupby(df_daily.index.year):
        thisyear_sharpe = np.mean(group) / np.std(group) * np.sqrt(240)
        dict_summary[str(year) + "_sharpe"] = thisyear_sharpe

    df_factor["changes"] = (df_factor.groupby("id")["signal"].transform(lambda x: x.diff().abs()))
    dict_summary["single_return"] = (df_daily.sum() / df_factor["changes"].sum() * 10000)
    dict_summary["backlook"] = backlook
    dict_summary["is_dimension"] = is_dimension
    dict_summary["is_rank"] = is_rank

    return dict_summary

# Helper functions for the main

def run_one(args):
    backlook, is_dimension, is_rank = args
    return calculate_sharpe(df_trend, backlook, is_dimension, is_rank)

def build_result_table(results):
    df_results = pd.DataFrame(results)
    yearly_cols = sorted([c for c in df_results.columns if c.endswith("_sharpe") and c != "total_sharpe"])
 
    param_cols = ["backlook", "is_dimension", "is_rank"]
    fixed_cols = ["total_sharpe", "single_return"] + param_cols + yearly_cols

    df_results = df_results[fixed_cols]
 
    df_results = df_results.sort_values("total_sharpe", ascending=False)
 
    df_results = df_results.reset_index(drop=True)
    df_results.index = df_results.index + 1
 
    float_cols = ["total_sharpe", "single_return"] + yearly_cols
    df_results[float_cols] = df_results[float_cols].round(4)
 
    return df_results

if __name__ == "__main__":

    backlooks     = [1, 3, 4, 5, 6, 7]
    is_dimensions = [True, False]
    is_ranks      = [True, False]
 
    params = [(backlook, is_dimension, is_rank)
                for backlook     in backlooks
                for is_dimension in is_dimensions
                for is_rank      in is_ranks]
 
    with ProcessPoolExecutor() as executor:
        results = list(executor.map(run_one, params))

    df_results = build_result_table(results)
        
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", None)
    pd.set_option("display.float_format", "{:.4f}".format)
    print(df_results)
 
    df_results.to_csv("results.csv")
    print("\nSaved to results.csv")
 