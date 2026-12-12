"""從 Yahoo 抓 NQ=F 期貨近 60 天 5 分 K,用來和指數 CFD 的回測對照(只能在 GitHub Actions 上跑)。"""
import sys
import pandas as pd
import yfinance as yf
out = sys.argv[1]
df = yf.download("NQ=F", period="60d", interval="5m", progress=False, auto_adjust=False)
if hasattr(df.columns, "levels"):
    df.columns = [c[0] for c in df.columns]
df = df.rename(columns=str.lower)[["open", "high", "low", "close"]].dropna()
df.insert(0, "time", ((df.index.tz_convert("UTC") - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta("1s")).astype("int64"))
df.to_csv(out, index=False)
print("NQ=F 5m", len(df), df.index.min(), df.index.max())
