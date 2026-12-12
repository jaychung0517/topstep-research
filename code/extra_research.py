"""補充研究:開盤突破策略按年份、星期拆解,以及開盤區間長度與進場截止時間的掃描(前 70% 選、後 30% 驗)。

輸出 results/extra_yearly.csv、results/extra_weekday.csv、results/extra_scan.csv
"""
import argparse
import itertools
import json
import os

import pandas as pd

import backtest_orb as bo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--symbol", default="MNQ")
    a = ap.parse_args()
    df = bo.load_csv(a.csv)
    os.makedirs(bo.RESULTS, exist_ok=True)

    p = bo.Params()
    tr = bo.backtest(df, a.symbol, p)
    tr["date"] = pd.to_datetime(tr["date"])
    t = tr[tr["side"] != 0]
    yearly = tr.groupby(tr["date"].dt.year).agg(days=("R", "size"), R_per_day=("R", "mean"), R_sum=("R", "sum"))
    yearly["trades"] = t.groupby(t["date"].dt.year).size()
    yearly["win_rate"] = t.groupby(t["date"].dt.year)["pnl"].apply(lambda x: (x > 0).mean())
    yearly["R_per_trade"] = t.groupby(t["date"].dt.year)["R"].mean()
    yearly.round(3).to_csv(os.path.join(bo.RESULTS, "extra_yearly.csv"))
    print("按年份(預設參數)\n", yearly.round(3).to_string())

    wd = t.groupby(t["date"].dt.dayofweek)["R"].agg(["size", "mean"]).round(3)
    wd.to_csv(os.path.join(bo.RESULTS, "extra_weekday.csv"))
    print("按星期(0=週一)\n", wd.to_string())

    days = sorted(set(df.index.date))
    cut = days[int(len(days) * 0.7)]
    ins, oos = df[df.index.date < cut], df[df.index.date >= cut]
    grid = dict(or_minutes=[5, 15, 30], entry_end=["10:30", "11:30"], target_R=[1.5, 2.0],
                trend_filter=[True, False], max_or_atr=[0.35, 1.0])
    rows = []
    for combo in itertools.product(*grid.values()):
        kw = dict(zip(grid.keys(), combo))
        kw["exit_time"] = "12:55" if kw["entry_end"] == "11:30" else "11:55"
        q = bo.Params(**kw)
        si = bo.stats(bo.backtest(ins, a.symbol, q), q.risk_usd)
        so = bo.stats(bo.backtest(oos, a.symbol, q), q.risk_usd)
        rows.append(dict(**kw, **{f"is_{k}": v for k, v in si.items()}, **{f"oos_{k}": v for k, v in so.items()}))
    res = pd.DataFrame(rows).sort_values("is_exp_R_per_day", ascending=False)
    res.to_csv(os.path.join(bo.RESULTS, "extra_scan.csv"), index=False)
    cols = list(grid) + ["is_trades", "is_exp_R_per_trade", "is_exp_R_per_day", "oos_trades", "oos_exp_R_per_trade",
                         "oos_exp_R_per_day", "oos_max_dd_usd"]
    print("OOS 起始日:", cut)
    print(res[cols].head(12).to_string())
    print("全部組合 OOS 每日 R 平均:", round(res["oos_exp_R_per_day"].mean(), 3),
          " OOS 為正的比例:", round((res["oos_exp_R_per_day"] > 0).mean(), 2))


if __name__ == "__main__":
    main()
