"""
一鍵流程:回測(或匯入 TradingView 交易清單)→ 每日 R 序列 → Topstep 蒙地卡羅
--------------------------------------------------------------------------
A) 有 5 分 K CSV:
   python3 run_pipeline.py --csv ../data/MNQ_5m.csv --symbol MNQ
B) 只有 TradingView 策略測試器匯出的「交易清單」CSV(List of trades):
   python3 run_pipeline.py --tv-trades ../data/tv_trades.csv --risk 200
C) 驗證程式(假資料):
   python3 run_pipeline.py --synthetic

會輸出 results/pipeline_<tag>.json 與 results/risk_scan_<tag>.csv
"""
from __future__ import annotations
import argparse
import json
import os
import numpy as np
import pandas as pd

import backtest_orb as bo
import topstep_sim as ts

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")


def daily_R_from_tv(path: str, risk: float) -> np.ndarray:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    typ = df[[c for c in df.columns if c.lower().startswith("type")][0]].astype(str)
    dtc = [c for c in df.columns if "date" in c.lower()][0]
    pc = [c for c in df.columns if c.lower().startswith("profit") and "%" not in c][0]
    ex = df[typ.str.lower().str.startswith("exit")].copy()
    ex["d"] = pd.to_datetime(ex[dtc]).dt.date
    per_day = ex.groupby("d")[pc].sum()
    all_days = pd.bdate_range(min(per_day.index), max(per_day.index)).date
    s = pd.Series(0.0, index=all_days)
    s.loc[per_day.index] = per_day.values
    return (s / risk).values


def risk_scan(daily_R, n=3000, tag="x"):
    rows = []
    for rc in [150, 200, 250, 300, 400, 500]:
        for rx in [150, 200, 250]:
            pol = ts.Policy(risk_combine=rc, risk_xfa=rx)
            r = ts.monte_carlo(ts.BootstrapSampler(daily_R, seed=7), n=n, pol=pol)
            rows.append(dict(risk_combine=rc, risk_xfa=rx, **r))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RESULTS, f"risk_scan_{tag}.csv"), index=False)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv")
    ap.add_argument("--symbol", default="MNQ")
    ap.add_argument("--tv-trades")
    ap.add_argument("--risk", type=float, default=200.0)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--tag")
    a = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    out = {}
    if a.tv_trades:
        tag = "tv"
        daily = daily_R_from_tv(a.tv_trades, a.risk)
    else:
        df = bo.synthetic() if a.synthetic else bo.load_csv(a.csv)
        tag = a.tag or ("synthetic" if a.synthetic else a.symbol)
        p = bo.Params(risk_usd=a.risk)
        tr = bo.backtest(df, a.symbol, p)
        out["backtest"] = bo.stats(tr, p.risk_usd)
        # 每日損益分布
        t = tr[tr.side != 0]
        out["daily_pnl_hist"] = np.histogram(t["pnl"], bins=[-1e9, -200, -100, 0, 100, 200, 300, 400, 600, 1e9])[0].tolist()
        out["exit_mix"] = t["how"].value_counts().to_dict()
        daily = tr["R"].values
    out["daily_R_mean"] = float(np.mean(daily))
    out["monte_carlo_default"] = ts.monte_carlo(ts.BootstrapSampler(daily, seed=1), n=5000)
    scan = risk_scan(daily, tag=tag)
    out["best_by_combine_pass"] = scan.sort_values("combine_pass", ascending=False).head(3).to_dict("records")
    with open(os.path.join(RESULTS, f"pipeline_{tag}.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=str)
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str)[:3000])
