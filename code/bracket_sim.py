"""把 bracket_research 的每日結果（R）丟進 Topstep 50K 規則，算考過率與出金。

每個起始日都跑一次：從那天開始按真實日期順序一天一筆，直到考過、爆掉或 90 個交易日。
每筆風險固定 RISK 美元（停損 = −1R，跳空時可能更多，用當天最差浮動 W 檢查即時 MLL）。
零優勢基準：把該段期間的平均 R 扣掉（保留分布形狀，只拿掉優勢）。

用法：python3 bracket_sim.py <results 目錄>
"""
import sys, os, itertools
import numpy as np
import pandas as pd

TARGET, MLL0, DAYCAP = 3000.0, 2000.0, 1600.0


def combine(R, W, risk, max_days=90):
    n = len(R)
    res = []
    for s in range(n):
        bal, peak_eod, mll, days = 0.0, 0.0, -MLL0, 0
        out = None
        for d in range(s, min(n, s + 400)):
            if not np.isfinite(R[d]):
                continue
            days += 1
            if bal + W[d] * risk <= mll:
                out = (0, days); break
            pnl = min(R[d] * risk, DAYCAP)          # 單日最多 $1,600（一致性）
            if days >= 2:
                pnl = min(pnl, TARGET - bal)            # 碰到目標當下就收工
            bal += pnl
            if bal >= TARGET and days >= 2:
                out = (1, days); break
            mll = min(max(mll, bal - MLL0), 0.0)
            if days >= max_days:
                out = (0, days); break
        if out is None:
            break                                    # 資料不夠走完，後面的起始日都不算
        res.append(out)
    a = np.array(res)
    return float(a[:, 0].mean()), float(np.median(a[a[:, 0] == 1, 1])) if a[:, 0].any() else np.nan, len(a)


def xfa(R, W, risk, horizon=120):
    """Standard 出金路徑：5 個 ≥$150 的日子且淨利 > 0 就領 min(50%, $2,000)，拿 90%；第一次出金後 MLL = 0。"""
    n = len(R)
    paid_all, any_all = [], []
    for s in range(0, n, 3):
        bal, mll, wins, since, paid, npay, days = 0.0, -MLL0, 0, 0.0, 0.0, 0, 0
        done = False
        for d in range(s, n):
            if not np.isfinite(R[d]):
                continue
            days += 1
            if bal + W[d] * risk <= mll:
                break
            pnl = R[d] * risk
            bal += pnl; since += pnl
            wins += pnl >= 150
            mll = 0.0 if npay else min(max(mll, bal - MLL0), 0.0)
            if wins >= 5 and since > 0 and bal > 0:
                amt = min(0.5 * bal, 2000.0)
                paid += 0.9 * amt; bal -= amt; npay += 1; wins = 0; since = 0.0; mll = 0.0
            if days >= horizon:
                done = True; break
        else:
            if days < horizon:
                break
        paid_all.append(paid); any_all.append(npay > 0)
    return float(np.mean(any_all)), float(np.mean(paid_all)), len(paid_all)


def main(resdir):
    rows = []
    for f in sorted(os.listdir(resdir)):
        if not (f.startswith("bracket_") and f.endswith(".npz")):
            continue
        mkt = f[8:-4]
        z = np.load(os.path.join(resdir, f))
        days, KS, RS = z["days"], z["ks"], z["rs"]
        years = days // 10000
        n = len(days); cut = int(n * 0.7)
        sigs = [k[2:] for k in z.files if k.startswith("R_")]
        for sname in sigs:
            Rm, Wm = z["R_" + sname], z["W_" + sname]
            for a, b in itertools.product(range(len(KS)), range(len(RS))):
                R, W = Rm[:, a, b].astype(float), Wm[:, a, b].astype(float)
                ok = np.isfinite(R)
                if ok.sum() < 200:
                    continue
                rr = R[ok]
                if rr[: int(len(rr) * 0.7)].mean() <= 0:      # 只模擬樣本內是正的
                    continue
                row = dict(market=mkt, signal=sname, stop_k=float(KS[a]), target_R=float(RS[b]),
                           R=round(float(rr.mean()), 4))
                for seg, sl in [("all", slice(0, n)), ("oos", slice(cut, n)), ("y25", np.where(years >= 2025)[0])]:
                    if isinstance(sl, np.ndarray):
                        sl = slice(sl[0], n) if len(sl) else slice(n, n)
                    Rs, Ws = R[sl], W[sl]
                    mu = np.nanmean(Rs)
                    row[f"R_{seg}"] = round(float(mu), 4)
                    for risk in [500]:
                        p, md, k = combine(Rs, Ws, risk)
                        pz, _, _ = combine(Rs - mu, Ws - mu, risk)
                        row[f"pass_{seg}"] = round(p, 3); row[f"pass0_{seg}"] = round(pz, 3)
                        if seg == "all":
                            row["days_to_pass"] = md
                    if seg in ("all", "y25"):
                        an, mp, _ = xfa(Rs, Ws, 500)
                        row[f"xfa_any_{seg}"] = round(an, 3); row[f"xfa_paid_{seg}"] = round(mp)
                rows.append(row)
                print(row, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(resdir, "bracket_sim.csv"), index=False)
    if len(df):
        cols = ["market", "signal", "stop_k", "target_R", "R_all", "R_oos", "R_y25", "pass_all", "pass_oos", "pass_y25",
                "pass0_all", "xfa_any_all", "xfa_paid_all", "xfa_paid_y25"]
        print(df.sort_values("pass_oos", ascending=False)[cols].head(30).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
