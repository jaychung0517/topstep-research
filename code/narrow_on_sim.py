"""「盤前窄幅 → 現貨順勢」：只在盤前（前一天 18:00 到 09:30 ET）區間小於近 14 天平均現貨日內波幅
（開盤到收盤）的日子做噪音邊界第一次突破，固定停損 / 3R 目標。丟進 Topstep 規則模擬。
用法：python3 narrow_on_sim.py <bracket results 目錄>
"""
import sys, os
import numpy as np, pandas as pd
from bracket_sim import combine, xfa

def legs(bdir, cut=1.0, ks=0.4, r=3.0, sig="NB1"):
    out = {}
    for mkt in ["NQ", "ES"]:
        z = np.load(os.path.join(bdir, f"bracket_{mkt}.npz"))
        KS, RS = list(z["ks"]), list(z["rs"])
        R = z["R_" + sig][:, KS.index(ks), RS.index(r)].astype(float)
        W = z["W_" + sig][:, KS.index(ks), RS.index(r)].astype(float)
        f = z["f_on_range_z"]
        keep = np.isfinite(f) & (f < cut)
        out[mkt] = (pd.Series(np.where(keep, R, np.nan), index=z["days"]), pd.Series(np.where(keep, W, np.nan), index=z["days"]),
                    pd.Series(np.where(np.isfinite(f), 0.0, np.nan), index=z["days"]))
    return out

def run(bdir):
    rows = []
    for cut in [0.8, 1.0, 1.2]:
        for ks, r in [(0.4, 3.0), (0.25, 3.0), (0.4, 2.0), (0.4, 99.0)]:
            L = legs(bdir, cut, ks, r)
            days = sorted(set(L["NQ"][0].index) | set(L["ES"][0].index))
            for name, use in [("NQ", ["NQ"]), ("ES", ["ES"]), ("NQ+ES", ["NQ", "ES"])]:
                Rs = pd.concat([L[m][0].reindex(days) for m in use], axis=1)
                Ws = pd.concat([L[m][1].reindex(days) for m in use], axis=1)
                valid = pd.concat([L[m][2].reindex(days) for m in use], axis=1).notna().any(axis=1)
                # 每天：有訊號的市場各用全額風險；兩個都有就各一半（總風險不變）
                n = Rs.notna().sum(axis=1)
                R = (Rs.sum(axis=1) / n.clip(lower=1)).where(n > 0, 0.0).where(valid)
                W = (Ws.sum(axis=1) / n.clip(lower=1)).where(n > 0, 0.0).where(valid)
                R, W = R.to_numpy(), W.to_numpy()
                y = np.array(days) // 10000
                N = len(R); c = int(N * 0.7)
                tr = np.nan_to_num(R) != 0
                row = dict(cut=cut, stop_k=ks, target_R=r, markets=name,
                           trades_per_year=round(tr.sum() / (len(set(y))), 1),
                           R_trade=round(float(R[tr].mean()), 3),
                           R_trade_oos=round(float(R[c:][tr[c:]].mean()), 3),
                           R_trade_y25=round(float(R[(y >= 2025) & tr].mean()), 3),
                           years_pos=int((pd.Series(R[tr]).groupby(y[tr]).mean() > 0).sum()))
                for seg, sl in [("all", slice(0, N)), ("oos", slice(c, N)), ("y25", slice(int(np.argmax(y >= 2025)), N))]:
                    Rx, Wx = R[sl], W[sl]
                    mu = np.nanmean(Rx[np.nan_to_num(Rx) != 0])
                    Rz = np.where(np.nan_to_num(Rx) != 0, Rx - mu, Rx); Wz = np.where(np.nan_to_num(Rx) != 0, Wx - mu, Wx)
                    for md in [90, 180]:
                        p, dd, k = combine(Rx, Wx, 500, max_days=md)
                        row[f"pass{md}_{seg}"] = round(p, 3)
                        if md == 180:
                            row[f"pass0_{seg}"] = round(combine(Rz, Wz, 500, max_days=md)[0], 3)
                            row[f"days_{seg}"] = dd
                    if seg != "oos":
                        an, mp, _ = xfa(Rx, Wx, 500, horizon=250)
                        row[f"xfa_any_{seg}"] = round(an, 3); row[f"xfa_paid_{seg}"] = round(mp)
                rows.append(row); print(row, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(bdir, "narrow_on_sim.csv"), index=False)
    pd.set_option("display.width", 300)
    print(df.to_string())

if __name__ == "__main__":
    run(sys.argv[1])
