"""盤勢過濾：依開盤前就知道的特徵（跳空大小、盤前區間、前日區間、開盤在盤前區間的位置、星期幾）
把交易日分三等份，在樣本內（前 70%）挑最好的一份，再看樣本外與 2025–2026 是否仍然較好。
用法：python3 regime_analysis.py <bracket results 目錄> [paths 目錄]
"""
import sys, os
import numpy as np, pandas as pd

def analyse(name, R, feats, days):
    out = []
    n = len(R); cut = int(n * 0.7); y = days // 10000
    ok = np.isfinite(R)
    base = dict(all=np.nanmean(R), oos=np.nanmean(R[cut:]), y25=np.nanmean(R[y >= 2025]))
    for f, v in feats.items():
        vi = v[:cut]; good = np.isfinite(vi) & ok[:cut]
        if good.sum() < 100: continue
        q = np.nanquantile(vi[good], [1/3, 2/3])
        b = np.digitize(v, q); b = np.where(np.isfinite(v), b, -1)
        is_m = [np.nanmean(R[:cut][b[:cut] == k]) for k in range(3)]
        k = int(np.nanargmax(is_m))
        sel = b == k
        out.append(dict(strategy=name, feature=f, best_third=k, cut_lo=round(q[0], 2), cut_hi=round(q[1], 2),
                        is_R=round(is_m[k], 3), is_base=round(np.nanmean(R[:cut]), 3),
                        oos_R=round(np.nanmean(R[cut:][sel[cut:]]), 3), oos_base=round(base["oos"], 3),
                        y25_R=round(np.nanmean(R[(y >= 2025) & sel]), 3), y25_base=round(base["y25"], 3),
                        oos_days=int(np.isfinite(R[cut:][sel[cut:]]).sum())))
    return out

def main(bdir, pdir=None):
    rows = []
    for mkt in ["NQ", "ES"]:
        z = np.load(os.path.join(bdir, f"bracket_{mkt}.npz"))
        days = z["days"]
        feats = {k[2:]: z[k].astype(float) for k in z.files if k.startswith("f_")}
        feats["abs_gap_z"] = np.abs(feats["gap_z"])
        feats["weekday"] = pd.to_datetime(days.astype(str)).weekday.to_numpy().astype(float)
        KS, RS = list(z["ks"]), list(z["rs"])
        for sig, ks, r in [("NB1", 0.4, 3.0), ("NB1", 0.4, 1.0), ("ONBRK", 0.4, 3.0), ("ONFAKE", 0.4, 3.0), ("TWFADE", 0.4, 1.0), ("RAND_L", 0.4, 99.0)]:
            R = z["R_" + sig][:, KS.index(ks), RS.index(r)].astype(float)
            rows += analyse(f"{mkt} {sig} {ks}/{r}", R, feats, days)
        if pdir and os.path.exists(os.path.join(pdir, f"paths_{mkt}.npz")):
            p = np.load(os.path.join(pdir, f"paths_{mkt}.npz"))
            key = "NB_m1.0_30min_bound"
            Rp = np.where(p[key + "__ok"], p[key + "__close"][:, -1], np.nan)
            s = pd.Series(Rp, index=p["days"]).reindex(days)
            rows += analyse(f"{mkt} NB full", s.to_numpy(), feats, days)
    df = pd.DataFrame(rows)
    df["holds"] = (df.oos_R > df.oos_base) & (df.y25_R > df.y25_base) & (df.y25_R > 0)
    df.to_csv(os.path.join(bdir, "regime_analysis.csv"), index=False)
    pd.set_option("display.width", 250)
    print(df.to_string())
    print("\n樣本外與 2025–26 都比不過濾好、且 2025–26 為正：", int(df.holds.sum()), "/", len(df))

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
