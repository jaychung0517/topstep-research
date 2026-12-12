"""要多少優勢、多高的交易頻率，Topstep 一年下來才划算？
把真實策略的形狀拿掉優勢後，每筆加回固定 e R，跑完整流程（lifecycle.py）。
另外測資金帳戶每筆風險 750 / 1000 與兩年期。
用法：python3 lifecycle_edge.py <bracket results 目錄>
"""
import sys, os
import numpy as np, pandas as pd
import lifecycle as lc

def nb1_all(bdir, ks=0.4, r=2.0):
    """噪音邊界第一次突破、不過濾（約 56% 的日子有交易），那指與標普平均。"""
    legs = []
    for mkt in ["NQ", "ES"]:
        z = np.load(os.path.join(bdir, f"bracket_{mkt}.npz"))
        KS, RS = list(z["ks"]), list(z["rs"])
        Rm = z["R_NB1"][:, KS.index(ks), RS.index(r)].astype(float)
        Wm = z["W_NB1"][:, KS.index(ks), RS.index(r)].astype(float)
        t = np.isfinite(Rm)
        legs.append(pd.DataFrame({"R": np.where(t, Rm, 0.0), "W": np.where(t, np.minimum(Wm, 0), 0.0), "t": t}, index=z["days"]))
    a, b = legs
    days = a.index.intersection(b.index)
    a, b = a.loc[days], b.loc[days]
    n = (a.t.astype(int) + b.t.astype(int)).clip(lower=1)
    return days.to_numpy(), ((a.R + b.R) / n).to_numpy(), ((a.W + b.W) / n).to_numpy()

def main(bdir):
    rng = np.random.default_rng(5)
    shapes = {"窄幅（一年約 47 筆）": lc.series_narrow(bdir), "每天都可能做（一年約 180 筆）": nb1_all(bdir)}
    rows = []
    for sname, (days, R, W) in shapes.items():
        R0, W0 = lc.zero_edge(R, W)
        t = R0 != 0
        for e in [0.0, 0.1, 0.2, 0.3, 0.5]:
            Re = np.where(t, R0 + e, 0.0); We = np.where(t, W0 + e, 0.0)
            for horizon in [252, 504]:
                lc.H = horizon
                Rb, Wb = lc.boot(Re, We, rng)
                for rx in [250, 500, 750, 1000]:
                    best = None
                    for keep in [0, 1000]:
                        for path in ["standard", "consistency"]:
                            res = lc.lifecycle(Rb, Wb, rc=500, rx=rx, keep=keep, path=path)
                            if best is None or res["mean_net"] > best["mean_net"]:
                                best = dict(keep=keep, path=path, **res)
                    rows.append(dict(shape=sname, edge_R=e, years=horizon // 252, rx=rx, **best))
                    print(rows[-1], flush=True)
    lc.H = 252
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(bdir, "lifecycle_edge.csv"), index=False)

if __name__ == "__main__":
    main(sys.argv[1])
