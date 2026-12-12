"""在窄幅順勢（那指、標普噪音邊界第一次突破）之外，加第二個訊號（標普窄幅日盤前區間突破），
看資金帳戶爆掉機率與出金是否變好。每天的總風險平均分給當天有訊號的腿。
用法：python3 xfa_combo.py <bracket results 目錄>"""
import sys, os, itertools
import numpy as np, pandas as pd
import xfa_safety as xs


def leg(bdir, mkt, sig, ks, r, cut=1.0):
    z = np.load(os.path.join(bdir, f"bracket_{mkt}.npz"))
    KS, RS = list(z["ks"]), list(z["rs"])
    R = z[f"R_{sig}"][:, KS.index(ks), RS.index(r)].astype(float)
    W = z[f"W_{sig}"][:, KS.index(ks), RS.index(r)].astype(float)
    f = z["f_on_range_z"]
    t = np.isfinite(f) & (f < cut) & np.isfinite(R)
    return pd.DataFrame({"R": np.where(t, R, 0.0), "W": np.where(t, np.minimum(W, 0), 0.0), "t": t, "v": np.isfinite(f)}, index=z["days"])


def combo(legs):
    days = legs[0].index
    for l in legs[1:]:
        days = days.union(l.index)
    L = [l.reindex(days) for l in legs]
    v = np.zeros(len(days), bool); n = np.zeros(len(days)); R = np.zeros(len(days)); W = np.zeros(len(days))
    for l in L:
        v |= l["v"].fillna(False).to_numpy(bool)
        n += l["t"].fillna(False).to_numpy(int)
        R += l["R"].fillna(0).to_numpy(); W += l["W"].fillna(0).to_numpy()
    n = np.clip(n, 1, None)
    return days.to_numpy()[v], (R / n)[v], (W / n)[v]   # W 相加是保守的（假設各腿同一時間最差）


def main(bdir):
    rng = np.random.default_rng(31)
    sets = {
        "窄幅順勢（那指+標普）": [("NQ", "NB1", 0.4, 2.0), ("ES", "NB1", 0.4, 2.0)],
        "窄幅順勢＋標普盤前區間突破": [("NQ", "NB1", 0.4, 2.0), ("ES", "NB1", 0.4, 2.0), ("ES", "ONBRK", 0.4, 2.0)],
    }
    pols = [dict(mode="fixed", risk=150), dict(mode="frac", frac=0.075, floor=150, cap=500),
            dict(mode="frac", frac=0.1, floor=150, cap=500)]
    rows = []
    for name, spec in sets.items():
        days, R, W = combo([leg(bdir, *s) for s in spec])
        y = days // 10000; n = len(R); cut = int(n * 0.7)
        segs = {"all": slice(0, n), "oos": slice(cut, n), "y25": slice(int(np.argmax(y >= 2025)), n)}
        for seg, sl in segs.items():
            Rs, Ws = R[sl], W[sl]; t = Rs != 0
            Rb, Wb = xs.boot(Rs, Ws, rng)
            for pol, keep, path in itertools.product(pols, [2000, 3000], ["standard", "consistency"]):
                res = xs.xfa(Rb, Wb, keep=keep, path=path, **pol)
                rows.append(dict(set=name, seg=seg, day_R=round(float(Rs[t].mean()), 3), trade_days=round(float(t.mean() * 252)),
                                 pol=f"{pol['mode']}{pol.get('risk', '')}{pol.get('frac', '')}", keep=keep, path=path, **res))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(bdir, "xfa_combo.csv"), index=False)
    pd.set_option("display.width", 250)
    print(df[["set", "seg", "day_R", "trade_days", "pol", "keep", "path", "blown_1y", "blown_2y", "pay1_2y", "paid_2y", "left_2y"]].to_string())


if __name__ == "__main__":
    main(sys.argv[1])
