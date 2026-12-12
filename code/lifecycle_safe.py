"""兩年完整流程（含考核費、重考、啟用費、資金帳戶爆掉後重來），比較「安全」與「出金」之間的折衷。
用法：python3 lifecycle_safe.py <bracket results 目錄>"""
import sys, os, itertools
import numpy as np, pandas as pd
import lifecycle as lc


def main(bdir):
    rng = np.random.default_rng(51)
    days, R, W = lc.series_narrow(bdir, 1.0, 0.4, 2.0)
    y = days // 10000; n = len(R); cut = int(n * 0.7)
    segs = {"all": slice(0, n), "oos": slice(cut, n), "y25": slice(int(np.argmax(y >= 2025)), n)}
    pols = [dict(rx=150), dict(rx=250), dict(rx=500)]
    pols += [dict(rx=cap, frac=fr, floor=150) for fr, cap in itertools.product([0.075, 0.1, 0.15], [500, 1000])]
    rows = []
    lc.H = 504
    for seg, sl in segs.items():
        Rb, Wb = lc.boot(R[sl], W[sl], rng)
        for pol, keep, path in itertools.product(pols, [1000, 2000, 3000], ["standard", "consistency"]):
            res = lc.lifecycle(Rb, Wb, rc=500, keep=keep, path=path, **pol)
            rows.append(dict(seg=seg, risk=pol["rx"], frac=pol.get("frac", 0), keep=keep, path=path, **res))
    lc.H = 252
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(bdir, "lifecycle_safe_2y.csv"), index=False)
    pd.set_option("display.width", 250)
    g = df.groupby(["risk", "frac", "keep", "path"])[["xfa_blown", "payout1", "payout3", "mean_net", "median_net", "p_net_pos"]].mean()
    print(g.sort_values("xfa_blown").round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
