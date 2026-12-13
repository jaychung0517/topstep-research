"""長期（5 年）模擬：資金帳戶（XFA）穩定後每年能領多少、多常爆掉；以及若被叫上真倉（Live）後的情況。
XFA：起始 $0、最大虧損 −$2,000 跟著日終餘額往上、到 0 鎖住、出金後永久 0；標準出金（5 天各 ≥$150、50%、上限 $2,000）。
Live（Topstep 說明頁 2026-12）：可交易餘額 = 轉入 XFA 餘額 20%，不足 $10,000 由 Topstep 補到 $10,000；
      餘額低於 $1,000 結清；50K 每日虧損上限 $2,000；每日可出金、無上限；這裡假設分潤 90%，Reserve 不計（保守）。
      Topstep 會在明顯回撤種子資金時把人叫下來（沒有固定數字），這裡記錄『回撤超過種子 30% / 50%』的比例。
用法：python3 longrun.py <bracket results 目錄>"""
import sys, os, itertools
import numpy as np, pandas as pd
import lifecycle as lc

YEARS = 5; H = 252 * YEARS; NP = 3000; BLOCK = 10


def boot(R, W, rng):
    n = len(R); nb = H // BLOCK + 1
    st = rng.integers(0, n - BLOCK, size=(NP, nb))
    idx = (st[:, :, None] + np.arange(BLOCK)[None, None, :]).reshape(NP, -1)[:, :H]
    return R[idx], W[idx]


def xfa_long(R, W, frac=0.15, floor=150.0, cap=500.0, keep=2000.0):
    n = R.shape[0]
    bal = np.zeros(n); mll = np.full(n, -2000.0); alive = np.ones(n, bool); npay = np.zeros(n, int)
    since = np.zeros(n); wins = np.zeros(n, int)
    paid_y = np.zeros((n, YEARS)); blown_day = np.full(n, np.inf)
    for d in range(H):
        r, w = R[:, d], W[:, d]
        rk = np.clip((bal - mll) * frac, floor, cap)
        tr = alive & (r != 0)
        brk = tr & (bal + w * rk <= mll)
        pnl = np.where(brk, mll - bal, np.where(tr, r * rk, 0.0))
        bal += pnl; blown_day = np.where(brk, d, blown_day); alive &= ~brk
        since += pnl; wins += tr & (pnl >= 150)
        mll = np.where(npay > 0, 0.0, np.minimum(np.maximum(mll, bal - 2000.0), 0.0))
        amt = np.minimum(np.minimum(0.5 * bal, 2000.0), np.maximum(bal - keep, 0.0))
        do = alive & (wins >= 5) & (since > 0) & (amt >= 125)
        paid_y[:, d // 252] += np.where(do, 0.9 * amt - 30, 0.0)
        npay += do; bal -= np.where(do, amt, 0.0); mll = np.where(do, 0.0, mll)
        since = np.where(do, 0.0, since); wins = np.where(do, 0, wins)
    res = dict(blown_by_y1=(blown_day < 252).mean(), blown_by_y3=(blown_day < 756).mean(), blown_by_y5=(blown_day < H).mean())
    for yi in range(YEARS):
        res[f"paid_y{yi+1}"] = round(float(paid_y[:, yi].mean()))
    res["paid_5y"] = round(float(paid_y.sum(1).mean())); res["median_5y"] = round(float(np.median(paid_y.sum(1))))
    res["end_bal_alive"] = round(float(np.where(alive, bal, 0).mean()))
    return res


def live_long(R, W, frac=0.05, floor=150.0, cap=1000.0, seed=10000.0, liq=1000.0):
    """每 21 個交易日把超過種子的部分全部領出（分潤 90%）。"""
    n = R.shape[0]
    bal = np.full(n, seed); alive = np.ones(n, bool)
    paid_y = np.zeros((n, YEARS)); dead_day = np.full(n, np.inf); low = np.full(n, seed)
    for d in range(H):
        r, w = R[:, d], W[:, d]
        rk = np.clip((bal - liq) * frac, floor, cap)
        tr = alive & (r != 0)
        brk = tr & (bal + w * rk <= liq)
        pnl = np.where(brk, liq - bal, np.where(tr, r * rk, 0.0))
        bal += pnl; dead_day = np.where(brk, d, dead_day); alive &= ~brk
        low = np.minimum(low, bal)
        if (d + 1) % 21 == 0:
            ex = np.where(alive, np.maximum(bal - seed, 0.0), 0.0)
            paid_y[:, d // 252] += 0.9 * ex; bal -= ex
    res = dict(liquidated_5y=(dead_day < H).mean(), dd30=(low < 0.7 * seed).mean(), dd50=(low < 0.5 * seed).mean())
    for yi in range(YEARS):
        res[f"paid_y{yi+1}"] = round(float(paid_y[:, yi].mean()))
    res["paid_5y"] = round(float(paid_y.sum(1).mean())); res["median_5y"] = round(float(np.median(paid_y.sum(1))))
    return res


def main(bdir):
    rng = np.random.default_rng(61)
    days, R, W = lc.series_narrow(bdir, 1.0, 0.4, 2.0)
    y = days // 10000; n = len(R); cut = int(n * 0.7)
    segs = {"all": slice(0, n), "oos": slice(cut, n), "y25": slice(int(np.argmax(y >= 2025)), n)}
    rows = []
    for seg, sl in segs.items():
        Rb, Wb = boot(R[sl], W[sl], rng)
        for fr, cap, keep in itertools.product([0.10, 0.15], [500, 1000, 2000], [2000, 5000]):
            rows.append(dict(kind="XFA", seg=seg, frac=fr, cap=cap, keep=keep, **xfa_long(Rb, Wb, fr, 150, cap, keep)))
        for fr, cap in itertools.product([0.03, 0.05, 0.08], [1000, 2000]):
            rows.append(dict(kind="Live", seg=seg, frac=fr, cap=cap, keep=10000, **live_long(Rb, Wb, fr, 150, cap)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(bdir, "longrun.csv"), index=False)
    pd.set_option("display.width", 300)
    print(df.round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
