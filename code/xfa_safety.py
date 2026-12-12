"""資金帳戶（XFA）「不爆掉」優先的模擬。
從拿到資金帳戶那天開始（餘額 $0、最大虧損 −$2,000 跟著日終餘額往上移、到 0 鎖住；每次出金後永久 0），
跑兩年（504 個交易日），比較不同的每筆風險、出金後留多少緩衝、停手規則，主看一年與兩年內爆掉的機率。
爆掉：當天最差浮動（W×風險）碰到最大虧損線。爆掉就停止（不重買），用來算「這個帳戶」的存活率。
用法：python3 xfa_safety.py <bracket results 目錄>
"""
import sys, os, itertools
import numpy as np, pandas as pd
import lifecycle as lc

H, NP, BLOCK = 504, 4000, 10


def boot(R, W, rng):
    n = len(R)
    nb = H // BLOCK + 1
    st = rng.integers(0, n - BLOCK, size=(NP, nb))
    idx = (st[:, :, None] + np.arange(BLOCK)[None, None, :]).reshape(NP, -1)[:, :H]
    return R[idx], W[idx]


def xfa(R, W, mode="fixed", risk=250.0, frac=0.1, floor=150.0, cap=500.0, keep=0.0, path="consistency",
        pause_n=0, pause_days=0, dd_cut=0.0):
    """mode fixed：每筆固定 risk。mode frac：每筆 = 緩衝（餘額−最大虧損線）× frac，介於 floor 與 cap 之間。
    keep：出金後帳上至少留這麼多。pause_n>0：連虧 pause_n 筆後停 pause_days 個交易日。
    dd_cut>0：緩衝低於 dd_cut 就停止交易（帳戶保住但不再交易，算『停手』而非爆掉）。"""
    n = R.shape[0]
    bal = np.zeros(n); mll = np.full(n, -2000.0)
    alive = np.ones(n, bool); stopped = np.zeros(n, bool)
    npay = np.zeros(n, int); paid = np.zeros(n)
    tdays = np.zeros(n, int); since = np.zeros(n); best = np.zeros(n); wins = np.zeros(n, int)
    streak = np.zeros(n, int); pause = np.zeros(n, int)
    blown_day = np.full(n, np.inf); pay1_day = np.full(n, np.inf)
    paid_1y = np.zeros(n)
    for d in range(H):
        r, w = R[:, d], W[:, d]
        act = alive & ~stopped & (pause == 0)
        pause = np.maximum(pause - 1, 0)
        cush = bal - mll
        if mode == "fixed":
            rk = np.full(n, risk)
        else:
            rk = np.clip(cush * frac, floor, cap)
        rk = np.where(act, rk, 0.0)
        traded = act & (r != 0)
        brk = traded & (bal + w * rk <= mll)
        pnl = np.where(traded, r * rk, 0.0)
        pnl = np.where(brk, mll - bal, pnl)
        bal = bal + pnl
        blown_day = np.where(brk, d, blown_day)
        alive &= ~brk
        # 連虧計數
        streak = np.where(traded, np.where(pnl < 0, streak + 1, 0), streak)
        if pause_n > 0:
            hit = traded & (streak >= pause_n)
            pause = np.where(hit, pause_days, pause)
            streak = np.where(hit, 0, streak)
        # 出金條件
        since += pnl; best = np.maximum(best, pnl); tdays += traded; wins += traded & (pnl >= 150)
        mll = np.where(npay > 0, 0.0, np.minimum(np.maximum(mll, bal - 2000.0), 0.0))
        if path == "standard":
            elig = alive & (wins >= 5) & (since > 0); pcap = 2000.0
        else:
            elig = alive & (tdays >= 3) & (since > 0) & (best <= 0.4 * since); pcap = 3000.0
        amt = np.minimum(np.minimum(0.5 * bal, pcap), np.maximum(bal - keep, 0.0))
        do = elig & (amt >= 125.0)
        net_amt = np.where(do, 0.9 * amt - 30.0, 0.0)
        paid += net_amt
        if d < 252:
            paid_1y += net_amt
        npay += do
        pay1_day = np.where(do & np.isinf(pay1_day), d, pay1_day)
        bal -= np.where(do, amt, 0.0)
        mll = np.where(do, 0.0, mll)
        since = np.where(do, 0.0, since); best = np.where(do, 0.0, best)
        tdays = np.where(do, 0, tdays); wins = np.where(do, 0, wins)
        if dd_cut > 0:
            stopped |= alive & ((bal - mll) < dd_cut)
    left = np.where(alive, bal, 0.0)
    return dict(blown_1y=float((blown_day < 252).mean()), blown_2y=float((blown_day < 504).mean()),
                stopped_2y=float((stopped & alive).mean()),
                pay1_1y=float((pay1_day < 252).mean()), pay1_2y=float((pay1_day < 504).mean()),
                pay3_2y=float((npay >= 3).mean()),
                paid_1y=round(float(paid_1y.mean())), paid_2y=round(float(paid.mean())),
                med_paid_2y=round(float(np.median(paid))), left_2y=round(float(left.mean())),
                days_pay1=float(np.median(pay1_day[np.isfinite(pay1_day)])) if np.isfinite(pay1_day).any() else np.nan)


def policies():
    out = []
    for rk in [150, 250, 350, 500]:
        out.append(dict(mode="fixed", risk=rk))
    for fr, cap in itertools.product([0.05, 0.075, 0.1, 0.15], [300, 500, 1000]):
        out.append(dict(mode="frac", frac=fr, floor=150, cap=cap))
    return out


def run(series, rng, segs_names=("all", "oos", "y25"), haircut=None):
    days, R, W = series
    y = days // 10000
    n = len(R); cut = int(n * 0.7)
    segs = {"all": slice(0, n), "oos": slice(cut, n), "y25": slice(int(np.argmax(y >= 2025)), n)}
    rows = []
    for seg in segs_names:
        Rs, Ws = R[segs[seg]], W[segs[seg]]
        if haircut is not None:            # 每筆優勢打折（扣掉 haircut R）
            t = Rs != 0
            Rs = np.where(t, Rs - haircut, 0.0); Ws = np.where(t, Ws - haircut, 0.0)
        Rb, Wb = boot(Rs, Ws, rng)
        t = Rs != 0
        for pol in policies():
            for keep, path in itertools.product([0, 2000, 3000, 5000], ["standard", "consistency"]):
                for pn in [0, 3]:
                    res = xfa(Rb, Wb, keep=keep, path=path, pause_n=pn, pause_days=10 if pn else 0, **pol)
                    rows.append(dict(seg=seg, edge_R=round(float(Rs[t].mean()), 3), trades_per_yr=round(float(t.mean() * 252)),
                                     **pol, keep=keep, path=path, pause_n=pn, **res))
    return rows


def main(bdir):
    rng = np.random.default_rng(21)
    rows = []
    s = lc.series_narrow(bdir, 1.0, 0.4, 2.0)
    for r in run(s, rng):
        rows.append(dict(strategy="窄幅順勢 2R", **r))
    for r in run(s, rng, segs_names=("all",), haircut=0.1):
        rows.append(dict(strategy="窄幅順勢 2R（每筆優勢扣 0.1R 壓力測試）", **r))
    d0, R0, W0 = s
    for r in run((d0, *lc.zero_edge(R0, W0)), rng, segs_names=("all",)):
        rows.append(dict(strategy="零優勢", **r))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(bdir, "xfa_safety.csv"), index=False)
    print(len(df), "rows")


if __name__ == "__main__":
    main(sys.argv[1])
