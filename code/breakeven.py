"""回本分析：把考核月費、重考費、啟用費（或免啟用費方案的較高月費）、匯費都算成本，
記錄 (1) 考過要多久、花多少；(2) 累計實拿出金 ≥ 累計所有費用（回本）要多久；(3) 回本前資金帳戶爆掉的機率；
(4) 回本後到第 3、5 年底多賺多少。單一帳戶，資金帳戶爆掉就重買考核。5 年，區塊重抽。
資金帳戶玩法可以「回本前」和「回本後」用不同的風險與緩衝。
用法：python3 breakeven.py <bracket results 目錄>"""
import sys, os, itertools
import numpy as np, pandas as pd
import lifecycle as lc

YEARS = 5; H = 252 * YEARS; NP = 3000; BLOCK = 10
PLANS = {"standard": (49.0, 149.0), "noact": (95.0, 0.0)}   # (月費, 啟用費)


def boot(R, W, rng):
    n = len(R); nb = H // BLOCK + 1
    st = rng.integers(0, n - BLOCK, size=(NP, nb))
    idx = (st[:, :, None] + np.arange(BLOCK)[None, None, :]).reshape(NP, -1)[:, :H]
    return R[idx], W[idx]


def run(R, W, rc=500.0, plan="standard", mode1=("fixed", 500.0), keep1=1000.0, mode2=None, keep2=None,
        cap=1000.0, path="standard"):
    """mode = ("fixed", 每筆金額) 或 ("frac", 緩衝比例)。mode1/keep1 回本前，mode2/keep2 回本後（None = 同回本前）。"""
    mode2 = mode2 or mode1; keep2 = keep1 if keep2 is None else keep2
    monthly, act_fee = PLANS[plan]
    n = R.shape[0]
    phase = np.zeros(n, int); bal = np.zeros(n); mll = np.full(n, -2000.0)
    tdays = np.zeros(n, int); cdays = np.zeros(n, int)
    since = np.zeros(n); wins = np.zeros(n, int); best = np.zeros(n); npay = np.zeros(n, int)
    fees = np.full(n, monthly); paid = np.zeros(n)
    first_pass = np.full(n, np.inf); fees_at_pass = np.full(n, np.nan); attempts = np.ones(n); att_at_pass = np.full(n, np.nan)
    be_day = np.full(n, np.inf); blown_before_be = np.zeros(n, bool); blowups = np.zeros(n, int)
    net_y3 = np.zeros(n)
    for d in range(H):
        r, w = R[:, d], W[:, d]
        c = phase == 0; x = ~c
        be = np.isfinite(be_day)
        traded = r != 0
        cdays += c
        fees += np.where(c & (cdays % 21 == 0), monthly, 0.0)
        fail = c & traded & (bal + w * rc <= mll)
        pnl_c = np.minimum(r * rc, 1600.0)
        pnl_c = np.where(tdays >= 1, np.minimum(pnl_c, 3000.0 - bal), pnl_c)
        # 資金帳戶風險
        cush = bal - mll
        def risk_of(mode):
            return np.full(n, mode[1]) if mode[0] == "fixed" else np.clip(cush * mode[1], 150.0, cap)
        rk = np.where(be, risk_of(mode2), risk_of(mode1))
        keep = np.where(be, keep2, keep1)
        brk = x & traded & (bal + w * rk <= mll)
        pnl_x = np.where(brk, mll - bal, r * rk)
        pnl = np.where(c, pnl_c, pnl_x)
        bal = np.where(fail, 0.0, bal + pnl)
        tdays = np.where(fail, 0, tdays + traded)
        attempts += fail
        fees += np.where(fail, 49.0, 0.0)
        mll = np.where(c, np.where(fail, -2000.0, np.minimum(np.maximum(mll, bal - 2000.0), 0.0)),
                       np.where(npay > 0, 0.0, np.minimum(np.maximum(mll, bal - 2000.0), 0.0)))
        pas = c & ~fail & (bal >= 3000.0) & (tdays >= 2)
        # 出金
        since = np.where(x, since + pnl_x, since); wins = np.where(x, wins + (traded & (pnl_x >= 150)), wins)
        best = np.where(x, np.maximum(best, pnl_x), best)
        if path == "standard":
            elig = x & ~brk & (wins >= 5) & (since > 0); pcap = 2000.0
        else:
            elig = x & ~brk & (tdays >= 3) & (since > 0) & (best <= 0.4 * since); pcap = 3000.0
        amt = np.minimum(np.minimum(0.5 * bal, pcap), np.maximum(bal - keep, 0.0))
        do = elig & (amt >= 125)
        paid += np.where(do, 0.9 * amt - 30.0, 0.0)
        npay += do; bal -= np.where(do, amt, 0.0); mll = np.where(do, 0.0, mll)
        since = np.where(do, 0.0, since); wins = np.where(do, 0, wins); best = np.where(do, 0.0, best)
        tdays = np.where(do, 0, tdays)
        # 狀態轉換與記錄
        newpass = pas & np.isinf(first_pass)
        fees_at_pass = np.where(newpass, fees + act_fee, fees_at_pass)
        att_at_pass = np.where(newpass, attempts, att_at_pass)
        first_pass = np.where(newpass, d, first_pass)
        fees += np.where(pas, act_fee, 0.0) + np.where(brk, 49.0, 0.0)
        blown_before_be |= brk & ~be
        blowups += brk
        reset = pas | brk
        bal = np.where(reset, 0.0, bal); mll = np.where(reset, -2000.0, mll)
        tdays = np.where(reset, 0, tdays); cdays = np.where(reset, 0, cdays)
        since = np.where(reset, 0.0, since); wins = np.where(reset, 0, wins); best = np.where(reset, 0.0, best)
        npay = np.where(reset, 0, npay)
        phase = np.where(pas, 1, np.where(brk, 0, phase))
        be_day = np.where(~be & (paid > 0) & (paid >= fees), d, be_day)
        if d == 3 * 252 - 1:
            net_y3 = paid - fees
    net5 = paid - fees
    def q(a, p):
        a = a[np.isfinite(a)]
        return float(np.percentile(a, p)) if len(a) else np.nan
    m = 21.0
    return dict(pass_month_med=round(q(first_pass, 50) / m, 1), pass_month_p80=round(q(first_pass, 80) / m, 1),
                p_pass_6m=float((first_pass < 6 * 21).mean()), cost_to_pass_med=round(float(np.nanmedian(fees_at_pass))),
                attempts_med=float(np.nanmedian(att_at_pass)), attempts_p80=float(np.nanpercentile(att_at_pass, 80)),
                p_be_1y=float((be_day < 252).mean()), p_be_2y=float((be_day < 504).mean()), p_be_3y=float((be_day < 756).mean()),
                p_be_5y=float((be_day < H).mean()), be_month_med=round(q(be_day, 50) / m, 1),
                p_blow_before_be=float(blown_before_be.mean()),
                net_y3=round(float(net_y3.mean())), net_y5=round(float(net5.mean())), median_net_y5=round(float(np.median(net5))),
                blowups_5y=round(float(blowups.mean()), 2))


CONFIGS = {
    # 名稱: (mode1, keep1, mode2, keep2, cap, path)
    "05版 固定$500 留$1,000 一致性": (("fixed", 500.0), 1000.0, None, None, 1000.0, "consistency"),
    "06版 緩衝15% 留$2,000": (("frac", 0.15), 2000.0, None, None, 500.0, "standard"),
    "07版 緩衝10% 存到$5,000": (("frac", 0.10), 5000.0, None, None, 1000.0, "standard"),
    "緩衝10% 留$2,000": (("frac", 0.10), 2000.0, None, None, 1000.0, "standard"),
    "緩衝15% 留$1,000": (("frac", 0.15), 1000.0, None, None, 500.0, "standard"),
    "緩衝20% 留$2,000": (("frac", 0.20), 2000.0, None, None, 500.0, "standard"),
    "先回本:緩衝15%留$1,000→後:10%存$5,000": (("frac", 0.15), 1000.0, ("frac", 0.10), 5000.0, 1000.0, "standard"),
    "先回本:緩衝10%留$1,000→後:10%存$5,000": (("frac", 0.10), 1000.0, ("frac", 0.10), 5000.0, 1000.0, "standard"),
    "先回本:緩衝15%留$2,000→後:10%存$5,000": (("frac", 0.15), 2000.0, ("frac", 0.10), 5000.0, 1000.0, "standard"),
    "先回本:緩衝20%留$1,000→後:10%存$5,000": (("frac", 0.20), 1000.0, ("frac", 0.10), 5000.0, 1000.0, "standard"),
    "先回本:緩衝15%留$1,000→後:10%存$3,000": (("frac", 0.15), 1000.0, ("frac", 0.10), 3000.0, 1000.0, "standard"),
}


def main(bdir):
    rng = np.random.default_rng(81)
    days, R, W = lc.series_narrow(bdir, 1.0, 0.4, 2.0)
    y = days // 10000; n = len(R); cut = int(n * 0.7)
    i25 = int(np.argmax(y >= 2025))
    data = {"all": (R, W), "oos": (R[cut:], W[cut:]), "y25": (R[i25:], W[i25:]), "zero_edge": lc.zero_edge(R, W)}
    rows = []
    for seg, (Rs, Ws) in data.items():
        Rb, Wb = boot(Rs, Ws, rng)
        for name, (m1, k1, m2, k2, cap, path) in CONFIGS.items():
            for rc, plan in itertools.product([300.0, 500.0, 750.0, 1000.0], ["standard", "noact"]):
                res = run(Rb, Wb, rc, plan, m1, k1, m2, k2, cap, path)
                rows.append(dict(seg=seg, config=name, rc=rc, plan=plan, **res))
        print(seg, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(bdir, "breakeven.csv"), index=False)


if __name__ == "__main__":
    main(sys.argv[1])
