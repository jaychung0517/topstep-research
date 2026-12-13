"""多個帳戶同時跑同一套訊號（Topstep 允許最多 5 個資金帳戶，允許自己帳戶間複製下單、禁止對沖）。
比較：1 個帳戶、5 個同時開、5 個每 3 個月錯開、5 個『階梯式』（前一個帳戶領到第一次出金才買下一個考核）。
每個帳戶：考核（每筆 $500、月費 $49、失敗 $49、考過 $149）→ 資金帳戶（每筆 = 緩衝×frac，最少 $150，最多 cap；
標準出金；出金後至少留 keep）→ 爆掉就重買考核。5 年，區塊重抽 2,000 條路徑，所有帳戶同一天看到同樣的交易結果。
用法：python3 portfolio.py <bracket results 目錄>"""
import sys, os, itertools
import numpy as np, pandas as pd
import lifecycle as lc

YEARS = 5; H = 252 * YEARS; NP = 2000; BLOCK = 10


def boot(R, W, rng):
    n = len(R); nb = H // BLOCK + 1
    st = rng.integers(0, n - BLOCK, size=(NP, nb))
    idx = (st[:, :, None] + np.arange(BLOCK)[None, None, :]).reshape(NP, -1)[:, :H]
    return R[idx], W[idx]


def portfolio(R, W, N=1, start="together", frac=0.10, cap=1000.0, keep=5000.0, rc=500.0):
    P = R.shape[0]
    sh = (P, N)
    started = np.zeros(sh, bool)
    phase = np.zeros(sh, int)                    # 0 考核 1 資金帳戶
    bal = np.zeros(sh); mll = np.full(sh, -2000.0)
    tdays = np.zeros(sh, int); cdays = np.zeros(sh, int)
    since = np.zeros(sh); wins = np.zeros(sh, int); npay = np.zeros(sh, int); npay_tot = np.zeros(sh, int)
    fees = np.zeros(sh); paid_y = np.zeros((P, YEARS)); blown = np.zeros(sh, int)
    reached = np.zeros(sh, bool)
    for d in range(H):
        # 決定哪些帳戶開始
        if start == "together":
            new = ~started
        elif start == "stagger":
            new = ~started & (np.arange(N)[None, :] * 63 <= d)
        elif start == "ladder":   # 帳戶 k 在帳戶 k−1 第一次出金後才開始
            prev_paid = np.concatenate([np.ones((P, 1), bool), npay_tot[:, :-1] > 0], axis=1)
            new = ~started & prev_paid
        else:   # ladder_bal：帳戶 k 在帳戶 k−1 的資金帳戶餘額曾到 $2,500（最大虧損線已鎖在 0）才開始
            prev_ok = np.concatenate([np.ones((P, 1), bool), reached[:, :-1]], axis=1)
            new = ~started & prev_ok
        fees += np.where(new, 49.0, 0.0); started |= new
        r = R[:, d][:, None]; w = W[:, d][:, None]
        act = started
        c = act & (phase == 0); x = act & (phase == 1)
        traded = act & (r != 0)
        # 考核
        cdays += c
        fees += np.where(c & (cdays % 21 == 0), 49.0, 0.0)
        fail = c & (bal + w * rc <= mll)
        pnl_c = np.minimum(r * rc, 1600.0)
        pnl_c = np.where(tdays >= 1, np.minimum(pnl_c, 3000.0 - bal), pnl_c)
        # 資金帳戶
        rk = np.clip((bal - mll) * frac, 150.0, cap)
        brk = x & (r != 0) & (bal + w * rk <= mll)
        pnl_x = np.where(brk, mll - bal, r * rk)
        pnl = np.where(c, pnl_c, np.where(x, pnl_x, 0.0))
        bal = np.where(fail, 0.0, bal + pnl)
        tdays = np.where(fail, 0, tdays + traded)
        mll_c = np.where(fail, -2000.0, np.minimum(np.maximum(mll, bal - 2000.0), 0.0))
        mll_x = np.where(npay > 0, 0.0, np.minimum(np.maximum(mll, bal - 2000.0), 0.0))
        mll = np.where(c, mll_c, np.where(x, mll_x, mll))
        fees += np.where(fail, 49.0, 0.0)
        pas = c & ~fail & (bal >= 3000.0) & (tdays >= 2)
        # 出金
        since = np.where(x, since + pnl_x, since); wins = np.where(x, wins + (traded & (pnl_x >= 150)), wins)
        amt = np.minimum(np.minimum(0.5 * bal, 2000.0), np.maximum(bal - keep, 0.0))
        do = x & ~brk & (wins >= 5) & (since > 0) & (amt >= 125)
        paid_y[:, d // 252] += np.where(do, 0.9 * amt - 30.0, 0.0).sum(1)
        npay += do; npay_tot += do
        bal -= np.where(do, amt, 0.0); mll = np.where(do, 0.0, mll)
        since = np.where(do, 0.0, since); wins = np.where(do, 0, wins)
        reached |= x & (bal >= 2500.0)
        # 狀態轉換
        fees += np.where(pas, 149.0, 0.0) + np.where(brk, 49.0, 0.0)
        blown += brk
        reset = pas | brk
        bal = np.where(reset, 0.0, bal); mll = np.where(reset, -2000.0, mll)
        tdays = np.where(reset, 0, tdays); cdays = np.where(reset, 0, cdays)
        since = np.where(reset, 0.0, since); wins = np.where(reset, 0, wins); npay = np.where(reset, 0, npay)
        phase = np.where(pas, 1, np.where(brk, 0, phase))
    net = paid_y.sum(1) - fees.sum(1)
    res = dict(any_blown=float((blown.sum(1) > 0).mean()), blowups_per_path=round(float(blown.sum(1).mean()), 2),
               fees_5y=round(float(fees.sum(1).mean())))
    for yi in range(YEARS):
        res[f"paid_y{yi+1}"] = round(float(paid_y[:, yi].mean()))
    res.update(net_5y=round(float(net.mean())), median_net_5y=round(float(np.median(net))), p_net_pos=float((net > 0).mean()),
               p_net_lt_minus1000=float((net < -1000).mean()), accounts_opened=round(float(started.sum(1).mean()), 1))
    return res


def main(bdir):
    rng = np.random.default_rng(71)
    days, R, W = lc.series_narrow(bdir, 1.0, 0.4, 2.0)
    y = days // 10000; n = len(R); cut = int(n * 0.7)
    data = {"all": (R, W), "oos": (R[cut:], W[cut:]),
            "y25": (R[int(np.argmax(y >= 2025)):], W[int(np.argmax(y >= 2025)):]),
            "zero_edge": lc.zero_edge(R, W)}
    rows = []
    for seg, (Rs, Ws) in data.items():
        Rb, Wb = boot(Rs, Ws, rng)
        for (N, st), (fr, cap, keep) in itertools.product(
                [(1, "together"), (5, "together"), (5, "stagger"), (5, "ladder"), (5, "ladder_bal")],
                [(0.10, 1000, 5000), (0.15, 500, 2000)]):
            res = portfolio(Rb, Wb, N, st, fr, cap, keep)
            rows.append(dict(seg=seg, N=N, start=st, frac=fr, cap=cap, keep=keep, **res))
            print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(bdir, "portfolio.csv"), index=False)


if __name__ == "__main__":
    main(sys.argv[1])
