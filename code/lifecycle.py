"""完整流程模擬：買考核 → 考過 → 資金帳戶（XFA）→ 出金，一年（252 個交易日）。
目標不是考過率，而是「一年下來實際拿到多少錢、扣掉所有費用後是賺是賠、資金帳戶多常爆掉」。

規則（Topstep 50K，官方說明頁 2026-12 查）：
  考核：目標 +$3,000、MLL $2,000 追收盤餘額鎖在 0、至少 2 個交易日、單日 ≤ $1,600（一致性）。
        Standard 方案月費 $49（每 21 個交易日收一次）、失敗重來 $49、考過啟用費 $149。
  XFA：起始 $0、MLL −$2,000 追收盤餘額鎖在 0；**每次出金後 MLL 永久變 $0**。
        Standard 出金：自上次出金後 5 個 ≥$150 的日子（出金當天不算）、淨利 > 0；
                        每次最多餘額 50%、上限 $2,000、最少 $125。
        Consistency 出金：至少 3 個交易日、最大單日 ≤ 總淨利 40%；每次最多 50%、上限 $3,000。
        分潤 90%，國際電匯每次 $30。XFA 爆掉 → 重新買考核（不買 Back2Funded）。
做法：把每天的結果（R 與當天最差浮動 W）用 10 天一塊的區塊重抽，做出 2,000 條一年路徑，
      分別用全期、樣本外（後 30%）、2025–2026 的日子當母體。

用法：python3 lifecycle.py <bracket results 目錄> <paths results 目錄>
"""
import sys, os, itertools
import numpy as np
import pandas as pd

H, NP, BLOCK = 252, 2000, 10


def boot(R, W, rng):
    n = len(R)
    nb = H // BLOCK + 1
    starts = rng.integers(0, n - BLOCK, size=(NP, nb))
    idx = (starts[:, :, None] + np.arange(BLOCK)[None, None, :]).reshape(NP, -1)[:, :H]
    return R[idx], W[idx]


def lifecycle(R, W, rc=500.0, rx=300.0, keep=0.0, path="standard", scale_k=0.0, combine_cap=1600.0, frac=0.0, floor=150.0):
    """R, W: (路徑, 天)。rc 考核每筆風險；rx 資金帳戶每筆風險；keep 出金後至少留在帳戶的餘額；
    frac > 0 時資金帳戶風險 = 緩衝 × frac，介於 floor 與 rx 之間（緩衝變厚才加碼）。
    scale_k > 0 時資金帳戶風險 = min(rx, (餘額 − MLL)/scale_k)，越接近爆掉越小。"""
    n = R.shape[0]
    phase = np.zeros(n, int)                 # 0 考核、1 資金帳戶
    bal = np.zeros(n); mll = np.full(n, -2000.0)
    tdays = np.zeros(n, int); cdays = np.zeros(n, int)
    fees = np.full(n, 49.0)                  # 第一個月
    paid = np.zeros(n); npay = np.zeros(n, int)
    wins = np.zeros(n, int); since = np.zeros(n); best = np.zeros(n)
    blown = np.zeros(n, int); passed = np.zeros(n, int)
    first_pay_day = np.full(n, np.nan); third_pay_day = np.full(n, np.nan)
    for d in range(H):
        r, w = R[:, d], W[:, d]
        traded = r != 0
        c = phase == 0
        x = ~c
        # ---- 考核 ----
        cdays += c
        fees += np.where(c & (cdays % 21 == 0), 49.0, 0.0)
        fail = c & (bal + w * rc <= mll)
        pnl_c = np.minimum(r * rc, combine_cap)
        pnl_c = np.where(tdays >= 1, np.minimum(pnl_c, 3000.0 - bal), pnl_c)
        bal_c = np.where(fail, 0.0, bal + pnl_c)
        tdays_c = np.where(fail, 0, tdays + traded)
        fees += np.where(fail, 49.0, 0.0)
        mll_c = np.where(fail, -2000.0, np.minimum(np.maximum(mll, bal_c - 2000.0), 0.0))
        pas = c & ~fail & (bal_c >= 3000.0) & (tdays_c >= 2)
        # ---- 資金帳戶 ----
        cushion = bal - mll
        risk = np.full(n, rx)
        if scale_k > 0:
            risk = np.minimum(rx, np.maximum(cushion - 50.0, 0.0) / scale_k)
        if frac > 0:                          # 每筆 = 緩衝 × frac，最少 floor（約 1 口微型），最多 rx
            risk = np.clip(cushion * frac, floor, rx)
        brk = x & ((bal + w * risk <= mll) | (risk < 25))
        pnl_x = r * risk
        bal_x = bal + pnl_x
        since_x = since + pnl_x
        wins_x = wins + (pnl_x >= 150)
        tdx = tdays + traded
        best_x = np.maximum(best, pnl_x)
        mll_x = np.where(npay > 0, 0.0, np.minimum(np.maximum(mll, bal_x - 2000.0), 0.0))
        if path == "standard":
            elig = x & ~brk & (wins_x >= 5) & (since_x > 0)
            cap = 2000.0
        else:
            elig = x & ~brk & (tdx >= 3) & (since_x > 0) & (best_x <= 0.4 * since_x)
            cap = 3000.0
        amt = np.minimum(np.minimum(0.5 * bal_x, cap), np.maximum(bal_x - keep, 0.0))
        do = elig & (amt >= 125.0)
        paid += np.where(do, 0.9 * amt - 30.0, 0.0)
        npay += do
        first_pay_day = np.where(do & (npay == 1) & np.isnan(first_pay_day), d, first_pay_day)
        third_pay_day = np.where(do & (npay == 3) & np.isnan(third_pay_day), d, third_pay_day)
        bal_x = bal_x - np.where(do, amt, 0.0)
        mll_x = np.where(do, 0.0, mll_x)
        # ---- 合併狀態 ----
        bal = np.where(c, np.where(pas, 0.0, bal_c), np.where(brk, 0.0, bal_x))
        mll = np.where(c, np.where(pas, -2000.0, mll_c), np.where(brk, -2000.0, mll_x))
        tdays = np.where(c, np.where(pas, 0, tdays_c), np.where(brk | do, 0, tdx))
        wins = np.where(x & ~brk, np.where(do, 0, wins_x), 0)
        since = np.where(x & ~brk, np.where(do, 0.0, since_x), 0.0)
        best = np.where(x & ~brk, np.where(do, 0.0, best_x), 0.0)
        fees += np.where(pas, 149.0, 0.0) + np.where(brk, 49.0, 0.0)   # 啟用費；爆掉後重買考核
        passed += pas; blown += brk
        cdays = np.where(pas | brk, 0, cdays)
        phase = np.where(pas, 1, np.where(brk, 0, phase))
    net = paid - fees
    return dict(passed_once=float((passed > 0).mean()), payout1=float((npay >= 1).mean()), payout3=float((npay >= 3).mean()),
                xfa_blown=float((blown > 0).mean()), blown_per_funded=round(float(blown.sum() / max(passed.sum(), 1)), 2),
                mean_paid=round(float(paid.mean())), mean_fees=round(float(fees.mean())), mean_net=round(float(net.mean())),
                median_net=round(float(np.median(net))), p_net_pos=float((net > 0).mean()),
                days_to_1st_pay=float(np.nanmedian(first_pay_day)) if np.isfinite(first_pay_day).any() else np.nan)


def series_narrow(bdir, cut=1.0, ks=0.4, r=2.0):
    legs = []
    for mkt in ["NQ", "ES"]:
        z = np.load(os.path.join(bdir, f"bracket_{mkt}.npz"))
        KS, RS = list(z["ks"]), list(z["rs"])
        Rm = z["R_NB1"][:, KS.index(ks), RS.index(r)].astype(float)
        Wm = z["W_NB1"][:, KS.index(ks), RS.index(r)].astype(float)
        f = z["f_on_range_z"]
        keep = np.isfinite(f) & (f < cut) & np.isfinite(Rm)
        valid = np.isfinite(f)
        legs.append(pd.DataFrame({"R": np.where(keep, Rm, 0.0), "W": np.where(keep, np.minimum(Wm, 0), 0.0),
                                  "t": keep, "v": valid}, index=z["days"]))
    a, b = legs[0], legs[1]
    days = a.index.union(b.index)
    a, b = a.reindex(days), b.reindex(days)
    v = a["v"].fillna(False).astype(bool) | b["v"].fillna(False).astype(bool)
    n = a["t"].fillna(False).astype(int) + b["t"].fillna(False).astype(int)
    R = (a["R"].fillna(0) + b["R"].fillna(0)) / n.clip(lower=1)
    W = (a["W"].fillna(0) + b["W"].fillna(0)) / n.clip(lower=1)
    return days.to_numpy()[v.to_numpy()], R[v].to_numpy(), W[v].to_numpy()


def series_nb(pdir, mkt="NQ"):
    p = np.load(os.path.join(pdir, f"paths_{mkt}.npz"))
    k = "NB_m1.0_30min_bound"
    ok = p[k + "__ok"]
    R = p[k + "__close"][:, -1].astype(float)
    W = np.minimum(np.nanmin(p[k + "__worst"], axis=1), 0).astype(float)
    return p["days"][ok], R[ok], W[ok]


def zero_edge(R, W):
    t = R != 0
    mu = R[t].mean()
    return np.where(t, R - mu, 0.0), np.where(t, W - mu, 0.0)


def main(bdir, pdir):
    rng = np.random.default_rng(11)
    strategies = {
        "窄幅順勢 2R": series_narrow(bdir, 1.0, 0.4, 2.0),
        "窄幅順勢 3R": series_narrow(bdir, 1.0, 0.4, 3.0),
        "窄幅順勢 1R": series_narrow(bdir, 1.0, 0.4, 1.0),
        "噪音邊界全天": series_nb(pdir, "NQ"),
    }
    d0, R0, W0 = strategies["窄幅順勢 2R"]
    strategies["零優勢（窄幅 2R 形狀）"] = (d0, *zero_edge(R0, W0))
    configs = []
    for rc, rx, keep, path, sk in itertools.product([500], [150, 250, 350, 500], [0, 1000, 2000],
                                                    ["standard", "consistency"], [0, 4]):
        configs.append(dict(rc=rc, rx=rx, keep=keep, path=path, scale_k=sk))
    rows = []
    for sname, (days, R, W) in strategies.items():
        y = days // 10000
        n = len(R); cut = int(n * 0.7)
        segs = {"all": slice(0, n), "oos": slice(cut, n), "y25": slice(int(np.argmax(y >= 2025)), n)}
        for seg, sl in segs.items():
            Rb, Wb = boot(R[sl], W[sl], rng)
            for cfg in configs:
                res = lifecycle(Rb, Wb, **cfg)
                rows.append(dict(strategy=sname, seg=seg, **cfg, **res))
            best = max([r for r in rows if r["strategy"] == sname and r["seg"] == seg], key=lambda r: r["mean_net"])
            print(sname, seg, {k: best[k] for k in ["rx", "keep", "path", "scale_k", "payout1", "payout3", "xfa_blown", "mean_net", "p_net_pos"]}, flush=True)
    df = pd.DataFrame(rows)
    out = os.path.join(bdir, "lifecycle.csv")
    df.to_csv(out, index=False)
    print("寫出", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
