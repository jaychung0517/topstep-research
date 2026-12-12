"""換一個思路：先從 Topstep 規則反推（rule_math.py），再找符合的市場行為。

rule_math.py 的結論：沒有優勢時，最容易考過的每日分布是「小停損、大目標」（風險 $500 博 $1,600），
不是高勝率小目標。所以這裡把每一種進場訊號都配上固定停損/停利（bracket），量它在真實資料上
有沒有比「公平賭局」更好，並存下每天的結果給 Topstep 模擬用。

訊號（每天最多一筆，在訊號 K 收盤後的下一根開盤進場，含 1 tick 滑價）：
  RAND_L / RAND_S   開盤第二根（例如 09:35）直接做多 / 做空，當作基準
  NB1               噪音邊界第一次突破（30 分鐘檢查點），順勢
  GAPFADE           開盤跳空超過 0.5 倍平均日波動，反向回補
  ONFAKE            開盤後 2 小時內，突破隔夜（盤前）高/低點後收回來 → 反向（掃流動性）
  PDFAKE            同上，用前一天現貨時段高/低點
  TWFADE            10:30 後價格偏離當天均價（TWAP）超過 0.5 倍平均日波動 → 反向回均價
  ONBRK             開盤後 2 小時內收盤站上隔夜高點 / 跌破隔夜低點 → 順勢

bracket：停損距離 = ks × 平均日波動 × 開盤價；目標 = r × 停損；都沒碰到就在時段最後一根收盤出場。
同一根 K 同時碰到停損和目標時算停損（保守）。開盤跳過停損價就用開盤價成交。

另外存每天的盤勢特徵（跳空、隔夜區間、前日區間），給 regime_analysis 做盤勢過濾的樣本內/外檢驗。
輸出 results/bracket_{MKT}.npz 與 results/bracket_summary.csv。
"""
import os

import numpy as np
import pandas as pd

import backtest_orb as bo
import strategy_search as ss
from path_research import MARKETS as PMARKETS, DATA

MARKETS = {
    "NQ": dict(PMARKETS["NQ"]),
    "ES": dict(PMARKETS["ES"]),
    "YM": dict(PMARKETS["YM"]),
    "RTY": dict(PMARKETS["RTY"]),
    # 黃金倫敦時段（美東 03:00–11:30 = 台灣冬令 16:00–00:30），配合台灣晚上
    "GC_LDN": dict(file="gold_5m.csv", contract="MGC", pv=10.0, tick=0.10, comm=1.92, start="03:00", end="11:30"),
}
KS = [0.15, 0.25, 0.40]
RS = [1.0, 2.0, 3.0, 5.0, 99.0]       # 99 = 不設目標，只有停損與收盤出場
SIGNALS = ["RAND_L", "RAND_S", "NB1", "GAPFADE", "ONFAKE", "PDFAKE", "TWFADE", "ONBRK"]


def pre_session_levels(df, days, start):
    """每個交易日開盤前（前一天 18:00 ET 到當天開盤）的最高/最低。"""
    hh, mm = int(start[:2]), int(start[3:])
    idx = df.index
    hi, lo = df["high"].to_numpy(), df["low"].to_numpy()
    onh = np.full(len(days), np.nan)
    onl = np.full(len(days), np.nan)
    for i, d in enumerate(days):
        d = pd.Timestamp(d).tz_localize(idx.tz)
        a = d - pd.Timedelta(hours=6)                    # 前一天 18:00
        b = d + pd.Timedelta(hours=hh, minutes=mm)        # 當天開盤
        i0, i1 = idx.searchsorted(a), idx.searchsorted(b)
        if i1 - i0 >= 12:
            onh[i], onl[i] = hi[i0:i1].max(), lo[i0:i1].min()
    return onh, onl


def bracket(Op, H, L, C, j, side, entry, s, r, slip):
    """從第 j 根開始持有。回傳 (點數損益, 是否碰停損, 最差浮動點數)。"""
    nb = len(C)
    stop = entry - side * s
    tgt = entry + side * r * s
    worst = 0.0
    for k in range(j, nb):
        adv = (L[k] - entry) * side if side == 1 else (entry - H[k])
        worst = min(worst, adv)
        hit_stop = (L[k] <= stop) if side == 1 else (H[k] >= stop)
        hit_tgt = (H[k] >= tgt) if side == 1 else (L[k] <= tgt)
        if hit_stop:
            # 開盤就跳過停損：用開盤價；否則用停損價再加滑價
            fill = Op[k] if ((Op[k] <= stop) if side == 1 else (Op[k] >= stop)) else stop
            fill -= side * slip
            return (fill - entry) * side, True, min(worst, (fill - entry) * side)
        if hit_tgt:
            fill = Op[k] if ((Op[k] >= tgt) if side == 1 else (Op[k] <= tgt)) else tgt
            return (fill - entry) * side, False, worst
    ex = C[-1] - side * slip
    return (ex - entry) * side, False, worst


def signals_for_day(d, P, onh, onl, pdh, pdl, rng_side):
    """回傳 {訊號: (進場那根的 index, 方向)}；index 是下一根（用它的開盤進場）。"""
    O, C, H, L, Op = P["O"][d], P["C"][d], P["H"][d], P["L"][d], P["Op"][d]
    prevC, sig, tw, dm = P["prevC"][d], P["sigma"][d], P["twap"][d], P["day_move"][d]
    nb = len(C)
    out = {"RAND_L": (1, 1), "RAND_S": (1, -1)}
    if np.isfinite(prevC) and np.all(np.isfinite(sig)):
        ub = max(O, prevC) * (1 + sig)
        lb = min(O, prevC) * (1 - sig)
        for k in range(5, nb - 1, 6):
            if C[k] > ub[k]:
                out["NB1"] = (k + 1, 1); break
            if C[k] < lb[k]:
                out["NB1"] = (k + 1, -1); break
        gap = O / prevC - 1
        if abs(gap) > 0.5 * dm:
            out["GAPFADE"] = (1, -int(np.sign(gap)))
    for name, hi, lo_, kind in [("ONFAKE", onh, onl, "fade"), ("PDFAKE", pdh, pdl, "fade"), ("ONBRK", onh, onl, "brk")]:
        if not (np.isfinite(hi) and np.isfinite(lo_)):
            continue
        if O > hi or O < lo_:      # 開盤已經在區間外，不算
            continue
        for k in range(0, min(24, nb - 1)):
            if kind == "fade":
                if H[k] > hi and C[k] < hi:
                    out[name] = (k + 1, -1); break
                if L[k] < lo_ and C[k] > lo_:
                    out[name] = (k + 1, 1); break
            else:
                if C[k] > hi:
                    out[name] = (k + 1, 1); break
                if C[k] < lo_:
                    out[name] = (k + 1, -1); break
    for k in range(12, nb - 12):
        if C[k] > tw[k] * (1 + 0.5 * dm):
            out["TWFADE"] = (k + 1, -1); break
        if C[k] < tw[k] * (1 - 0.5 * dm):
            out["TWFADE"] = (k + 1, 1); break
    return out


def run_market(name, m):
    path = os.path.join(DATA, m["file"])
    if not os.path.exists(path):
        print(name, "沒有資料，略過")
        return None
    df = bo.load_csv(path)
    mats, nb = ss.session_matrix(df, m["start"], m["end"])
    P = ss.prepare(mats)
    days = P["days"]
    onh, onl = pre_session_levels(df, days, m["start"])
    pdh = np.r_[np.nan, P["H"][:-1].max(1)]
    pdl = np.r_[np.nan, P["L"][:-1].min(1)]
    gapd = np.r_[999, np.diff(pd.to_datetime(days)).astype("timedelta64[D]").astype(int)]
    pdh[gapd > 4] = np.nan; pdl[gapd > 4] = np.nan
    nd = len(days)
    slip = m["tick"]
    R = {s: np.full((nd, len(KS), len(RS)), np.nan, dtype=np.float32) for s in SIGNALS}
    WR = {s: np.full((nd, len(KS), len(RS)), np.nan, dtype=np.float32) for s in SIGNALS}
    side_arr = {s: np.zeros(nd, dtype=np.int8) for s in SIGNALS}
    ent_bar = {s: np.full(nd, -1, dtype=np.int16) for s in SIGNALS}
    for d in range(nd):
        dm = P["day_move"][d]
        if not np.isfinite(dm) or dm <= 0:
            continue
        sigs = signals_for_day(d, P, onh[d], onl[d], pdh[d], pdl[d], None)
        Op, H, L, C = P["Op"][d], P["H"][d], P["L"][d], P["C"][d]
        for sname, (j, side) in sigs.items():
            if j >= nb:
                continue
            entry = Op[j] + side * slip
            side_arr[sname][d] = side
            ent_bar[sname][d] = j
            for a, ks in enumerate(KS):
                s = ks * dm * P["O"][d]
                cost_pts = m["comm"] / m["pv"]          # 來回手續費換成點數（滑價已在價格裡）
                for b, r in enumerate(RS):
                    pts, _, worst = bracket(Op, H, L, C, j, side, entry, s, r, slip)
                    R[sname][d, a, b] = (pts - cost_pts) / s
                    WR[sname][d, a, b] = (worst - cost_pts) / s
    feats = dict(
        gap_z=(P["O"] / P["prevC"] - 1) / P["day_move"],
        on_range_z=(onh - onl) / (P["O"] * P["day_move"]),
        pd_range_z=(pdh - pdl) / (P["O"] * P["day_move"]),
        open_in_on=(P["O"] - onl) / (onh - onl),
        dm_px=P["day_move"] * P["O"],          # 1 倍平均日內波幅換成點數；停損點數 = stop_k × 這個
    )
    save_pv = m["pv"]
    dint = np.array([int(pd.Timestamp(x).strftime("%Y%m%d")) for x in days])
    save = dict(days=dint, ks=np.array(KS), rs=np.array(RS), pv=np.array(save_pv), **{f"f_{k}": v for k, v in feats.items()})
    for s in SIGNALS:
        save[f"R_{s}"] = R[s]; save[f"W_{s}"] = WR[s]; save[f"side_{s}"] = side_arr[s]; save[f"bar_{s}"] = ent_bar[s]
    np.savez_compressed(os.path.join(bo.RESULTS, f"bracket_{name}.npz"), **save)
    rows = []
    year = dint // 10000
    for s in SIGNALS:
        for a, ks in enumerate(KS):
            for b, r in enumerate(RS):
                x = R[s][:, a, b]
                ok = np.isfinite(x)
                if ok.sum() < 50:
                    continue
                xs, ys = x[ok], year[ok]
                cut = int(len(xs) * 0.7)
                t = lambda v: round(float(v.mean() / (v.std() / np.sqrt(len(v)))), 2) if len(v) > 5 and v.std() > 0 else 0.0
                rows.append(dict(market=name, signal=s, stop_k=ks, target_R=r, trades=int(ok.sum()),
                                 trade_rate=round(float(ok.mean()), 3), win=round(float((xs > 0).mean()), 3),
                                 R=round(float(xs.mean()), 4), t=t(xs),
                                 is_R=round(float(xs[:cut].mean()), 4), oos_R=round(float(xs[cut:].mean()), 4),
                                 r2025=round(float(xs[ys >= 2025].mean()), 4) if (ys >= 2025).sum() else np.nan,
                                 years_pos=int((pd.Series(xs).groupby(ys).mean() > 0).sum()),
                                 years=int(len(set(ys)))))
    summ = pd.DataFrame(rows)
    print(summ.sort_values("t", ascending=False).head(25).to_string())
    return summ


def main():
    os.makedirs(bo.RESULTS, exist_ok=True)
    out = []
    for name, m in MARKETS.items():
        s = run_market(name, m)
        if s is not None:
            out.append(s)
    if out:
        pd.concat(out).to_csv(os.path.join(bo.RESULTS, "bracket_summary.csv"), index=False)


if __name__ == "__main__":
    main()
