"""需要多少優勢才值得考?在固定 2R 停利下,不同「每筆期望值」× 不同每筆風險金額的考核通過率與 XFA 出金率。"""
import json, os
import numpy as np, pandas as pd
import topstep_sim as ts
rows = []
for edge in [0.0, 0.05, 0.10, 0.15, 0.20, 0.30]:
    # 停利 2R、輸 1.05R(含滑價)、每筆成本 0.05R → 勝率 p 解出期望值 edge
    p = (edge + 0.05 + 1.05) / (2.0 + 1.05)
    for risk in [150, 200, 250, 300, 400]:
        s = ts.ParamSampler(p, 2.0, trade_prob=0.9, seed=3)
        pol = ts.Policy(risk_combine=risk, risk_xfa=min(risk, 200))
        r = ts.monte_carlo(s, n=4000, pol=pol)
        rows.append(dict(edge_R_per_trade=edge, win_rate=round(p, 3), risk=risk,
                         combine_pass=round(r["combine_pass"], 3),
                         combine_days_median=r["combine_days_median"],
                         xfa_any_payout=round(r["xfa_any_payout"], 3),
                         xfa_blown_before_payout=round(r["xfa_blown_before_payout"], 3),
                         xfa_net_payout_mean_6m=round(r["xfa_net_payout_mean_6m"]),
                         end_to_end=round(r["end_to_end_payout_prob_single_try"], 3)))
df = pd.DataFrame(rows)
out = os.path.join(os.path.dirname(__file__), "..", "results", "edge_requirement.csv")
df.to_csv(out, index=False)
print(df.to_string(index=False))
