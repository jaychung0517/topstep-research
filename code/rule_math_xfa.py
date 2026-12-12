"""Express Funded Account with NO edge: expected trader payout per funded
account for simple bracket policies (one bracket per day, +W / -L).
Rules (50K XFA, Standard payout path): start 0, MLL -2000 trails end-of-day
balance and locks at 0; payout after 5 days with net >= +150 and net > 0
since last payout; payout = min(50% balance, 2000), trader keeps 90%;
after the first payout the MLL is 0. Horizon 120 trading days.
"""
import numpy as np, itertools, json
rng = np.random.default_rng(7)
N, H, COST = 20000, 120, 10.0

def run(W, L, wait_bal, edge=0.0):
    bal = np.zeros(N); peak = np.zeros(N); mll = np.full(N, -2000.0)
    alive = np.ones(N, bool); wins = np.zeros(N, int); paid = np.zeros(N)
    since = np.zeros(N); npay = np.zeros(N, int)
    p = (L * (1 + edge) - COST) / (W + L)
    for d in range(H):
        Ld = np.minimum(L, bal - mll - 50)          # never risk more than the cushion
        Ld = np.where(alive, np.maximum(Ld, 0), 0)
        act = alive & (Ld >= 50)
        pd = (Ld * (1 + edge) - COST) / (W + Ld + 1e-9)
        win = rng.random(N) < pd
        pnl = np.where(act, np.where(win, W, -Ld), 0.0)
        bal += pnl; since += pnl
        dead = act & (bal <= mll); alive &= ~dead
        wins += (act & (pnl >= 150)).astype(int)
        mll = np.where(npay > 0, 0.0, np.minimum(np.maximum(mll, bal - 2000), 0.0))
        ok = alive & (wins >= 5) & (since > 0) & (bal >= wait_bal)
        amt = np.where(ok, np.minimum(0.5 * bal, 2000), 0)
        paid += 0.9 * amt; bal -= amt; npay += ok; wins = np.where(ok, 0, wins); since = np.where(ok, 0, since)
        mll = np.where(npay > 0, 0.0, mll)
        alive &= ~(ok & (bal <= 0))
    return dict(W=W, L=L, wait=wait_bal, any_payout=float((npay > 0).mean()), mean_paid=float(paid.mean()),
                median_paid=float(np.median(paid)), alive_end=float(alive.mean()))

res = []
for W, L, wb in itertools.product([160, 200, 300, 500, 800, 1600], [100, 200, 300, 500], [0, 1500, 3000, 4000]):
    res.append(run(W, L, wb))
res.sort(key=lambda r: -r["mean_paid"])
for r in res[:12]: print(r)
print("--- best 'high win rate' (W<=300):")
for r in [x for x in res if x["W"] <= 300][:5]: print(r)
json.dump(res, open("rule_math_xfa.json", "w"), indent=1)
