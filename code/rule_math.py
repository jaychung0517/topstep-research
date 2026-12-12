"""Rule math: with NO edge (every bracket is a fair bet), which daily
win/loss shape gives the best chance to pass the Topstep 50K Combine,
and what is that best chance?

State = (balance b, MLL level m). Each day one bracket: +W with prob p,
-L with prob 1-p. Fair bet: p = L/(W+L); costs lower p by cost/(W+L).
'edge' adds probability points to p (a real edge).
Rules: target +3000, MLL trails end-of-day balance by 2000, locks at 0,
touching it = fail (bracket loss is capped so it never overshoots),
best day <= 1600 (55% consistency), >= 2 days (automatic).
Vectorised value iteration on a $50 grid.
"""
import numpy as np, json

U = 50

def build(target=3000, mll0=2000, daycap=1600, lock=0, lcap=None):
    bs = np.arange(-mll0, target, U)
    ms = np.arange(-mll0, lock + U, U)
    nb, nm = len(bs), len(ms)
    Ws = np.arange(U, daycap + U, U)
    Ls = np.arange(U, (lcap or mll0 + target) + U, U)
    W, L = np.meshgrid(Ws, Ls, indexing="ij"); W = W.ravel(); L = L.ravel()
    S = nb * nm
    FAIL, PASS = S, S + 1
    B = np.repeat(bs, nm); M = np.tile(ms, nb)
    valid_state = B > M
    def nxt(bn):
        mn = np.minimum(np.maximum(M[:, None], bn - mll0), lock)
        bi = np.clip((bn - bs[0]) // U, 0, nb - 1)
        mi = np.clip((mn - ms[0]) // U, 0, nm - 1)
        idx = bi * nm + mi
        idx = np.where(bn >= target, PASS, idx)
        idx = np.where(bn <= mn, FAIL, idx)
        return idx
    bw = np.minimum(B[:, None] + W[None, :], target)
    iw = nxt(bw)
    il = nxt(B[:, None] - L[None, :])
    ok = (L[None, :] < (B - M)[:, None]) & (W[None, :] <= np.maximum(target - B, U)[:, None] + U - 1)
    return dict(bs=bs, ms=ms, nm=nm, W=W, L=L, iw=iw, il=il, ok=ok, S=S, valid=valid_state)

def solve(g, edge=0.0, cost=10.0, iters=3000, tol=1e-9):
    W, L = g["W"], g["L"]
    # edge is in R per trade: expected value = edge * L
    p = np.clip((L * (1 + edge) - cost) / (W + L), 0, 1)
    V = np.zeros(g["S"] + 2); V[-1] = 1.0
    for it in range(iters):
        Q = p[None, :] * V[g["iw"]] + (1 - p[None, :]) * V[g["il"]]
        Q = np.where(g["ok"], Q, -1)
        Vn = Q.max(1); Vn = np.where(g["valid"], np.maximum(Vn, 0), 0)
        d = np.abs(Vn - V[:-2]).max(); V[:-2] = Vn
        if d < tol: break
    a = Q.argmax(1)
    return V, a

if __name__ == "__main__":
    import sys
    res = []
    for lcap in [300, 500, 750, 1000, 2000]:
        g = build(lcap=lcap)
        nm, bs, ms = g["nm"], g["bs"], g["ms"]
        s0 = list(bs).index(0) * nm + list(ms).index(-2000)
        for edge in [0.0, 0.05, 0.10, 0.20]:
            V, a = solve(g, edge)
            r = dict(max_risk=lcap, edge_R=edge, pass_prob=round(float(V[s0]), 4),
                     first_bet_win=int(g["W"][a[s0]]), first_bet_loss=int(g["L"][a[s0]]))
            print(r, flush=True); res.append(r)
    json.dump(res, open("rule_math_combine.json", "w"), indent=1)
