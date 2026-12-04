"""Own-history bias (before-after, degree-day baseline) and imputation bias by half-year of the placebo start, health posts, 500 replications.
Needs results/r3_benchmark_bldgap.csv from r3_benchmark.py (same draws)."""
import os, sys, json, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RES
import s04_analysis as A, s06_benchmark as BM, x03_review_round1 as X3
SEED = int(json.loads((RES / "B2_benchmark_meta.json").read_text())["seed"])
def by_half(d):
    d = d[d.use == "보건"].copy()
    d["half"] = d.pseudo_start.astype(str).str[:4] + np.where(d.pseudo_start % 100 <= 6, "H1", "H2")
    g = d.groupby(["half", "method"]).agg(mean_log=("gap_log", "mean"), building_reps=("gap_log", "size"), reps=("rep", "nunique")).reset_index()
    g["bias_pct"] = (np.exp(g.mean_log) - 1) * 100; return g
if __name__ == "__main__":
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    B, E = A.load(); Bp, e = BM.population(B, E, "elec", X3.USES)
    pools = BM.date_pools(B, X3.USES, "use"); um = Bp.set_index("pid").use_class; rows = []; t0 = time.time()
    for rep in range(reps):
        pseudo, _ = BM.draw(Bp, e, pools, np.random.default_rng([SEED, rep]))
        P = BM.make_panel(e, pseudo).reset_index(drop=True)
        act = P[P.pphase == "post"].groupby("pid").kwh.sum()
        for name, cf in (("naive", BM.cf_naive(P)), ("dd", BM.cf_dd(P))):
            d = pd.concat([act.rename("a"), cf.rename("c")], axis=1).dropna(); d = d[(d.a > 0) & (d.c > 0)]
            for pid, r in d.iterrows():
                rows.append(dict(rep=rep, pid=pid, use=um.get(pid), method=name, gap_log=float(np.log(r.a / r.c)),
                                 pseudo_start=pseudo[pid][0], pseudo_end=pseudo[pid][1]))
        if (rep + 1) % 50 == 0: print(f"rep {rep+1} {time.time()-t0:.0f}s", flush=True)
    c = pd.DataFrame(rows); c.to_csv(RES / "x08c_ownhist_by_start.csv", index=False)  # building level, not distributed
    b = pd.read_csv(RES / "r3_benchmark_bldgap.csv"); b = b[b.rep < reps].assign(method="imp", gap_log=lambda x: x.tau)
    pd.concat([by_half(c), by_half(b)]).sort_values(["half", "method"]).round(4).to_csv(RES / "x08c_ownhist_by_start_summary.csv", index=False)
