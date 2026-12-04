"""Benchmark split by the fit of the degree-day baseline (CV(RMSE) <= 15% and <= 20%), placebo retrofits, first 100 replications."""
import os, sys, json, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("XGB_DEVICE", "cpu")
from common import RES
import s04_analysis as A, s06_benchmark as BM, x03_review_round1 as X3
SEED = int(json.loads((RES / "B2_benchmark_meta.json").read_text())["seed"])
if __name__ == "__main__":
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    B, E = A.load(); Bp, e = BM.population(B, E, "elec", X3.USES); e = e.merge(Bp[["pid", "use_class"]], on="pid", how="left")
    pools = BM.date_pools(B, X3.USES, "use"); um = Bp.set_index("pid").use_class; AS = []; t0 = time.time()
    for rep in range(reps):
        pseudo, _ = BM.draw(Bp, e, pools, np.random.default_rng([SEED, rep]))
        P = BM.make_panel(e, pseudo).reset_index(drop=True)
        AS += [dict(r, use=um.get(r["pid"])) for r in X3.ashrae_rows(P, rep)]
        if (rep + 1) % 10 == 0: print(f"rep {rep+1} {time.time()-t0:.0f}s", flush=True)
    a = pd.DataFrame(AS); a.to_csv(RES / "x08b_fit_split.csv", index=False)  # building level, not distributed
    out = []
    for th in (15, 20):
        g = a.assign(pass_=a.cvrmse <= th).groupby(["use", "pass_"]).agg(
            fits=("gap_log", "size"), blds=("pid", "nunique"), m=("gap_log", "mean"), md=("gap_log", "median")).reset_index()
        g["mean_pct"] = ((np.exp(g.m) - 1) * 100).round(3); g["median_pct"] = ((np.exp(g.md) - 1) * 100).round(3)
        out.append(g.assign(threshold_pct=th)[["threshold_pct", "use", "pass_", "fits", "blds", "mean_pct", "median_pct"]])
    pd.concat(out).to_csv(RES / "x08b_fit_split_summary.csv", index=False)
