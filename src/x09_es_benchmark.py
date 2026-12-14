"""Event study (main estimator, r3_analysis.event_long) on the benchmark's placebo retrofits, health posts, months 1-12,
municipality clusters; true effect zero and an injected -10%. Same draws as r3_benchmark. Optional args: reps, processes."""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(_k, "1")
import sys, json, time, multiprocessing as mp
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RES
import s04_analysis as A, s06_benchmark as BM, r3_analysis as R3
SEED = int(json.loads((RES / "B2_benchmark_meta.json").read_text())["seed"]); USES = ("보건", "어린이집")
_G = {}
def init():
    B, E = A.load(); Bp, e = BM.population(B, E, "elec", USES)
    _G.update(Bp=Bp, e=e, pools=BM.date_pools(B, USES, "use"))
def one(rep):
    Bp, e, pools = _G["Bp"], _G["e"], _G["pools"]
    pseudo, _ = BM.draw(Bp, e, pools, np.random.default_rng([SEED, rep])); out = []
    P = BM.make_panel(e, pseudo)
    for tau in (0.0, -0.10):
        B2, E2 = BM.did_inputs(Bp, P, tau)
        try:
            o, ev, S = R3.event_long(B2, E2, cluster="sigungu", post_hi=12)
            r = o["post_1_12"]; out.append(dict(rep=rep, tau=tau, est_log=r["theta_log"], se_log=r["se_log"], crit=o["crit"],
                n_treated=o["n_treated"], n_control=o["n_control"], p_pre=o["pretrend"]["p_F"]))
        except Exception as ex:
            out.append(dict(rep=rep, tau=tau, est_log=np.nan, err=str(ex)[:120]))
    return out
def summarise(R):
    out = {}
    for tau, g in R.groupby("tau"):
        g = g.dropna(subset=["est_log"]); t = np.log1p(tau); m = g.est_log.mean(); se = g.est_log.std(ddof=1) / np.sqrt(len(g))
        rej = np.abs(g.est_log / g.se_log) > g.crit; cov = np.abs(g.est_log - t) <= g.crit * g.se_log
        out[str(tau)] = dict(reps=int(len(g)), mean_log=float(m), mc_se=float(se), mean_pct=float((np.exp(m) - 1) * 100),
            mc_lo_pct=float((np.exp(m - 1.96 * se) - 1) * 100), mc_hi_pct=float((np.exp(m + 1.96 * se) - 1) * 100),
            rmse_log=float(np.sqrt(((g.est_log - t) ** 2).mean())), reject_all=float(rej.mean()),
            reject_first100=float(rej[g.rep < 100].mean()), coverage=float(cov.mean()),
            pretrend_reject_share=float((g.p_pre < 0.05).mean()), n_treated_mean=float(g.n_treated.mean()))
    return out
if __name__ == "__main__":
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    nproc = int(sys.argv[2]) if len(sys.argv) > 2 else (os.cpu_count() or 1)
    t0 = time.time()
    with mp.get_context("fork").Pool(nproc, initializer=init) as pool:
        rows = [r for rr in pool.imap(one, range(reps)) for r in rr]
    R = pd.DataFrame(rows); R.to_csv(RES / "x09_es_benchmark_reps.csv", index=False)
    (RES / "x09_es_benchmark_summary.json").write_text(json.dumps(summarise(R), indent=1))
    print(f"done {reps} reps {time.time()-t0:.0f}s")
