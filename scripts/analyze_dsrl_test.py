"""Test analysis of the DSRL runs (docs/dsrl-test.md).

Reads the reports written by results/dsrl_test/run_test.sh (one policy x one condition each) and
writes the tables under docs/evidence/dsrl_test/. CPU only.

Statistics follow the Residual run's configs/robustness_protocol.json unchanged: M1/M2/M3 as
per-episode paired differences, sign-flip permutation test (200,000 flips, seed 0), Holm over the
9 tests of a comparison set, 95% paired bootstrap CI (10,000 resamples, seed 0).

Usage: "$PY" -B scripts/analyze_dsrl_test.py [--residual-evals DIR]
  --residual-evals  directory with the Residual test reports (<policy>_<tag>.json, e.g.
                    results/residual_robustness/evals of the eval/residual-robustness worktree);
                    enables the Base cross-check and the DSRL - Residual table.
"""
import argparse
import csv
import json
import math
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TEST = ROOT / "results/dsrl_test"
ABLATION = ROOT / "results/dsrl_ablation"  # --post-perturb base runs; tables skipped when absent
OUT = ROOT / "docs/evidence/dsrl_test"

CONDS = (("primary", "0cm"), ("primary", "+x2"), ("primary", "-x2"), ("primary", "+y2"),
         ("primary", "-y2"), ("distance_4cm", "+x4"), ("distance_4cm", "-x4"),
         ("distance_4cm", "+y4"), ("distance_4cm", "-y4"))
COND_NAMES = [c for _, c in CONDS]
METRICS = {"M1_0cm": ["0cm"], "M2_2cm": ["+x2", "-x2", "+y2", "-y2"],
           "M3_4cm": ["+x4", "-x4", "+y4", "-y4"]}
POLICIES = ("base", "gaussian", "s42_val", "s43_val_rule", "s43_val_trained", "s44_val",
            "s42_final", "s43_final", "s44_final")
# seed 43 has two candidates (test_plan.json, open_decision); both sets are reported.
VAL_SETS = {"s43_rule": ("s42_val", "s43_val_rule", "s44_val"),
            "s43_trained": ("s42_val", "s43_val_trained", "s44_val")}
RESIDUAL_OF = {"s42_val": "s42_val", "s43_val_rule": "s43_val", "s43_val_trained": "s43_val",
               "s44_val": "s44_val", "s42_final": "s42_final", "s43_final": "s43_final",
               "s44_final": "s44_final"}
N_PERM, N_BOOT = 200_000, 10_000


def tag(cond):
    return cond.replace("+", "p").replace("-", "m")


def load_dsrl(policy, cond_set, cond, root=TEST, post_perturb="policy"):
    path = root / policy / f"{cond_set}_{tag(cond)}.json"
    d = json.loads(path.read_text())
    if "wall_seconds" not in d or d["post_perturb"] != post_perturb or d["args"]["stochastic"]:
        raise SystemExit(f"incomplete or mismatched report: {path}")
    eps = d["conditions"][cond]["episodes"]
    if [e["seed"] for e in eps] != list(range(50)):
        raise SystemExit(f"{path}: not eval seed 0, 50 episodes")
    return eps, d.get("policy")


def succ(eps):
    return np.array([float(bool(e["success"])) for e in eps])


def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return mid - half, mid + half


def mcnemar(wins, losses):
    n = wins + losses
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(wins, losses) + 1)) / 2 ** n)


def signflip_p(d, rng):
    d = d[d != 0]
    if len(d) == 0:
        return 1.0
    obs = abs(d.mean())
    signs = rng.choice([-1.0, 1.0], size=(N_PERM, len(d)))
    null = np.abs((signs * d).mean(1))
    return float((1 + (null >= obs - 1e-12).sum()) / (N_PERM + 1))


def boot_ci(d, rng):
    idx = rng.integers(0, len(d), size=(N_BOOT, len(d)))
    m = d[idx].mean(1)
    return float(np.quantile(m, .025)), float(np.quantile(m, .975))


def holm(ps):
    ps = np.asarray(ps)
    adj = np.empty(len(ps))
    running = 0.0
    for rank, i in enumerate(np.argsort(ps)):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def metric_rows(label, pairs, a_of, b_of, b_name):
    """One comparison set: (policy, reference) pairs x M1..M3, Holm over the whole set."""
    rows = []
    for a, b in pairs:
        for m, conds in METRICS.items():
            ya = np.mean([a_of(a, c) for c in conds], axis=0)
            yb = np.mean([b_of(b, c) for c in conds], axis=0)
            d = ya - yb
            lo, hi = boot_ci(d, np.random.default_rng(0))
            rows.append({"set": label, "policy": a, "reference": f"{b_name}:{b}", "metric": m,
                         "reference_pct": round(100 * yb.mean(), 2),
                         "policy_pct": round(100 * ya.mean(), 2),
                         "diff_pp": round(100 * d.mean(), 2),
                         "boot95_lo_pp": round(100 * lo, 2), "boot95_hi_pp": round(100 * hi, 2),
                         "signflip_p": round(signflip_p(d, np.random.default_rng(0)), 5)})
    for r, h in zip(rows, holm([r["signflip_p"] for r in rows])):
        r["holm_p"] = round(float(h), 5)
        r["n_tests"] = len(rows)
    return rows


def write(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {name} ({len(rows)} rows)")


def ablation(D):
    """Post-perturbation ablation (exploratory): full vs --post-perturb base vs Frozen Base."""
    pols = ("s42_val", "s43_val_rule", "s43_val_trained", "s44_val")
    perturbed = [(s, c) for s, c in CONDS if c != "0cm"]
    A = {(p, c): load_dsrl(f"{p}_postoff", s, c, ABLATION, "base")[0] for p in pols for s, c in perturbed}
    sanity, by_cond, rows = [], [], []
    for p in pols:
        n = same_state = same_step = same_pre = steered = decisions = 0
        for _, c in perturbed:
            for a, f in zip(A[p, c], D[p, c]):
                k = sum(z is not None for z in a["latents"])
                n += 1
                same_state += a["initial_state_hash"] == f["initial_state_hash"]
                same_step += a["perturb_events"][0]["step"] == f["perturb_events"][0]["step"]
                same_pre += (all(z is None for z in a["latents"][k:]) and
                             all(np.allclose(x, y) for x, y in zip(a["latents"][:k], f["latents"][:k])))
                steered += a["steered_decisions"]
                decisions += a["decisions"]
            by_cond.append({"policy": p, "condition": c, "base": int(succ(D["base", c]).sum()),
                            "full": int(succ(D[p, c]).sum()), "postoff": int(succ(A[p, c]).sum())})
        sanity.append({"policy": p, "episodes": n, "same_initial_state": same_state,
                       "same_perturb_step": same_step, "same_latents_before_perturbation": same_pre,
                       "steered_decisions_per_episode": round(steered / n, 2),
                       "decisions_per_episode": round(decisions / n, 2)})
        for m in ("M2_2cm", "M3_4cm"):
            cat = lambda T, q: np.concatenate([succ(T[q, c]) for c in METRICS[m]]).astype(bool)  # noqa: E731
            f, a, b = cat(D, p), cat(A, p), cat(D, "base")
            w, l = int((f & ~a).sum()), int((~f & a).sum())
            w2, l2 = int((a & ~b).sum()), int((~a & b).sum())
            rows.append({"policy": p, "metric": m, "episodes": len(f),
                         "base_pct": round(100 * b.mean(), 2), "full_pct": round(100 * f.mean(), 2),
                         "postoff_pct": round(100 * a.mean(), 2),
                         "full_minus_postoff_pp": round(100 * (f.mean() - a.mean()), 2),
                         "full_only": w, "postoff_only": l, "mcnemar_p_full_vs_postoff": round(mcnemar(w, l), 5),
                         "postoff_minus_base_pp": round(100 * (a.mean() - b.mean()), 2),
                         "postoff_only_vs_base": w2, "base_only": l2,
                         "mcnemar_p_postoff_vs_base": round(mcnemar(w2, l2), 5)})
    write("A_postperturb_ablation.csv", rows)
    write("A_postperturb_by_condition.csv", by_cond)
    write("A_postperturb_sanity.csv", sanity)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--residual-evals", type=Path)
    args = ap.parse_args()

    D, ckpt = {}, {}
    for p in POLICIES:
        for s, c in CONDS:
            D[p, c], ckpt[p] = load_dsrl(p, s, c)
    for c in COND_NAMES:  # pairing: same initial state for every policy
        ref = [e["initial_state_hash"] for e in D["base", c]]
        for p in POLICIES:
            if [e["initial_state_hash"] for e in D[p, c]] != ref:
                raise SystemExit(f"pairing broken: {p} {c}")
    y = lambda p, c: succ(D[p, c])  # noqa: E731

    # ---- success by condition, perturbation check, per-episode table
    rows, pert, eps_rows = [], [], []
    for p in POLICIES:
        for c in COND_NAMES:
            k = int(y(p, c).sum())
            lo, hi = wilson(k, 50)
            rows.append({"policy": p, "condition": c, "episodes": 50, "successes": k,
                         "success_rate": k / 50, "wilson95_lo": round(lo, 4),
                         "wilson95_hi": round(hi, 4), "policy_source": ckpt[p]})
            ev = [e["perturb_events"][0] for e in D[p, c]]
            steps = [x["step"] for x in ev]
            pert.append({"policy": p, "condition": c,
                         "applied": sum(bool(x["applied"]) for x in ev),
                         "trigger_step_mean": round(float(np.mean(steps)), 2),
                         "trigger_step_min": min(steps), "trigger_step_max": max(steps),
                         "max_displacement_error_m": float(max(
                             abs(x["actual_displacement_m"] - x["distance_m"]) for x in ev))})
            for e in D[p, c]:
                lat = [np.linalg.norm(z) for z in e["latents"] if z is not None]
                eps_rows.append({"policy": p, "condition": c, "episode": e["episode"],
                                 "success": int(bool(e["success"])), "env_steps": e["env_steps"],
                                 "trigger_step": e["perturb_events"][0]["step"],
                                 "decisions": e["decisions"],
                                 "latent_norm_mean": round(float(np.mean(lat)), 4) if lat else "",
                                 "initial_state_hash": e["initial_state_hash"][:12]})
    write("T_success_by_condition.csv", rows)
    write("T_perturbation_check.csv", pert)
    write("T_episodes.csv", eps_rows)

    # ---- primary metrics vs Base (9 tests per set) and exploratory sets
    prim = []
    for label, pols in VAL_SETS.items():
        prim += metric_rows(f"val_vs_base/{label}", [(p, "base") for p in pols], y, y, "dsrl")
    write("T_primary_metrics.csv", prim)
    expl = metric_rows("gaussian_vs_base", [("gaussian", "base")], y, y, "dsrl")
    expl += metric_rows("final_vs_base", [(f"s{s}_final", "base") for s in (42, 43, 44)],
                        y, y, "dsrl")
    for label, pols in VAL_SETS.items():
        expl += metric_rows(f"val_vs_gaussian/{label}", [(p, "gaussian") for p in pols],
                            y, y, "dsrl")
    write("T_exploratory_metrics.csv", expl)

    # ---- per-condition exact McNemar vs Base (exploratory, unadjusted)
    mc = []
    for p in POLICIES[1:]:
        for c in COND_NAMES:
            a, b = y(p, c).astype(bool), y("base", c).astype(bool)
            w, l = int((a & ~b).sum()), int((~a & b).sum())
            mc.append({"policy": p, "condition": c, "policy_only": w, "base_only": l,
                       "diff_successes": w - l, "mcnemar_p": round(mcnemar(w, l), 5)})
    write("T_mcnemar_by_condition.csv", mc)

    # ---- success by horizon, latent summary, episodes nobody / everybody solves
    hz = []
    for p in POLICIES:
        for m, conds in METRICS.items():
            es = [e for c in conds for e in D[p, c]]
            ok = [e["env_steps"] for e in es if e["success"]]
            row = {"policy": p, "metric": m, "episodes": len(es)}
            for h in (160, 200, 240, 280):
                row[f"success_by_{h}"] = sum(s <= h for s in ok)
            row["success_step_median"] = float(np.median(ok))
            row["failures_before_280"] = sum((not e["success"]) and e["env_steps"] < 280
                                             for e in es)
            hz.append(row)
    write("T_success_by_horizon.csv", hz)
    lat = []
    for p in POLICIES[1:]:
        z = np.array([v for c in COND_NAMES for e in D[p, c] for v in e["latents"]
                      if v is not None])
        row = {"policy": p, "decisions": len(z),
               "norm_mean": round(float(np.linalg.norm(z, axis=1).mean()), 4)}
        row.update({f"mean_dim{i}": round(float(z[:, i].mean()), 4) for i in range(z.shape[1])})
        lat.append(row)
    write("T_latent_summary.csv", lat)
    hard = []
    for c in COND_NAMES:
        m = np.array([y(p, c) for p in POLICIES]).sum(0)
        hard.append({"condition": c, "failed_by_all_9": int((m == 0).sum()),
                     "solved_by_all_9": int((m == len(POLICIES)).sum())})
    write("T_episode_difficulty.csv", hard)

    # ---- Residual: Base cross-check and DSRL - Residual
    if args.residual_evals and args.residual_evals.is_dir():
        def rload(policy, cond):
            return json.loads((args.residual_evals / f"{policy}_{tag(cond)}.json")
                              .read_text())["episodes"]
        R = {(p, c): rload(p, c) for p in ("base", *set(RESIDUAL_OF.values())) for c in COND_NAMES}
        ry = lambda p, c: succ(R[p, c])  # noqa: E731
        cross = []
        for c in COND_NAMES:
            a, b = D["base", c], R["base", c]
            cross.append({"condition": c, "episodes": len(a),
                          "same_initial_state": sum(x["initial_state_hash"] ==
                                                    z["initial_state_hash"] for x, z in zip(a, b)),
                          "same_success": sum(bool(x["success"]) == bool(z["success"])
                                              for x, z in zip(a, b)),
                          "same_env_steps": sum(x["env_steps"] == z["env_steps"]
                                                for x, z in zip(a, b)),
                          "same_trigger_step": sum(
                              x["perturb_events"][0]["step"] == z["perturb_events"][0]["step"]
                              for x, z in zip(a, b))})
        write("R_base_cross_check.csv", cross)
        vs = []
        for label, pols in VAL_SETS.items():
            vs += metric_rows(f"dsrl_val_minus_residual_val/{label}",
                              [(p, RESIDUAL_OF[p]) for p in pols], y, ry, "residual")
        vs += metric_rows("dsrl_final_minus_residual_final",
                          [(f"s{s}_final", f"s{s}_final") for s in (42, 43, 44)], y, ry,
                          "residual")
        write("R_dsrl_minus_residual.csv", vs)
        lv = []
        for p in sorted(set(RESIDUAL_OF.values())):
            row = {"policy": f"residual:{p}"}
            row.update({c: int(ry(p, c).sum()) for c in COND_NAMES})
            lv.append(row)
        write("R_residual_successes.csv", lv)
    else:
        print("no --residual-evals: skipped the Residual tables")

    if ABLATION.is_dir():
        ablation(D)
    else:
        print("no results/dsrl_ablation: skipped the ablation tables")


if __name__ == "__main__":
    main()
