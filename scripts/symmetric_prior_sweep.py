#!/usr/bin/env python3
"""Symmetric-box prior sweep for w0waCDM vs LCDM.

The existing homothetic sweep (``referee_prior_sweep.py``) contracts the DESI box
w0 in [-3, 1], wa in [-3, 2] about the LCDM point, giving wa in [-3f, 2f], which is
asymmetric about wa = 0. This script instead uses boxes symmetric about the LCDM
point in both parameters,

    w0 in [-1 - 2f, -1 + 2f],   wa in [-2f, +2f],   f in (0, 1],

which belong to the class of priors (symmetric and unimodal about the null) for
which the Sellke/Trotta bound applies. Both ranges lie inside the DESI box for all
f <= 1, so the importance reweighting of the existing nested runs is exact. No
w0 + wa < 0 cut is applied. The evidence pipeline (importance_evidence, logF
correction, bootstrap errors, ESS and PSIS k-hat) is identical to the existing
sweep. ``--mode homothetic`` reproduces the existing sweep as a sanity check.

Chains are read either from the grid roots (CSD3, default) or from a local
directory of ``ns_<model>_<dataset>.csv`` files with ``--chain-dir``.

Example::

    python symmetric_prior_sweep.py --out prior_sweep_symmetric.json
    python symmetric_prior_sweep.py --chain-dir ../paper1/desi_paper/chains \
        --datasets bao.desi_dr2+planck_2018_CamSpec+sn.desdovekie --out sym.json
"""

import argparse
import json
import os
import sys

import numpy as np
from anesthetic import read_chains

from cosmocompare.evidence import importance_evidence, nested_evidence
from cosmocompare.prior import prior_log_ratio
from cosmocompare.psis import psis
from cosmocompare.sweep import shrink_uniform

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from grid_prior_sweep import _exact_flip, read_logf, strip_bom_columns  # noqa: E402

BASE = {"w": (-3.0, 1.0), "wa": (-3.0, 2.0)}  # the DESI box (w = w0)
CENTRE = {"w": -1.0, "wa": 0.0}  # the LCDM point
HALF_WIDTH = 2.0  # half-width at f = 1, for both w0 and wa
ESS_FLOOR, KHAT_CEIL = 200.0, 0.7  # the paper's reliability gate
DATASETS = [
    "bao.desi_dr2+planck_2018_CamSpec",
    "bao.desi_dr2+planck_2018_CamSpec+sn.desdovekie",
    "bao.desi_dr2+planck_2018_CamSpec+sn.union3",
    "bao.desi_dr2+planck_2018_CamSpec+sn.desy5",
]


def symmetric_box(f):
    """Return the (w0, wa) bounds of the symmetric box at width f."""
    return {
        name: (CENTRE[name] - HALF_WIDTH * f, CENTRE[name] + HALF_WIDTH * f)
        for name in BASE
    }


def homothetic_box(f):
    """Return the (w0, wa) bounds of the existing homothetic sweep at width f."""
    return {name: shrink_uniform(BASE[name], f, CENTRE[name]) for name in BASE}


def _bounds(cfg):
    """Return (min, max) from a bounds tuple or a shrink_uniform config dict."""
    if isinstance(cfg, dict):
        lo, hi = cfg["min"], cfg["max"]
    else:
        lo, hi = cfg
    return round(float(lo), 10), round(float(hi), 10)


def load(dataset, args):
    """Load the w0waCDM and LCDM runs and return the reweighting context."""
    if args.chain_dir:
        ext_stem = os.path.join(args.chain_dir, f"ns_{args.ext_model}_{dataset}")
        base_stem = os.path.join(args.chain_dir, f"ns_{args.base_model}_{dataset}")
        ext = read_chains(ext_stem + ".csv")
        base = read_chains(base_stem + ".csv")
    else:
        from cosmocompare.config import resolve_chain_stem

        ext_stem = str(resolve_chain_stem(args.ext_model, dataset))
        base_stem = str(resolve_chain_stem(args.base_model, dataset))
        ext = read_chains(ext_stem)
        base = read_chains(base_stem)
    ext, base = strip_bom_columns(ext), strip_bom_columns(base)
    logf = read_logf(ext_stem) - read_logf(base_stem)
    base_logZ, base_logZ_err = nested_evidence(base, args.nsamples)
    ext_logZ, ext_logZ_err = nested_evidence(ext, args.nsamples)
    return {
        "ext": ext,
        "logf": logf,
        "ext_logL": np.asarray(ext.logL, float),
        "ext_weights": np.asarray(ext.get_weights(), float),
        "ext_logZ": ext_logZ,
        "ext_logZ_err": ext_logZ_err,
        "base_logZ": base_logZ,
        "base_logZ_err": base_logZ_err,
        "ext_stem": ext_stem,
    }


def evaluate(ctx, box, args):
    """Reweight onto a (w0, wa) box and return ln B, its error, ESS and k-hat."""
    changes = {}
    for name, cfg in box.items():
        lo, hi = _bounds(cfg)
        b0, b1 = BASE[name]
        if not (b0 - 1e-12 <= lo < hi <= b1 + 1e-12):
            raise ValueError(f"{name} box [{lo}, {hi}] is not inside [{b0}, {b1}]")
        changes[name] = {
            "base": {"type": "uniform", "min": b0, "max": b1},
            "new": {"type": "uniform", "min": lo, "max": hi},
        }
    log_r = prior_log_ratio(ctx["ext"], changes)
    ev = importance_evidence(
        ctx["ext_logL"],
        ctx["ext_logL"],
        base_weights=ctx["ext_weights"],
        log_prior_correction=log_r,
        base_log_evidence=ctx["ext_logZ"],
        base_log_evidence_err=ctx["ext_logZ_err"],
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )
    ln_b = ev.log_evidence - ctx["base_logZ"] + ctx["logf"]
    err = float(np.hypot(ev.log_evidence_err or 0.0, ctx["base_logZ_err"]))
    with np.errstate(divide="ignore"):
        log_w = np.log(ctx["ext_weights"]) + log_r
    khat = psis(log_w).pareto_k if np.any(np.isfinite(log_w)) else float("nan")
    ess = ev.effective_sample_size
    ok = bool(ess is not None and ess >= ESS_FLOOR and np.isfinite(khat) and khat < KHAT_CEIL)
    return {
        "w0_range": list(_bounds(box["w"])),
        "wa_range": list(_bounds(box["wa"])),
        "log_bayes_factor": float(ln_b),
        "log_bayes_factor_err": err,
        "effective_sample_size": float(ess) if ess is not None else None,
        "pareto_k": float(khat),
        "reliable": ok,
    }


def run(dataset, args):
    """Run the sweep for one dataset and return a JSON-friendly summary."""
    ctx = load(dataset, args)
    boxer = symmetric_box if args.mode == "symmetric" else homothetic_box
    rows = []
    for f in args.fractions:
        row = evaluate(ctx, boxer(f), args)
        row["fraction"] = f
        rows.append(row)
        print(
            f"  f={f:.2f}  w0={row['w0_range']}  wa={row['wa_range']}  "
            f"lnB={row['log_bayes_factor']:+.3f}±{row['log_bayes_factor_err']:.3f}  "
            f"ESS={row['effective_sample_size']:.0f}  k={row['pareto_k']:+.2f}"
            f"{'' if row['reliable'] else '  [unreliable]'}"
        )
    flip = _exact_flip(
        lambda f: evaluate(ctx, boxer(f), args)["log_bayes_factor"],
        [(r["fraction"], r["log_bayes_factor"]) for r in rows],
    )
    flip_row = None
    if flip is not None:
        flip_row = evaluate(ctx, boxer(flip), args)
        flip_row["fraction"] = flip
    good = [r for r in rows if r["reliable"]]
    best = max(good, key=lambda r: r["log_bayes_factor"]) if good else None
    return {
        "mode": args.mode,
        "chain_stem": ctx["ext_stem"],
        "logf_correction": ctx["logf"],
        "baseline": {
            "lnB": float(ctx["ext_logZ"] - ctx["base_logZ"] + ctx["logf"]),
            "err": float(np.hypot(ctx["ext_logZ_err"], ctx["base_logZ_err"])),
        },
        "sweep": rows,
        "flip_fraction": flip,
        "flip": flip_row,
        "max_reliable": best,
    }


def main():
    """Parse arguments, run every dataset and write the JSON."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["symmetric", "homothetic"], default="symmetric")
    p.add_argument("--datasets", nargs="+", default=DATASETS)
    p.add_argument("--chain-dir", default=None)
    p.add_argument("--ext-model", default="walcdm")
    p.add_argument("--base-model", default="lcdm")
    p.add_argument("--fractions", nargs="+", type=float, default=None)
    p.add_argument("--nsamples", type=int, default=1000)
    p.add_argument("--n-bootstrap", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if args.fractions is None:
        args.fractions = [round(1.0 - 0.02 * i, 2) for i in range(50)]  # 1.00 -> 0.02
    out = {
        "source": f"cosmocompare symmetric_prior_sweep.py ({args.mode}), "
        "w0 in [-1-2f, -1+2f], wa in [-2f, 2f], reweighting of the unimpeded "
        "w0waCDM runs, w0waCDM vs LCDM",
        "reliability": {"ess_min": ESS_FLOOR, "khat_max": KHAT_CEIL},
        "combinations": {},
    }
    for dataset in args.datasets:
        print(f"\n=== {dataset} ({args.mode}) ===")
        try:
            out["combinations"][dataset] = run(dataset, args)
        except (FileNotFoundError, OSError) as exc:
            print(f"[skip] {dataset}: {exc}")
    with open(args.out, "w") as stream:
        json.dump(out, stream, indent=1)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
