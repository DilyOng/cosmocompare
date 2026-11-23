#!/usr/bin/env python3
r"""Cross-model importance sampling with THETA-TRANSPORT (moment-match).

Forward cross-model IS (``extend_run.py``) holds the inherited parameters theta
fixed at the base posterior draws and only draws the new parameter phi. When the
extended model's theta-posterior SHIFTS away from the base posterior (for example
wCDM -> w0waCDM), the importance weights collapse: the base draws sit where the
extended likelihood has little support, the Kish ESS falls to ~0 and the PSIS
k-hat exceeds 1. This is a support/geometry failure that no phi-space proposal can
fix (see cosmocompare_results/extend/TOY_BENCHMARK.md and the collapse law
ESS/N ~ 1/(1+chi2(pi_ext(theta)||pi_base(theta)))).

The cure is to MOVE theta: transport each base draw to where the extended
posterior lives, re-evaluate there, and correct for the move. This driver uses a
linear moment-match (affine) transport

    theta' = mean_ext + A (theta_base - mean_base),
    A = chol(cov_ext) @ inv(chol(cov_base)),   |det A| = sqrt(det cov_ext/det cov_base)

built from the base-chain moments (free) and the EXTENDED-chain moments of the
SAME shared parameters. Using the extended chain only sets the PROPOSAL geometry
(efficiency), exactly as the 'informed' phi-proposal does; the estimand is
unchanged and the result is still validated against the direct nested evidence.
This makes it an oracle-proposal UPPER BOUND on what transport can achieve -- the
clean test of "does moving theta cure the collapse?", isolated from the separate
problem of building the proposal without the extended chain (a flow/pilot; future
work).

Estimator (derivation in TOY_BENCHMARK.md; the toy verifies it is unbiased). With
theta drawn by transporting base-posterior draws theta_base, and phi drawn from
the informed proposal q_phi,

    Z_ext/Z_base = < L_ext(theta',phi) * (pi_ext(phi)/q_phi(phi)) * |det A|
                      * [theta' in shared prior box]
                      / L_base(theta_base) >_{theta_base ~ p_base, phi ~ q_phi}

so per sample, in log space,

    log w = logL_ext(theta',phi) + log(pi_ext/q_phi)(phi) + log|det A|
            + (log pi_shared(theta') - log pi_shared(theta_base))   # 0 in box, -inf out
            - logL_base(theta_base).

The shared uniform prior ratio is 0 inside the box and -inf outside, so draws
transported out of the prior box are correctly killed (missing support). Cost is
the same ~2 likelihood calls per sample as forward IS: L_ext at the transported
point and L_base at the original base draw (in the base-model limit).

Needs a Cobaya environment (COBAYA_PACKAGES_PATH set, run under a Slurm
allocation). Example::

    python extend_transport_run.py --base-model wlcdm --ext-model walcdm \
        --dataset bao.desi_dr2 --posterior-samples 2000 --n-cores 1
"""

import argparse
import json
import os

import numpy as np
import yaml
from anesthetic import read_chains
from scipy.special import logsumexp

from cosmocompare.config import resolve_chain_stem
from cosmocompare.diagnostics import effective_sample_size
from cosmocompare.evidence import nested_evidence
from cosmocompare.extend import infer_new_parameters, resolve_base_limits
from cosmocompare.likelihood import LikelihoodCalculator
from cosmocompare.models import TargetModel
from cosmocompare.psis import psis


# ---- yaml / proposal helpers (self-contained copies of extend_run.py's) ----
def _load_yaml(path):
    with open(path) as stream:
        text = stream.read()
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError:
        try:
            from cobaya.yaml import yaml_load
            return yaml_load(text)
        except Exception:
            return yaml.load(text, Loader=yaml.UnsafeLoader)


def resolve_input_yaml(stem):
    stem = str(stem)
    base = os.path.basename(stem)
    candidates = [
        f"{stem}.input.yaml",
        os.path.join(os.path.dirname(os.path.dirname(stem)), f"{base}.input.yaml"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise SystemExit(f"No .input.yaml found for {stem!r}; looked in: {candidates}")


def prior_from_yaml(yaml_path, name):
    cfg = _load_yaml(yaml_path)
    p = cfg.get("params", {}).get(name, {})
    pr = p.get("prior", {}) if isinstance(p, dict) else {}
    lo, hi = pr.get("min"), pr.get("max")
    if lo is None or hi is None:
        raise SystemExit(
            f"Could not read a uniform (min/max) prior for {name!r} from "
            f"{yaml_path} (got {pr!r}).")
    return {"type": "uniform", "min": float(lo), "max": float(hi)}


def sampled_params_from_yaml(yaml_path):
    cfg = _load_yaml(yaml_path)
    return [name for name, p in cfg.get("params", {}).items()
            if isinstance(p, dict) and isinstance(p.get("prior"), dict)]


def _column(samples, name):
    if name in samples.columns:
        return np.asarray(samples[name], dtype=float)
    for c in samples.columns:
        if isinstance(c, tuple) and c[0] == name:
            return np.asarray(samples[c], dtype=float)
    raise SystemExit(f"column {name!r} not found.")


def informed_proposal(ext_samples, name, prior, inflate=1.5):
    w = np.asarray(ext_samples.get_weights(), dtype=float)
    x = _column(ext_samples, name)
    mean = float(np.average(x, weights=w))
    var = float(np.average((x - mean) ** 2, weights=w))
    std = max(np.sqrt(var) * float(inflate), 1e-6)
    return {"type": "truncated_gaussian", "mean": mean, "std": std,
            "min": prior["min"], "max": prior["max"]}


def _set_column(frame, name, values):
    """Set a sampled-parameter column by name, tolerating anesthetic tuple labels."""
    if name in frame.columns:
        frame[name] = values
        return
    for c in frame.columns:
        if isinstance(c, tuple) and c[0] == name:
            frame[c] = values
            return
    frame[name] = values


def weighted_mean_cov(samples, names):
    """Posterior mean and covariance of ``names`` from weighted samples."""
    w = np.asarray(samples.get_weights(), dtype=float)
    w = w / w.sum()
    X = np.column_stack([_column(samples, n) for n in names])
    mean = np.average(X, axis=0, weights=w)
    Xc = X - mean
    cov = (Xc * w[:, None]).T @ Xc / (1.0 - np.sum(w ** 2))
    return mean, cov


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default="lcdm")
    parser.add_argument("--ext-model", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--new-param", nargs="+", default=None)
    parser.add_argument("--lcdm-value", nargs="+", type=float, default=None)
    parser.add_argument("--posterior-samples", type=int, default=2000)
    parser.add_argument("--proposal-inflate", type=float, default=1.5)
    parser.add_argument("--cov-inflate", type=float, default=1.0,
                        help="inflate the transport target covariance by this "
                             "factor (defensive tail coverage; 1.0 = exact moments)")
    parser.add_argument("--n-cores", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--nsamples", type=int, default=1000)
    parser.add_argument("--primary", default=None)
    parser.add_argument("--fallback", default=None)
    parser.add_argument("--outdir", default="cc_extend")
    parser.add_argument("--save-samples", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    base_stem = resolve_chain_stem(args.base_model, args.dataset,
                                   primary=args.primary, fallback=args.fallback)
    ext_stem = resolve_chain_stem(args.ext_model, args.dataset,
                                  primary=args.primary, fallback=args.fallback)
    ext_yaml = resolve_input_yaml(ext_stem)
    base_yaml = resolve_input_yaml(base_stem)
    print(f"base: {base_stem}\next : {ext_stem}\nyaml: {ext_yaml}")

    base = read_chains(str(base_stem))
    ext = read_chains(str(ext_stem))
    base_logZ, base_logZ_err = nested_evidence(base, args.nsamples)
    ext_logZ, ext_logZ_err = nested_evidence(ext, args.nsamples)
    nested_lnB = ext_logZ - base_logZ
    print(f"nested ln Z: base={base_logZ:.3f}+/-{base_logZ_err:.3f}  "
          f"ext={ext_logZ:.3f}+/-{ext_logZ_err:.3f}  nested ln B={nested_lnB:+.3f}")

    if args.posterior_samples and len(base) > args.posterior_samples:
        base = base.compress(args.posterior_samples)
        print(f"compressed base to {len(base)} equal-weight posterior samples")

    calc = LikelihoodCalculator(ext_yaml)
    base_sampled = sampled_params_from_yaml(base_yaml)   # the shared theta params
    new_params = infer_new_parameters(calc.sampled_params, set(base_sampled),
                                      requested=args.new_param)
    limits = resolve_base_limits(new_params, values=args.lcdm_value)
    print(f"shared theta params: {base_sampled}")
    print(f"new parameter(s): {new_params}   base limit(s): {limits}")

    # Shared-parameter uniform prior boxes (for the transport support mask).
    shared_box = {p: prior_from_yaml(base_yaml, p) for p in base_sampled}

    # Moment-match transport built from base-chain and ext-chain moments of the
    # SHARED parameters. (ext moments set proposal geometry only; see module doc.)
    base_mean, base_cov = weighted_mean_cov(base, base_sampled)
    ext_mean, ext_cov = weighted_mean_cov(ext, base_sampled)
    ext_cov = ext_cov * float(args.cov_inflate) ** 2
    Lb = np.linalg.cholesky(base_cov)
    Le = np.linalg.cholesky(ext_cov)
    A = Le @ np.linalg.inv(Lb)
    logdetA = float(np.sum(np.log(np.abs(np.diag(Le))))
                    - np.sum(np.log(np.abs(np.diag(Lb)))))
    print(f"transport: |det A| = {np.exp(logdetA):.4g}  logdetA = {logdetA:+.4f}")

    # Informed phi-proposal, then augment (draws phi, keeps theta = base draws).
    new_params_cfg = {}
    for p in new_params:
        prior = prior_from_yaml(ext_yaml, p)
        new_params_cfg[p] = {"prior": prior,
                             "proposal": informed_proposal(ext, p, prior,
                                                           inflate=args.proposal_inflate)}
    target = TargetModel(args.ext_model,
                         {"yaml_path": ext_yaml, "new_params": new_params_cfg})
    rng = np.random.default_rng(args.seed)
    augmented = target.augment_samples(base, rng=rng)
    corr = np.asarray(target.log_prior_correction(augmented), dtype=float)  # log(pi/q)

    # Original base theta and the transported theta'.
    theta_base = np.column_stack([_column(augmented, p) for p in base_sampled])
    theta_prime = ext_mean + (theta_base - base_mean) @ A.T

    # Support mask: theta' must lie in every shared-parameter prior box.
    in_box = np.ones(len(theta_base), dtype=bool)
    for j, p in enumerate(base_sampled):
        in_box &= (theta_prime[:, j] >= shared_box[p]["min"]) & \
                  (theta_prime[:, j] <= shared_box[p]["max"])
    print(f"transported draws inside shared prior box: {in_box.sum()}/{len(in_box)}")

    # L_ext at the TRANSPORTED point (theta', phi).
    ext_frame = augmented.copy()
    for j, p in enumerate(base_sampled):
        _set_column(ext_frame, p, theta_prime[:, j])
    logL_ext = np.asarray(
        calc.log_likelihood(ext_frame, use_parallel=True, n_cores=args.n_cores),
        dtype=float)

    # L_base at the ORIGINAL base draw, in the base-model limit (same calculator).
    base_frame = augmented.copy()
    for name, value in limits.items():
        _set_column(base_frame, name, np.full(len(base_frame), value))
    logL_base = np.asarray(
        calc.log_likelihood(base_frame, use_parallel=True, n_cores=args.n_cores),
        dtype=float)

    # Per-sample log importance weight.
    log_w = logL_ext + corr + logdetA - logL_base
    log_w = np.where(in_box, log_w, -np.inf)
    finite = np.isfinite(log_w)
    n = len(log_w)
    if not np.any(finite):
        raise SystemExit("all weights zero/non-finite; transport produced no "
                         "in-support, finite-likelihood draws.")

    is_lnB = float(logsumexp(log_w[finite]) - np.log(n))
    shifted = np.zeros(n)
    shifted[finite] = np.exp(log_w[finite] - log_w[finite].max())
    ess = float(effective_sample_size(shifted))
    total = shifted.sum()
    max_weight = float(shifted.max() / total) if total > 0 else 1.0
    khat = float(psis(log_w).pareto_k)

    # Bootstrap error on is_lnB.
    boot = np.random.default_rng(args.seed + 1)
    idx = np.arange(n)
    lnBs = []
    for _ in range(1000):
        s = boot.choice(idx, size=n, replace=True)
        lw = log_w[s]
        f = np.isfinite(lw)
        if np.any(f):
            lnBs.append(logsumexp(lw[f]) - np.log(n))
    is_lnB_err = float(np.std(lnBs)) if lnBs else float("nan")

    reliable = bool(np.isfinite(khat) and khat < 0.7 and ess >= 100.0)
    out = {
        "method": "moment_match_transport",
        "base_model": args.base_model, "ext_model": args.ext_model,
        "dataset": args.dataset, "new_params": new_params, "limits": limits,
        "shared_params": base_sampled, "cov_inflate": args.cov_inflate,
        "proposal_inflate": args.proposal_inflate,
        "posterior_samples": int(n), "n_samples": int(n),
        "logdetA": logdetA, "in_box_fraction": float(in_box.mean()),
        "is_log_bayes_factor": is_lnB, "is_log_bayes_factor_err": is_lnB_err,
        "nested_log_bayes_factor": float(nested_lnB),
        "nested_log_bayes_factor_err": float(np.hypot(ext_logZ_err, base_logZ_err)),
        "is_vs_nested_diff": float(is_lnB - nested_lnB),
        "effective_sample_size": ess, "ess_fraction": float(ess / n),
        "pareto_k": khat, "max_weight": max_weight, "reliable": reliable,
    }
    name = (f"transport_{args.base_model}_to_{args.ext_model}_{args.dataset}"
            f"_N{n}_ci{args.cov_inflate}")
    with open(os.path.join(args.outdir, f"extend_{name}.json"), "w") as f:
        json.dump(out, f, indent=2)

    if args.save_samples:
        cols = list(set(calc.sampled_params))
        data = {}
        for c in cols:
            try:
                data[c] = (theta_prime[:, base_sampled.index(c)]
                           if c in base_sampled else _column(ext_frame, c))
            except Exception:
                pass
        wnorm = np.zeros(n)
        wnorm[finite] = np.exp(log_w[finite] - logsumexp(log_w[finite]))
        data["weights"] = wnorm
        np.savez_compressed(
            os.path.join(args.outdir, f"extend_{name}_samples.npz"), **data)

    print("\n=== TRANSPORT RESULT ===")
    print(f"  IS(transport) ln B = {is_lnB:+.3f} +/- {is_lnB_err:.3f}")
    print(f"  nested        ln B = {nested_lnB:+.3f}  (diff {out['is_vs_nested_diff']:+.3f})")
    print(f"  ESS = {ess:.1f} ({100*ess/n:.3f}% of {n})   k-hat = {khat:.2f}   "
          f"max w = {max_weight:.3f}")
    print(f"  in-box fraction = {in_box.mean():.3f}   reliable = {reliable}")


if __name__ == "__main__":
    main()
