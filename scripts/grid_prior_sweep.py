#!/usr/bin/env python3
"""Full-grid prior-sensitivity map: every registered model, every dataset.

For each (extended model, dataset) this reweights the model's nested run onto a
homothetic contraction of its extra-parameter prior about the LCDM point, plus any
registered hard cuts, and recomputes the log Bayes factor against the LCDM run
(whose evidence is read directly from nested sampling). Results go to a
:class:`cosmocompare.catalogue.Catalogue` so posteriors and Bayes factors become a
later lookup.

Parallel-safe for a scheduler array: run with ``--task-index K`` to process the
single (model, dataset) pair K of the enumerated grid, writing to a per-pair shard.
After the array finishes, merge once with ``--merge``. Without ``--task-index`` it
runs all pairs sequentially (for a small validation subset on a login node).

Models and their priors come from :mod:`cosmocompare.models_registry` (neutrino
models included, with stale pre-fix cells filtered by ``num_massive_neutrinos``).
Nothing is submitted to a scheduler by this script.

Examples::

    # enumerate the grid
    python grid_prior_sweep.py --list
    # one array task
    python grid_prior_sweep.py --outdir ~/cc_grid --task-index $SLURM_ARRAY_TASK_ID
    # merge shards afterwards
    python grid_prior_sweep.py --outdir ~/cc_grid --merge
"""

import argparse
import os

import numpy as np
from anesthetic import read_chains

from cosmocompare.catalogue import Catalogue, Cell
from cosmocompare.config import (
    CHAINS_PRIMARY_ENV,
    DEFAULT_PRIMARY_ROOT,
    available_datasets,
    cell_massive_neutrinos,
    resolve_chain_stem,
)
from cosmocompare.evidence import importance_evidence, nested_evidence
from cosmocompare.models_registry import REGISTRY, REQUIRED_NMN, model_names
from cosmocompare.prior import prior_log_ratio, region_volume_fraction
from cosmocompare.psis import psis
from cosmocompare.sweep import flip_fraction, shrink_uniform

FRACTIONS = [round(1.0 - 0.05 * i, 2) for i in range(19)]  # 1.00 -> 0.10
ESS_FLOOR = 1000.0

#: Dataset-name markers for cells that are not finished production runs.
_SKIP_DATASET_MARKERS = ("unfinished_", "test_", "_lens_only_False")


def _skip_dataset(dataset):
    """Return True for provisional/abandoned dataset directories."""
    return any(m in dataset for m in _SKIP_DATASET_MARKERS)


def _effective_primary(primary):
    """Resolve the primary (new_grid) root the way config.py does."""
    return primary or os.environ.get(CHAINS_PRIMARY_ENV, DEFAULT_PRIMARY_ROOT)


def _model_fallback(model, primary, fallback):
    """Fallback root for a model: neutrino models are new_grid-only.

    The ``grid`` root holds superseded/wrong neutrino chains (``grid/mlcdm`` is an
    ``nnu`` duplicate, ``grid/Nlcdm`` is the pre-fix run), so allowing the fallback
    would silently read the wrong model. Pinning the fallback to the primary root
    keeps neutrino cells to ``new_grid`` only; other models keep the normal
    new_grid-then-grid resolution.
    """
    if model in REQUIRED_NMN:
        return _effective_primary(primary)
    return fallback


def read_logf(stem):
    """Return log(nprior/ndiscarded) for a chain stem, or 0.0 if unavailable."""
    info = f"{stem}.prior_info"
    if not os.path.exists(info):
        return 0.0
    nprior = ndiscarded = None
    with open(info) as stream:
        for line in stream:
            parts = line.split()
            if len(parts) >= 3 and parts[1] == "=":
                if parts[0] == "nprior":
                    nprior = float(parts[2])
                elif parts[0] == "ndiscarded":
                    ndiscarded = float(parts[2])
    if not nprior or not ndiscarded:
        return 0.0
    return float(np.log(nprior / ndiscarded))


def strip_bom_columns(samples):
    r"""Strip a leading UTF-8 BOM (``﻿``) from a chain's column labels.

    Some chains' ``.paramnames`` files were written with a byte-order mark, which
    anesthetic reads into the first parameter's name (for example
    ``'﻿Alens'`` instead of ``'Alens'``). Any lookup of that parameter by
    name then raises ``KeyError`` and the reweighting of that pair fails while the
    direct-nested baseline, which never indexes it, still succeeds. This renames
    the affected columns in place so the parameter is addressable again.
    """

    def fix(label):
        if isinstance(label, tuple):
            return tuple(x.lstrip("﻿") if isinstance(x, str) else x for x in label)
        return label.lstrip("﻿") if isinstance(label, str) else label

    samples.columns = samples.columns.map(fix)
    return samples


def enumerate_pairs(models, base_model, primary=None, fallback=None):
    """Return the sorted list of (model, dataset) pairs with both chains present.

    Provisional dataset directories (``unfinished_``/``test_``/``_lens_only_False``)
    are skipped. For a neutrino model in :data:`REQUIRED_NMN`, a cell is kept only
    when its ``input.yaml`` ``num_massive_neutrinos`` matches the post-fix
    convention, so pre-correction (stale) chains never enter the sweep.
    """
    pairs = []
    base_ds = set(available_datasets(base_model, primary=primary, fallback=fallback))
    for model in models:
        mfb = _model_fallback(model, primary, fallback)
        for dataset in available_datasets(model, primary=primary, fallback=mfb):
            if dataset not in base_ds or _skip_dataset(dataset):
                continue
            if model in REQUIRED_NMN:
                stem = resolve_chain_stem(model, dataset, primary=primary, fallback=mfb)
                if cell_massive_neutrinos(stem) != REQUIRED_NMN[model]:
                    continue
            pairs.append((model, dataset))
    return sorted(pairs)


def _evaluate(ctx, log_r, logf, frac_sigma=0.0):
    """Reweight by a log prior ratio; return the metrics for a cell."""
    args = ctx["args"]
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
    ln_evidence_err = float(np.hypot(ev.log_evidence_err or 0.0, frac_sigma))
    ln_b = ev.log_evidence - ctx["base_logZ"] + logf
    with np.errstate(divide="ignore"):
        log_w = np.log(ctx["ext_weights"]) + log_r
    # A fully collapsed region (no sample survives) has no tail to fit: report a
    # non-finite k-hat (so the cell is flagged unreliable) rather than letting psis
    # raise and abort the task. This happens for deep contractions / off-centre scans.
    khat = psis(log_w).pareto_k if np.any(np.isfinite(log_w)) else float("nan")
    return {
        "ln_evidence": ev.log_evidence,
        "ln_evidence_err": ln_evidence_err,
        "ln_bayes_factor": ln_b,
        "ln_bayes_factor_err": float(np.hypot(ln_evidence_err, ctx["base_logZ_err"])),
        "ess": ev.effective_sample_size,
        "pareto_k": khat,
        "degenerate_fraction": ev.bootstrap_degenerate_fraction,
    }


def _reliable(m):
    """Reliability gate: ESS above the floor and a finite Pareto k-hat < 0.7.

    A reweighted cell with enough surviving samples yields a finite k-hat (the base
    posterior weights vary within the region), so a non-finite k-hat means the fit
    failed for want of samples and the cell is unreliable. The direct-NS baseline,
    which has no k-hat, is marked reliable where it is saved, not here.
    """
    ess_ok = m["ess"] is not None and m["ess"] >= ESS_FLOOR
    k = m["pareto_k"]
    return bool(ess_ok and np.isfinite(k) and k < 0.7)


def _cell(ctx, method, params, m, log_r, flip=None):
    """Build a catalogue Cell from metrics and a per-sample log ratio."""
    return Cell(
        model=ctx["model"],
        base_model=ctx["base_model"],
        dataset=ctx["dataset"],
        prior_method=method,
        prior_params=params,
        estimator="is_ratio",
        ln_evidence=m["ln_evidence"],
        ln_evidence_err=m["ln_evidence_err"],
        ln_bayes_factor=m["ln_bayes_factor"],
        ln_bayes_factor_err=m["ln_bayes_factor_err"],
        ess=m["ess"],
        pareto_k=m["pareto_k"],
        degenerate_fraction=m["degenerate_fraction"],
        flip_fraction=flip,
        reliable=_reliable(m),
        chain_source=ctx["chain_source"],
        dlogw=log_r,
    )


def _exact_flip(eval_lnB, sweep_records, tol=1.0e-3, max_iter=60):
    """Locate the exact width where ln B crosses zero by bisecting the reweighting.

    ``sweep_records`` is a list of ``(fraction, ln_bayes_factor)`` from the dense
    sweep; the widest (largest-fraction) sign change is bracketed and then refined
    by calling ``eval_lnB(fraction)`` (a fresh reweighting) until ``|ln B| < tol``.
    This refines the sampled sign change rather than linearly interpolating it.
    Returns the flip fraction, or None if no finite sign change exists.

    Caveat: the IS ln B(f) is not continuous in f (samples leave the contracted box
    at discrete thresholds), so a bracketed sign change need not contain a true zero.
    This therefore returns a width only when it is a *genuine* zero crossing (``|ln B|``
    small there); if the bracket collapses onto a discontinuity jump with no real root
    it returns None rather than a spurious flip. Multi-crossings are not resolved (the
    widest sampled sign change is taken). Non-finite (collapsed) points are dropped
    before bracketing so a crossing is not hidden by an intervening NaN, and the
    ``flip_exact`` cell carries the ESS/Pareto-k so an unreliable crossing is visible.
    A full interval/bracket report (rather than a point) is left as future work.
    """
    ordered = sorted(
        (r for r in sweep_records if np.isfinite(r[1])), key=lambda r: -r[0]
    )
    # A sampled exact zero is the crossing (covers the single-finite-point case too).
    for f, v in ordered:
        if v == 0.0:
            return float(f)
    bracket = None
    for (fa, ba), (fb, bb) in zip(ordered, ordered[1:]):
        if (ba > 0) != (bb > 0):
            bracket = (fb, fa, bb, ba)  # lo_f, hi_f, lnB(lo), lnB(hi)
            break
    if bracket is None:
        return None
    lo, hi, _, fhi = bracket
    mid = 0.5 * (lo + hi)
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        bm = eval_lnB(mid)
        if not np.isfinite(bm):  # starved midpoint: treat as the narrow (lo) side
            lo = mid
            continue
        if abs(bm) < tol:
            return float(mid)
        if (hi - lo) < 1.0e-5:
            break
        if (bm > 0) == (fhi > 0):
            hi, fhi = mid, bm
        else:
            lo = mid
    # Only report a genuine root: if the converged point is not ~zero (the bracket
    # straddled a discontinuity, not a crossing), report no exact flip.
    final = eval_lnB(0.5 * (lo + hi))
    return (
        float(0.5 * (lo + hi)) if np.isfinite(final) and abs(final) < 10 * tol else None
    )


def _load_pair(model, dataset, args):
    """Load the extended/base chains for a pair and build the reweighting context."""
    ext_fallback = _model_fallback(model, args.primary, args.fallback)
    ext_stem = resolve_chain_stem(
        model, dataset, primary=args.primary, fallback=ext_fallback
    )
    base_stem = resolve_chain_stem(
        args.base_model, dataset, primary=args.primary, fallback=args.fallback
    )
    source = "new_grid" if "new_grid" in str(ext_stem) else "grid"
    ext = strip_bom_columns(read_chains(str(ext_stem)))
    base = strip_bom_columns(read_chains(str(base_stem)))
    logf = 0.0 if args.no_logf else read_logf(ext_stem) - read_logf(base_stem)

    base_logZ, base_logZ_err = nested_evidence(base, args.nsamples)
    ext_logZ, ext_logZ_err = nested_evidence(ext, args.nsamples)
    ctx = {
        "ext": ext,
        "model": model,
        "base_model": args.base_model,
        "dataset": dataset,
        "chain_source": source,
        "ext_logL": np.asarray(ext.logL, dtype=float),
        "ext_weights": np.asarray(ext.get_weights(), dtype=float),
        "ext_logZ": ext_logZ,
        "ext_logZ_err": ext_logZ_err,
        "base_logZ": base_logZ,
        "base_logZ_err": base_logZ_err,
        "args": args,
    }
    return ctx, source, logf


def run_pair(model, dataset, args, catalogue):
    """Run baseline + homothetic sweep + cuts for one (model, dataset) pair."""
    spec = REGISTRY[model]
    ctx, source, logf = _load_pair(model, dataset, args)
    ext = ctx["ext"]
    ext_logZ, ext_logZ_err = ctx["ext_logZ"], ctx["ext_logZ_err"]
    base_logZ, base_logZ_err = ctx["base_logZ"], ctx["base_logZ_err"]

    # Baseline (direct nested evidences).
    catalogue.save(
        Cell(
            model=model,
            base_model=args.base_model,
            dataset=dataset,
            prior_method="baseline",
            prior_params={},
            estimator="direct_ns",
            ln_evidence=ext_logZ,
            ln_evidence_err=ext_logZ_err,
            ln_bayes_factor=ext_logZ - base_logZ + logf,
            ln_bayes_factor_err=float(np.hypot(ext_logZ_err, base_logZ_err)),
            reliable=True,
            chain_source=source,
            dlogw=None,
        )
    )

    # Homothetic contraction about each parameter's LCDM centre. One reweighting
    # per width; eval_at(f) is reused for the root-found exact flip below.
    def eval_at(f):
        changes = {
            p.column: {
                "base": {"type": "uniform", "min": p.low, "max": p.high},
                "new": shrink_uniform((p.low, p.high), f, p.centre),
            }
            for p in spec.params.values()
        }
        log_r = prior_log_ratio(ext, changes)
        return log_r, _evaluate(ctx, log_r, logf)

    sweep = [(float(f),) + eval_at(f) for f in args.fractions]
    records = [
        {"fraction": f, "log_bayes_factor": m["ln_bayes_factor"]} for f, _, m in sweep
    ]
    # Exact flip: the true zero of the IS estimate, not the linear interpolant.
    fstar = _exact_flip(
        lambda f: eval_at(f)[1]["ln_bayes_factor"],
        [(f, m["ln_bayes_factor"]) for f, _, m in sweep],
    )
    ff = fstar if fstar is not None else flip_fraction(records)
    for f, log_r, m in sweep:
        catalogue.save(_cell(ctx, "homothetic", {"fraction": f}, m, log_r, flip=ff))
    # A dedicated cell holding the metrics exactly at the flip, so its reliability
    # (ESS, Pareto k-hat) can be judged: a flip buried below the ESS floor is noise.
    if fstar is not None:
        log_r, m = eval_at(fstar)
        catalogue.save(
            _cell(
                ctx, "flip_exact", {"fraction": round(fstar, 6)}, m, log_r, flip=fstar
            )
        )

    # Registered hard cuts (regions).
    for cut in spec.cuts:
        box = [(spec.params[c].low, spec.params[c].high) for c in cut.columns]
        frac = region_volume_fraction(cut.inside, box, n_mc=args.n_mc)
        if frac <= 0.0:  # empty region: no prior volume, skip rather than divide by 0
            continue
        values = np.column_stack([np.asarray(ext[c], float) for c in cut.columns])
        in_region = np.asarray(cut.inside(values), dtype=bool)
        log_r = np.where(in_region, -np.log(frac), -np.inf)
        frac_sigma = float(np.sqrt((1.0 - frac) / (frac * args.n_mc)))
        m = _evaluate(ctx, log_r, logf, frac_sigma=frac_sigma)
        catalogue.save(_cell(ctx, cut.method, {"kind": cut.kind}, m, log_r))

    return source, ext_logZ - base_logZ + logf, ff


def run_centre_scan(model, dataset, args, catalogue):
    """Scan the contraction centre as well as the width (the bias cross-check).

    For a one-parameter extension, reweight over a grid of (centre, width): the
    homothetic prior is contracted about each centre, not only the LCDM nesting
    point. The LCDM-centred slice is the headline diagnostic; the min/max over
    centres at each width is the envelope that reveals how much the verdict depends
    on where the prior is concentrated. One reweighting per grid node, no new
    likelihood calls. Two-parameter models are skipped (a 2D centre grid is a
    separate, heavier job).
    """
    spec = REGISTRY[model]
    if len(spec.params) != 1:
        print(f"[skip] {model} {dataset}: centre-scan is one-parameter only")
        return None
    (p,) = tuple(spec.params.values())
    ctx, source, logf = _load_pair(model, dataset, args)
    ext = ctx["ext"]

    # Span the prior range, and force-include the LCDM nesting-point centre so the
    # headline LCDM-centred slice is always present (np.linspace need not hit it).
    centres = np.unique(np.append(np.linspace(p.low, p.high, args.n_centres), p.centre))
    for c in centres:
        for f in args.fractions:
            changes = {
                p.column: {
                    "base": {"type": "uniform", "min": p.low, "max": p.high},
                    "new": shrink_uniform((p.low, p.high), f, float(c)),
                }
            }
            log_r = prior_log_ratio(ext, changes)
            m = _evaluate(ctx, log_r, logf)
            catalogue.save(
                _cell(
                    ctx,
                    "centre_scan",
                    {"centre": round(float(c), 5), "fraction": round(float(f), 5)},
                    m,
                    log_r,
                )
            )
    return source, len(centres) * len(args.fractions)


def run_centre_plane_scan(model, dataset, args, catalogue):
    """Scan a 2-D grid of prior-box centres ``(c0, c1)`` x width for a TWO-parameter
    extension - the (w0, wa) landscape.

    Mirrors :func:`run_centre_scan` but over both parameters jointly: at each width
    ``f`` the box is homothetically contracted about the centre ``(c0, c1)``. The
    LCDM-centred node ``(p0.centre, p1.centre)`` is the single valid evidential
    slice; the surrounding plane is the bias/robustness cross-check (contracting
    about a non-LCDM centre is not a valid test). One reweighting per node, no new
    likelihood calls. Models without exactly two parameters are skipped.
    """
    spec = REGISTRY[model]
    if len(spec.params) != 2:
        print(f"[skip] {model} {dataset}: centre-plane is two-parameter only")
        return None
    p0, p1 = tuple(spec.params.values())
    ctx, source, logf = _load_pair(model, dataset, args)
    ext = ctx["ext"]

    # Each axis spans its prior range with the LCDM nesting-point centre forced in,
    # so the headline LCDM-centred column is always present.
    c0s = np.unique(np.append(np.linspace(p0.low, p0.high, args.n_centres), p0.centre))
    c1s = np.unique(np.append(np.linspace(p1.low, p1.high, args.n_centres), p1.centre))
    n = 0
    for c0 in c0s:
        for c1 in c1s:
            for f in args.fractions:
                changes = {
                    p0.column: {
                        "base": {"type": "uniform", "min": p0.low, "max": p0.high},
                        "new": shrink_uniform((p0.low, p0.high), f, float(c0)),
                    },
                    p1.column: {
                        "base": {"type": "uniform", "min": p1.low, "max": p1.high},
                        "new": shrink_uniform((p1.low, p1.high), f, float(c1)),
                    },
                }
                log_r = prior_log_ratio(ext, changes)
                m = _evaluate(ctx, log_r, logf)
                catalogue.save(
                    _cell(
                        ctx,
                        "centre_plane",
                        {
                            "c0": round(float(c0), 5),
                            "c1": round(float(c1), 5),
                            "fraction": round(float(f), 5),
                        },
                        m,
                        log_r,
                    )
                )
                n += 1
    return source, n


def _expected_centre_scan_ids(model, dataset, args, base_model):
    """Return the cell_ids a centre-scan pair *should* write, or None if N/A.

    Computed from the model spec and CLI args alone - no chains are loaded - so a
    resume can decide, for free, whether a pair's shard is already complete. The
    ``(centre, fraction)`` grid and rounding mirror :func:`run_centre_scan` exactly,
    and ``cell_id`` depends only on the identifying key
    ``(model, base_model, dataset, prior_method, prior_params, estimator)``, none of
    which touch the data. Returns None for a non-one-parameter model (which the
    centre-scan skips), so such a pair is never falsely judged complete.
    """
    spec = REGISTRY[model]
    if len(spec.params) != 1:
        return None
    (p,) = tuple(spec.params.values())
    centres = np.unique(np.append(np.linspace(p.low, p.high, args.n_centres), p.centre))
    ids = set()
    for c in centres:
        for f in args.fractions:
            params = {"centre": round(float(c), 5), "fraction": round(float(f), 5)}
            ids.add(
                Cell(
                    model=model,
                    base_model=base_model,
                    dataset=dataset,
                    prior_method="centre_scan",
                    prior_params=params,
                    estimator="is_ratio",
                ).cell_id()
            )
    return ids


def _centre_scan_complete(model, dataset, args, catalogue):
    """True iff every expected centre-scan cell is already present in the shard.

    The check requires *all* expected cell_ids to be present, so a shard left
    partial by a killed task (missing some ids) is not complete and the pair is
    re-run; :meth:`Catalogue.save` is idempotent per cell_id, so the re-run simply
    fills the gaps. Returns False for a model the centre-scan does not cover.
    """
    expected = _expected_centre_scan_ids(model, dataset, args, args.base_model)
    if not expected:
        return False
    try:
        summary = catalogue.load_summary()
    except Exception:
        # A shard left truncated by a kill (the write is atomic now, but an older
        # run may predate that) is treated as incomplete, so the pair is re-run and
        # save() rewrites it cleanly rather than the resume task crashing here.
        return False
    if summary.empty or "cell_id" not in summary.columns:
        return False
    return expected <= set(summary["cell_id"].astype(str))


def _expected_centre_plane_ids(model, dataset, args, base_model):
    """Cell_ids a centre-*plane* pair should write, or None for a non-2-param model.

    Mirrors :func:`run_centre_plane_scan`'s ``(c0, c1, fraction)`` grid and rounding
    exactly, from the spec and CLI args alone (no chains), so a resume can judge a
    shard complete for free.
    """
    spec = REGISTRY[model]
    if len(spec.params) != 2:
        return None
    p0, p1 = tuple(spec.params.values())
    c0s = np.unique(np.append(np.linspace(p0.low, p0.high, args.n_centres), p0.centre))
    c1s = np.unique(np.append(np.linspace(p1.low, p1.high, args.n_centres), p1.centre))
    ids = set()
    for c0 in c0s:
        for c1 in c1s:
            for f in args.fractions:
                params = {
                    "c0": round(float(c0), 5),
                    "c1": round(float(c1), 5),
                    "fraction": round(float(f), 5),
                }
                ids.add(
                    Cell(
                        model=model,
                        base_model=base_model,
                        dataset=dataset,
                        prior_method="centre_plane",
                        prior_params=params,
                        estimator="is_ratio",
                    ).cell_id()
                )
    return ids


def _centre_plane_complete(model, dataset, args, catalogue):
    """True iff every expected centre-plane cell is already in the shard."""
    expected = _expected_centre_plane_ids(model, dataset, args, args.base_model)
    if not expected:
        return False
    try:
        summary = catalogue.load_summary()
    except Exception:
        return False
    if summary.empty or "cell_id" not in summary.columns:
        return False
    return expected <= set(summary["cell_id"].astype(str))


def main():
    """Enumerate the grid and run one pair (array) or all pairs (sequential)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=model_names())
    parser.add_argument("--base-model", default="lcdm")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="restrict to these datasets (default: discover all)",
    )
    parser.add_argument("--primary", default=None)
    parser.add_argument("--fallback", default=None)
    parser.add_argument("--fractions", nargs="+", type=float, default=None)
    parser.add_argument(
        "--n-fractions",
        type=int,
        default=None,
        help="build a dense linear grid of this many widths from 1.0 to "
        "--fraction-min (overrides --fractions when set)",
    )
    parser.add_argument("--fraction-min", type=float, default=0.02)
    parser.add_argument("--nsamples", type=int, default=1000)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--n-mc", type=int, default=1_000_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-logf", action="store_true")
    parser.add_argument("--outdir", default="cc_grid")
    parser.add_argument(
        "--task-index",
        type=int,
        default=None,
        help="run only pair K of the enumerated grid (array mode)",
    )
    parser.add_argument("--list", action="store_true", help="print the grid and exit")
    parser.add_argument(
        "--merge", action="store_true", help="merge shards into summary.csv and exit"
    )
    parser.add_argument(
        "--centre-scan",
        action="store_true",
        help="scan centre x width for one-parameter models (bias cross-check)",
    )
    parser.add_argument("--n-centres", type=int, default=21)
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="skip a centre-scan pair whose shard already holds every expected "
        "cell (for resuming an interrupted run on another allocation); a shard "
        "left partial by a killed task is missing cells and is re-run to completion",
    )
    args = parser.parse_args()

    if args.n_fractions is not None:
        args.fractions = [
            round(float(x), 6)
            for x in np.linspace(1.0, args.fraction_min, args.n_fractions)
        ]
    elif args.fractions is None:
        args.fractions = FRACTIONS

    cat_root = os.path.join(args.outdir, "catalogue")

    if args.merge:
        merged = Catalogue(cat_root).merge_shards()
        print(f"Merged {len(merged)} cells into {cat_root}/summary.csv")
        return

    pairs = enumerate_pairs(args.models, args.base_model, args.primary, args.fallback)
    if args.datasets is not None:
        pairs = [(m, d) for (m, d) in pairs if d in set(args.datasets)]

    if args.list:
        for i, (m, d) in enumerate(pairs):
            print(f"{i:4d}  {m:10s}  {d}")
        print(f"\n{len(pairs)} pairs")
        return

    if args.task_index is not None:
        if not 0 <= args.task_index < len(pairs):
            raise SystemExit(
                f"task-index {args.task_index} out of range " f"[0, {len(pairs) - 1}]"
            )
        pairs = [pairs[args.task_index]]

    for model, dataset in pairs:
        shard = None if args.task_index is None else f"{model}__{dataset}"
        catalogue = Catalogue(cat_root, shard=shard)
        two_param = len(REGISTRY[model].params) == 2
        if args.skip_existing and args.centre_scan:
            done = (
                _centre_plane_complete(model, dataset, args, catalogue)
                if two_param
                else _centre_scan_complete(model, dataset, args, catalogue)
            )
            if done:
                print(f"[skip-existing] {model:10s} {dataset:55s} already complete")
                continue
        try:
            if args.centre_scan:
                result = (
                    run_centre_plane_scan(model, dataset, args, catalogue)
                    if two_param
                    else run_centre_scan(model, dataset, args, catalogue)
                )
                if result is not None:
                    source, n = result
                    print(f"[ok] {model:10s} {dataset:55s} [{source}] {n} scan nodes")
            else:
                source, lnb, ff = run_pair(model, dataset, args, catalogue)
                print(
                    f"[ok] {model:10s} {dataset:55s} [{source}] "
                    f"baseline lnB {lnb:+.3f}  flip {ff}"
                )
        except Exception as exc:  # keep the array task alive, record the failure
            print(f"[FAIL] {model} {dataset}: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
