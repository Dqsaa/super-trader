"""Do runs with different seeds agree? Plain functions (no files, no backtests) used by the seeds report.

  sensitivity  nudge one gene of a champion up and down (a share of the gene's range) and see how much its
               fitness moves. A gene that barely moves fitness doesn't matter, so champions may disagree on it.
  clusters     group champions of the same species whose genes that matter are all close to each other.
  outliers     a champion alone in its cluster, or a validation score far from the rest, is flagged instead
               of letting one seed flip the verdict.
  consensus    one bot per cluster, made of the median genes of its members.
Thresholds are judgment calls (see the constants).
"""
from collections import defaultdict

import numpy as np

from .strategies import STRATEGIES, check_params

STEPS = (-0.15, -0.05, 0.05, 0.15)  # nudges, as a share of each gene's range (15% = the gene agreement tolerance)
MATTERS = 0.05     # a gene matters if a nudge moves training fitness by at least this much (R)
GENE_TOL = 0.15    # two champions agree on a gene if they differ by at most 15% of its range
VAL_TOL = 0.10     # validation scores are "similar" if the middle half of them spans at most 0.10R
MAIN_SHARE = 0.6   # the champions agree if at least 60% of them fall in one cluster
OUTLIER_K = 3.0    # a validation score is an outlier if it's over 3 robust standard deviations from the median


def nudges(species, params, fixed=None):
    """[(gene, step, params)] with ONE gene moved per entry: numbers by each of STEPS x the gene's range
    (clipped into the range; a step that clips back to the same value is skipped), switches flipped."""
    out = []
    for g, (kind, lo, hi, _) in STRATEGIES[species]["genes"].items():
        if g in (fixed or {}):
            continue
        if kind == "bool":
            out.append((g, "flip", check_params(species, params | {g: not params[g]})))
            continue
        for s in STEPS:
            p = check_params(species, params | {g: params[g] + s * (hi - lo)})
            if p[g] != params[g]:
                out.append((g, s, p))
    return out


def sensitivity(base, scored):
    """base: the scored champion; scored: [(gene, step, scored bot)] from nudges(). Returns
    {"fitness", "val", "genes": {gene: {"value", "steps": {step: (new value, change in train, change in val)},
    "biggest": the biggest change in training fitness}}}."""
    genes = {}
    for g, step, b in scored:
        d = genes.setdefault(g, {"value": base["params"][g], "steps": {}})
        d["steps"][step] = (b["params"][g], b["fitness"] - base["fitness"], b["val"] - base["val"])
    for d in genes.values():
        d["biggest"] = max(abs(x[1]) for x in d["steps"].values())
    return {"fitness": base["fitness"], "val": base["val"], "genes": genes}


def gene_effects(sens):
    """{gene: median over the champions of its biggest training-fitness change}."""
    by = defaultdict(list)
    for s in sens:
        for g, d in s["genes"].items():
            by[g].append(d["biggest"])
    return {g: float(np.median(x)) for g, x in by.items()}


def spread(a, b, species, genes):
    """The biggest difference between two bots on these genes, as a share of each gene's range (0 = same)."""
    spec = STRATEGIES[species]["genes"]
    return max((abs(a[g] - b[g]) / (spec[g][2] - spec[g][1]) for g in genes), default=0.0)


def clusters(champs, important):
    """Group champions: same species, and on every gene that matters (important[species]) within GENE_TOL of
    EVERY other member. Greedy, best validation first, so each cluster forms around its strongest member and
    lists members best first. Returns lists of indexes into champs, biggest cluster first."""
    groups = []
    for i in sorted(range(len(champs)), key=lambda i: -champs[i]["val"]):
        c = champs[i]
        for grp in groups:
            if champs[grp[0]]["strategy"] == c["strategy"] and all(
                    spread(c["params"], champs[j]["params"], c["strategy"], important[c["strategy"]]) <= GENE_TOL
                    for j in grp):
                grp.append(i)
                break
        else:
            groups.append([i])
    return sorted(groups, key=lambda g: (-len(g), -float(np.median([champs[i]["val"] for i in g]))))


def score_outliers(vals):
    """Indexes of validation scores far from the others: more than OUTLIER_K robust standard deviations
    (1.4826 x the median absolute deviation) from the median, and more than VAL_TOL away."""
    v = np.asarray(vals, dtype=float)
    if len(v) < 3:
        return set()
    med = np.median(v)
    limit = max(OUTLIER_K * 1.4826 * np.median(np.abs(v - med)), VAL_TOL)
    return {i for i, x in enumerate(v) if abs(x - med) > limit}


def consensus(species, members):
    """One bot from a cluster's genes (members best first): each number gene's median (whole numbers rounded);
    each switch by majority, a tie going to the best member."""
    out = {}
    for g, (kind, *_) in STRATEGIES[species]["genes"].items():
        xs = [m[g] for m in members]
        if kind == "bool":
            on = sum(xs)
            out[g] = xs[0] if 2 * on == len(xs) else 2 * on > len(xs)
        else:
            out[g] = float(np.median(xs))
    return check_params(species, out)


def verdict(groups, vals, outliers):
    """'agree': one cluster holds >= MAIN_SHARE of the champions and its validation scores (outliers left out)
    are similar; 'partly': that cluster exists but its scores differ; 'split': two or more clusters of 2+;
    'disagree': otherwise."""
    main = groups[0]
    if len(main) >= max(2, MAIN_SHARE * len(vals)):
        core = [vals[i] for i in main if i not in outliers] or [vals[i] for i in main]
        q1, q3 = np.percentile(core, [25, 75])
        return "agree" if q3 - q1 <= VAL_TOL else "partly"
    return "split" if sum(len(g) >= 2 for g in groups) >= 2 else "disagree"
