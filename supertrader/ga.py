"""The genetic algorithm as plain functions: no files, no network, no processes (so it's easy to test).

A bot is a dict: {"strategy": "ma_cross", "params": {...genes...}}. Once scored it also has "fitness"
(its training score) and, if it took the validation exam, "val". Every random choice comes from one
numpy Generator (rng), always in the same order, so the same seed always breeds the same bots.

One generation (next_generation):
  1. Seats. Each species (strategy type) always keeps at least min_species_share of the population, so
     neither can be wiped out. The other seats go to the species in proportion to how many of the top
     `top_frac` bots belong to them: the species that's winning grows, the other can't vanish.
  2. Inside each species, separately:
       elites     the best few bots are copied unchanged (the best ideas are never lost)
       children   two parents picked by tournament -> crossover (mix their genes) -> mutation (small
                  random nudges) -> clipped back into each gene's range
       immigrants a few brand-new random bots, so fresh ideas keep coming in
Genes listed in `fixed_genes` (size_frac = 1: the rails already control risk) never change.
"""
import json

import numpy as np

from .backtest import after_tax
from .strategies import STRATEGIES, check_params, random_params


def key(bot):
    """A bot's identity: its species and exact genes (used to spot duplicates)."""
    return bot["strategy"] + json.dumps(bot["params"], sort_keys=True)


def _fixed(species, fixed):
    """The fixed genes (e.g. {"size_frac": 1.0}) that this species has."""
    return {g: v for g, v in (fixed or {}).items() if g in STRATEGIES[species]["genes"]}


def random_bot(species, rng, fixed=None):
    return {"strategy": species,
            "params": check_params(species, random_params(species, rng) | _fixed(species, fixed))}


def initial_population(size, species, rng, fixed=None):
    """Random bots, dealt out evenly across the species (ma_cross, dip_buy, ma_cross, ...)."""
    return [random_bot(species[i % len(species)], rng, fixed) for i in range(size)]


def mutate(species, params, rng, rate, sigma, fixed=None):
    """Each gene, with probability `rate`, gets a random nudge: a bell-curve draw whose spread is
    sigma x the gene's range (sigma 0.1 on stop_pct's 0.5..15 range = a typical nudge of ~1.5).
    check_params then clips it back into the range and rounds whole-number genes.
    An on/off switch has only two values, so its "nudge" is a flip with probability sigma."""
    out = dict(params)
    for g, (kind, lo, hi, _) in STRATEGIES[species]["genes"].items():
        if rng.random() < rate:
            if kind == "bool":
                out[g] = out[g] != (rng.random() < sigma)
            else:
                out[g] = out[g] + rng.normal(0.0, sigma * (hi - lo))
    return check_params(species, out | _fixed(species, fixed))


def crossover(a, b, rng):
    """Uniform crossover: each gene comes from parent a or parent b on a coin flip.
    Same species only: a ma_cross has no 'lookback' gene to give a dip_buy."""
    if a["strategy"] != b["strategy"]:
        raise ValueError(f"crossover needs two bots of the same species, got {a['strategy']} and {b['strategy']}")
    return {g: (a if rng.random() < 0.5 else b)["params"][g] for g in STRATEGIES[a["strategy"]]["genes"]}


def tournament(members, k, rng):
    """Pick k bots at random; the fittest of them becomes a parent. Good bots win more often, but weaker
    ones still get picked sometimes, which keeps the population from collapsing onto one idea too fast."""
    return max((members[i] for i in rng.integers(0, len(members), size=k)), key=lambda b: b["fitness"])


def seats(pop, species, size, min_share, top_frac):
    """How many bots each species gets next generation (see step 1 at the top of this file)."""
    floor = int(size * min_share)
    free = size - floor * len(species)
    if free < 0:
        raise ValueError("min_species_share x number of species must be at most 1")
    top = sorted(pop, key=lambda b: -b["fitness"])[:max(1, int(len(pop) * top_frac))]
    out = {s: floor + int(free * sum(b["strategy"] == s for b in top) / len(top)) for s in species}
    out[top[0]["strategy"]] += size - sum(out.values())    # seats lost to rounding go to the leader's species
    return out


def next_generation(pop, size, evo, rng):
    """Breed the next population from a scored one. Elites keep their scores; every other bot is new
    and gets scored next generation. evo = the "evolution" settings from config/sim.json."""
    new, fixed = [], evo.get("fixed_genes")
    for sp, n in seats(pop, evo["species"], size, evo["min_species_share"], evo["top_frac"]).items():
        members = sorted((b for b in pop if b["strategy"] == sp), key=lambda b: -b["fitness"])
        if not members:            # species died out (only possible with min_species_share 0): restart it
            new += [random_bot(sp, rng, fixed) for _ in range(n)]
            continue
        elites = [dict(b) for b in members[:min(evo["elites"], n)]]
        n_random = min(n - len(elites), round(n * evo["immigrants"]))
        children = []
        for _ in range(n - len(elites) - n_random):
            mom = tournament(members, evo["tournament"], rng)
            if rng.random() < evo["crossover_rate"]:
                genes = crossover(mom, tournament(members, evo["tournament"], rng), rng)
            else:
                genes = mom["params"]
            children.append({"strategy": sp,
                             "params": mutate(sp, genes, rng, evo["mutation_rate"], evo["mutation_sigma"], fixed)})
        new += elites + children + [random_bot(sp, rng, fixed) for _ in range(n_random)]
    return new


def fitness(rows, fit, tax):
    """Score of one bot, from its backtests on the training stocks (one metrics dict per stock, with "rs" =
    each trade's R). fit = the "fitness" settings of the run; tax = the tax rate on profits.

    For each stock:  after-tax expectancy in R = the average trade's profit divided by the money that trade
                     risked (its max loss at the stop), after costs; profits taxed, losses not refunded.
                     +0.10R = the average trade earned 10% of what it risked. A plain stop-out is about -1R.
                     Each trade counts at most +r_cap: one +40% move on a 1.3% stop (~+28R) can't carry a bot.
                     Losses aren't capped (a gap past the stop can cost more than 1R).
                     - few_trades_penalty x the shortfall below min_trades (too little evidence: a few lucky trades)
                     min_trades is for a window as long as the training window (min_trades_days calendar days);
                     a shorter window (validation, test) needs proportionally fewer, so the same trading pace
                     gets the same penalty everywhere (validation is 1/3 as long: 10 -> 3.3 trades).
    The bot's fitness is the MEDIAN of those, so one lucky stock can't carry it. R doesn't depend on position
    size, so a bot can't score better just by betting smaller.
    Example: +0.30R on a stock with 5 trades, min_trades 10, penalty 3R -> 0.30 - 3.0 x 0.5 = -1.20R.
    Fitness v2 runs have no r_cap or min_trades_days in their frozen settings: they score exactly as before."""
    if not rows:
        raise ValueError("no training stocks to score on")
    cap = fit.get("r_cap")
    cap = float("inf") if cap is None else cap

    def stock(m):
        exp = float(np.mean([min(r, cap) for r in m["rs"]])) if m["rs"] else 0.0
        need = fit["min_trades"] * (m["days"] / fit["min_trades_days"] if fit.get("min_trades_days") else 1.0)
        return after_tax(exp, tax) - fit["few_trades_penalty"] * (max(0.0, 1 - len(m["rs"]) / need) if need > 0 else 0.0)
    return float(np.median([stock(m) for m in rows]))


def diversity(pop, species):
    """How varied the genes are: 0 = every bot in a species is identical, about 1 = as varied as random bots.
    (Each gene's standard deviation divided by its range, averaged; random bots score 1/sqrt(12) = 0.29.)"""
    spreads = []
    for sp in species:
        members = [b["params"] for b in pop if b["strategy"] == sp]
        if len(members) > 1:
            spreads += [np.std([p[g] for p in members]) / (hi - lo)
                        for g, (_, lo, hi, _) in STRATEGIES[sp]["genes"].items()]
    return float(np.mean(spreads) * np.sqrt(12)) if spreads else 0.0


def update_hall_of_fame(hof, pop, size, gen):
    """The best `size` different bots ever scored, by training fitness, with the generation they appeared in."""
    best = {key(b): b for b in hof}
    for b in pop:
        old = best.get(key(b))
        if old is None:
            best[key(b)] = {k: b[k] for k in ("strategy", "params", "fitness", "val") if k in b} | {"gen": gen}
        elif "val" in b:
            old["val"] = b["val"]
    return sorted(best.values(), key=lambda b: -b["fitness"])[:size]
