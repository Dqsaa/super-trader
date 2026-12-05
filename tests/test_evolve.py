"""Part 2 (evolution): gene operators stay in range, runs are reproducible, fitness uses the train slice only,
test and held-out data are never touched during evolution, and checkpoint/resume works."""
import copy
import csv

import numpy as np
import pytest

from helpers import costs, rails, scramble_after, walk
from supertrader import evolve, ga
from supertrader.cli import evolution_report
from supertrader.strategies import STRATEGIES

SPECIES = ["ma_cross", "dip_buy"]
SIM = {**costs(fractional_shares=True), "train_frac": 0.7, "universe": {"holdout": ["HOLD"]},
       "evolution": {"species": SPECIES, "min_species_share": 0.25, "top_frac": 0.2, "elites": 1, "tournament": 3,
                     "crossover_rate": 0.7, "mutation_rate": 0.3, "mutation_sigma": 0.1, "immigrants": 0.1,
                     "hall_of_fame": 5, "val_frac": 0.25,
                     "fitness": {"drawdown_weight": 0.5, "min_trades": 3, "few_trades_penalty": 0.05}}}
DAYS = 150


def market(seed=0):
    """Three normal stocks and one held-out stock: 150 days of random-walk hourly bars each."""
    return {sym: walk(DAYS, seed + i) for i, sym in enumerate(["AAA", "BBB", "CCC", "HOLD"])}


def start(data, seed=1, gens=3, population=16):
    cuts = evolve.cut_times(data["AAA"]["time"], SIM)
    train = evolve.training_data(data, cuts, SIM["universe"]["holdout"])
    state = evolve.new_state("test", copy.deepcopy(SIM), rails(), cuts, evolve.fingerprint(train), "1h", seed,
                             population, gens, None)
    return state, train


def run(tmp_path, data, name="run", processes=1, **kw):
    state, train = start(data, **kw)
    return evolve.evolve(state, str(tmp_path / name), train, processes, db=str(tmp_path / "evo.sqlite"))[0]


def outcome(state):
    """Everything a run decides (leaves out wall-clock fields like the elapsed time)."""
    return {k: state[k] for k in ("gen", "evals", "val_evals", "population", "rng", "champion", "hall_of_fame")}


def cut_index(data, which):
    cuts = evolve.cut_times(data["AAA"]["time"], SIM)
    return evolve.windows(data["AAA"]["time"], cuts)[{"val": 1, "test": 2}[which]]


def test_mutation_and_crossover_stay_inside_the_gene_ranges():
    rng = np.random.default_rng(0)
    for sp in SPECIES:
        genes = STRATEGIES[sp]["genes"]
        for _ in range(300):
            a, b = ga.random_bot(sp, rng), ga.random_bot(sp, rng)
            child = ga.crossover(a, b, rng)
            assert all(child[g] in (a["params"][g], b["params"][g]) for g in genes)
            wild = ga.mutate(sp, child, rng, rate=1.0, sigma=3.0)      # huge nudges: must be clipped back
            for g, (kind, lo, hi, _) in genes.items():
                assert lo <= wild[g] <= hi
                assert isinstance(wild[g], int) == (kind == "int")


def test_crossover_never_mixes_two_species():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        ga.crossover(ga.random_bot("ma_cross", rng), ga.random_bot("dip_buy", rng), rng)


def test_fitness_is_the_median_stock_with_risk_penalties():
    fit = SIM["evolution"]["fitness"]
    ok = {"after_tax_return": 0.01, "max_drawdown": 0.0, "trades": 10}
    assert ga.fitness([dict(ok, after_tax_return=0.80), ok, ok, ok, ok], fit) == pytest.approx(0.01)  # one lucky stock
    assert ga.fitness([dict(ok, max_drawdown=0.04)], fit) == pytest.approx(0.01 - 0.5 * 0.04)
    assert ga.fitness([dict(ok, trades=0)], fit) == pytest.approx(0.01 - 0.05)       # never traded: full penalty
    assert ga.fitness([dict(ok, trades=1)], fit) == pytest.approx(0.01 - 0.05 * 2 / 3)


def test_a_losing_species_keeps_its_minimum_share():
    rng = np.random.default_rng(0)
    pop = ga.initial_population(40, SPECIES, rng)
    for b in pop:
        b["fitness"] = 1.0 if b["strategy"] == "ma_cross" else -1.0      # ma_cross wins everything
    nxt = ga.next_generation(pop, 40, SIM["evolution"], rng)
    assert {s: sum(b["strategy"] == s for b in nxt) for s in SPECIES} == {"ma_cross": 30, "dip_buy": 10}


def test_same_seed_same_result(tmp_path):
    data = market()
    a, b, c = run(tmp_path, data, "a", seed=1), run(tmp_path, data, "b", seed=1), run(tmp_path, data, "c", seed=2)
    assert outcome(a) == outcome(b)
    assert outcome(a)["population"] != outcome(c)["population"]


def test_fitness_uses_the_train_slice_only(tmp_path):
    data = market()
    v = cut_index(data, "val")
    changed = {s: scramble_after(b, v, 50 + i) for i, (s, b) in enumerate(data.items())}   # new prices from val on
    a, b = run(tmp_path, data, "a"), run(tmp_path, changed, "b")
    bred = lambda st: [(x["strategy"], x["params"], x.get("fitness")) for x in st["population"]]
    assert bred(a) == bred(b)                       # every bot was bred and scored exactly the same...
    vals = lambda st: [h.get("val") for h in st["hall_of_fame"]] + [st["champion"]["val"]]
    assert vals(a) != vals(b)                       # ...while the validation exam did see the change


def test_evolution_never_touches_test_or_holdout_data(tmp_path):
    data = market()
    cuts = evolve.cut_times(data["AAA"]["time"], SIM)
    train = evolve.training_data(data, cuts, SIM["universe"]["holdout"])
    assert "HOLD" not in train and all(d["bars"]["time"][-1] < cuts["test"] for d in train.values())
    t = cut_index(data, "test")
    changed = {s: scramble_after(b, t, 70 + i) for i, (s, b) in enumerate(data.items())}   # new test-period prices
    changed["HOLD"] = walk(DAYS, 999)                                                      # a different held-out stock
    assert outcome(run(tmp_path, data, "a")) == outcome(run(tmp_path, changed, "b"))


def test_resume_after_a_crash_matches_one_straight_run(tmp_path):
    data = market()
    straight = run(tmp_path, data, "straight", gens=4)
    run(tmp_path, data, "split", gens=2)
    path = tmp_path / "split" / "generations.csv"
    with open(path, newline="") as fh:              # crash after logging generation 3, before its checkpoint
        rows = list(csv.DictReader(fh))
    with open(path, "a", newline="") as fh:
        csv.DictWriter(fh, fieldnames=list(rows[0])).writerow(dict(rows[-1], gen=3))

    state = evolve.load_state(str(tmp_path / "split"))
    state["max_generations"] = 4
    resumed, _ = evolve.evolve(state, str(tmp_path / "split"), start(data)[1], db=str(tmp_path / "evo.sqlite"))
    assert outcome(resumed) == outcome(straight)
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert [int(r["gen"]) for r in rows] == [1, 2, 3, 4]
    # The champion is the best validation result of the whole run, not the last generation's best.
    assert resumed["champion"]["val"] == max(float(r[f"{s}_val"]) for r in rows for s in SPECIES)


def test_worker_processes_give_the_same_result(tmp_path):
    data = market()
    assert outcome(run(tmp_path, data, "one", gens=2)) == outcome(run(tmp_path, data, "pool", processes=2, gens=2))


def test_final_report_scores_all_four_periods(tmp_path):
    data = market()
    state = run(tmp_path, data, gens=2)
    ch, fit = state["champion"], SIM["evolution"]["fitness"]
    rows = evolve.period_rows(state, data, ch["strategy"], ch["params"])
    assert [len(rows[p]) for p in evolve.PERIODS] == [3, 3, 3, 1]
    assert ga.fitness(rows["train"], fit) == pytest.approx(ch["fitness"])        # same numbers as during evolution
    assert ga.fitness(rows["validation"], fit) == pytest.approx(ch["val"])
    text = evolution_report(state, data)
    assert "CHAMPION" in text and "holdout" in text and "WARNING (luck)" in text


def test_ctrl_c_mid_generation_falls_back_to_the_last_checkpoint(tmp_path, monkeypatch):
    data = market()
    state, train = start(data, gens=5)
    real, calls = evolve._score, []

    def score_then_ctrl_c(bots, window, *a):
        calls.append(window)
        if calls.count("train") == 3:              # Ctrl+C in the middle of generation 3
            raise KeyboardInterrupt
        real(bots, window, *a)

    monkeypatch.setattr(evolve, "_score", score_then_ctrl_c)
    stopped, why = evolve.evolve(state, str(tmp_path / "r"), train, db=str(tmp_path / "evo.sqlite"))
    assert why == "you pressed Ctrl+C" and stopped["gen"] == 2
    assert outcome(stopped) == outcome(evolve.load_state(str(tmp_path / "r")))
