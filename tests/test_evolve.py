"""Part 2 (evolution): gene operators stay in range, runs are reproducible, fitness uses the train slice only,
test and held-out data are never touched during evolution, checkpoint/resume and early stopping work."""
import copy
import csv

import numpy as np
import pytest

from helpers import P, bars, costs, day, rails, scramble_after, walk
from supertrader import agree, evolve, ga, tradelog
from supertrader.backtest import run_backtest
from supertrader.cli import compare_seeds, final_test_report, run_summary, sensitivities, sensitivity_text
from supertrader.data import make_bars
from supertrader.strategies import STRATEGIES, check_params, dip_buy

SPECIES = ["ma_cross", "dip_buy"]
SIM = {**costs(fractional_shares=True), "train_frac": 0.7, "universe": {"holdout": ["HOLD"]},
       "evolution": {"species": SPECIES, "min_species_share": 0.25, "top_frac": 0.2, "elites": 1, "tournament": 3,
                     "crossover_rate": 0.7, "mutation_rate": 0.3, "mutation_sigma": 0.1, "immigrants": 0.1,
                     "hall_of_fame": 5, "val_frac": 0.25, "fixed_genes": {"size_frac": 1.0}, "patience": None,
                     "fitness": {"r_cap": 5.0, "min_trades": 3, "few_trades_penalty": 3.0}}}
TAX = SIM["account"]["tax_rate"]
DAYS = 150


def market(seed=0):
    """Three normal stocks and one held-out stock: 150 days of random-walk hourly bars each."""
    return {sym: walk(DAYS, seed + i) for i, sym in enumerate(["AAA", "BBB", "CCC", "HOLD"])}


def daily_market(seed=0, n=600):
    """The same four tickers as daily bars (one bar per business day)."""
    times = __import__("pandas").bdate_range("2000-01-03", periods=n).strftime("%Y-%m-%d")
    out = {}
    for i, sym in enumerate(["AAA", "BBB", "CCC", "HOLD"]):
        h = walk(n // 7 + 1, seed + i)        # reuse the hourly walk's prices, one per day
        o, hi, lo, c = (h[k][:n] for k in ("open", "high", "low", "close"))
        out[sym] = make_bars(times, o, hi, lo, c, np.full(n, 1e6), np.full(n, 1e10), False)
    return out


def start(data, seed=1, gens=3, population=16, interval="1h", **evo):
    sim = copy.deepcopy(SIM)
    sim["evolution"].update(evo)
    cuts = evolve.cut_times(data["AAA"]["time"], sim)
    train = evolve.training_data(data, cuts, sim["universe"]["holdout"])
    state = evolve.new_state("test", sim, rails(), cuts, evolve.fingerprint(train), interval, seed,
                             population, gens, None)
    return state, train


def run(tmp_path, data, name="run", processes=1, **kw):
    return run_why(tmp_path, data, name, processes, **kw)[0]


def run_why(tmp_path, data, name="run", processes=1, **kw):
    state, train = start(data, **kw)
    return evolve.evolve(state, str(tmp_path / name), train, processes, db=str(tmp_path / "evo.sqlite"))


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
                assert type(wild[g]) is {"int": int, "float": float, "bool": bool}[kind]


def test_crossover_never_mixes_two_species():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        ga.crossover(ga.random_bot("ma_cross", rng), ga.random_bot("dip_buy", rng), rng)


def test_expectancy_is_profit_per_trade_in_units_of_risk():
    # Flat at 100, then a clean stop-out: price drops through the 2% stop during one bar (no gap).
    rows = [(t, 100.0, 100.0, 100.0, 100.0) for t in day("2025-03-03")]
    rows[3] = (rows[3][0], 100.0, 100.0, 97.0, 97.5)
    m, trades = run_backtest(bars(rows, enter=[1]), "scripted", P, costs(), rails())
    t = trades[0]
    assert t["reason"] == "stop" and t["r"] == pytest.approx(t["pnl"] / t["risk"])
    assert -1.0 <= t["r"] < -0.9          # a stop-out loses about 1R: never more (the risk includes fees + worst slippage)
    assert t["risk"] <= 10.0              # the money risked is at most the $10 max loss
    assert m["expectancy_r"] == pytest.approx(t["r"]) and m["expectancy_r_after_tax"] == m["expectancy_r"]


def test_fitness_is_the_median_stock_with_a_few_trades_penalty():
    fit = {"r_cap": 5.0, "min_trades": 10, "few_trades_penalty": 3.0}
    ok = {"rs": [0.5, -0.5] * 5}                                           # 10 trades, average 0
    assert ga.fitness([{"rs": [3.0] * 10}, ok, ok, ok, ok], fit, 0.0) == pytest.approx(0.0)     # one lucky stock
    assert ga.fitness([{"rs": []}], fit, TAX) == pytest.approx(-3.0)                           # never traded: -3R
    assert ga.fitness([{"rs": [1.0] * 5}], fit, 0.0) == pytest.approx(1.0 - 3.0 * 0.5)         # half the trades
    assert ga.fitness([{"rs": [1.0] * 9}], fit, 0.0) == pytest.approx(1.0 - 3.0 * 0.1)         # nearly enough
    assert ga.fitness([{"rs": [0.4] * 10}], fit, TAX) == pytest.approx(0.4 * (1 - TAX))        # profits are taxed


def test_shorter_windows_need_proportionally_fewer_trades():
    fit = {"r_cap": 5.0, "min_trades": 9, "few_trades_penalty": 3.0, "min_trades_days": 300}
    assert ga.fitness([{"rs": [1.0] * 3, "days": 100}], fit, 0.0) == pytest.approx(1.0)    # same pace in 1/3 the time
    assert ga.fitness([{"rs": [1.0] * 3, "days": 300}], fit, 0.0) == pytest.approx(1.0 - 3.0 * (1 - 3 / 9))
    assert ga.fitness([{"rs": [], "days": 0}], fit, 0.0) == 0.0                # a zero-length window can't demand trades


def test_one_huge_winner_counts_at_most_r_cap():
    fit = {"r_cap": 5.0, "min_trades": 10, "few_trades_penalty": 3.0}
    rs = [28.0] + [-1.0] * 9                       # the lookback=5 outlier's shape: one +40% move on a tight stop
    assert ga.fitness([{"rs": rs}], fit, 0.0) == pytest.approx((5.0 - 9) / 10)                 # -0.40R, not +1.90R
    assert ga.fitness([{"rs": [-3.0] + [0.0] * 9}], fit, 0.0) == pytest.approx(-0.3)           # losses aren't capped
    old = {"min_trades": 10, "few_trades_penalty": 1.0}      # a fitness v2 run's frozen settings: no r_cap
    assert ga.fitness([{"rs": rs}], old, 0.0) == pytest.approx(1.9)


def test_size_frac_stays_fixed_at_100_percent_during_evolution(tmp_path):
    state = run(tmp_path, market(), gens=3)
    bots = state["population"] + state["hall_of_fame"] + [state["champion"]]
    assert all(b["params"]["size_frac"] == 1.0 for b in bots)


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


def test_run_summary_shows_training_data_only_and_final_test_shows_everything(tmp_path):
    data = market()
    state, train = start(data, gens=2)
    state, why = evolve.evolve(state, str(tmp_path / "r"), train, db=str(tmp_path / "evo.sqlite"))
    ch, fit = state["champion"], state["sim"]["evolution"]["fitness"]      # the run's frozen settings
    days = state["sim"]["evolution"]["fitness"]["min_trades_days"]          # the training window's calendar length
    assert days == (np.datetime64(state["cuts"]["val"][:10]) - np.datetime64(state["cuts"]["start"][:10])).astype(int)
    assert (f"fitness v3 (R capped at +5R per trade, few-trades penalty up to 3R under 3 trades per {days} days, "
            f"scaled to each window's length)") in run_summary(state, train, why)
    summary = run_summary(state, train, why)
    assert "\n  validation " in summary and "\n  test " not in summary and "holdout" not in summary
    rows = evolve.period_rows(state, data, ch["strategy"], ch["params"])
    assert [len(rows[p]) for p in evolve.PERIODS] == [3, 3, 3, 1]
    assert ga.fitness(rows["train"], fit, TAX) == pytest.approx(ch["fitness"])   # same numbers as during evolution
    assert ga.fitness(rows["validation"], fit, TAX) == pytest.approx(ch["val"])
    assert "EXPOSURE" in summary and "per $ invested" in summary
    text, scores = final_test_report(state, data, 1, 1)
    assert "holdout" in text and "peek #1" in text and scores["test_fitness"] == pytest.approx(ga.fitness(rows["test"], fit, TAX))


def test_every_final_test_is_logged_as_a_peek(tmp_path):
    db = str(tmp_path / "evo.sqlite")
    state = run(tmp_path, market(), gens=1)
    scores = dict.fromkeys(("test_fitness", "holdout_fitness", "test_after_tax", "holdout_after_tax"), 0.0)
    assert tradelog.count_final_tests("test", db) == (0, 0)
    tradelog.log_final_test("test", state["champion"], 3, scores, "report", db)
    tradelog.log_final_test("backtest", {"strategy": "dip_buy", "params": {}}, 3, scores, "report", db)
    assert tradelog.count_final_tests("test", db) == (2, 1)
    import sqlite3
    with sqlite3.connect(db) as con:
        assert con.execute("SELECT fitness_version FROM evo_final_tests").fetchall() == [(3,), (3,)]


def test_early_stop_when_validation_stalls(tmp_path):
    state, why = run_why(tmp_path, market(), gens=500, patience=3)
    assert "early stop" in why and state["gen"] - state["champion"]["gen"] == 3 and state["gen"] < 500


def test_evolves_on_daily_bars_too(tmp_path):
    data = daily_market()
    state = run(tmp_path, data, gens=2, interval="1d")
    assert state["gen"] == 2 and state["champion"] is not None
    assert all(len(d["bars"]["time"][0]) == 10 for d in evolve.training_data(data, state["cuts"], ["HOLD"]).values())


def champ(seed, val, sp="ma_cross", **genes):
    return {"strategy": sp, "fitness": 0.1, "val": val, "params": check_params(sp, genes)}


def test_clusters_ignore_genes_that_dont_matter_and_flag_outliers():
    ch = [champ(1, 0.20, fast=10, slow=40), champ(2, 0.22, fast=12, slow=45), champ(3, 0.21, fast=11, slow=400),
          champ(4, 1.10, fast=140, slow=40)]
    matter = {"ma_cross": {"fast", "slow"}}
    groups = agree.clusters(ch, matter)
    assert groups == [[1, 0], [3], [2]]                    # slow=400 and fast=140 are each far from the rest
    assert agree.clusters(ch, {"ma_cross": {"fast"}})[0] == [1, 2, 0]   # slow doesn't matter: seed 3 joins
    assert agree.score_outliers([c["val"] for c in ch]) == {3}           # the lucky 1.10R
    assert agree.verdict(groups, [c["val"] for c in ch], {3}) == "disagree"   # 2 of 4 together isn't enough
    # One odd seed out of five can't flip the verdict: 4 of 5 in one cluster = agree.
    five = [champ(i, 0.2 + i / 100, fast=10 + i, slow=40) for i in range(4)] + [champ(9, 1.5, sp="dip_buy")]
    g = agree.clusters(five, {"ma_cross": {"fast", "slow"}, "dip_buy": set()})
    assert len(g[0]) == 4 and agree.verdict(g, [c["val"] for c in five], {4}) == "agree"
    assert agree.verdict(g, [0.0, 0.5, 0.0, 0.5, 1.5], set()) == "partly"     # same genes, scattered scores
    assert agree.verdict([[0], [1], [2]], [0.1, 0.2, 0.3], set()) == "disagree"


def test_consensus_bot_is_the_median_of_each_gene():
    members = [check_params("ma_cross", dict(fast=f, slow=s, take_profit_on=on))
               for f, s, on in ((10, 40, True), (13, 60, False), (20, 41, False))]
    c = agree.consensus("ma_cross", members)
    assert (c["fast"], c["slow"], c["take_profit_on"]) == (13, 41, False)
    assert agree.consensus("ma_cross", members[:2])["take_profit_on"] is True      # a tie goes to the best member


def test_nudges_move_one_gene_inside_its_range():
    p = check_params("dip_buy", {"lookback": 5, "size_frac": 1.0})
    for g, step, q in agree.nudges("dip_buy", p, {"size_frac": 1.0}):
        assert [k for k in p if p[k] != q[k]] == [g]                   # exactly one gene changed
        assert check_params("dip_buy", q) == q                         # still a valid bot
    assert {s for g, s, _ in agree.nudges("dip_buy", p) if g == "lookback"} == {0.05, 0.15}   # at the minimum
    assert "size_frac" not in {g for g, *_ in agree.nudges("dip_buy", p, {"size_frac": 1.0})}


def test_lookback_5_can_never_reach_an_exit_z_of_2():
    b = walk(200, 3)            # Samuelson: over n bars the last bar's z-score stays within +-sqrt(n - 1)
    enter, exit_ = dip_buy(b, {"lookback": 5, "entry_z": -2.0, "exit_z": 2.0})
    assert not enter.any() and not exit_.any()


def test_sensitivity_and_seeds_report_use_training_data_only(tmp_path):
    data = market()
    states = []
    for seed in (1, 2, 3):
        state, train = start(data, seed=seed, gens=2)
        states.append(evolve.evolve(state, str(tmp_path / str(seed)), train, db=str(tmp_path / "evo.sqlite"))[0])
    states[1]["champion"] = copy.deepcopy(states[0]["champion"])      # two seeds found the same bot: a cluster of 2
    sens = sensitivities(states[:1], train)[0]
    assert sens["fitness"] == pytest.approx(states[0]["champion"]["fitness"])   # same score as during evolution
    assert "size_frac" not in sens["genes"] and "matters?" in sensitivity_text(states[0], sens)
    text, bots = compare_seeds(states, train)
    assert "CLUSTERS" in text and "VERDICT" in text and "vs B&H" in text and "per $ invested" in text
    (b,) = [b for b in bots.values() if b["seeds"] == [1, 2]]
    assert b["params"] == states[0]["champion"]["params"] and f"--consensus {b['cluster']}" in text
    t = cut_index(data, "test")
    changed = {s: scramble_after(b, t, 70 + i) for i, (s, b) in enumerate(data.items())}   # new test-period prices
    assert compare_seeds(states, evolve.training_data(changed, states[0]["cuts"], ["HOLD"])) == (text, bots)
    with pytest.raises(SystemExit):                                   # never mix fitness versions in one comparison
        compare_seeds([states[0], dict(states[1], version=2)], train)


def test_an_old_fitness_v2_run_still_loads_labeled_as_v2(tmp_path):
    state = run(tmp_path, market(), gens=1)
    state["version"], state["sim"]["evolution"]["fitness"] = 2, {"min_trades": 3, "few_trades_penalty": 1.0}
    evolve.save_state(str(tmp_path / "run"), state)
    old = evolve.load_state(str(tmp_path / "run"))
    assert evolve.fitness_label(old) == "fitness v2 (R not capped, few-trades penalty up to 1R under 3 trades)"
    evolve.save_state(str(tmp_path / "run"), dict(state, version=1))
    with pytest.raises(SystemExit):
        evolve.load_state(str(tmp_path / "run"))


def test_final_test_takes_a_consensus_bot_and_logs_it_as_its_own_peek(tmp_path, monkeypatch, capsys):
    import json
    from argparse import Namespace
    from supertrader import cli
    data = market()
    monkeypatch.setattr(cli, "RUNS", str(tmp_path))
    state, train = start(data, gens=1)
    state, _ = evolve.evolve(dict(state, run_id="g-seed1", group="g"), str(tmp_path / "g-seed1"), train,
                             db=str(tmp_path / "evo.sqlite"))
    peeks = []
    monkeypatch.setattr(cli, "universe", lambda sim: list(data))
    monkeypatch.setattr(cli, "load_data", lambda tickers, interval: (data, data["AAA"]["time"]))
    monkeypatch.setattr(cli.tradelog, "count_final_tests", lambda run_id: (len(peeks), 0))
    monkeypatch.setattr(cli.tradelog, "log_final_test", lambda *a: peeks.append(a))
    ask = lambda letter: cli.cmd_final_test(Namespace(run="g-seed1", consensus=letter), {})
    with pytest.raises(SystemExit, match="compare"):                     # nothing saved yet
        ask("A")
    bot = {"strategy": "dip_buy", "params": {"lookback": 30}, "fitness": 0.1, "val": 0.2, "cluster": "A",
           "seeds": [1, 2], "runs": ["g-seed1", "g-seed2"]}
    (tmp_path / "g-consensus.json").write_text(json.dumps({"batch": "g", "version": 3, "evals": 9, "bots": {"A": bot}}))
    with pytest.raises(SystemExit, match="no consensus bot B"):
        ask("B")
    ask("a")
    out = capsys.readouterr().out
    assert "CONSENSUS BOT A of batch g" in out and "holdout" in out and "at this bot" in out
    assert peeks[0][0] == "g-consensus-A" and peeks[0][1]["params"]["lookback"] == 30 and peeks[0][2] == 3
    assert (tmp_path / "g-consensus-A-final_test_1.txt").exists()


def test_an_old_checkpoint_gets_new_genes_with_their_defaults(tmp_path):
    state = run(tmp_path, market(), gens=1)
    for b in state["population"] + [state["champion"]]:
        b["params"].pop("take_profit_on", None)            # as saved before the switch gene existed
    evolve.save_state(str(tmp_path / "run"), state)
    loaded = evolve.load_state(str(tmp_path / "run"))
    assert all(b["params"]["take_profit_on"] is True for b in loaded["population"] + [loaded["champion"]])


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


def test_a_seeds_batch_is_found_in_seed_order(tmp_path, monkeypatch):
    from supertrader import cli
    monkeypatch.setattr(cli, "RUNS", str(tmp_path))
    for name in ("g-seed9", "g-seed10", "g-seed8", "other-seed1"):
        (tmp_path / name).mkdir()
    (tmp_path / "g-seeds.txt").write_text("the saved comparison is a file, not a run")
    assert [p.rsplit("-", 1)[1] for p in cli.group_dirs("g")] == ["seed8", "seed9", "seed10"]


def test_workers_come_from_the_flag_then_config_then_cpu_count(monkeypatch):
    from argparse import Namespace
    from supertrader import cli
    monkeypatch.setattr(cli.os, "cpu_count", lambda: 16)
    sim = lambda w: {"evolution": {"workers": w}}
    assert cli.workers(Namespace(workers=4), sim(8)) == 4          # the flag wins
    assert cli.workers(Namespace(workers=None), sim(8)) == 8       # then config/sim.json
    assert cli.workers(Namespace(workers=None), sim(None)) == 14   # then all threads but 2
    assert cli.workers(Namespace(workers=None), {"evolution": {}}) == 14
    for bad in (0, -2, 2.5, "4"):
        with pytest.raises(SystemExit):
            cli.workers(Namespace(workers=None), sim(bad))
    seen = []
    monkeypatch.setattr(cli, "cmd_evolve", lambda a, s: seen.append(cli.workers(a, s)))
    monkeypatch.setattr(cli, "cmd_resume", lambda a, s: seen.append(cli.workers(a, s)))
    cli.main(["evolve", "--workers", "3"])
    cli.main(["resume", "--workers", "5"])
    cli.main(["evolve", "--processes", "6"])                       # the old name still works
    assert seen == [3, 5, 6]
