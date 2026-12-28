"""Local test tooling: random map generator, fast runner, and parallel evaluator.

Usage: python3 tests/harness.py storm_bot.py [bot.py ...] [--maps 16] [--seed 0]
Not part of the submission.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from skyfleet.engine import SimulationEngine  # noqa: E402
from skyfleet.validator import validate_fleet_draft  # noqa: E402


def public_maps() -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted((ROOT / "scenarios").glob("pub_*.json"))]


def random_map(seed: int) -> dict:
    """An unseen map with ranges modelled on the public maps and the documented private set."""
    r = random.Random(seed)
    hubs: list[dict] = []
    while len(hubs) < r.choice([3, 3, 4]):
        x, y = r.uniform(130, 870), r.uniform(130, 870)
        if all(math.hypot(x - h["x"], y - h["y"]) > 300 for h in hubs):
            hubs.append({"id": f"H{len(hubs) + 1}", "x": x, "y": y, "charge_pads": r.choice([1, 2, 2, 3, 3])})
    ids = [h["id"] for h in hubs]
    wind, t = [], 0
    while t < 240:
        wind.append({"tick": t, "vx": r.uniform(-19, 19), "vy": r.uniform(-14, 14)})
        t += r.randint(45, 90)
    storms = []
    for i in range(r.choice([1, 1, 2])):
        rad, st = r.uniform(70, 90), r.randint(60, 110)
        storms.append({
            "id": f"S{i}", "x": r.uniform(250, 750), "y": r.uniform(250, 750),
            "vx": r.uniform(-3, 3), "vy": r.uniform(-3, 3), "radius": rad,
            "surges": [{"warn_tick": st - 10, "start_tick": st, "end_tick": st + 45, "surge_radius": rad + 32}]
            if r.random() < 0.6 else [],
        })
    nfzs = []
    for i in range(r.choice([1, 1, 2])):
        st = r.randint(30, 150)
        nfzs.append({"id": f"N{i}", "x": r.uniform(300, 700), "y": r.uniform(300, 700), "radius": r.uniform(70, 90),
                     "warn_tick": st - 15, "start_tick": st, "end_tick": st + r.randint(55, 70)})
    blackouts = []
    for i in range(r.choice([0, 1, 1, 2])):
        st = 50 + 85 * i + r.randint(0, 35)
        blackouts.append({"id": f"B{i}", "hub_id": r.choice(ids), "warn_tick": st - 15, "start_tick": st,
                          "end_tick": st + r.randint(35, 50)})
    heavy, cold = r.uniform(0.1, 0.35), r.uniform(0.2, 0.5)
    crit, reach = r.uniform(0.18, 0.36), r.choice([440, 440, 440, 900])

    def cargo(hub: dict) -> dict:
        while True:
            d, a = r.uniform(125, reach), r.uniform(0, math.tau)
            x, y = hub["x"] + d * math.cos(a), hub["y"] + d * math.sin(a)
            if 30 <= x <= 970 and 30 <= y <= 970:
                break
        u = r.random()
        prio = "CRITICAL" if u < crit else "URGENT" if u < crit + 0.35 else "STANDARD"
        per = r.random() < cold
        return {"x": x, "y": y, "hub_id": hub["id"], "origin_hub_id": hub["id"],
                "weight": round(r.uniform(7.6, 11.5) if r.random() < heavy else r.uniform(1, 7.4), 1),
                "priority": prio, "base_reward": round(r.uniform(80, 150) + 0.1 * d, 1),
                "perishable": per, "decay_rate": round(r.uniform(0.02, 0.035), 4) if per else 0.0,
                "_slack": int(d / 32) + r.randint(16, 28)}

    orders, hidden, zones = [], [], []
    for i in range(r.randint(145, 200)):
        c = cargo(r.choice(hubs))
        sp, sl = (0 if i < 12 else r.randint(1, 205)), c.pop("_slack")
        orders.append({"id": f"O{i:03d}", **c, "spawn_tick": sp, "deadline_tick": sp + sl,
                       "expire_tick": sp + sl + r.randint(20, 32)})
    if r.random() < 0.7:
        zones.append({"id": "R1", "x": r.uniform(150, 850), "y": r.uniform(150, 850), "radius": 85.0,
                      "active_tick": 25, "expire_tick": 185})
        for i in range(r.randint(5, 9)):
            c = cargo(r.choice(hubs))
            sl = c.pop("_slack")
            hidden.append({"id": f"HO{i:03d}", "recon_zone_id": "R1", **c, "rel_deadline": sl, "rel_expire": sl + 25})
    return {"id": f"rnd_{seed:03d}", "max_ticks": 240, "fleet_budget": r.choice([850, 900, 950, 1000, 1050, 1100]),
            "max_fleet_size": 14, "hubs": hubs, "wind_schedule": wind, "storms": storms, "no_fly_zones": nfzs,
            "hub_blackouts": blackouts, "recon_zones": zones, "orders": orders, "hidden_orders": hidden,
            "default_fleet": [{"drone_class": "RUNNER", "home_hub": ids[0]}]}


def load_bot(path: str | Path):
    spec = importlib.util.spec_from_file_location(Path(path).stem, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def play(controller_cls, scenario: dict, on_tick=None) -> SimulationEngine:
    """Run one map and return the finished engine."""
    config = SimulationEngine(scenario, record_replay=False).get_init_config()
    pick = getattr(controller_cls, "select_fleet", None)
    draft = pick(controller_cls.__new__(controller_cls), config) if pick else None
    if draft is not None:
        _, errors = validate_fleet_draft(draft, config["fleet_budget"], config["max_fleet_size"],
                                         {h["id"] for h in config["hubs"]})
        assert not errors, errors
    eng = SimulationEngine(scenario, record_replay=False, fleet_draft=draft)
    bot = controller_cls(eng.get_init_config())
    while eng.tick < eng.max_ticks:
        acts = bot.decide(eng.get_observation())
        if on_tick:
            on_tick(eng, acts)
        eng.step(acts)
    return eng


def _job(args) -> dict:
    path, scenario, params = args
    mod = load_bot(path)
    if params:
        mod.PARAMS.update(params)
    t0 = time.process_time()
    bots = []

    class Watched(mod.SkyFleetController):
        def __init__(self, config):
            super().__init__(config)
            bots.append(self)

    eng = play(Watched, scenario)
    s = eng.get_score()
    c = s["components"]
    return {"map": scenario["id"], "score": s["total_score"], "crash": sum(d["crashed"] for d in eng.drones),
            "nfz": eng.nfz_violations, "inv": eng.invalid_actions, "effort": getattr(bots[0], "effort", 0), "cpu": time.process_time() - t0,
            "deliv": sum(o["status"] == "DELIVERED" for o in eng._all_orders), "total": len(eng._all_orders),
            "comp": {k: round(v, 1) for k, v in c.items() if isinstance(v, (int, float))}}


def evaluate(path: str, scenarios: list[dict], params: dict | None = None, workers: int = 6) -> list[dict]:
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(_job, [(path, s, params) for s in scenarios]))


def round_score(rows: list[dict]) -> float:
    v = [r["score"] for r in rows]
    return 0.7 * sum(v) / len(v) + 0.3 * min(v)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("bots", nargs="+")
    ap.add_argument("--maps", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--set", default="{}", help="JSON overrides for the bot's PARAMS")
    a = ap.parse_args()
    pub, rnd = public_maps(), [random_map(a.seed + i) for i in range(a.maps)]
    for b in a.bots:
        rows = evaluate(b, pub + rnd, json.loads(a.set))
        for r in rows:
            print(f"{r['map']:26s} {r['score']:7.1f} del {r['deliv']:3d}/{r['total']} crash {r['crash']} "
                  f"nfz {r['nfz']} inv {r['inv']} cpu {r['cpu']:.1f}s {r['comp']}")
        p, q = rows[:4], rows[4:]
        print(f"== {b}: public {round_score(p):.1f}" + (f" | random {round_score(q):.1f} avg "
              f"{sum(r['score'] for r in q) / len(q):.1f} min {min(r['score'] for r in q):.1f}" if q else ""))
