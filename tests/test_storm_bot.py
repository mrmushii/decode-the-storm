"""Behaviour tests for storm_bot.py. Run: python3 -m unittest discover tests"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness  # noqa: E402
from skyfleet.engine import SimulationEngine  # noqa: E402


def order(oid, x, y, hub="H1", weight=2.0, priority="URGENT", spawn=0, deadline=60, **kw):
    return {"id": oid, "x": x, "y": y, "hub_id": hub, "weight": weight, "priority": priority, "spawn_tick": spawn,
            "deadline_tick": deadline, "expire_tick": deadline + 20, "base_reward": 100.0, **kw}


def world(orders, hubs=None, fleet=("SCOUT",), **kw):
    hubs = hubs or [{"id": "H1", "x": 100.0, "y": 500.0, "charge_pads": 2}]
    return {"id": "t", "max_ticks": 240, "hubs": hubs, "orders": orders,
            "wind_schedule": [{"tick": 0, "vx": 0.0, "vy": 0.0}],
            "default_fleet": [{"drone_class": c, "home_hub": hubs[0]["id"]} for c in fleet], **kw}


class StormBotTest(unittest.TestCase):
    def setUp(self):
        self.mod = harness.load_bot("storm_bot.py")

    def fly(self, scenario):
        """Play with the scenario's own fleet, recording actions as (tick, action)."""
        log = []

        class FixedFleet(self.mod.SkyFleetController):
            def select_fleet(self, config):
                return None

        eng = harness.play(FixedFleet, scenario, lambda e, acts: log.extend((e.tick, a) for a in acts))
        self.assertEqual(eng.invalid_actions, 0)
        return eng, log

    def test_predicted_flight_matches_engine_in_wind_and_storm(self):
        sc = world([], fleet=("RUNNER",),
                   wind_schedule=[{"tick": 0, "vx": 12.0, "vy": -9.0}, {"tick": 8, "vx": -15.0, "vy": 6.0}],
                   storms=[{"id": "S", "x": 450.0, "y": 520.0, "vx": 2.0, "vy": 1.0, "radius": 300.0}])
        eng = SimulationEngine(sc, record_replay=False)
        obs = eng.get_observation()
        d = obs["drones"][0]
        leg = self.mod.Forecast(obs).fly("RUNNER", d["x"], d["y"], 0, 800.0, 600.0, 20.0, 3.0)
        self.assertIsNone(leg.via)  # the storm is too wide to skirt
        eng.drones[0]["payload_weight"] = 3.0
        eng.drones[0]["battery"] = 1000.0  # compare physics only, whatever the range
        ticks = 0
        while harness.math.hypot(eng.drones[0]["x"] - 800, eng.drones[0]["y"] - 600) > 20.0:
            self.assertFalse(eng.drones[0]["crashed"] or eng.tick >= eng.max_ticks, "never arrived")
            o = eng.get_observation()
            p = o["drones"][0]
            mx, my = self.mod.Forecast(o).steer("RUNNER", p["x"], p["y"], 0, 800.0, 600.0, 20.0)
            eng.step([{"type": "MOVE", "drone_id": p["id"], "x": mx, "y": my}])
            ticks += 1
        self.assertEqual(leg.ticks, ticks)
        self.assertAlmostEqual(leg.energy, eng.total_battery_used, delta=0.1)

    def test_declines_order_it_could_not_return_from(self):
        eng, _ = self.fly(world([order("FAR", 960, 500, deadline=100)]))
        self.assertFalse(eng.drones[0]["crashed"])
        self.assertEqual(eng._order_map["FAR"]["status"], "EXPIRED")

    def test_charges_before_a_second_long_trip(self):
        eng, log = self.fly(world([order("A", 700, 500), order("B", 700, 500, spawn=30, deadline=100)]))
        self.assertFalse(eng.drones[0]["crashed"])
        self.assertEqual({o["status"] for o in eng._all_orders}, {"DELIVERED"})
        self.assertIn("CHARGE", {a["type"] for _, a in log})

    def test_batches_neighbouring_orders_into_one_load(self):
        eng, log = self.fly(world([order("A", 400, 500), order("B", 420, 540, weight=1.5)]))
        loads = [a for _, a in log if a["type"] == "LOAD"]
        self.assertEqual([sorted(a["order_ids"]) for a in loads], [["A", "B"]])
        self.assertEqual({o["status"] for o in eng._all_orders}, {"DELIVERED"})

    def test_serves_critical_before_standard(self):
        eng, log = self.fly(world([order("STD", 400, 200, weight=3, priority="STANDARD", deadline=25),
                                   order("CRIT", 400, 800, weight=3, priority="CRITICAL", deadline=25)]))
        first = next(a for _, a in log if a["type"] == "LOAD")
        self.assertEqual(first["order_ids"], ["CRIT"])

    def test_two_drones_do_not_chase_the_same_order(self):
        eng, log = self.fly(world([order("A", 400, 200, weight=3), order("B", 400, 800, weight=3)],
                                  fleet=("SCOUT", "SCOUT")))
        self.assertEqual(len([a for t, a in log if a["type"] == "LOAD" and t == 0]), 2)

    def test_lands_at_powered_hub_when_nearer_one_is_blacked_out(self):
        hubs = [{"id": "H1", "x": 100.0, "y": 500.0, "charge_pads": 2},
                {"id": "H2", "x": 700.0, "y": 500.0, "charge_pads": 2},
                {"id": "H3", "x": 500.0, "y": 800.0, "charge_pads": 2}]
        eng, _ = self.fly(world([order("A", 550, 500)], hubs=hubs, hub_blackouts=[
            {"id": "B", "hub_id": "H2", "warn_tick": 0, "start_tick": 5, "end_tick": 200}]))
        d = eng.drones[0]
        self.assertFalse(d["crashed"])
        self.assertGreater(harness.math.hypot(d["x"] - 700, d["y"] - 500), 25)
        self.assertEqual(d["battery"], d["max_battery"])

    def test_draft_is_legal_and_leaves_no_affordable_drone_unbought(self):
        bot = self.mod.SkyFleetController
        for budget in (80, 300, 850, 1000, 1100, 2000):
            with self.subTest(budget):
                sc = {**harness.random_map(1), "fleet_budget": budget}
                cfg = SimulationEngine(sc, record_replay=False).get_init_config()
                draft = bot.select_fleet(bot.__new__(bot), cfg)
                _, errors = harness.validate_fleet_draft(draft, budget, 14, {h["id"] for h in cfg["hubs"]})
                self.assertEqual(errors, [])
                spent = sum(cfg["drone_specs"][d["drone_class"]]["cost"] for d in draft)
                self.assertTrue(len(draft) == 14 or budget - spent < 80)

    def test_draft_is_one_heavy_and_an_even_mix_of_scouts_and_runners(self):
        for budget in (750, 800, 850, 900, 950, 1000, 1050, 1100):
            cfg = SimulationEngine({**harness.random_map(1), "fleet_budget": budget}, record_replay=False).get_init_config()
            draft = self.mod.SkyFleetController.select_fleet(None, cfg)
            n = {c: sum(d["drone_class"] == c for d in draft) for c in ("SCOUT", "RUNNER", "HEAVY")}
            self.assertEqual(n["HEAVY"], 1, (budget, n))
            self.assertLessEqual(abs(n["SCOUT"] - n["RUNNER"]), 2, (budget, n))

    def test_crowded_pad_goes_to_the_drone_that_can_leave_first(self):
        hubs = [{"id": "H1", "x": 100.0, "y": 500.0, "charge_pads": 1}]
        eng = SimulationEngine(world([order("A", 500, 500, deadline=100)], hubs, ("SCOUT", "SCOUT")), record_replay=False)
        eng.drones[0]["battery"], eng.drones[1]["battery"] = 5.0, 35.0  # the engine would serve the emptier one
        acts = self.mod.SkyFleetController(eng.get_init_config()).decide(eng.get_observation())
        self.assertEqual([a["drone_id"] for a in acts if a["type"] == "CHARGE"], [eng.drones[1]["id"]])

    def test_picks_the_shorter_trip_not_the_one_ending_at_a_hub_full_of_orders_it_cannot_lift(self):
        hubs = [{"id": "H1", "x": 500.0, "y": 500.0, "charge_pads": 2}, {"id": "H2", "x": 900.0, "y": 500.0, "charge_pads": 2}]
        heavy = [order(f"X{i}", 900, 800, hub="H2", weight=9.0, deadline=200) for i in range(8)]
        near, far = order("NEAR", 500, 330, weight=3.0), order("FAR", 760, 500, weight=3.0)  # too heavy to share a load
        _, log = self.fly(world([near, far] + heavy, hubs))
        self.assertEqual(next(a["order_ids"] for _, a in log if a["type"] == "LOAD"), ["NEAR"])

    def test_heavy_orders_do_not_make_a_scout_too_busy_for_a_small_job(self):
        small = order("SMALL", 400, 500, weight=1.0, priority="STANDARD", deadline=100, base_reward=90.0)
        heavy = [order(f"X{i}", 400, 300, weight=9.0, deadline=200) for i in range(12)]
        eng, _ = self.fly(world([small] + heavy, fleet=("SCOUT",) * 4))
        self.assertEqual(eng._order_map["SMALL"]["status"], "DELIVERED")

    def test_uses_the_rest_of_the_arrival_tick_to_get_closer_to_the_next_stop(self):
        # The flight to A ends with movement to spare. Using it to edge towards B saves a whole tick on the next flight.
        eng, log = self.fly(world([order("A", 380, 500), order("B", 380, 745)]))
        at = {o: next(t for t, a in log if a["type"] == "DELIVER" and a["order_id"] == o) for o in ("A", "B")}
        self.assertEqual((at["A"], at["B"]), (8, 14))

    def test_flies_around_active_no_fly_zone(self):
        nfz = {"id": "Z", "x": 350.0, "y": 505.0, "radius": 80.0, "warn_tick": 0, "start_tick": 0, "end_tick": 239}
        eng, _ = self.fly(world([order("A", 600, 500, priority="CRITICAL")], no_fly_zones=[nfz]))
        self.assertEqual(eng._order_map["A"]["status"], "DELIVERED")
        self.assertEqual(eng.nfz_violations, 0)

    def test_skirts_a_storm_when_the_detour_is_cheaper(self):
        storm = {"id": "S", "x": 350.0, "y": 520.0, "vx": 0.0, "vy": 0.0, "radius": 90.0}
        fc = self.mod.Forecast(SimulationEngine(world([], storms=[storm]), record_replay=False).get_observation())
        leg = fc.fly("SCOUT", 100.0, 500.0, 0, 600.0, 500.0, 20.0)
        self.assertEqual(leg.load_ticks, leg.ticks)  # no tick spent at the storm's 2.4x drain

    def fly_home_past_a_drifting_storm(self, battery):
        """The storm drifts, so a detour recomputed every tick can vanish halfway and leave only the way through."""
        hubs = [{"id": "H1", "x": 620.0, "y": 220.0, "charge_pads": 2}]
        eng = SimulationEngine(world([], hubs, ("RUNNER",), wind_schedule=[{"tick": 0, "vx": 7.9, "vy": 7.4}],
                                     storms=[{"id": "S", "x": 570.0, "y": 315.0, "vx": 1.815, "vy": -2.11, "radius": 105.0}]),
                               record_replay=False)
        d = eng.drones[0]
        d["x"], d["y"], d["battery"] = 369.0, 158.0, battery
        bot = self.mod.SkyFleetController(eng.get_init_config())
        plan = self.mod.Forecast(eng.get_observation()).fly("RUNNER", d["x"], d["y"], 0, 620.0, 220.0, 25.0)
        self.assertIsNotNone(plan.via)
        while harness.math.hypot(d["x"] - 620, d["y"] - 220) > 25.0 and not d["crashed"]:
            eng.step(bot.decide(eng.get_observation()))
        return eng, plan

    def test_keeps_flying_the_detour_it_planned(self):
        eng, plan = self.fly_home_past_a_drifting_storm(23.5)
        self.assertFalse(eng.drones[0]["crashed"])
        # Cutting a corner is fine if it saves more time than the extra battery takes to recharge.
        self.assertLessEqual(eng.tick + eng.total_battery_used / 9.0, plan.ticks + plan.energy / 9.0 + 0.1)

    def test_takes_the_frugal_route_when_the_faster_one_would_drain_the_battery(self):
        eng, plan = self.fly_home_past_a_drifting_storm(18.2)
        self.assertGreater(18.2, plan.energy)  # the detour is affordable from the start
        self.assertFalse(eng.drones[0]["crashed"])

    def test_drone_time_loses_worth_as_the_game_ends(self):
        bot = self.mod.SkyFleetController(SimulationEngine(world([]), record_replay=False).get_init_config())
        bot.left = 200
        self.assertAlmostEqual(bot._worth(0) - bot._worth(20), 20.0)
        bot.left = 20
        self.assertLess(bot._worth(0) - bot._worth(20), 5.0)

    def count_searches(self, orders, ticks):
        """Tour searches per tick for one parked Runner."""
        eng = SimulationEngine(world(orders, fleet=("RUNNER",)), record_replay=False)
        bot, calls, per_tick = self.mod.SkyFleetController(eng.get_init_config()), [], []
        search = bot._best_tour
        bot._best_tour = lambda *a, **k: calls.append(1) or search(*a, **k)
        for _ in range(ticks):
            calls.clear()
            eng.step(bot.decide(eng.get_observation()))
            per_tick.append(len(calls))
        return per_tick

    def test_parked_drone_does_not_replan_while_nothing_changes(self):
        out_of_reach = order("FAR", 970, 500, weight=7.0, deadline=150)
        self.assertEqual(self.count_searches([out_of_reach], 4), [1, 0, 0, 0])

    def test_parked_drone_replans_as_soon_as_an_order_arrives(self):
        out_of_reach = order("FAR", 970, 500, weight=7.0, deadline=150)
        new = order("NEW", 300, 500, spawn=2)
        self.assertGreater(self.count_searches([out_of_reach, new], 3)[2], 0)

    def test_never_switches_to_a_remembered_plan_for_a_hub_now_out_of_reach(self):
        # On this map a Scout lost its order mid-flight and turned to a hub it could reach only 4 ticks earlier.
        eng = harness.play(self.mod.SkyFleetController, harness.random_map(2011))
        self.assertEqual([d["id"] for d in eng.drones if d["crashed"]], [])

    def test_drone_off_course_never_reuses_leftover_offers_for_a_remote_hub(self):
        eng = SimulationEngine(world([order("A", 300, 500)]), record_replay=False)
        bot, obs = self.mod.SkyFleetController(eng.get_init_config()), eng.get_observation()
        bot._observe(obs)
        offer = self.mod.Tour(0.5, tuple(obs["orders"]), obs["hubs"][0], 0, obs["hubs"][0])
        searches = []

        def fresh():
            searches.append(bot.tick)
            return None, [offer]  # not good enough to be the best plan, but still on the table

        ask = lambda: bot._recall(("D01_S", "H1"), (None, ()), obs["orders"], [], False, False, fresh)  # noqa: E731
        ask()
        bot.tick += 5
        ask()
        self.assertEqual(searches, [0, 5])

    def test_leaves_for_another_hub_as_soon_as_it_has_charged_enough(self):
        hubs = [{"id": "H1", "x": 100.0, "y": 500.0, "charge_pads": 2},
                {"id": "H2", "x": 400.0, "y": 500.0, "charge_pads": 2}]
        eng = SimulationEngine(world([order("A", 550, 500, hub="H2", priority="CRITICAL", deadline=100)], hubs=hubs),
                               record_replay=False)
        eng.drones[0]["battery"] = 10.0
        bot = self.mod.SkyFleetController(eng.get_init_config())
        while eng.drones[0]["x"] == 100.0 and eng.tick < 20:
            eng.step(bot.decide(eng.get_observation()))
        self.assertLessEqual(eng.tick, 4)

    def test_does_not_hover_where_a_no_fly_zone_is_about_to_start(self):
        nfz = {"id": "Z", "x": 500.0, "y": 500.0, "radius": 80.0, "warn_tick": 190, "start_tick": 205, "end_tick": 239}
        eng = SimulationEngine(world([], no_fly_zones=[nfz]), record_replay=False)
        eng.tick = 195
        eng.drones[0].update(x=500.0, y=500.0, battery=70.0)
        bot = self.mod.SkyFleetController(eng.get_init_config())
        while eng.tick < 240:
            eng.step(bot.decide(eng.get_observation()))
        self.assertEqual((eng.nfz_violations, eng.drones[0]["crashed"]), (0, False))

    def test_flies_full_speed_until_a_surge_really_arrives(self):
        storm = {"id": "S", "x": 100.0, "y": 610.0, "vx": 0.0, "vy": 0.0, "radius": 80.0,
                 "surges": [{"warn_tick": 0, "start_tick": 10, "end_tick": 50, "surge_radius": 130.0}]}
        fc = self.mod.Forecast(SimulationEngine(world([], storms=[storm]), record_replay=False).get_observation())
        x, y = fc.steer("RUNNER", 100.0, 500.0, 0, 100.0, 100.0, 20.0)
        self.assertAlmostEqual(harness.math.hypot(x - 100, y - 500), 32.0, places=3)

    def test_team_plan_beats_giving_the_best_drone_first_pick(self):
        a, b = order("A", 300, 500), order("B", 300, 600)
        bot = self.mod.SkyFleetController(SimulationEngine(world([]), record_replay=False).get_init_config())
        trip = lambda score, *stops: self.mod.Tour(score, stops, None, 0)  # noqa: E731
        offers = {"D1": [trip(10.0, a), trip(9.0, b)], "D2": [trip(8.0, a)]}
        plan = bot._team_plan(offers, {"D1": offers["D1"][0], "D2": None})
        self.assertEqual({i: t.stops[0]["id"] for i, t in plan.items()}, {"D1": "B", "D2": "A"})

    def test_hovers_out_the_clock_when_home_is_out_of_reach_before_the_end(self):
        eng = harness.play(self.mod.SkyFleetController, harness.random_map(13))
        self.assertEqual([d["id"] for d in eng.drones if d["crashed"]], [])

    def test_arrival_tick_heads_for_home_when_the_next_drop_is_already_in_reach(self):
        sc = world([order("A", 500, 500, weight=1.5), order("B", 506, 500, weight=1.5)])
        eng = SimulationEngine(sc, record_replay=False)
        bot, drops = self.mod.SkyFleetController(eng.get_init_config()), []
        while eng.tick < 60:
            acts = bot.decide(eng.get_observation())
            drops += [eng.drones[0]["x"] for a in acts if a["type"] == "DELIVER"]
            eng.step(acts)
        self.assertEqual(len(drops), 2)
        self.assertLess(max(drops), 495)  # both circles are in reach from the near side

    def test_drops_everything_when_only_an_empty_drone_can_get_home(self):
        # Either drop alone leaves too much weight for the way back; both together do not.
        sc = world([order("A", 260, 500, weight=8.0, deadline=200), order("B", 262, 500, weight=7.5, deadline=200)],
                   fleet=("HEAVY",))
        eng = SimulationEngine(sc, record_replay=False)
        bot = self.mod.SkyFleetController(eng.get_init_config())
        d = eng.drones[0]
        eng.step([{"type": "LOAD", "drone_id": d["id"], "hub_id": "H1", "order_ids": ["A", "B"]}])
        self.assertEqual(len(d["cargo"]), 2)
        d["x"], d["y"], d["battery"] = 260.0, 500.0, 20.5
        while eng.tick < 30 and not d["crashed"]:
            eng.step(bot.decide(eng.get_observation()))
        self.assertFalse(d["crashed"])
        self.assertEqual({o["status"] for o in eng._all_orders}, {"DELIVERED"})

    def test_drone_time_is_cheaper_where_every_trip_is_long(self):
        # A tick earns less on a long-distance map, so it must not be priced as if short trips were waiting.
        def price(distance):
            sc = world([order(f"O{i}", 100 + distance, 480 + i, deadline=200) for i in range(40)], fleet=("SCOUT", "SCOUT"))
            eng = SimulationEngine(sc, record_replay=False)
            bot = self.mod.SkyFleetController(eng.get_init_config())
            bot.decide(eng.get_observation())
            return bot.prices["SCOUT"]

        self.assertEqual(price(150), price(280))  # ordinary maps: full price
        self.assertLess(price(500), 0.75 * price(280))

    def test_full_maps_have_no_crashes_or_invalid_actions_and_beat_baseline(self):
        maps = harness.public_maps() + [harness.random_map(9000 + i) for i in range(8)]
        ours, base = harness.evaluate("storm_bot.py", maps), harness.evaluate("bot.py", maps)
        for a, b in zip(ours, base):
            with self.subTest(a["map"]):
                self.assertEqual((a["crash"], a["inv"]), (0, 0))
                self.assertGreater(a["score"], 2 * b["score"])
                self.assertLess(a["cpu"], 20.0)


if __name__ == "__main__":
    unittest.main()
