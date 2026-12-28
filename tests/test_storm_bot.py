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
        eng.drones[0]["battery"] = 500.0
        eng.drones[0]["payload_weight"] = 3.0
        ticks = 0
        while harness.math.hypot(eng.drones[0]["x"] - 800, eng.drones[0]["y"] - 600) > 20.0:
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
        for budget in (80, 150, 300, 720, 850, 950, 1000, 1100, 1200, 2000):
            with self.subTest(budget):
                sc = {**harness.random_map(1), "fleet_budget": budget}
                cfg = SimulationEngine(sc, record_replay=False).get_init_config()
                draft = bot.select_fleet(bot.__new__(bot), cfg)
                _, errors = harness.validate_fleet_draft(draft, budget, 14, {h["id"] for h in cfg["hubs"]})
                self.assertEqual(errors, [])
                spent = sum(cfg["drone_specs"][d["drone_class"]]["cost"] for d in draft)
                self.assertTrue(len(draft) == 14 or budget - spent < 80)

    def test_draft_orders_heavies_before_runners_before_scouts_and_scales_heavies(self):
        bot = self.mod.SkyFleetController
        rank = {"HEAVY": 0, "RUNNER": 1, "SCOUT": 2}
        for budget in (720, 850, 1000, 1100, 1200):
            with self.subTest(budget):
                sc = {**harness.random_map(2), "fleet_budget": budget}
                cfg = SimulationEngine(sc, record_replay=False).get_init_config()
                draft = bot.select_fleet(bot.__new__(bot), cfg)
                classes = [d["drone_class"] for d in draft]
                self.assertEqual([rank[c] for c in classes], sorted(rank[c] for c in classes))
                # Ensure heavy cargo coverage is never dropped to 0 at >= 850 budget, and scales to >= 2 at >= 900.
                heavies = classes.count("HEAVY")
                self.assertGreaterEqual(heavies, 2 if budget >= 950 else 1)
                self.assertGreaterEqual(classes.count("SCOUT"), 1)

    def test_draft_handles_single_hub_and_minimum_budget(self):
        bot = self.mod.SkyFleetController
        sc = world([], hubs=[{"id": "H1", "x": 500.0, "y": 500.0, "charge_pads": 1}], fleet_budget=80, max_fleet_size=14)
        cfg = SimulationEngine(sc, record_replay=False).get_init_config()
        draft = bot.select_fleet(bot.__new__(bot), cfg)
        _, errors = harness.validate_fleet_draft(draft, 80, 14, {"H1"})
        self.assertEqual(errors, [])
        self.assertEqual(len(draft), 1)
        self.assertEqual(draft[0]["drone_class"], "SCOUT")
        self.assertEqual(draft[0]["home_hub"], "H1")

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

    def test_hovers_out_the_clock_when_home_is_out_of_reach_before_the_end(self):
        eng = harness.play(self.mod.SkyFleetController, harness.random_map(13))
        self.assertEqual([d["id"] for d in eng.drones if d["crashed"]], [])

    def test_routes_cleanly_around_double_obstacle_corridor(self):
        nfz = {"id": "Z1", "x": 360.0, "y": 440.0, "radius": 85.0, "warn_tick": 0, "start_tick": 0, "end_tick": 239}
        storm = {"id": "S1", "x": 420.0, "y": 585.0, "vx": 0.0, "vy": 0.0, "radius": 85.0}
        sc = world([order("A", 680, 500, priority="CRITICAL", deadline=80)], fleet=("RUNNER",),
                   no_fly_zones=[nfz], storms=[storm])
        fc = self.mod.Forecast(SimulationEngine(sc, record_replay=False).get_observation())
        leg = fc.fly("RUNNER", 100.0, 500.0, 0, 680.0, 500.0, 20.0)
        self.assertIsNotNone(leg)
        self.assertEqual(leg.hits, 0)
        self.assertEqual(leg.load_ticks, leg.ticks)
        eng, _ = self.fly(sc)
        self.assertEqual(eng._order_map["A"]["status"], "DELIVERED")
        self.assertEqual(eng.nfz_violations, 0)
        self.assertFalse(eng.drones[0]["crashed"])

    def test_storm_warning_respects_pre_surge_base_radius(self):
        storm = {
            "id": "S1", "x": 350.0, "y": 595.0, "vx": 0.0, "vy": 0.0, "radius": 70.0,
            "surges": [{"warn_tick": 0, "start_tick": 15, "end_tick": 60, "surge_radius": 125.0}],
        }
        eng = SimulationEngine(world([], storms=[storm]), record_replay=False)
        obs = eng.get_observation()
        self.assertEqual(obs["storms"][0]["surge_status"], "WARNING")
        # Pass explicit warn onset tick=0 so controller knows surge starts after warning window.
        fc = self.mod.Forecast(obs, surge_starts={"S1": 15})
        # Distance from (100,500)->(600,500) to (350,595) is 95u (> base 70, < surge 125).
        # A Scout crosses in ~12 ticks (all before tick 15), so it should NOT trigger 2.4x storm drain.
        leg = fc.fly("SCOUT", 100.0, 500.0, 0, 600.0, 500.0, 20.0)
        self.assertIsNotNone(leg)
        self.assertEqual(leg.load_ticks, leg.ticks)

    def test_fast_cpu_under_budget_on_dense_map(self):
        import time
        pub4 = [m for m in harness.public_maps() if m["id"] == "pub_04_frontier_relay"][0]
        t0 = time.process_time()
        eng = harness.play(self.mod.SkyFleetController, pub4)
        cpu_s = time.process_time() - t0
        self.assertEqual(sum(d["crashed"] for d in eng.drones), 0)
        self.assertEqual(eng.invalid_actions, 0)
        self.assertLess(cpu_s, 6.0)

    def test_proactively_scans_off_route_recon_zone_and_delivers_hidden_orders(self):
        # Recon zone is far north of regular orders so no drone passes it by accident.
        rz = {"id": "RZ1", "x": 500.0, "y": 120.0, "radius": 65.0, "active_tick": 10, "expire_tick": 180}
        hidden = [
            {"id": f"HO{i}", "recon_zone_id": "RZ1", "x": 380.0 + 30 * i, "y": 520.0, "hub_id": "H1",
             "weight": 2.0, "priority": "CRITICAL", "base_reward": 140.0, "rel_deadline": 35, "rel_expire": 60}
            for i in range(4)
        ]
        sc = world(
            [order("STD1", 250, 720, weight=2.0, priority="STANDARD", deadline=80)],
            fleet=("SCOUT",), recon_zones=[rz], hidden_orders=hidden,
        )
        eng, _ = self.fly(sc)
        self.assertTrue(eng.recon_zones[0]["scanned"])
        self.assertLessEqual(eng.recon_zones[0]["scanned_tick"], 35)
        self.assertGreaterEqual(sum(o["status"] == "DELIVERED" for o in eng._all_orders if o["recon_zone_id"]), 3)
        self.assertFalse(eng.drones[0]["crashed"])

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
