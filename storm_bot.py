"""Decode the Storm controller: battery-safe, multi-order tour planner.

Each tick the bot projects wind, storms and no-fly zones forward, then plans whole
tours (load -> several drops -> hub) for every drone that can still change its mind.
A tour is only allowed if its predicted battery use, plus a margin, still ends at a
hub. Flights skirt storms and no-fly zones when that is cheaper than crossing them.
Tours are compared in scenario points, minus the price of the drone time and
energy they use, and handed out best-first so drones never chase the same order.
"""

from __future__ import annotations

import itertools
import math
from typing import NamedTuple

from skyfleet.helpers import (
    CHARGE_RATE_PER_TICK,
    DELIVERY_RADIUS,
    DIST_DRAIN_COEFF,
    DRONE_SPECS,
    HOVER_DRAIN,
    HUB_DOCK_RADIUS,
    NFZ_EXTRA_DRAIN,
    NFZ_SPEED_MULT,
    PERISHABLE_MIN_FRESHNESS,
    STORM_BATTERY_MULT,
    STORM_SPEED_MULT,
    STORM_WIND_COUPLING,
    WEIGHT_DRAIN_COEFF,
    WIND_DRIFT_FACTOR,
    WORK_WEIGHT_FLOOR,
    segment_intersects_circle,
)

PRIORITY_WEIGHT = {"STANDARD": 1.0, "URGENT": 2.0, "CRITICAL": 4.0}
DELIVER_DRAIN = 0.3
NFZ_HIT_POINTS = 6.25  # 125 safety points * 0.05
MAX_LEG_TICKS = 90
WAYPOINT_REACH = 8.0

PARAMS = {
    "tick_price": 0.12,  # points one drone-tick is worth elsewhere, when orders are plentiful
    "busy_queue": 2.0,  # waiting orders per drone that count as plentiful
    "hub_pull": 1.0,  # points for ending a tour at a hub with a full queue
    "energy_price": 0.008,  # efficiency points lost per battery unit
    "work_price": 0.00025,  # efficiency points gained per unit of useful work
    "margin": 3.0,  # battery always kept in reserve
    "margin_rate": 0.05,  # extra reserve per unit of planned energy
    "margin_late": 0.3,  # extra reserve per tick flown past the wind forecast
    "beam": 10,
    "pool": 14,
    "max_stops": 5,
    "effort": 1_000_000,  # simulation steps per game before searching gets cheaper
    "heavies": 1,  # drafted for orders only a HEAVY can lift
}


class Leg(NamedTuple):
    ticks: int
    energy: float  # battery used at the payload the leg was asked for
    load_ticks: float  # storm-weighted ticks, i.e. extra energy per kg / WEIGHT_DRAIN_COEFF
    x: float
    y: float
    hits: int  # no-fly-zone violations
    via: tuple[float, float] | None = None  # waypoint that skirts a hazard


class Tour(NamedTuple):
    score: float
    stops: tuple  # orders in delivery sequence
    hub: dict | None  # where the tour ends (None: airborne when the game ends)
    wait: int  # ticks of charging needed before departure
    via: dict | None = None  # hub to fly to first, when loading elsewhere


def _inside(x: float, y: float, circles: list) -> bool:
    for cx, cy, r in circles:
        if (x - cx) ** 2 + (y - cy) ** 2 <= r * r:
            return True
    return False


def _touches(x1: float, y1: float, x2: float, y2: float, circles: list, pad: float = 0.0) -> bool:
    """Does the segment come within `pad` of any circle? Skips far circles cheaply."""
    if not circles:
        return False
    mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    half = math.hypot(x2 - x1, y2 - y1) / 2.0
    for cx, cy, r in circles:
        if (mx - cx) ** 2 + (my - cy) ** 2 <= (half + r + pad) ** 2 and segment_intersects_circle(
                x1, y1, x2, y2, cx, cy, r + pad):
            return True
    return False


class Forecast:
    """Wind, storms and no-fly zones for the coming ticks, plus exact flight physics."""

    def __init__(self, state: dict, detours: bool = True) -> None:
        self.detours = detours  # False: only plan detours for flights starting right now
        self.steps = 0  # simulation effort, a deterministic stand-in for CPU time
        self.tick = tick = state["tick"]
        self.nfzs = [(z["x"], z["y"], z["radius"], z["start_tick"], z["end_tick"]) for z in state["no_fly_zones"]]
        changes = {w["tick"]: (w["vx"], w["vy"]) for w in state["wind_forecast"]}
        wind = (state["wind"]["vx"], state["wind"]["vy"])
        storms = [[s["x"], s["y"], s["vx"], s["vy"], s["radius"] if s["surge_status"] == "CALM"
                   else max(s["radius"], s["target_radius"])] for s in state["storms"]]
        self.drift: list[tuple[float, float]] = []
        self.storms: list[list[tuple[float, float, float]]] = []
        for k in range(MAX_LEG_TICKS + 1):
            if k:
                wind = changes.get(tick + k, wind)
                for s in storms:
                    for axis in (0, 1):
                        p = s[axis] + s[axis + 2] + STORM_WIND_COUPLING * wind[axis]
                        if p < 0.0:
                            p, s[axis + 2] = -p, abs(s[axis + 2])
                        elif p > 1000.0:
                            p, s[axis + 2] = 2000.0 - p, -abs(s[axis + 2])
                        s[axis] = p
            self.drift.append((WIND_DRIFT_FACTOR * wind[0], WIND_DRIFT_FACTOR * wind[1]))
            self.storms.append([(s[0], s[1], s[4]) for s in storms])
        self.gust = max(math.hypot(*w) for w in self.drift)
        self.left = state["max_ticks"] - tick
        self.steady = [1] * (MAX_LEG_TICKS + 1)  # ticks the wind stays unchanged from k
        for k in range(MAX_LEG_TICKS - 1, -1, -1):
            if self.drift[k + 1] == self.drift[k]:
                self.steady[k] = self.steady[k + 1] + 1
        self.zones = [[z[:3] for z in self.nfzs if z[3] <= tick + k <= z[4]] for k in range(MAX_LEG_TICKS + 1)]
        self._cache: dict[tuple, Leg | None] = {}

    def _speed(self, cls: str, x: float, y: float, k: int) -> float:
        speed = DRONE_SPECS[cls]["max_speed"]
        if _inside(x, y, self.storms[k]):
            speed *= STORM_SPEED_MULT
        if _inside(x, y, self.zones[k]):
            speed *= NFZ_SPEED_MULT
        return speed

    def in_nfz(self, x: float, y: float, k: int) -> bool:
        return _inside(x, y, self.zones[min(k, MAX_LEG_TICKS)])

    def storm_mult(self, x: float, y: float, k: int) -> float:
        return STORM_BATTERY_MULT if _inside(x, y, self.storms[min(k, MAX_LEG_TICKS)]) else 1.0

    def steer(self, cls: str, x: float, y: float, k: int, tx: float, ty: float, reach: float) -> tuple[float, float]:
        """MOVE target that cancels crosswind and stops just inside `reach` of (tx, ty)."""
        leg = self.fly(cls, x, y, k, tx, ty, reach)
        if leg is not None and leg.via is not None:
            (tx, ty), reach = leg.via, WAYPOINT_REACH
        k = min(k, MAX_LEG_TICKS)
        return self._aim(self._speed(cls, x, y, k), x, y, k, tx, ty, reach)

    def _aim(self, speed, x, y, k, tx, ty, reach):
        wx, wy = self.drift[k]
        dist = math.hypot(tx - x, ty - y)
        if dist < 1e-6:
            return x, y
        ux, uy = (tx - x) / dist, (ty - y) / dist
        along, cross = wx * ux + wy * uy, wx * uy - wy * ux
        ground = along + math.sqrt(max(0.0, speed * speed - cross * cross))
        go = min(ground, max(0.0, dist - reach + 1.0))
        return (min(1000.0, max(0.0, x + go * ux - wx)), min(1000.0, max(0.0, y + go * uy - wy)))

    def fly(self, cls: str, x: float, y: float, k: int, tx: float, ty: float, reach: float,
            payload: float = 0.0) -> Leg | None:
        """Predict the flight to within `reach` of (tx, ty), starting k ticks from now."""
        key = (cls, x, y, k, tx, ty, reach)
        if key in self._cache:
            leg = self._cache[key]
        else:
            leg = self._cache[key] = self._route(cls, x, y, k, tx, ty, reach)
        if leg is None or not payload:
            return leg
        return leg._replace(energy=leg.energy + WEIGHT_DRAIN_COEFF * payload * leg.load_ticks)

    def _route(self, cls, x, y, k, tx, ty, reach) -> Leg | None:
        """Straight flight, or the cheapest single-waypoint detour if a hazard is in the way."""
        best = self._simulate(cls, x, y, k, tx, ty, reach)
        if best is None or (k and not self.detours) or (best.hits == 0 and best.load_ticks == best.ticks):
            return best

        def cost(leg: Leg) -> float:
            return leg.ticks + leg.energy / CHARGE_RATE_PER_TICK + 40.0 * leg.hits

        spec = DRONE_SPECS[cls]
        fastest = spec["max_speed"] + self.gust
        per_unit = (1.0 + spec["base_drain"] / CHARGE_RATE_PER_TICK) / fastest + DIST_DRAIN_COEFF / CHARGE_RATE_PER_TICK
        dist = math.hypot(tx - x, ty - y)
        ux, uy = (tx - x) / dist, (ty - y) / dist
        t0, t1 = self.tick + k, self.tick + k + best.ticks
        circles = [(zx, zy, r) for zx, zy, r, a, b in self.nfzs if a <= t1 and b >= t0]
        circles += self.storms[min(MAX_LEG_TICKS, k + best.ticks // 2)]
        for cx, cy, r in circles:
            along = (cx - x) * ux + (cy - y) * uy
            aside = (cy - y) * ux - (cx - x) * uy
            if not -r < along < dist + r or abs(aside) > r + 40.0:
                continue
            for side in ((-1.0, 1.0) if aside > 0.0 else (1.0, -1.0)):  # shorter way round first
                for gap in (1.12 * r + 10.0, 1.4 * r + 15.0):
                    wx, wy = cx - side * gap * uy, cy + side * gap * ux
                    if not (0.0 <= wx <= 1000.0 and 0.0 <= wy <= 1000.0):
                        continue
                    rest = max(0.0, math.hypot(tx - wx, ty - wy) - reach - WAYPOINT_REACH) * per_unit
                    first = max(0.0, math.hypot(wx - x, wy - y) - WAYPOINT_REACH) * per_unit
                    if first + rest >= cost(best):
                        break
                    one = self._simulate(cls, x, y, k, wx, wy, WAYPOINT_REACH)
                    if one is None or one.ticks == 0 or cost(one) + rest >= cost(best):
                        continue
                    two = self._simulate(cls, one.x, one.y, k + one.ticks, tx, ty, reach)
                    if two is None:
                        continue
                    leg = Leg(one.ticks + two.ticks, one.energy + two.energy, one.load_ticks + two.load_ticks,
                              two.x, two.y, one.hits + two.hits, (wx, wy))
                    if cost(leg) < cost(best) - 1e-9:
                        best = leg
                    if leg.hits == 0 and leg.load_ticks == leg.ticks:
                        break  # already clean: a wider berth only costs more
        return best

    def _simulate(self, cls, x, y, k, tx, ty, reach) -> Leg | None:
        """Copy of the engine's MOVE physics; None if the drone cannot arrive before the game ends."""
        spec = DRONE_SPECS[cls]
        base, vmax = spec["base_drain"], spec["max_speed"]
        energy = load_ticks = 0.0
        hits = n = 0
        limit = min(MAX_LEG_TICKS, self.left) - k
        while True:
            dist = math.hypot(tx - x, ty - y)
            if dist <= reach - 0.01:
                return Leg(n, energy, load_ticks, x, y, hits)
            if n >= limit:
                return None
            i = k + n
            self.steps += 1
            wx, wy = self.drift[i]

            # Away from hazards the drone tracks a straight line: jump several ticks at once.
            ux, uy = (tx - x) / dist, (ty - y) / dist
            need = dist - reach + 1.0
            cross = wx * uy - wy * ux
            ground = wx * ux + wy * uy + math.sqrt(max(0.0, vmax * vmax - cross * cross))
            if ground > 3.0:
                jump = min(6, self.steady[i], limit - n, math.ceil(need / ground))
                go = min(need, jump * ground)
                nx, ny = x + go * ux, y + go * uy
                if self._clear(x, y, nx, ny, i, jump):
                    energy += jump * base + DIST_DRAIN_COEFF * go
                    load_ticks += jump
                    n += jump
                    x, y = nx, ny
                    continue

            speed = self._speed(cls, x, y, i)
            ax, ay = self._aim(speed, x, y, i, tx, ty, reach)
            span = math.hypot(ax - x, ay - y)
            f = min(1.0, speed / span) if span > 1e-6 else 0.0
            nx = min(1000.0, max(0.0, x + f * (ax - x) + wx))
            ny = min(1000.0, max(0.0, y + f * (ay - y) + wy))
            mult = 1.0
            if _touches(x, y, nx, ny, self.storms[i]):
                mult = STORM_BATTERY_MULT
            energy += (base + DIST_DRAIN_COEFF * math.hypot(nx - x, ny - y)) * mult
            load_ticks += mult
            if _touches(x, y, nx, ny, self.zones[i]):
                energy += NFZ_EXTRA_DRAIN
                hits += 1
            x, y = nx, ny
            n += 1

    def _clear(self, x, y, nx, ny, i, ticks) -> bool:
        """True if no storm or active no-fly zone can touch this stretch while it is flown."""
        # Storms move well under 8 units per tick.
        if _touches(x, y, nx, ny, self.storms[min(MAX_LEG_TICKS, i + ticks // 2)], 4.0 * ticks + 1.0):
            return False
        if not self.nfzs:
            return True
        last = min(MAX_LEG_TICKS, i + ticks - 1)  # zones last far longer than one jump
        return not (_touches(x, y, nx, ny, self.zones[i], 1.0) or _touches(x, y, nx, ny, self.zones[last], 1.0))


class SkyFleetController:
    def select_fleet(self, config: dict) -> list[dict] | None:
        """Spend the whole budget on a Runner core with some Scouts and a fixed few Heavies."""
        budget, hubs = int(config["fleet_budget"]), [h["id"] for h in config["hubs"]]
        size = int(config["max_fleet_size"])
        cost = {c: int(s["cost"]) for c, s in config["drone_specs"].items()}
        best = None
        for r, s, h in itertools.product(range(size + 1), repeat=3):
            spent = r * cost["RUNNER"] + s * cost["SCOUT"] + h * cost["HEAVY"]
            if not 1 <= r + s + h <= size or spent > budget:
                continue
            # Every penalty is below a Scout's price, so no affordable drone is left unbought.
            fit = spent - 60 * abs(h - PARAMS["heavies"]) - 40 * max(0, s - (r + 1) // 2) - 40 * (s == 0)
            if best is None or (fit, r) > best[0]:
                best = ((fit, r), ["RUNNER"] * r + ["SCOUT"] * s + ["HEAVY"] * h)
        if best is None:
            return None
        return [{"drone_class": c, "home_hub": hubs[i % len(hubs)]} for i, c in enumerate(best[1])]

    def __init__(self, config: dict) -> None:
        self.p = dict(PARAMS)
        self.max_ticks = int(config["max_ticks"])
        self.seen: dict[str, float] = {}
        self.effort = 0

    # ---- scoring -------------------------------------------------------------

    def _observe(self, state: dict) -> None:
        self.tick = state["tick"]
        self.left = self.max_ticks - self.tick
        # Pace the search so that no map, however stormy, can run into the CPU limit.
        self.thrifty = self.effort > self.p["effort"] * (self.tick + 30) / self.max_ticks
        self.fc = Forecast(state, detours=not self.thrifty)
        self.hubs = state["hubs"]
        self.hub_xy = {h["id"]: (h["x"], h["y"]) for h in self.hubs}
        for o in state["orders"]:
            self.seen.setdefault(o["id"], o["base_reward"] * PRIORITY_WEIGHT[o["priority"]])
        # Scale from raw reward to scenario points: ~160 orders per map, prior mean 260.
        mean = (sum(self.seen.values()) + 20 * 260.0) / (len(self.seen) + 20)
        self.scale = 1.0 / (mean * 160.0)

    def _value(self, o: dict, k: int, load_k: int) -> float:
        """Scenario points for delivering `o` k ticks from now."""
        t = self.tick + k
        if t > o["expire_tick"] or t >= self.max_ticks:
            return 0.0
        fresh = 1.0
        if o["perishable"]:
            loaded = o["first_loaded_tick"]
            loaded = self.tick + load_k if loaded is None else loaded
            fresh = max(PERISHABLE_MIN_FRESHNESS, 1.0 - o["decay_rate"] * max(0, t - loaded))
        v = o["base_reward"] * PRIORITY_WEIGHT[o["priority"]] * fresh * self.scale
        hx, hy = self.hub_xy[o["origin_hub_id"]]
        work = (o["weight"] + WORK_WEIGHT_FLOOR) * math.hypot(o["x"] - hx, o["y"] - hy) * self.p["work_price"]
        if t > o["deadline_tick"]:
            return 225.0 * v + work
        if o["priority"] == "STANDARD":
            return 700.0 * v + work
        slack = (o["deadline_tick"] - t) / max(1, o["deadline_tick"] - o["spawn_tick"])
        return (700.0 + 60.0 * slack) * v + work

    def _reserve(self, energy: float, end_k: int) -> float:
        p = self.p
        return p["margin"] + p["margin_rate"] * energy + p["margin_late"] * max(0, end_k - 18)

    def _wait_for(self, hub: dict, k: int, deficit: float) -> int:
        """Ticks to gain `deficit` battery at a hub from k ticks ahead, sitting out any blackout."""
        if deficit <= 0.0:
            return 0
        ticks = math.ceil(deficit / CHARGE_RATE_PER_TICK)
        if hub["blackout_end"] is not None:
            start, end = hub["blackout_in"], hub["blackout_end"] - self.tick + 1
            if k + ticks > start and k < end:
                ticks += end - max(k, start)
        return ticks

    # ---- tour search -----------------------------------------------------------

    def _best_tour(self, d: dict, x: float, y: float, k0: int, battery: float, carried: list[dict],
                   pool: list[dict], dock: dict | None, beam: int, slack: float = 1.0) -> Tour | None:
        """Beam search over delivery sequences; every kept tour can get home on its battery."""
        p, cls, cap = self.p, d["drone_class"], d["max_payload"] + 1e-6
        base_load = sum(o["weight"] for o in carried)
        options = [(o, 0.0) for o in carried]
        if pool:
            ranked = []
            for o in pool:
                leg = self.fc.fly(cls, x, y, k0 + 1, o["x"], o["y"], DELIVERY_RADIUS)
                if leg and base_load + o["weight"] <= cap:
                    v = self._value(o, k0 + 1 + leg.ticks, k0)
                    if v > 0.0:
                        ranked.append((-v / (leg.ticks + 3), o["id"], o))
            ranked.sort()
            options += [(r[2], r[2]["weight"]) for r in ranked[:p["pool"]]]

        # (score, stops, delivery ticks, x, y, k, energy, load_ticks, payload, undelivered, hits)
        start = (0.0, (), (), x, y, k0, 0.0, 0.0, base_load, base_load, 0)
        best = self._finish(d, start, battery, dock, k0, slack)
        frontier = [start]
        for _ in range(p["max_stops"]):
            children = []
            for node in frontier:
                _, stops, ticks, nx, ny, k, energy, lt, load, left, hits = node
                for o, extra in options:
                    if load + extra > cap or any(o is s for s in stops):
                        continue
                    k1 = k + 1 if extra and load == base_load else k  # LOAD takes one tick
                    leg = self.fc.fly(cls, nx, ny, k1, o["x"], o["y"], DELIVERY_RADIUS)
                    if leg is None:
                        continue
                    at = k1 + leg.ticks
                    lt1 = lt + leg.load_ticks
                    drain = DELIVER_DRAIN * self.fc.storm_mult(leg.x, leg.y, at)
                    hit = hits + leg.hits
                    if self.fc.nfzs and self.fc.in_nfz(leg.x, leg.y, at):
                        drain += NFZ_EXTRA_DRAIN
                        hit += 1
                    child = (0.0, stops + (o,), ticks + (at,), leg.x, leg.y, at + 1,
                             energy + leg.energy + drain + WEIGHT_DRAIN_COEFF * o["weight"] * lt1, lt1,
                             load + extra, left if extra else left - o["weight"], hit)
                    tour = self._finish(d, child, battery, dock, k0, slack)
                    if tour is not None:
                        children.append((tour.score, child))
                        if best is None or tour.score > best.score + 1e-9:
                            best = tour
            children.sort(key=lambda c: -c[0])
            frontier = [c[1] for c in children[:beam]]
            if not frontier:
                break
        return best

    def _finish(self, d: dict, node: tuple, battery: float, dock: dict | None, k0: int, slack: float) -> Tour | None:
        """Best way to end a tour after its last stop, or None if no hub is safely reachable."""
        p = self.p
        _, stops, ticks, x, y, k, energy, lt, _, left, hits = node
        best = None
        # Near the end of the game a drone may simply stay airborne.
        spare = max(0, self.left - k)
        ends = [(None, Leg(0, 0.0, 0.0, x, y, 0))] if spare <= 40 else []
        for h in self.hubs:
            leg = self.fc.fly(d["drone_class"], x, y, k, h["x"], h["y"], HUB_DOCK_RADIUS)
            if leg:
                ends.append((h, leg))
        for hub, leg in ends:
            used = energy + leg.energy + WEIGHT_DRAIN_COEFF * left * (lt + leg.load_ticks)
            if hub is None:
                used += spare * HOVER_DRAIN * STORM_BATTERY_MULT
            end = k + leg.ticks
            need = used + slack * self._reserve(used, end - k0)
            wait = 0
            if need > battery:
                if dock is None or need > d["max_battery"]:
                    continue
                wait = self._wait_for(dock, k0, need - battery)
            value = sum(self._value(o, t + wait, k0 + wait) for o, t in zip(stops, ticks))
            busy = min(end - k0, max(0, self.left - k0))
            busy += used / CHARGE_RATE_PER_TICK * min(1.0, max(0, self.left - end) / 30.0)
            if hub is not None and hub["blackout_end"] is not None:
                spare_battery = battery + wait * CHARGE_RATE_PER_TICK - used
                dark = hub["blackout_end"] - self.tick + 1 - end
                if spare_battery < 0.5 * d["max_battery"] and end >= hub["blackout_in"] and dark > 0:
                    busy += dark
            score = (value - self.price * busy - p["energy_price"] * used
                     - NFZ_HIT_POINTS * (hits + leg.hits))
            if hub is not None and end < self.left - 12:
                score += self.pull[hub["id"]]
            if best is None or score > best.score:
                best = Tour(score, stops, hub, wait)
        return best

    def _best_job(self, d: dict, dock: dict | None, carried: list[dict], pools: dict[str, list[dict]]) -> Tour | None:
        """Best tour from this hub, or from another hub after flying there empty."""
        best = None
        if dock is not None:
            best = self._best_tour(d, d["x"], d["y"], 0, d["battery"], carried, pools[dock["id"]], dock,
                                   3 if self.thrifty else self.p["beam"])
            if carried or (best and best.stops and best.wait == 0 and best.score > 4.0):
                return best
        for h in self.hubs:
            if h is dock or not pools[h["id"]]:
                continue
            leg = self.fc.fly(d["drone_class"], d["x"], d["y"], 0, h["x"], h["y"], HUB_DOCK_RADIUS)
            if leg is None or leg.ticks >= self.left:
                continue
            after = d["battery"] - leg.energy
            if after < self._reserve(leg.energy, leg.ticks):
                continue
            tour = self._best_tour(d, leg.x, leg.y, leg.ticks, after, [], pools[h["id"]], h, 3)
            if tour is None or not tour.stops:
                continue
            score = (tour.score - self.price * (leg.ticks + leg.energy / CHARGE_RATE_PER_TICK)
                     - self.p["energy_price"] * leg.energy - NFZ_HIT_POINTS * leg.hits)
            if best is None or not best.stops or score > best.score:
                best = tour._replace(score=score, via=h)
        return best if best and best.stops and best.score > 0.0 else None

    # ---- per-tick control ------------------------------------------------------

    def decide(self, state: dict) -> list[dict]:
        self._observe(state)
        orders = {o["id"]: o for o in state["orders"]}
        pools: dict[str, list[dict]] = {h["id"]: [] for h in self.hubs}
        for o in state["orders"]:
            if o["status"] == "AVAILABLE":
                pools[o["hub_id"]].append(o)

        # Drone time is only precious while there are enough orders to fill it.
        fleet = sum(not d["crashed"] for d in state["drones"])
        waiting = sum(len(pool) for pool in pools.values())
        self.price = self.p["tick_price"] * min(1.0, waiting / max(1.0, self.p["busy_queue"] * fleet))
        self.pull = {hid: self.p["hub_pull"] * min(1.0, len(pool) / 6.0) for hid, pool in pools.items()}

        actions, free = [], []
        for d in state["drones"]:
            if d["crashed"]:
                continue
            carried = [orders[i] for i in d["cargo"] if i in orders]
            dock = next((h for h in self.hubs
                         if math.hypot(d["x"] - h["x"], d["y"] - h["y"]) <= HUB_DOCK_RADIUS - 0.005), None)
            if carried and dock is None:
                actions.append(self._continue(d, carried))
            else:
                free.append((d, dock, carried))

        # Hand out tours best-first; only drones that lost an order have to re-plan.
        jobs = {d["id"]: self._best_job(d, dock, carried, pools) for d, dock, carried in free}
        while free:
            pick = max(free, key=lambda f: jobs[f[0]["id"]].score if jobs[f[0]["id"]] else -1e9)
            free.remove(pick)
            d, dock, carried = pick
            job = jobs[d["id"]]
            actions.append(self._start(d, dock, carried, job))
            if job is None:
                continue
            taken = {o["id"] for o in job.stops}
            for hid in pools:
                pools[hid] = [o for o in pools[hid] if o["id"] not in taken]
            for other, odock, ocarried in free:
                ojob = jobs[other["id"]]
                if ojob and any(o["id"] in taken for o in ojob.stops):
                    jobs[other["id"]] = self._best_job(other, odock, ocarried, pools)
        self.effort += self.fc.steps
        return actions

    def _continue(self, d: dict, carried: list[dict]) -> dict:
        """Airborne with cargo: re-plan the remaining stops with the latest forecast."""
        for slack in (0.7, 0.2):
            tour = self._best_tour(d, d["x"], d["y"], 0, d["battery"], carried, [], None, self.p["beam"], slack)
            if tour is not None:
                if tour.stops:
                    return self._deliver_or_move(d, tour.stops[0])
                if tour.hub is not None:
                    return self._move(d, tour.hub["x"], tour.hub["y"], HUB_DOCK_RADIUS, f"home_{tour.hub['id']}")
        return self._go_home(d)

    def _start(self, d: dict, dock: dict | None, carried: list[dict], job: Tour | None) -> dict:
        """Docked, or airborne and empty: begin the chosen job."""
        if job is not None and job.via is not None:
            return self._move(d, job.via["x"], job.via["y"], HUB_DOCK_RADIUS, f"fetch_{job.via['id']}")
        if dock is None:
            return self._go_home(d)
        if job is not None and job.stops and job.wait == 0:
            held = {o["id"] for o in carried}
            fresh = [o["id"] for o in job.stops if o["id"] not in held]
            if fresh:
                return {"type": "LOAD", "drone_id": d["id"], "hub_id": dock["id"], "order_ids": fresh,
                        "debug_label": f"load_x{len(fresh)}"}
            return self._deliver_or_move(d, job.stops[0])
        if d["battery"] < d["max_battery"] and dock["power_status"] != "OUTAGE":
            return {"type": "CHARGE", "drone_id": d["id"], "hub_id": dock["id"], "debug_label": "charge"}
        return {"type": "IDLE", "drone_id": d["id"], "debug_label": "wait"}

    def _go_home(self, d: dict) -> dict:
        """Head for the most useful hub in safe reach, or hover if that outlasts the game."""
        if d["battery"] > self.left * HOVER_DRAIN * STORM_BATTERY_MULT + 1.0 and not self.fc.in_nfz(d["x"], d["y"], 0):
            return {"type": "IDLE", "drone_id": d["id"], "debug_label": "hover_end"}

        def cost(h: dict) -> tuple:
            leg = self.fc.fly(d["drone_class"], d["x"], d["y"], 0, h["x"], h["y"], HUB_DOCK_RADIUS, d["payload_weight"])
            if leg is None:
                return (2, 0.0, h["id"])
            left = d["battery"] - leg.energy
            wait = self._wait_for(h, leg.ticks, d["max_battery"] - left)
            safe = 0 if left > 0.5 * self._reserve(leg.energy, leg.ticks) else 1
            return (safe, leg.energy if safe else leg.ticks + wait + 30 * leg.hits, h["id"])

        h = min(self.hubs, key=cost)
        return self._move(d, h["x"], h["y"], HUB_DOCK_RADIUS, f"home_{h['id']}")

    def _deliver_or_move(self, d: dict, o: dict) -> dict:
        if math.hypot(d["x"] - o["x"], d["y"] - o["y"]) <= DELIVERY_RADIUS - 0.005:
            return {"type": "DELIVER", "drone_id": d["id"], "order_id": o["id"], "debug_label": f"drop_{o['id']}"}
        return self._move(d, o["x"], o["y"], DELIVERY_RADIUS, f"to_{o['id']}_{o['priority'][:4]}")

    def _move(self, d: dict, x: float, y: float, reach: float, label: str) -> dict:
        mx, my = self.fc.steer(d["drone_class"], d["x"], d["y"], 0, x, y, reach)
        return {"type": "MOVE", "drone_id": d["id"], "x": mx, "y": my, "debug_label": label}
