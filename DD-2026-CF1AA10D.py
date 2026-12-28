"""Decode the Storm controller: battery-safe, multi-order tour planner.

Each tick the bot projects wind, storms and no-fly zones forward, then plans whole
tours (load -> several drops -> hub) for every drone that can still change its mind.
A tour is only allowed if its predicted battery use, plus a margin, still ends at a
hub. Flights skirt storms and no-fly zones when that is cheaper than crossing them.
Tours are compared in scenario points, minus the price of the drone time and
energy they use. A team plan then picks the combination of tours with the highest
total, so no two drones chase the same order; drones about to land bid as well.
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
    "busy_queue": 1.2,  # waiting orders per drone that count as plentiful, for one class of drone
    "usual_trip": 300.0,  # average hub-to-customer distance up to which tick_price holds; longer trips earn less a tick
    "fade": 90.0,  # drone time loses its worth over this many ticks before the end
    "energy_price": 0.008,  # efficiency points lost per battery unit
    "work_price": 0.00025,  # efficiency points gained per unit of useful work
    "margin": 3.0,  # battery always kept in reserve
    "margin_rate": 0.05,  # extra reserve per unit of planned energy
    "margin_late": 0.3,  # extra reserve per tick flown past the wind forecast
    "beam": 6,
    "pool": 14,
    "max_stops": 5,
    "effort": 500_000,  # simulation steps per game before searching gets cheaper
    "offers": 12,  # alternative trips per drone weighed up in the team plan (0: greedy only)
    "bidders": True,  # let drones that are about to land bid for orders
    "recall": 8,  # ticks a drone may keep a plan that nothing has touched
    "scouts": 0.5,  # share of the light drones that are cheap, fast SCOUTs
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
    end: int = 0  # ticks from now until it is over
    spare: float = 0.0  # battery left at that point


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


class Memo(NamedTuple):
    """Result of one tour search, kept until something it depends on changes."""

    tick: int
    orders: frozenset  # ids that were on offer
    context: tuple
    best: Tour | None
    found: list


class Forecast:
    """Wind, storms and no-fly zones for the coming ticks, plus exact flight physics."""

    def __init__(self, state: dict, detours: bool = True, vias: dict | None = None) -> None:
        self.detours = detours  # False: only plan detours for flights starting right now
        self.vias = vias or {}  # target -> waypoints of the detours being flown to it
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
        self.storms[0] = [(s["x"], s["y"], s["radius"]) for s in state["storms"]]  # this tick is known exactly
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

    def zone_free(self, x: float, y: float, k: int) -> bool:
        """Can a drone stay at this point from k ticks ahead until the game ends without a violation?"""
        return not self.nfzs or not any(self.in_nfz(x, y, i) for i in range(k, self.left))

    def storm_mult(self, x: float, y: float, k: int) -> float:
        return STORM_BATTERY_MULT if _inside(x, y, self.storms[min(k, MAX_LEG_TICKS)]) else 1.0

    def steer(self, cls: str, x: float, y: float, k: int, tx: float, ty: float, reach: float,
              frugal: bool = False) -> tuple[float, float]:
        """MOVE target that cancels crosswind and stops just inside `reach` of (tx, ty)."""
        leg = self.fly(cls, x, y, k, tx, ty, reach, frugal=frugal)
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
            payload: float = 0.0, frugal: bool = False) -> Leg | None:
        """Predict the flight to within `reach` of (tx, ty), starting k ticks from now.

        Picks the best mix of time and battery, or with `frugal` the least battery whatever the time.
        """
        key = (cls, x, y, k, tx, ty, reach, frugal)
        if key in self._cache:
            leg = self._cache[key]
        else:
            leg = self._cache[key] = self._route(cls, x, y, k, tx, ty, reach, frugal)
        if leg is None or not payload:
            return leg
        return leg._replace(energy=leg.energy + WEIGHT_DRAIN_COEFF * payload * leg.load_ticks)

    def _route(self, cls, x, y, k, tx, ty, reach, frugal=False) -> Leg | None:
        """Straight flight, or the cheapest single-waypoint detour if a hazard is in the way."""
        best = self._simulate(cls, x, y, k, tx, ty, reach)
        if best is None or (k and not self.detours) or (best.hits == 0 and best.load_ticks == best.ticks):
            return best

        per_tick = 0.01 if frugal else 1.0

        def cost(leg: Leg) -> float:
            return per_tick * leg.ticks + leg.energy / CHARGE_RATE_PER_TICK + 40.0 * leg.hits

        spec = DRONE_SPECS[cls]
        fastest = spec["max_speed"] + self.gust
        per_unit = (per_tick + spec["base_drain"] / CHARGE_RATE_PER_TICK) / fastest + DIST_DRAIN_COEFF / CHARGE_RATE_PER_TICK
        dist = math.hypot(tx - x, ty - y)
        ux, uy = (tx - x) / dist, (ty - y) / dist
        t0, t1 = self.tick + k, self.tick + k + best.ticks

        def through(wx: float, wy: float) -> Leg | None:
            """The flight by way of (wx, wy), or None if it cannot beat the best one so far."""
            rest = max(0.0, math.hypot(tx - wx, ty - wy) - reach - WAYPOINT_REACH) * per_unit
            first = max(0.0, math.hypot(wx - x, wy - y) - WAYPOINT_REACH) * per_unit
            if first + rest >= cost(best):
                return None
            one = self._simulate(cls, x, y, k, wx, wy, WAYPOINT_REACH)
            if one is None or one.ticks == 0 or cost(one) + rest >= cost(best):
                return None
            two = self._simulate(cls, one.x, one.y, k + one.ticks, tx, ty, reach)
            if two is None:
                return None
            leg = Leg(one.ticks + two.ticks, one.energy + two.energy, one.load_ticks + two.load_ticks,
                      two.x, two.y, one.hits + two.hits, (wx, wy))
            return leg if cost(leg) < cost(best) - 1e-9 else None

        # Hazards move, so a fresh search can lose a good detour halfway: always consider the one being flown.
        for via in self.vias.get((tx, ty), ()) if k <= 1 else ():
            best = through(*via) or best
        circles = [(zx, zy, r) for zx, zy, r, a, b in self.nfzs if a <= t1 and b >= t0]
        circles += self.storms[min(MAX_LEG_TICKS, k + best.ticks // 2)]
        for cx, cy, r in circles:
            along = (cx - x) * ux + (cy - y) * uy
            aside = (cy - y) * ux - (cx - x) * uy
            if not -r < along < dist + r or abs(aside) > r + 40.0:
                continue
            sides = (-1.0, 1.0) if aside > 0.0 else (1.0, -1.0)  # shorter way round first
            for side in sides if k <= 1 else sides[:1]:  # planning ahead: the short way is estimate enough
                for gap in (1.12 * r + 10.0, 1.4 * r + 15.0) if k <= 1 else (1.12 * r + 10.0,):
                    wx, wy = cx - side * gap * uy, cy + side * gap * ux
                    if not (0.0 <= wx <= 1000.0 and 0.0 <= wy <= 1000.0):
                        continue
                    leg = through(wx, wy)
                    if leg is not None:
                        best = leg
                        if leg.hits == 0 and leg.load_ticks == leg.ticks:
                            break  # already clean: a wider berth only costs more
        return best

    def _simulate(self, cls, x, y, k, tx, ty, reach) -> Leg | None:
        """Copy of the engine's MOVE physics; None if the drone cannot arrive before the game ends."""
        spec = DRONE_SPECS[cls]
        base, vmax = spec["base_drain"], spec["max_speed"]
        energy = load_ticks = 0.0
        hits = n = near = 0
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
                clear = near <= 0 and self._clear(x, y, nx, ny, i, jump)
                if not clear:
                    # Close to a hazard: test one tick at a time, exactly, before trying long jumps again.
                    near = 3 if near <= 0 else near - 1
                    jump, go = 1, min(need, ground)
                    nx, ny = x + go * ux, y + go * uy
                    clear = not (_touches(x, y, nx, ny, self.storms[i]) or _touches(x, y, nx, ny, self.zones[i]))
                if clear:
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
        """Spend the budget on an even mix of Scouts and Runners plus a fixed few Heavies."""
        budget, hubs = int(config["fleet_budget"]), [h["id"] for h in config["hubs"]]
        size = int(config["max_fleet_size"])
        cost = {c: int(s["cost"]) for c, s in config["drone_specs"].items()}
        best = None
        for r, s, h in itertools.product(range(size + 1), repeat=3):
            spent = r * cost["RUNNER"] + s * cost["SCOUT"] + h * cost["HEAVY"]
            if not 1 <= r + s + h <= size or spent > budget:
                continue
            # Every penalty is below a Scout's price, so no affordable drone is left unbought.
            fit = spent - 60 * abs(h - PARAMS["heavies"]) - 45 * abs(s - PARAMS["scouts"] * (r + s))
            if best is None or (fit, r) > best[0]:
                best = ((fit, r), ["RUNNER"] * r + ["SCOUT"] * s + ["HEAVY"] * h)
        if best is None:
            return None
        return [{"drone_class": c, "home_hub": hubs[i % len(hubs)]} for i, c in enumerate(best[1])]

    def __init__(self, config: dict) -> None:
        self.p = dict(PARAMS)
        self.max_ticks = int(config["max_ticks"])
        self.seen: dict[str, float] = {}
        self.trips: dict[str, float] = {}  # order -> distance from its hub
        self.effort = 0
        self.heading: dict[str, str] = {}  # empty drone in the air -> hub it is flying to
        self.flown: dict[str, tuple] = {}  # drone on a detour -> (its target, the waypoint it is flying to)
        self.memos: dict[tuple[str, str], Memo] = {}  # (drone, hub) -> latest search

    # ---- scoring -------------------------------------------------------------

    def _observe(self, state: dict) -> None:
        self.tick = state["tick"]
        self.left = self.max_ticks - self.tick
        # Pace the search so that no map, however stormy, can run into the CPU limit.
        self.thrifty = self.effort > self.p["effort"] * (self.tick + 30) / self.max_ticks
        vias: dict[tuple[float, float], list[tuple[float, float]]] = {}
        for target, via in self.flown.values():
            vias.setdefault(target, []).append(via)
        self.flown = {}
        self.fc = Forecast(state, detours=not self.thrifty, vias=vias)
        self.hubs = state["hubs"]
        # Anything here changing makes earlier plans unreliable.
        self.weather = (
            tuple(w["tick"] for w in state["wind_forecast"]),
            tuple((z["id"], z["status"]) for z in state["no_fly_zones"]),
            tuple(s["surge_status"] for s in state["storms"]),
            tuple((b["id"], b["status"]) for b in state["hub_blackouts"]),
        )
        self.hub_xy = {h["id"]: (h["x"], h["y"]) for h in self.hubs}
        for o in state["orders"]:
            self.seen.setdefault(o["id"], o["base_reward"] * PRIORITY_WEIGHT[o["priority"]])
            hx, hy = self.hub_xy[o["origin_hub_id"]]
            self.trips.setdefault(o["id"], math.hypot(o["x"] - hx, o["y"] - hy))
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

    def _worth(self, k: float) -> float:
        """Drone-ticks left from k ticks ahead, counting the last ones less: little new can be started."""
        left, fade = max(0, self.left - k), self.p["fade"]
        return left - fade / 2.0 if left >= fade else left * left / (2.0 * fade)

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

    def _glide(self, d: dict, x: float, y: float, reach: float, ahead: list[tuple[float, float, float]],
               mx: float, my: float) -> tuple[float, float]:
        """If this tick already arrives, end it at the reachable point of the circle with the least flying left."""
        fc, px, py = self.fc, d["x"], d["y"]
        speed = fc._speed(d["drone_class"], px, py, 0) - 0.01
        wx, wy = fc.drift[0]
        if math.hypot(x - px - wx, y - py - wy) > reach + speed:
            return mx, my
        step = math.hypot(mx - px, my - py)
        f = min(1.0, speed / step) if step > 1e-6 else 0.0
        ex, ey = px + f * (mx - px) + wx, py + f * (my - py) + wy  # where the normal move ends
        if math.hypot(ex - x, ey - y) > reach + 0.5:
            return mx, my

        def cost(qx: float, qy: float) -> float:
            total = 0.15 * math.hypot(qx - px, qy - py)
            for cx, cy, r in ahead:  # enter every later circle at its nearest edge
                gap = math.hypot(cx - qx, cy - qy)
                if gap > r:
                    total += gap - r
                    qx, qy = cx + (qx - cx) * r / gap, cy + (qy - cy) * r / gap
            return total

        best, least = None, cost(ex, ey) - 0.5
        for r in (reach, 0.5 * reach, 0.0):
            for i in range(16 if r else 1):
                qx, qy = x + r * math.cos(i * math.pi / 8), y + r * math.sin(i * math.pi / 8)
                if (math.hypot(qx - px - wx, qy - py - wy) <= speed and 1.0 <= qx <= 999.0 and 1.0 <= qy <= 999.0
                        and cost(qx, qy) < least and fc._clear(px, py, qx, qy, 0, 1)):
                    best, least = (qx - wx, qy - wy), cost(qx, qy)
        return best if best is not None and 0.0 <= best[0] <= 1000.0 and 0.0 <= best[1] <= 1000.0 else (mx, my)

    # ---- tour search -----------------------------------------------------------

    def _best_tour(self, d: dict, x: float, y: float, k0: int, battery: float, carried: list[dict],
                   pool: list[dict], dock: dict | None, beam: int, slack: float = 1.0,
                   found: list[Tour] | None = None) -> Tour | None:
        """Beam search over delivery sequences; every kept tour can get home on its battery.

        Every worthwhile tour met on the way is also added to `found`, if given.
        """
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
                        if found is not None and tour.score > 0.0:
                            found.append(tour)
                        if best is None or tour.score > best.score + 1e-9:
                            best = tour
                    elif child[9] > 1e-6:  # too heavy to get home from here, but the next drop may change that
                        children.append((-math.inf, child))
            children.sort(key=lambda c: -c[0])
            frontier = [c[1] for c in children[:beam]]
            if not frontier:
                break
        return best

    def _finish(self, d: dict, node: tuple, battery: float, dock: dict | None, k0: int, slack: float) -> Tour | None:
        """Best way to end a tour after its last stop, or None if no hub is safely reachable."""
        p = self.p
        _, stops, ticks, x, y, k, energy, lt, _, left, hits = node
        price = self.prices[d["drone_class"]]
        best = None
        # Near the end of the game a drone may simply stay airborne.
        spare = max(0, self.left - k)
        spec = DRONE_SPECS[d["drone_class"]]
        fastest = spec["max_speed"] + self.fc.gust
        values = {0: sum(self._value(o, t, k0) for o, t in zip(stops, ticks))}
        ends = [(0.0, "", None)] if spare <= 40 and self.fc.zone_free(x, y, k) else []
        ends += sorted((max(0.0, math.hypot(h["x"] - x, h["y"] - y) - HUB_DOCK_RADIUS), h["id"], h) for h in self.hubs)
        for gap, _, hub in ends:
            if hub is None:
                leg = Leg(0, 0.0, 0.0, x, y, 0)
            else:
                if best is not None:
                    # Best score this hub could possibly give: straight there, tailwind, no storm.
                    least = gap / fastest
                    used = energy + least * spec["base_drain"] + DIST_DRAIN_COEFF * gap
                    busy = self._worth(k0) - self._worth(k + least)
                    if self.left - k > 90:
                        busy += used / CHARGE_RATE_PER_TICK
                    if (values[0] - price * busy - p["energy_price"] * used
                            - NFZ_HIT_POINTS * hits <= best.score):
                        continue
                leg = self.fc.fly(d["drone_class"], x, y, k, hub["x"], hub["y"], HUB_DOCK_RADIUS)
                if leg is None:
                    continue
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
            if wait not in values:
                values[wait] = sum(self._value(o, t + wait, k0 + wait) for o, t in zip(stops, ticks))
            value = values[wait]
            busy = self._worth(k0) - self._worth(end)
            busy += used / CHARGE_RATE_PER_TICK * min(1.0, max(0, self.left - end) / 30.0)
            if hub is not None and hub["blackout_end"] is not None:
                spare_battery = battery + wait * CHARGE_RATE_PER_TICK - used
                dark = hub["blackout_end"] - self.tick + 1 - end
                if spare_battery < 0.5 * d["max_battery"] and end >= hub["blackout_in"] and dark > 0:
                    busy += dark
            score = (value - price * busy - p["energy_price"] * used
                     - NFZ_HIT_POINTS * (hits + leg.hits))
            if best is None or score > best.score:
                best = Tour(score, stops, hub, wait, None, end + wait, battery + wait * CHARGE_RATE_PER_TICK - used)
        return best

    def _best_job(self, d: dict, dock: dict | None, carried: list[dict], pools: dict[str, list[dict]]) -> Tour | None:
        """Best tour from this hub, or from another hub after flying there empty."""
        best = None
        offers = self.offers.setdefault(d["id"], [])  # earlier bids stay on the table for the team plan
        if dock is not None:
            best, found = self._search(d, dock, dock, carried, pools)
            offers += found
            if carried or (best and best.wait == 0 and best.score > 4.0):
                return best
        for h in self.hubs:
            if h is dock or not pools[h["id"]]:
                continue
            tour, found = self._search(d, h, dock, [], pools)
            offers += found
            if tour and (best is None or tour.score > best.score):
                best = tour
        return best

    def _search(self, d: dict, hub: dict, dock: dict | None, carried: list[dict],
                pools: dict[str, list[dict]]) -> tuple[Tour | None, list[Tour]]:
        """Worthwhile tours loading at `hub`, reusing the last search while it still holds."""
        pool = pools[hub["id"]]
        # Charging brings other hubs within reach, so for those the battery matters too.
        reach = d["battery"] if dock and hub is not dock else None
        context = (dock["id"] if dock else None, tuple(d["cargo"]), reach)
        return self._recall((d["id"], hub["id"]), context, pool, carried, hub is dock,
                            dock is None and self.heading.get(d["id"]) == hub["id"],
                            lambda: self._fresh_search(d, hub, dock, carried, pool))

    def _recall(self, key: tuple[str, str], context: tuple, pool: list[dict], carried: list[dict],
                loading_here: bool, on_course: bool, fresh) -> tuple[Tour | None, list[Tour]]:
        """The remembered result for `key` if nothing it depends on has changed, else `fresh()`."""
        on_offer = frozenset(o["id"] for o in pool)
        context += (self.weather,)
        memo = self.memos.get(key)
        if memo and memo.context == context and on_offer <= memo.orders:
            age, best = self.tick - memo.tick, memo.best
            usable = on_offer | {o["id"] for o in carried}
            # Only charging, or flying on towards the same hub, may rest on an earlier search:
            # any departure or change of course needs battery figures from this very tick.
            # Even without a best plan, leftover offers could still reach the team plan.
            steady = (on_course or (loading_here and (best is None or best.wait >= age + 2))
                      or (best is None and not memo.found))
            if (age == 0 or (age <= self.p["recall"] and steady)) and (
                    best is None or all(o["id"] in usable for o in best.stops)):
                rested = age if loading_here else 0

                def aged(t: Tour) -> Tour:
                    return t._replace(wait=t.wait - rested, end=t.end - age) if age else t

                live = [aged(t) for t in memo.found
                        if (not rested or t.wait >= rested + 2) and all(o["id"] in usable for o in t.stops)]
                return best and aged(best), live
        best, found = fresh()
        self.memos[key] = Memo(self.tick, on_offer, context, best, found)
        return best, found

    def _fresh_search(self, d: dict, hub: dict, dock: dict | None, carried: list[dict],
                      pool: list[dict]) -> tuple[Tour | None, list[Tour]]:
        found: list[Tour] = []
        if hub is dock:
            beam = 3 if self.thrifty else self.p["beam"]
            best = self._best_tour(d, d["x"], d["y"], 0, d["battery"], carried, pool, dock, beam, found=found)
            return (best if best and best.stops and best.score > 0.0 else None), found
        leg = self.fc.fly(d["drone_class"], d["x"], d["y"], 0, hub["x"], hub["y"], HUB_DOCK_RADIUS)
        if leg is None or leg.ticks >= self.left:
            return None, []
        after = d["battery"] - leg.energy
        if after < self._reserve(leg.energy, leg.ticks):
            return None, []
        fetch = (self.prices[d["drone_class"]] * (self._worth(0) - self._worth(leg.ticks) + leg.energy / CHARGE_RATE_PER_TICK)
                 + self.p["energy_price"] * leg.energy + NFZ_HIT_POINTS * leg.hits)
        best = self._best_tour(d, leg.x, leg.y, leg.ticks, after, [], pool, hub, 3, found=found)
        found = [t._replace(score=t.score - fetch, via=hub) for t in found if t.score > fetch]
        if best is None or not best.stops or best.score <= fetch:
            return None, found
        return best._replace(score=best.score - fetch, via=hub), found

    def _next_job(self, d: dict, tour: Tour, pools: dict[str, list[dict]]) -> Tour | None:
        """What a drone still in the air would do after landing at the end of `tour`."""
        hub = tour.hub
        if hub is None or tour.end >= self.left or not pools[hub["id"]]:
            return None
        pool = pools[hub["id"]]

        def fresh() -> tuple[Tour | None, list[Tour]]:
            found: list[Tour] = []
            best = self._best_tour(d, hub["x"], hub["y"], tour.end, tour.spare, [], pool, hub, 3, found=found)
            return (best if best and best.stops and best.score > 0.0 else None), found

        schedule = ("landing", tuple(o["id"] for o in tour.stops), self.tick + tour.end)
        best, found = self._recall((d["id"], hub["id"]), schedule, pool, [], False, True, fresh)
        self.offers.setdefault(d["id"], []).extend(found)
        return best

    def _team_plan(self, offers: dict[str, list[Tour]], greedy: dict[str, Tour | None]) -> dict[str, Tour | None]:
        """Pick at most one trip per drone, sharing no order, with the highest total score.

        Branch and bound that starts from the greedy hand-out, so it can only improve on it.
        """
        choices = []
        for did in greedy:
            best: dict[frozenset, Tour] = {}
            for t in offers.get(did, []):
                key = frozenset(o["id"] for o in t.stops)
                if key not in best or t.score > best[key].score:
                    best[key] = t
            top = sorted(best.items(), key=lambda kt: (-kt[1].score, sorted(kt[0])))[:self.p["offers"]]
            if top:
                choices.append((did, top))
        choices.sort(key=lambda c: (-c[1][0][1].score, c[0]))
        ceiling = [0.0] * (len(choices) + 1)
        for i in range(len(choices) - 1, -1, -1):
            ceiling[i] = ceiling[i + 1] + choices[i][1][0][1].score
        plan, total = dict(greedy), sum(t.score for t in greedy.values() if t) + 1e-6
        budget = 4000

        def search(i: int, score: float, used: frozenset, picked: tuple) -> None:
            nonlocal plan, total, budget
            if score > total:
                total = score
                plan = {**{did: None for did in greedy}, **dict(picked)}
            if i == len(choices) or score + ceiling[i] <= total or budget <= 0:
                return
            did, top = choices[i]
            for key, t in top:
                budget -= 1
                if score + t.score + ceiling[i + 1] <= total:
                    break
                if not key & used:
                    search(i + 1, score + t.score, used | key, picked + ((did, t),))
            search(i + 1, score, used, picked)

        search(0, 0.0, frozenset(), ())
        return plan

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
        usual = self.p["usual_trip"]
        trip = (sum(self.trips.values()) + 10 * usual) / (len(self.trips) + 10)
        full = self.p["tick_price"] * min(1.0, usual / trip)
        # A lone order has nothing to compete with, and orders too heavy for a class do not keep it busy.
        self.prices = {}
        for cls, spec in DRONE_SPECS.items():
            able = sum(o["weight"] <= spec["max_payload"] for pool in pools.values() for o in pool)
            crowd = able / max(1.0, self.p["busy_queue"] * fleet) if able > 1 else 0.0
            self.prices[cls] = full * min(1.0, crowd)

        actions, free = [], []  # free: (drone, hub it is docked at, cargo, tour it must finish first)
        self.offers: dict[str, list[Tour]] = {}
        for d in state["drones"]:
            if d["crashed"]:
                continue
            carried = [orders[i] for i in d["cargo"] if i in orders]
            dock = next((h for h in self.hubs
                         if math.hypot(d["x"] - h["x"], d["y"] - h["y"]) <= HUB_DOCK_RADIUS - 0.005), None)
            if carried and dock is None:
                action, tour = self._continue(d, carried)
                actions.append(action)
                if self.p["bidders"] and tour is not None and tour.end <= 20 and not self.thrifty:
                    free.append((d, None, carried, tour))
            else:
                free.append((d, dock, carried, None))

        def bid(f: tuple) -> Tour | None:
            d, dock, carried, flying = f
            return self._next_job(d, flying, pools) if flying else self._best_job(d, dock, carried, pools)

        # Hand out tours best-first; only drones that lost an order have to re-plan.
        jobs = {f[0]["id"]: bid(f) for f in free}
        waiting_turn = list(free)
        while waiting_turn:
            pick = max(waiting_turn, key=lambda f: jobs[f[0]["id"]].score if jobs[f[0]["id"]] else -1e9)
            waiting_turn.remove(pick)
            job = jobs[pick[0]["id"]]
            if job is None:
                break
            taken = {o["id"] for o in job.stops}
            for hid in pools:
                pools[hid] = [o for o in pools[hid] if o["id"] not in taken]
            for other in waiting_turn:
                ojob = jobs[other[0]["id"]]
                if ojob and any(o["id"] in taken for o in ojob.stops):
                    jobs[other[0]["id"]] = bid(other)
        if self.p["offers"]:
            jobs = self._team_plan(self.offers, jobs)
        starts = [(d, dock, jobs[d["id"]], self._start(d, dock, carried, jobs[d["id"]]))
                  for d, dock, carried, flying in free if not flying]
        self._share_pads(starts)
        actions += [action for *_, action in starts]
        self.effort += self.fc.steps
        return actions

    def _share_pads(self, starts: list[tuple]) -> None:
        """At a crowded hub only the drones that gain most from a pad ask for it.

        The engine serves the emptiest drone first, so equals would take turns and all leave late.
        """
        for h in self.hubs:
            queue = [s for s in starts if s[3]["type"] == "CHARGE" and s[1] is h]
            if len(queue) <= h["charge_pads"]:
                continue

            def rank(s: tuple) -> tuple:
                d, _, job, _ = s
                if job is not None and job.stops and job.via is None and job.wait > 0:
                    return (0, -job.score / job.wait, d["id"])
                return (1, d["battery"] / d["max_battery"], d["id"])

            for d, _, _, action in sorted(queue, key=rank)[h["charge_pads"]:]:
                action.clear()
                action.update(type="IDLE", drone_id=d["id"], debug_label="pad_wait")

    def _continue(self, d: dict, carried: list[dict]) -> tuple[dict, Tour | None]:
        """Airborne with cargo: re-plan the remaining stops with the latest forecast."""
        for slack in (0.7, 0.2):
            tour = self._best_tour(d, d["x"], d["y"], 0, d["battery"], carried, [], None, self.p["beam"], slack)
            if tour is not None:
                if tour.stops:
                    return self._deliver_or_move(d, tour.stops[0], self._ahead(tour.stops[1:], tour.hub)), tour
                if tour.hub is not None:
                    return self._move(d, tour.hub["x"], tour.hub["y"], HUB_DOCK_RADIUS, f"home_{tour.hub['id']}"), tour
        return self._go_home(d), None

    def _start(self, d: dict, dock: dict | None, carried: list[dict], job: Tour | None) -> dict:
        """Docked, or airborne and empty: begin the chosen job."""
        self.heading.pop(d["id"], None)
        if job is not None and job.via is not None:
            self.heading[d["id"]] = job.via["id"]
            return self._move(d, job.via["x"], job.via["y"], HUB_DOCK_RADIUS, f"fetch_{job.via['id']}",
                              self._ahead(job.stops, job.hub))
        if dock is None:
            return self._go_home(d)
        if job is not None and job.stops and job.wait == 0:
            held = {o["id"] for o in carried}
            fresh = [o["id"] for o in job.stops if o["id"] not in held]
            if fresh:
                return {"type": "LOAD", "drone_id": d["id"], "hub_id": dock["id"], "order_ids": fresh,
                        "debug_label": f"load_x{len(fresh)}"}
            return self._deliver_or_move(d, job.stops[0], self._ahead(job.stops[1:], job.hub))
        if d["battery"] < d["max_battery"] and dock["power_status"] != "OUTAGE":
            return {"type": "CHARGE", "drone_id": d["id"], "hub_id": dock["id"], "debug_label": "charge"}
        return {"type": "IDLE", "drone_id": d["id"], "debug_label": "wait"}

    def _go_home(self, d: dict) -> dict:
        """Head for the most useful hub in safe reach, or hover if that outlasts the game."""
        if d["battery"] > self.left * HOVER_DRAIN * STORM_BATTERY_MULT + 1.0 and self.fc.zone_free(d["x"], d["y"], 0):
            return {"type": "IDLE", "drone_id": d["id"], "debug_label": "hover_end"}

        def cost(h: dict) -> tuple:
            leg, _ = self._leg_now(d, h["x"], h["y"], HUB_DOCK_RADIUS)
            if leg is None:
                return (2, 0.0, h["id"])
            left = d["battery"] - leg.energy
            wait = self._wait_for(h, leg.ticks, d["max_battery"] - left)
            safe = 0 if left > 0.5 * self._reserve(leg.energy, leg.ticks) else 1
            return (safe, leg.energy if safe else leg.ticks + wait + 30 * leg.hits, h["id"])

        h = min(self.hubs, key=cost)
        return self._move(d, h["x"], h["y"], HUB_DOCK_RADIUS, f"home_{h['id']}")

    def _leg_now(self, d: dict, x: float, y: float, reach: float) -> tuple[Leg | None, bool]:
        """The flight to take from here, and whether a tight battery forces the frugal route."""
        flight = (d["drone_class"], d["x"], d["y"], 0, x, y, reach, d["payload_weight"])
        leg = self.fc.fly(*flight)
        if leg is not None and d["battery"] < leg.energy + self.p["margin"]:
            thrifty = self.fc.fly(*flight, frugal=True)
            if thrifty.energy < leg.energy:
                return thrifty, True
        return leg, False

    @staticmethod
    def _ahead(stops: tuple, hub: dict | None) -> list[tuple[float, float, float]]:
        """The circles these stops and the final hub have to be reached in, as (x, y, radius)."""
        ahead = [(o["x"], o["y"], DELIVERY_RADIUS) for o in stops]
        return ahead + ([(hub["x"], hub["y"], HUB_DOCK_RADIUS)] if hub is not None else [])

    def _deliver_or_move(self, d: dict, o: dict, ahead: list[tuple[float, float, float]]) -> dict:
        if math.hypot(d["x"] - o["x"], d["y"] - o["y"]) <= DELIVERY_RADIUS - 0.005:
            return {"type": "DELIVER", "drone_id": d["id"], "order_id": o["id"], "debug_label": f"drop_{o['id']}"}
        return self._move(d, o["x"], o["y"], DELIVERY_RADIUS, f"to_{o['id']}_{o['priority'][:4]}", ahead)

    def _move(self, d: dict, x: float, y: float, reach: float, label: str,
              ahead: list[tuple[float, float, float]] | None = None) -> dict:
        leg, frugal = self._leg_now(d, x, y, reach)
        mx, my = self.fc.steer(d["drone_class"], d["x"], d["y"], 0, x, y, reach, frugal)
        if ahead:
            mx, my = self._glide(d, x, y, reach - 0.5, ahead, mx, my)
        if leg is not None and leg.via is not None:
            self.flown[d["id"]] = ((x, y), leg.via)
        return {"type": "MOVE", "drone_id": d["id"], "x": mx, "y": my, "debug_label": label}
