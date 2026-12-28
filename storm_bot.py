"""Decode the Storm controller: battery-safe, multi-order tour planner.

Each tick the bot projects wind, storms and no-fly zones forward, then plans whole
tours (load -> several drops -> hub) for every drone that can still change its mind.
A tour is only allowed if its predicted battery use, plus a margin, still ends at a
hub. Flights skirt storms and no-fly zones when that is cheaper than crossing them.
Tours are compared in scenario points, minus the price of the drone time and
energy they use, and handed out best-first so drones never chase the same order.
"""

from __future__ import annotations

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
    "beam": 6,
    "pool": 12,
    "max_stops": 4,
    "effort": 400_000,  # simulation steps per game before searching gets cheaper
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
    recon_zone: dict | None = None  # recon zone to sweep before returning to hub
    relay_hub: dict | None = None  # destination hub for bulk UNLOAD relay shuttle
    pitstop_hub: dict | None = None  # intermediate hub for mid-trip CHARGE with cargo


def _inside(x: float, y: float, circles: list) -> bool:
    for cx, cy, r in circles:
        dx = x - cx
        dy = y - cy
        if dx * dx + dy * dy <= r * r:
            return True
    return False


def _touches(x1: float, y1: float, x2: float, y2: float, circles: list, pad: float = 0.0) -> bool:
    """Exact squared-distance segment-circle test with optional padding."""
    if not circles:
        return False
    dx = x2 - x1
    dy = y2 - y1
    seg_sq = dx * dx + dy * dy
    if seg_sq <= 1e-12:
        for cx, cy, r in circles:
            rp = r + pad + 1e-7
            ex = cx - x1
            ey = cy - y1
            if ex * ex + ey * ey <= rp * rp:
                return True
        return False
    inv_seg = 1.0 / seg_sq
    for cx, cy, r in circles:
        rp = r + pad + 1e-7
        t = ((cx - x1) * dx + (cy - y1) * dy) * inv_seg
        if t <= 0.0:
            ex = cx - x1
            ey = cy - y1
        elif t >= 1.0:
            ex = cx - x2
            ey = cy - y2
        else:
            ex = cx - (x1 + t * dx)
            ey = cy - (y1 + t * dy)
        if ex * ex + ey * ey <= rp * rp:
            return True
    return False


class Forecast:
    """Wind, storms and no-fly zones for the coming ticks, plus exact flight physics."""

    def __init__(self, state: dict, detours: bool = True, surge_starts: dict[str, int] | None = None) -> None:
        self.detours = detours  # False: only plan detours for flights starting right now
        self.steps = 0  # simulation effort, a deterministic stand-in for CPU time
        self.tick = tick = state["tick"]
        self.nfzs = [(z["x"], z["y"], z["radius"], z["start_tick"], z["end_tick"]) for z in state["no_fly_zones"]]
        changes = {w["tick"]: (w["vx"], w["vy"]) for w in state["wind_forecast"]}
        wind = (state["wind"]["vx"], state["wind"]["vy"])
        s_starts = surge_starts or {}
        storms = []
        for s in state["storms"]:
            sid = s["id"]
            br = s.get("base_radius", s["radius"])
            tr = s.get("target_radius", s["radius"])
            st = s.get("surge_status", "CALM")
            st_tick = s_starts.get(sid, tick) if st == "WARNING" else (tick if st == "SURGE" else 9999)
            storms.append([s["x"], s["y"], s["vx"], s["vy"], s["radius"], br, tr, st, st_tick])
        self.drift: list[tuple[float, float]] = []
        self.storms: list[list[tuple[float, float, float]]] = []
        max_sv = 0.0
        max_rgrow = 0.0
        for k in range(MAX_LEG_TICKS + 1):
            t_cur = tick + k
            if k:
                wind = changes.get(t_cur, wind)
                for s in storms:
                    step_x = s[2] + STORM_WIND_COUPLING * wind[0]
                    step_y = s[3] + STORM_WIND_COUPLING * wind[1]
                    sv = math.hypot(step_x, step_y)
                    if sv > max_sv:
                        max_sv = sv
                    for axis in (0, 1):
                        p = s[axis] + s[axis + 2] + STORM_WIND_COUPLING * wind[axis]
                        if p < 0.0:
                            p, s[axis + 2] = -p, abs(s[axis + 2])
                        elif p > 1000.0:
                            p, s[axis + 2] = 2000.0 - p, -abs(s[axis + 2])
                        s[axis] = p
            self.drift.append((WIND_DRIFT_FACTOR * wind[0], WIND_DRIFT_FACTOR * wind[1]))
            s_slice = []
            for s in storms:
                st = s[7]
                if st == "CALM":
                    rad = s[4]
                elif st == "WARNING":
                    if t_cur < s[8]:
                        rad = s[5]
                    else:
                        ramp = min(1.0, (t_cur - s[8]) / 5.0)
                        rad = s[5] + (s[6] - s[5]) * ramp
                        rg = (s[6] - s[5]) / 5.0
                        if rg > max_rgrow:
                            max_rgrow = rg
                else:
                    rad = max(s[4], s[6])
                s_slice.append((s[0], s[1], rad))
            self.storms.append(s_slice)
        self.storm_pad_rate = max(max_sv, 5.5 if storms else 0.0) + max_rgrow
        self.gust = max(math.hypot(*w) for w in self.drift)
        self.left = state["max_ticks"] - tick
        self.steady = [1] * (MAX_LEG_TICKS + 1)  # ticks the wind stays unchanged from k
        for k in range(MAX_LEG_TICKS - 1, -1, -1):
            if self.drift[k + 1] == self.drift[k]:
                self.steady[k] = self.steady[k + 1] + 1
        self.zones = [[z[:3] for z in self.nfzs if z[3] <= tick + k <= z[4]] for k in range(MAX_LEG_TICKS + 1)]
        self._cache: dict[tuple, Leg | None] = {}
        self._vmax_fast = {c: DRONE_SPECS[c]["max_speed"] + self.gust for c in DRONE_SPECS}
        self._base_drain = {c: DRONE_SPECS[c]["base_drain"] for c in DRONE_SPECS}

    def lb_leg(self, cls: str, x: float, y: float, tx: float, ty: float, reach: float) -> tuple[int, float]:
        """Fast O(1) optimistic lower bound on (ticks, empty_energy) to reach within `reach`."""
        d = math.hypot(tx - x, ty - y) - reach
        if d <= 0.01:
            return 0, 0.0
        t_lb = math.ceil(d / self._vmax_fast[cls])
        return t_lb, t_lb * self._base_drain[cls] + DIST_DRAIN_COEFF * d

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
            payload: float = 0.0, allow_detour: bool = True) -> Leg | None:
        """Predict the flight to within `reach` of (tx, ty), starting k ticks from now."""
        if k == 0:
            key = (cls, x, y, 0, tx, ty, reach, allow_detour)
        else:
            key = (cls, int(x * 0.5), int(y * 0.5), k // 2 if self.steady[min(k, MAX_LEG_TICKS)] >= 6 else k,
                   int(tx * 0.5), int(ty * 0.5), reach, allow_detour)
        if key in self._cache:
            leg = self._cache[key]
        else:
            leg = self._cache[key] = self._route(cls, x, y, k, tx, ty, reach, allow_detour=allow_detour)
        if leg is None or not payload:
            return leg
        return leg._replace(energy=leg.energy + WEIGHT_DRAIN_COEFF * payload * leg.load_ticks)

    def _waypoint_candidates(self, x: float, y: float, k: int, tx: float, ty: float, span_ticks: int) -> list[tuple[float, float]]:
        dist = math.hypot(tx - x, ty - y)
        if dist < 1e-6:
            return []
        ux, uy = (tx - x) / dist, (ty - y) / dist
        t0, t1 = self.tick + k, self.tick + k + span_ticks
        circles = [(zx, zy, r) for zx, zy, r, a, b in self.nfzs if a <= t1 and b >= t0]
        circles += self.storms[min(MAX_LEG_TICKS, k + span_ticks // 2)]
        out: list[tuple[float, float]] = []
        for cx, cy, r in circles:
            along = (cx - x) * ux + (cy - y) * uy
            aside = (cy - y) * ux - (cx - x) * uy
            if not -r < along < dist + r or abs(aside) > r + 45.0:
                continue
            for side in ((-1.0, 1.0) if aside > 0.0 else (1.0, -1.0)):
                for gap in (1.12 * r + 10.0, 1.4 * r + 15.0):
                    wx, wy = cx - side * gap * uy, cy + side * gap * ux
                    if 0.0 <= wx <= 1000.0 and 0.0 <= wy <= 1000.0:
                        out.append((wx, wy))
        return out

    def _route(self, cls, x, y, k, tx, ty, reach, depth: int = 0, allow_detour: bool = True) -> Leg | None:
        """Straight flight, or shortest 1- or 2-waypoint detour around storms and no-fly zones."""
        best = self._simulate(cls, x, y, k, tx, ty, reach)
        if best is None or (best.hits == 0 and best.load_ticks == best.ticks):
            return best
        if not allow_detour:
            return best
        if k > 0 and (not self.detours or self.steps > 4000) and best.hits == 0:
            return best
        if k > 0 and self.steps > 8000:
            return best

        def cost(leg: Leg) -> float:
            return leg.ticks + leg.energy / CHARGE_RATE_PER_TICK + 40.0 * leg.hits

        spec = DRONE_SPECS[cls]
        fastest = spec["max_speed"] + self.gust
        per_unit = (1.0 + spec["base_drain"] / CHARGE_RATE_PER_TICK) / fastest + DIST_DRAIN_COEFF / CHARGE_RATE_PER_TICK
        best_cost = cost(best)
        clean_firsts: list[tuple[float, Leg, tuple[float, float]]] = []
        for wx, wy in self._waypoint_candidates(x, y, k, tx, ty, best.ticks):
            rest = max(0.0, math.hypot(tx - wx, ty - wy) - reach - WAYPOINT_REACH) * per_unit
            first = max(0.0, math.hypot(wx - x, wy - y) - WAYPOINT_REACH) * per_unit
            if first + rest >= best_cost:
                continue
            one = self._simulate(cls, x, y, k, wx, wy, WAYPOINT_REACH)
            if one is None or one.ticks == 0 or cost(one) + rest >= best_cost:
                continue
            two = self._simulate(cls, one.x, one.y, k + one.ticks, tx, ty, reach)
            if two is None:
                continue
            leg = Leg(one.ticks + two.ticks, one.energy + two.energy, one.load_ticks + two.load_ticks,
                      two.x, two.y, one.hits + two.hits, (wx, wy))
            c_leg = cost(leg)
            if c_leg < best_cost - 1e-9:
                best = leg
                best_cost = c_leg
            if depth == 0 and k == 0 and one.hits == 0 and one.load_ticks == one.ticks and (
                    two.hits > 0 or two.load_ticks > two.ticks):
                clean_firsts.append((cost(one) + rest, one, (wx, wy)))
            if leg.hits == 0 and leg.load_ticks == leg.ticks:
                break

        # If a single waypoint still clips a second obstacle (2+ hazards), try 2-waypoint routing on immediate legs.
        if (depth == 0 and k == 0 and len(self.nfzs) + len(self.storms[0]) >= 2
                and (best.hits > 0 or best.load_ticks > best.ticks + 0.5) and clean_firsts):
            clean_firsts.sort(key=lambda item: item[0])
            for lb_c, one, wp1 in clean_firsts[:3]:
                if lb_c >= best_cost:
                    break
                two = self._route(cls, one.x, one.y, k + one.ticks, tx, ty, reach, depth=1)
                if two is None:
                    continue
                leg = Leg(one.ticks + two.ticks, one.energy + two.energy, one.load_ticks + two.load_ticks,
                          two.x, two.y, one.hits + two.hits, wp1)
                c_leg = cost(leg)
                if c_leg < best_cost - 1e-9:
                    best = leg
                    best_cost = c_leg
                if leg.hits == 0 and leg.load_ticks == leg.ticks:
                    break
        return best

    def _simulate(self, cls, x, y, k, tx, ty, reach) -> Leg | None:
        """Copy of the engine's MOVE physics; None if the drone cannot arrive before the game ends."""
        spec = DRONE_SPECS[cls]
        base, vmax = spec["base_drain"], spec["max_speed"]
        energy = load_ticks = 0.0
        hits = n = 0
        limit = min(MAX_LEG_TICKS, self.left) - k
        drift = self.drift
        steady = self.steady
        storms = self.storms
        zones = self.zones
        while True:
            dx = tx - x
            dy = ty - y
            dist = math.hypot(dx, dy)
            if dist <= reach - 0.01:
                return Leg(n, energy, load_ticks, x, y, hits)
            if n >= limit:
                return None
            i = k + n
            self.steps += 1
            wx, wy = drift[i]

            # Away from hazards the drone tracks a straight line: jump as many clear ticks as possible.
            ux, uy = dx / dist, dy / dist
            need = dist - reach + 1.0
            cross = wx * uy - wy * ux
            rad_sq = vmax * vmax - cross * cross
            ground = wx * ux + wy * uy + (math.sqrt(rad_sq) if rad_sq > 0.0 else 0.0)
            if ground > 3.0:
                rem = limit - n
                jump = min(steady[i], rem, math.ceil(need / ground))
                if self.storms[i]:
                    jump = min(jump, 16)
                jumped = False
                while jump >= 2:
                    go = min(need, jump * ground)
                    nx, ny = x + go * ux, y + go * uy
                    if 0.0 <= nx <= 1000.0 and 0.0 <= ny <= 1000.0 and self._clear(x, y, nx, ny, i, jump):
                        energy += jump * base + DIST_DRAIN_COEFF * go
                        load_ticks += jump
                        n += jump
                        x, y = nx, ny
                        jumped = True
                        break
                    jump >>= 1
                if jumped:
                    continue

            speed = self._speed(cls, x, y, i)
            ax, ay = self._aim(speed, x, y, i, tx, ty, reach)
            span = math.hypot(ax - x, ay - y)
            f = min(1.0, speed / span) if span > 1e-6 else 0.0
            nx = min(1000.0, max(0.0, x + f * (ax - x) + wx))
            ny = min(1000.0, max(0.0, y + f * (ay - y) + wy))
            mult = STORM_BATTERY_MULT if _touches(x, y, nx, ny, storms[i]) else 1.0
            energy += (base + DIST_DRAIN_COEFF * math.hypot(nx - x, ny - y)) * mult
            load_ticks += mult
            if zones[i] and _touches(x, y, nx, ny, zones[i]):
                energy += NFZ_EXTRA_DRAIN
                hits += 1
            x, y = nx, ny
            n += 1

    def _clear(self, x, y, nx, ny, i, ticks) -> bool:
        """True if no storm or active no-fly zone can touch this stretch while it is flown."""
        if self.storms[i]:
            mid = min(MAX_LEG_TICKS, i + ticks // 2)
            pad = self.storm_pad_rate * (ticks * 0.5 + 1.0) + 1.5
            if _touches(x, y, nx, ny, self.storms[mid], pad):
                return False
        if not self.nfzs:
            return True
        t_start = self.tick + i
        t_end = t_start + ticks - 1
        active = [z[:3] for z in self.nfzs if z[3] <= t_end and z[4] >= t_start]
        return not (active and _touches(x, y, nx, ny, active, 1.0))


class SkyFleetController:
    def select_fleet(self, config: dict) -> list[dict] | None:
        """Draft a balanced fleet ordered HEAVY -> RUNNER -> SCOUT for same-tick relays."""
        budget = int(config["fleet_budget"])
        hubs = list(config["hubs"])
        if not hubs:
            return None
        size = int(config["max_fleet_size"])
        cost = {c: int(s["cost"]) for c, s in config["drone_specs"].items()}
        min_cost = min(cost.values())
        total_pads = sum(max(1, int(h.get("charge_pads", 1))) for h in hubs)
        recons = list(config.get("initial_recon_zones", []))
        early_dark = {
            b["hub_id"]
            for b in config.get("initial_hub_blackouts", [])
            if int(b.get("start_tick", 999)) <= 35
        }

        h_tgt = 0 if budget < 320 else (1 if budget < 1150 else 2)
        tight_pads = total_pads <= len(hubs) + 1
        s_base = 2 if not recons else max(2, min(3, len(recons) + 1))

        best = None
        for h in range(min(size, budget // cost["HEAVY"]) + 1):
            rem_h = budget - h * cost["HEAVY"]
            for r in range(min(size - h, rem_h // cost["RUNNER"]) + 1):
                rem_r = rem_h - r * cost["RUNNER"]
                s = min(size - h - r, rem_r // cost["SCOUT"])
                n = h + r + s
                spent = h * cost["HEAVY"] + r * cost["RUNNER"] + s * cost["SCOUT"]
                if n < 1 or spent > budget:
                    continue
                if n < size and budget - spent >= min_cost:
                    continue
                s_tgt = min(s_base, max(1 if budget >= 250 else 0, round(0.28 * n)))
                if tight_pads and budget >= 800:
                    s_tgt = min(s_tgt, 2)
                if recons and budget >= 400:
                    s_tgt = max(s_tgt, min(3, len(recons) + 1))
                fit = (
                    48.0 * n
                    + 0.4 * spent
                    + 18.0 * r
                    - 160.0 * abs(h - h_tgt)
                    - 25.0 * abs(s - s_tgt)
                    - (100.0 if s == 0 and budget >= 250 else 0.0)
                )
                key = (fit, n, r, -abs(h - h_tgt))
                if best is None or key > best[0]:
                    best = (key, (h, r, s))
        if best is None:
            return None

        h_cnt, r_cnt, s_cnt = best[1]
        hub_weight = {
            h["id"]: max(1, int(h.get("charge_pads", 1))) * (0.6 if h["id"] in early_dark else 1.0)
            for h in hubs
        }
        placed = {h["id"]: 0 for h in hubs}

        def pick_hub(used_for_class: set[str] | None = None) -> str:
            cands = hubs
            if used_for_class is not None:
                fresh = [hb for hb in hubs if hb["id"] not in used_for_class]
                if fresh:
                    cands = fresh
            chosen = min(
                cands,
                key=lambda hb: (placed[hb["id"]] / hub_weight[hb["id"]], -hub_weight[hb["id"]], hb["id"]),
            )
            placed[chosen["id"]] += 1
            return chosen["id"]

        draft: list[dict[str, str]] = []
        # 1. Place HEAVY drones first (execution order allows 0-tick UNLOAD -> LOAD handoffs).
        heavy_hubs: set[str] = set()
        for _ in range(h_cnt):
            hid = pick_hub(heavy_hubs)
            heavy_hubs.add(hid)
            draft.append({"drone_class": "HEAVY", "home_hub": hid})

        # Reserve Scout slots near recon zones, then fill Runners and Scouts cleanly in order.
        scout_hubs: list[str] = []
        for rz in sorted(recons, key=lambda z: (int(z.get("active_tick", 0)), str(z.get("id", "")))):
            if len(scout_hubs) >= s_cnt:
                break
            near = min(
                hubs,
                key=lambda hb: (math.hypot(hb["x"] - rz["x"], hb["y"] - rz["y"]), hb["id"]),
            )
            placed[near["id"]] += 1
            scout_hubs.append(near["id"])

        for _ in range(r_cnt):
            draft.append({"drone_class": "RUNNER", "home_hub": pick_hub()})

        for hid in scout_hubs:
            draft.append({"drone_class": "SCOUT", "home_hub": hid})
        for _ in range(s_cnt - len(scout_hubs)):
            draft.append({"drone_class": "SCOUT", "home_hub": pick_hub()})

        return draft

    def __init__(self, config: dict) -> None:
        self.p = dict(PARAMS)
        self.max_ticks = int(config["max_ticks"])
        self.seen: dict[str, float] = {}
        self._surge_starts: dict[str, int] = {}
        self.recon_init: dict[str, dict] = {
            rz["id"]: dict(rz) for rz in config.get("initial_recon_zones", [])
        }
        self.recon_scanned: set[str] = set()
        self.relay_plan: dict[str, tuple[str, set[str]]] = {}
        self.pitstop_plan: dict[str, str] = {}
        self.work_done: float = 0.0
        self.bat_used: float = 0.0
        self._prev_bat: dict[str, float] = {}
        self._prev_cargo: dict[str, list[str]] = {}
        self._known_orders: dict[str, dict] = {}
        self.effort = 0

    # ---- scoring -------------------------------------------------------------

    def _observe(self, state: dict) -> None:
        self.tick = state["tick"]
        self.left = self.max_ticks - self.tick
        self.hubs = state["hubs"]
        self.hub_xy = {h["id"]: (h["x"], h["y"]) for h in self.hubs}
        self.hub_by_id = {h["id"]: h for h in self.hubs}

        # Track live cumulative battery used & useful work delivered for exact marginal efficiency derivatives.
        cur_order_ids = {o["id"] for o in state["orders"]}
        for o in state["orders"]:
            self._known_orders[o["id"]] = o
            self.seen.setdefault(o["id"], o["base_reward"] * PRIORITY_WEIGHT[o["priority"]])
        for d in state["drones"]:
            did = d["id"]
            if did in self._prev_bat:
                diff = self._prev_bat[did] - d["battery"]
                if diff > 0.0:
                    self.bat_used += diff
                if not d["crashed"]:
                    cur_c = set(d["cargo"])
                    for oid in self._prev_cargo.get(did, ()):
                        if oid not in cur_c and oid not in cur_order_ids:
                            ko = self._known_orders.get(oid)
                            if ko is not None and self.tick - 1 <= ko["expire_tick"]:
                                hx, hy = self.hub_xy[ko["origin_hub_id"]]
                                self.work_done += (ko["weight"] + WORK_WEIGHT_FLOOR) * math.hypot(
                                    ko["x"] - hx, ko["y"] - hy
                                )
            self._prev_bat[did] = d["battery"]
            self._prev_cargo[did] = list(d["cargo"])

        for s in state["storms"]:
            sid = s["id"]
            st = s.get("surge_status", "CALM")
            if st == "CALM":
                self._surge_starts.pop(sid, None)
            elif st == "WARNING":
                if sid not in self._surge_starts:
                    self._surge_starts[sid] = 5 if self.tick == 0 else self.tick + 10
            else:
                self._surge_starts[sid] = min(self._surge_starts.get(sid, self.tick), self.tick)
        # Pace the search so that no map, however stormy, can run into the CPU limit.
        self.thrifty = self.effort > self.p["effort"] * (self.tick + 30) / self.max_ticks
        self.fc = Forecast(state, detours=not self.thrifty, surge_starts=self._surge_starts)

        # Order -> nearest-hub optimistic distance for O(1) tour pruning.
        self.order_home_d = {
            o["id"]: min(max(0.0, math.hypot(o["x"] - h["x"], o["y"] - h["y"]) - HUB_DOCK_RADIUS) for h in self.hubs)
            for o in state["orders"]
        }

        # Track active and soon-to-activate unscanned recon zones.
        active_ids = {z["id"] for z in state.get("recon_zones", [])}
        for zid, rz in self.recon_init.items():
            if rz["active_tick"] <= self.tick <= rz["expire_tick"] and zid not in active_ids:
                self.recon_scanned.add(zid)
        self.target_recons: list[dict] = []
        if self.left > 22:
            seen_rz: set[str] = set()
            for rz in state.get("recon_zones", []):
                if not rz.get("scanned", False) and rz["expire_tick"] >= self.tick + 3:
                    self.target_recons.append(rz)
                    seen_rz.add(rz["id"])
            for zid, rz in self.recon_init.items():
                if zid not in seen_rz and zid not in self.recon_scanned:
                    if 0 < rz["active_tick"] - self.tick <= 12 and rz["expire_tick"] >= self.tick + 3:
                        self.target_recons.append(rz)

        # Stable reward scaling + gently bounded live marginal efficiency pricing.
        self.mean_order_val = (sum(self.seen.values()) + 20 * 260.0) / (len(self.seen) + 20)
        self.scale = 1.0 / (self.mean_order_val * 160.0)

        w_tot = self.work_done + 55000.0
        b_tot = self.bat_used + 1300.0
        denom = (w_tot + 32.0 * b_tot) ** 2
        raw_w = 175.0 * 32.0 * b_tot / denom
        raw_e = 175.0 * 32.0 * w_tot / denom
        # Blend gently around calibrated baseline so energy pricing never chokes high-value deliveries.
        self.work_price = 0.5 * self.p["work_price"] + 0.5 * min(0.00035, raw_w)
        self.energy_price = 0.7 * self.p["energy_price"] + 0.3 * min(0.012, raw_e)

        self.has_live_scout = any(not d["crashed"] and d["drone_class"] == "SCOUT" for d in state["drones"])
        self.has_live_fast = any(
            not d["crashed"] and d["drone_class"] in ("SCOUT", "RUNNER") for d in state["drones"]
        )

    def _is_relay_hop(self, h_src: dict, h_dst: dict, o: dict) -> bool:
        """Strictly monotonic bridge-hub check (prevents relay ping-pong)."""
        d_src = math.hypot(o["x"] - h_src["x"], o["y"] - h_src["y"])
        if d_src < 360.0:
            return False
        d_dst = math.hypot(o["x"] - h_dst["x"], o["y"] - h_dst["y"])
        if d_dst >= d_src - 130.0:
            return False
        d_hop = math.hypot(h_dst["x"] - h_src["x"], h_dst["y"] - h_src["y"])
        return d_hop + d_dst <= d_src * 1.42

    def _best_relay_job(self, d: dict, dock: dict, pool: list[dict],
                        k0: int = 0, battery: float | None = None,
                        sx: float | None = None, sy: float | None = None) -> Tour | None:
        """Pack relay-friendly orders into a shuttle batch to UNLOAD at a closer bridge hub."""
        if len(self.hubs) < 2 or not pool or not self.has_live_fast:
            return None
        cls, cap = d["drone_class"], d["max_payload"] + 1e-6
        if cls == "SCOUT":
            return None
        bat = d["battery"] if battery is None else battery
        x0 = d["x"] if sx is None else sx
        y0 = d["y"] if sy is None else sy
        best: Tour | None = None
        for h_dst in self.hubs:
            if h_dst["id"] == dock["id"]:
                continue
            leg = self.fc.fly(cls, x0, y0, k0 + 1, h_dst["x"], h_dst["y"], HUB_DOCK_RADIUS)
            if leg is None or k0 + 1 + leg.ticks >= self.left:
                continue
            cands = []
            for o in pool:
                # Hand off <=7.5kg orders to fast Scouts/Runners at bridge hub.
                if o["weight"] > min(7.5, cap) or not self._is_relay_hop(dock, h_dst, o):
                    continue
                d_dst = math.hypot(o["x"] - h_dst["x"], o["y"] - h_dst["y"])
                spd = 36.0 if (o["weight"] <= 4.0 and self.has_live_scout) else 28.0
                est_deliv = math.ceil(max(0.0, d_dst - DELIVERY_RADIUS) / spd) + 5
                arr_drop = k0 + 1 + leg.ticks + est_deliv
                if self.tick + arr_drop > o["deadline_tick"] + 6 or self.tick + arr_drop >= self.max_ticks:
                    continue
                v_down = self._value(o, arr_drop, k0)
                if v_down > 0.0:
                    cands.append((-v_down / (o["weight"] + 1.2), o["id"], o, v_down, d_dst, est_deliv))
            if not cands:
                continue
            cands.sort()
            batch: list[dict] = []
            batch_w = 0.0
            batch_val = 0.0
            down_cost = 0.0
            for _, _, o, v_down, d_dst, est_deliv in cands:
                if batch_w + o["weight"] > cap:
                    continue
                new_w = batch_w + o["weight"]
                used = leg.energy + WEIGHT_DRAIN_COEFF * new_w * leg.load_ticks
                need = used + self._reserve(used, 1 + leg.ticks)
                if need > d["max_battery"]:
                    continue
                batch.append(o)
                batch_w = new_w
                batch_val += v_down
                # Include outbound + return trip estimate at h_dst so direct trips still win when faster.
                down_cost += self.price * (est_deliv * 1.65) + self.energy_price * (d_dst * 0.11 + 6.0)
                if len(batch) >= 5:
                    break
            if len(batch) < 2:
                continue
            used = leg.energy + WEIGHT_DRAIN_COEFF * batch_w * leg.load_ticks
            need = used + self._reserve(used, 1 + leg.ticks)
            wait = 0 if need <= bat else self._wait_for(dock, k0, need - bat)
            if wait > 0:
                batch_val = 0.0
                for o in batch:
                    d_dst = math.hypot(o["x"] - h_dst["x"], o["y"] - h_dst["y"])
                    spd = 36.0 if (o["weight"] <= 4.0 and self.has_live_scout) else 28.0
                    est_deliv = math.ceil(max(0.0, d_dst - DELIVERY_RADIUS) / spd) + 5
                    if self.tick + k0 + wait + 1 + leg.ticks + est_deliv <= o["expire_tick"]:
                        batch_val += self._value(o, k0 + wait + 1 + leg.ticks + est_deliv, k0 + wait)
            if len(batch) >= 2:
                down_cost *= 0.72
            end_k = k0 + wait + 2 + leg.ticks
            busy = min(end_k - k0, max(0, self.left - k0)) + used / CHARGE_RATE_PER_TICK * min(1.0, max(0, self.left - end_k) / 30.0)
            if h_dst["blackout_end"] is not None:
                spare_b = bat + wait * CHARGE_RATE_PER_TICK - used
                dark = h_dst["blackout_end"] - self.tick + 1 - end_k
                if spare_b < 0.45 * d["max_battery"] and end_k >= h_dst["blackout_in"] and dark > 0:
                    busy += dark * 0.7
            score = (batch_val - down_cost - self.price * busy - self.energy_price * used
                     - NFZ_HIT_POINTS * leg.hits)
            if end_k < self.left - 12:
                score += self.pull[h_dst["id"]]
            if best is None or score > best.score:
                best = Tour(score, tuple(batch), h_dst, wait, relay_hub=h_dst)
        return best if best is not None and best.score > 0.0 else None

    def _best_pitstop_job(self, d: dict, dock: dict, pool: list[dict],
                          k0: int = 0, battery: float | None = None,
                          sx: float | None = None, sy: float | None = None) -> Tour | None:
        """Load long-range cargo, fly to an intermediate hub to CHARGE, then deliver from there."""
        if len(self.hubs) < 2 or not pool:
            return None
        cls, cap = d["drone_class"], d["max_payload"] + 1e-6
        if cls == "SCOUT":
            return None
        bat = d["battery"] if battery is None else battery
        x0 = d["x"] if sx is None else sx
        y0 = d["y"] if sy is None else sy
        best: Tour | None = None
        for h_mid in self.hubs:
            if h_mid["id"] == dock["id"]:
                continue
            leg1 = self.fc.fly(cls, x0, y0, k0 + 1, h_mid["x"], h_mid["y"], HUB_DOCK_RADIUS)
            if leg1 is None or k0 + 1 + leg1.ticks >= self.left:
                continue
            cands = []
            for o in pool:
                if o["weight"] > cap or not self._is_relay_hop(dock, h_mid, o):
                    continue
                orig_d = math.hypot(o["x"] - dock["x"], o["y"] - dock["y"])
                if orig_d < 460.0 and o["weight"] <= 7.5:
                    continue
                d_mid = math.hypot(o["x"] - h_mid["x"], o["y"] - h_mid["y"])
                v_est = self._value(o, k0 + 1 + leg1.ticks + math.ceil(d_mid / DRONE_SPECS[cls]["max_speed"]) + 6, k0)
                if v_est > 0.0:
                    cands.append((-v_est, o["id"], o))
            cands.sort()
            for _, _, o in cands[:2]:
                e1 = leg1.energy + WEIGHT_DRAIN_COEFF * o["weight"] * leg1.load_ticks
                need1 = e1 + self._reserve(e1, 1 + leg1.ticks)
                if need1 > d["max_battery"]:
                    continue
                wait1 = 0 if need1 <= bat else self._wait_for(dock, k0, need1 - bat)
                arr_mid = k0 + wait1 + 1 + leg1.ticks
                if arr_mid >= self.left:
                    continue
                bat_at_mid = min(d["max_battery"], bat + wait1 * CHARGE_RATE_PER_TICK) - e1
                leg2 = self.fc.fly(cls, h_mid["x"], h_mid["y"], arr_mid, o["x"], o["y"], DELIVERY_RADIUS, o["weight"])
                if leg2 is None:
                    continue
                drop_k_base = arr_mid + leg2.ticks
                leg3 = self.fc.fly(cls, leg2.x, leg2.y, drop_k_base + 1, h_mid["x"], h_mid["y"], HUB_DOCK_RADIUS)
                if leg3 is None:
                    continue
                e23 = leg2.energy + DELIVER_DRAIN + leg3.energy
                need2 = e23 + self._reserve(e23, leg2.ticks + 1 + leg3.ticks)
                if need2 > d["max_battery"]:
                    continue
                wait2 = 0 if need2 <= bat_at_mid else self._wait_for(h_mid, arr_mid, need2 - bat_at_mid)
                drop_k = arr_mid + wait2 + leg2.ticks
                if self.tick + drop_k > o["expire_tick"] or self.tick + drop_k >= self.max_ticks:
                    continue
                end_k = drop_k + 1 + leg3.ticks
                if end_k > self.left:
                    continue
                val = self._value(o, drop_k, k0 + wait1)
                if val <= 0.0:
                    continue
                total_e = e1 + e23
                busy = min(end_k - k0, max(0, self.left - k0)) + total_e / CHARGE_RATE_PER_TICK * min(1.0, max(0, self.left - end_k) / 30.0)
                score = (val - self.price * busy - self.energy_price * total_e
                         - NFZ_HIT_POINTS * (leg1.hits + leg2.hits + leg3.hits))
                if end_k < self.left - 12:
                    score += self.pull[h_mid["id"]]
                if best is None or score > best.score:
                    best = Tour(score, (o,), h_mid, wait1, pitstop_hub=h_mid)
        return best if best is not None and best.score > 0.0 else None

    def _recon_value(self, rz: dict) -> float:
        n_hid = max(1, int(rz.get("hidden_order_count", 6)))
        # Hidden orders are disproportionately CRITICAL/URGENT; unlocking them early boosts Val + SLA + Early.
        return n_hid * 0.65 * 700.0 * (self.mean_order_val * 1.45) * self.scale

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
        work = (o["weight"] + WORK_WEIGHT_FLOOR) * math.hypot(o["x"] - hx, o["y"] - hy) * self.work_price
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
                   pool: list[dict], dock: dict | None, beam: int, slack: float = 1.0,
                   max_stops: int | None = None) -> Tour | None:
        """Beam search over delivery sequences; every kept tour can get home on its battery."""
        p, cls, cap = self.p, d["drone_class"], d["max_payload"] + 1e-6
        bat_cap = d["max_battery"] if dock is not None else battery
        base_load = sum(o["weight"] for o in carried)
        options = [(o, 0.0) for o in carried]
        if pool:
            # Class specialization: when a Heavy is at a hub with both heavy (>7.5kg) orders and a free Scout,
            # reserve <=4kg perishable orders for the fast Scout so both dispatch in parallel.
            reserve_light_for_scout = (
                dock is not None and k0 == 0 and cls == "HEAVY"
                and self.hub_free_scouts.get(dock["id"], 0) > 0
                and any(o["weight"] > 7.5 for o in pool)
            )
            pre = []
            vmax_f = self.fc._vmax_fast[cls]
            base_d = self.fc._base_drain[cls]
            for o in pool:
                if base_load + o["weight"] > cap:
                    continue
                if reserve_light_for_scout and o["weight"] <= 4.0 and o["perishable"]:
                    continue
                t_lb, e_lb = self.fc.lb_leg(cls, x, y, o["x"], o["y"], DELIVERY_RADIUS)
                if k0 + 1 + t_lb >= self.left or self.tick + k0 + 1 + t_lb > o["expire_tick"]:
                    continue
                hd = self.order_home_d.get(o["id"], 0.0)
                ht_lb = math.ceil(hd / vmax_f) if hd > 0.01 else 0
                he_lb = ht_lb * base_d + DIST_DRAIN_COEFF * hd
                if self.left - (k0 + 1 + t_lb) > 40:
                    if e_lb + he_lb + WEIGHT_DRAIN_COEFF * (base_load + o["weight"]) * t_lb + p["margin"] > bat_cap:
                        continue
                v_lb = self._value(o, k0 + 1 + t_lb, k0)
                if v_lb > 0.0:
                    pre.append((-v_lb / (t_lb + 3), o["id"], o))
            pre.sort()
            # Sector-clustered pool: preserve top-10 individual orders + up to 2 tight spatial neighbors.
            chosen: list[dict] = []
            chosen_ids: set[str] = set()
            seed_cap = max(8, p["pool"] - 2)
            for _, oid, o in pre[:seed_cap]:
                chosen.append(o)
                chosen_ids.add(oid)
            if len(pre) > seed_cap and len(chosen) < p["pool"]:
                rem_cands = [o for _, oid, o in pre[seed_cap:] if oid not in chosen_ids]
                for seed in chosen[:3]:
                    if len(chosen) >= p["pool"]:
                        break
                    if base_load + seed["weight"] >= cap - 1.0:
                        continue
                    nbs = sorted(
                        (
                            (math.hypot(nb["x"] - seed["x"], nb["y"] - seed["y"]), nb["id"], nb)
                            for nb in rem_cands
                            if nb["id"] not in chosen_ids and base_load + seed["weight"] + nb["weight"] <= cap
                        ),
                        key=lambda item: (item[0], item[1]),
                    )
                    for dist_nb, nb_id, nb in nbs[:2]:
                        if dist_nb <= 240.0 and len(chosen) < p["pool"]:
                            chosen.append(nb)
                            chosen_ids.add(nb_id)
            for _, oid, o in pre[seed_cap:]:
                if len(chosen) >= p["pool"]:
                    break
                if oid not in chosen_ids:
                    chosen.append(o)
                    chosen_ids.add(oid)
            options += [(o, o["weight"]) for o in chosen]

        # (score, stops, delivery ticks, x, y, k, energy, load_ticks, payload, undelivered, hits)
        start = (0.0, (), (), x, y, k0, 0.0, 0.0, base_load, base_load, 0)
        best = self._finish(d, start, battery, dock, k0, slack)
        frontier = [start]
        limit_stops = p["max_stops"] if max_stops is None else max_stops
        vmax_f = self.fc._vmax_fast[cls]
        base_d = self.fc._base_drain[cls]
        for _ in range(limit_stops):
            children = []
            for node in frontier:
                _, stops, ticks, nx, ny, k, energy, lt, load, left, hits = node
                for o, extra in options:
                    if load + extra > cap or any(o is s for s in stops):
                        continue
                    k1 = k + 1 if extra and load == base_load else k  # LOAD takes one tick
                    t_lb, e_lb = self.fc.lb_leg(cls, nx, ny, o["x"], o["y"], DELIVERY_RADIUS)
                    if k1 + t_lb >= self.left or self.tick + k1 + t_lb > o["expire_tick"]:
                        continue
                    e_next_lb = energy + e_lb + DELIVER_DRAIN + WEIGHT_DRAIN_COEFF * o["weight"] * (lt + t_lb)
                    if self.left - (k1 + t_lb + 1) > 40:
                        hd = self.order_home_d.get(o["id"], 0.0)
                        ht_lb = math.ceil(hd / vmax_f) if hd > 0.01 else 0
                        e_next_lb += ht_lb * base_d + DIST_DRAIN_COEFF * hd
                    if e_next_lb + slack * p["margin"] > bat_cap:
                        continue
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
        cls = d["drone_class"]
        bat_cap = d["max_battery"] if dock is not None else battery
        _, stops, ticks, x, y, k, energy, lt, _, left, hits = node
        val_now = sum(self._value(o, t, k0) for o, t in zip(stops, ticks)) if stops else 0.0
        best: Tour | None = None

        def eval_end(hub: dict | None, leg: Leg) -> None:
            nonlocal best
            used = energy + leg.energy + WEIGHT_DRAIN_COEFF * left * (lt + leg.load_ticks)
            if hub is None:
                used_safe = used + spare * HOVER_DRAIN * STORM_BATTERY_MULT
                used_score = used + spare * HOVER_DRAIN * self.fc.storm_mult(x, y, k)
            else:
                used_safe = used
                used_score = used
            end = k + leg.ticks
            need = used_safe + slack * self._reserve(used_safe, end - k0)
            wait = 0
            if need > battery:
                if dock is None or need > d["max_battery"]:
                    return
                wait = self._wait_for(dock, k0, need - battery)
            value = val_now if wait == 0 else sum(self._value(o, t + wait, k0 + wait) for o, t in zip(stops, ticks))
            busy = min(end - k0, max(0, self.left - k0))
            busy += used_score / CHARGE_RATE_PER_TICK * min(1.0, max(0, self.left - end) / 30.0)
            if hub is not None and hub["blackout_end"] is not None:
                spare_battery = battery + wait * CHARGE_RATE_PER_TICK - used_safe
                dark = hub["blackout_end"] - self.tick + 1 - end
                if spare_battery < 0.5 * d["max_battery"] and end >= hub["blackout_in"] and dark > 0:
                    busy += dark
            score = (value - self.price * busy - self.energy_price * used_score
                     - NFZ_HIT_POINTS * (hits + leg.hits))
            if hub is not None and end < self.left - 12:
                score += self.pull[hub["id"]]
            if best is None or score > best.score:
                best = Tour(score, stops, hub, wait)

        # Near the end of the game a drone may stay airborne only when safer/cheaper than docking and NFZ-free.
        spare = max(0, self.left - k)
        if spare <= 28:
            hover_used = energy + WEIGHT_DRAIN_COEFF * left * lt + spare * HOVER_DRAIN * STORM_BATTERY_MULT
            if (hover_used + slack * self._reserve(hover_used, k - k0) <= bat_cap
                    and not any(self.fc.in_nfz(x, y, t) for t in range(min(k, MAX_LEG_TICKS), min(self.left, MAX_LEG_TICKS + 1)))):
                eval_end(None, Leg(0, 0.0, 0.0, x, y, 0))

        hub_lbs = []
        for h in self.hubs:
            t_lb, e_lb = self.fc.lb_leg(cls, x, y, h["x"], h["y"], HUB_DOCK_RADIUS)
            used_lb = energy + e_lb + WEIGHT_DRAIN_COEFF * left * (lt + t_lb)
            need_lb = used_lb + slack * self._reserve(used_lb, k + t_lb - k0)
            if need_lb <= bat_cap and k + t_lb <= self.left:
                hub_lbs.append((e_lb, t_lb, h))
        hub_lbs.sort(key=lambda item: (item[0], item[2]["id"]))

        for e_lb, t_lb, h in hub_lbs:
            if best is not None:
                used_lb = energy + e_lb + WEIGHT_DRAIN_COEFF * left * (lt + t_lb)
                end_lb = k + t_lb
                busy_lb = min(end_lb - k0, max(0, self.left - k0))
                busy_lb += used_lb / CHARGE_RATE_PER_TICK * min(1.0, max(0, self.left - end_lb) / 30.0)
                ub_score = val_now - self.price * busy_lb - self.energy_price * used_lb - NFZ_HIT_POINTS * hits
                if end_lb < self.left - 12:
                    ub_score += self.pull[h["id"]]
                if ub_score <= best.score + 1e-6:
                    continue
            leg = self.fc.fly(cls, x, y, k, h["x"], h["y"], HUB_DOCK_RADIUS)
            if leg:
                eval_end(h, leg)
        return best

    def _best_recon_job(self, d: dict, dock: dict | None, claimed_recons: set[str]) -> Tour | None:
        """Dedicated low-cost sweep to graze an unscanned recon zone's center with sensor_radius."""
        if not self.target_recons:
            return None
        cls = d["drone_class"]
        if self.has_live_scout and cls != "SCOUT":
            return None
        reach = max(10.0, float(d["sensor_radius"]) - 4.0)
        best: Tour | None = None
        for rz in self.target_recons:
            if rz["id"] in claimed_recons:
                continue
            leg1 = self.fc.fly(cls, d["x"], d["y"], 0, rz["x"], rz["y"], reach)
            if leg1 is None or leg1.ticks >= self.left:
                continue
            arr_t = self.tick + leg1.ticks
            if arr_t > rz["expire_tick"]:
                continue
            wait_act = max(0, rz["active_tick"] - arr_t)
            if wait_act > 0 and dock is None:
                continue
            val = self._recon_value(rz)
            # Pick cheapest safe return hub after grazing the recon sensor rim.
            for h in self.hubs:
                leg2 = self.fc.fly(cls, leg1.x, leg1.y, leg1.ticks + wait_act, h["x"], h["y"], HUB_DOCK_RADIUS)
                if leg2 is None:
                    continue
                used = leg1.energy + leg2.energy
                end_k = wait_act + leg1.ticks + leg2.ticks
                if end_k > self.left:
                    continue
                need = used + self._reserve(used, leg1.ticks + leg2.ticks)
                wait = wait_act
                if need > d["battery"]:
                    if dock is None or need > d["max_battery"]:
                        continue
                    wait = max(wait_act, self._wait_for(dock, 0, need - d["battery"]))
                if self.tick + wait + leg1.ticks > rz["expire_tick"]:
                    continue
                busy = (leg1.ticks + leg2.ticks + wait) + used / CHARGE_RATE_PER_TICK * min(
                    1.0, max(0, self.left - (wait + leg1.ticks + leg2.ticks)) / 30.0
                )
                score = (val - self.price * busy - self.energy_price * used
                         - NFZ_HIT_POINTS * (leg1.hits + leg2.hits))
                if wait + leg1.ticks + leg2.ticks < self.left - 12:
                    score += self.pull[h["id"]]
                if best is None or score > best.score:
                    best = Tour(score, (), h, wait, via=None, recon_zone=rz)
        return best if best is not None and best.score > 0.0 else None

    def _best_job(self, d: dict, dock: dict | None, carried: list[dict], pools: dict[str, list[dict]],
                  claimed_recons: set[str] | None = None) -> Tour | None:
        """Best tour from this hub, from another hub, or sweeping an active recon zone."""
        best = None
        cap = d["max_payload"] + 1e-6
        if dock is not None:
            best = self._best_tour(d, d["x"], d["y"], 0, d["battery"], carried, pools[dock["id"]], dock,
                                   3 if self.thrifty else self.p["beam"])
            if carried:
                return best
            if best is None or not best.stops or best.score < 6.0:
                rel = self._best_relay_job(d, dock, pools[dock["id"]])
                if rel is not None and (best is None or not best.stops or rel.score > best.score):
                    best = rel
                pit = self._best_pitstop_job(d, dock, pools[dock["id"]])
                if pit is not None and (best is None or not best.stops or pit.score > best.score):
                    best = pit
        if not carried and self.target_recons:
            rjob = self._best_recon_job(d, dock, claimed_recons or set())
            if rjob is not None and (best is None or (not best.stops and best.relay_hub is None) or rjob.score > best.score):
                best = rjob
        if best and (best.stops or best.recon_zone is not None) and best.wait == 0 and best.score > 4.0:
            return best
        for h in self.hubs:
            if h is dock or not any(o["weight"] <= cap for o in pools[h["id"]]):
                continue
            t_lb, e_lb = self.fc.lb_leg(d["drone_class"], d["x"], d["y"], h["x"], h["y"], HUB_DOCK_RADIUS)
            if t_lb >= self.left or d["battery"] - e_lb < self._reserve(e_lb, t_lb):
                continue
            leg = self.fc.fly(d["drone_class"], d["x"], d["y"], 0, h["x"], h["y"], HUB_DOCK_RADIUS)
            if leg is None or leg.ticks >= self.left:
                continue
            after = d["battery"] - leg.energy
            if after < self._reserve(leg.energy, leg.ticks):
                continue
            tour = self._best_tour(d, leg.x, leg.y, leg.ticks, after, [], pools[h["id"]], h, 3, max_stops=3)
            if (tour is None or not tour.stops) and not self.thrifty:
                rel_h = self._best_relay_job(d, h, pools[h["id"]], leg.ticks, after, leg.x, leg.y)
                if rel_h is not None:
                    tour = rel_h
                pit_h = self._best_pitstop_job(d, h, pools[h["id"]], leg.ticks, after, leg.x, leg.y)
                if pit_h is not None and (tour is None or not tour.stops or pit_h.score > tour.score):
                    tour = pit_h
            if tour is None or not tour.stops:
                continue
            score = (tour.score - self.price * (leg.ticks + leg.energy / CHARGE_RATE_PER_TICK)
                     - self.energy_price * leg.energy - NFZ_HIT_POINTS * leg.hits)
            if best is None or (not best.stops and best.recon_zone is None) or score > best.score:
                best = tour._replace(score=score, via=h)
        return best if best and (best.stops or best.recon_zone is not None) and best.score > 0.0 else None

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
        # Track same-tick UNLOADs with unloader draft index so only later-drafted drones may LOAD them on this tick.
        same_tick_unloaded: dict[str, list[tuple[int, dict]]] = {h["id"]: [] for h in self.hubs}
        for idx, d in enumerate(state["drones"]):
            if d["crashed"]:
                self.relay_plan.pop(d["id"], None)
                self.pitstop_plan.pop(d["id"], None)
                continue
            did = d["id"]
            carried = [orders[i] for i in d["cargo"] if i in orders]
            carried_ids = {o["id"] for o in carried}
            dock = next((h for h in self.hubs
                         if math.hypot(d["x"] - h["x"], d["y"] - h["y"]) <= HUB_DOCK_RADIUS - 0.005), None)
            # Clean stale transit plans.
            if did in self.relay_plan:
                thid, rids = self.relay_plan[did]
                rids = rids & carried_ids
                if not rids:
                    self.relay_plan.pop(did, None)
                else:
                    self.relay_plan[did] = (thid, rids)
            if did in self.pitstop_plan:
                if not carried:
                    self.pitstop_plan.pop(did, None)
                elif dock is not None and dock["id"] == self.pitstop_plan[did]:
                    self.pitstop_plan.pop(did, None)

            # Execute relay UNLOAD immediately on arrival at target hub (enables 0-tick handoff to later drones).
            if dock is not None and did in self.relay_plan and dock["id"] == self.relay_plan[did][0]:
                to_unload = [o["id"] for o in carried if o["id"] in self.relay_plan[did][1]]
                if to_unload:
                    actions.append({
                        "type": "UNLOAD", "drone_id": did, "hub_id": dock["id"],
                        "order_ids": to_unload, "debug_label": f"relay_{dock['id']}x{len(to_unload)}",
                    })
                    for oid in to_unload:
                        oc = dict(orders[oid])
                        oc["hub_id"] = dock["id"]
                        oc["status"] = "AVAILABLE"
                        oc["assigned_drone"] = None
                        same_tick_unloaded[dock["id"]].append((idx, oc))
                    self.relay_plan.pop(did, None)
                    continue

            # Continue active relay shuttle or pit-stop flight with cargo.
            if carried and did in self.relay_plan:
                th = self.hub_by_id[self.relay_plan[did][0]]
                leg = self.fc.fly(d["drone_class"], d["x"], d["y"], 0, th["x"], th["y"], HUB_DOCK_RADIUS, d["payload_weight"])
                if leg is not None and leg.energy + 0.5 * self._reserve(leg.energy, leg.ticks) <= d["battery"]:
                    actions.append(self._move(d, th["x"], th["y"], HUB_DOCK_RADIUS, f"shuttle_{th['id']}"))
                    continue
                if dock is not None and d["battery"] < d["max_battery"] and dock["power_status"] != "OUTAGE":
                    actions.append({"type": "CHARGE", "drone_id": did, "hub_id": dock["id"], "debug_label": "chg_shuttle"})
                    continue
                self.relay_plan.pop(did, None)

            if carried and did in self.pitstop_plan:
                ph = self.hub_by_id[self.pitstop_plan[did]]
                leg = self.fc.fly(d["drone_class"], d["x"], d["y"], 0, ph["x"], ph["y"], HUB_DOCK_RADIUS, d["payload_weight"])
                if leg is not None and leg.energy + 0.5 * self._reserve(leg.energy, leg.ticks) <= d["battery"]:
                    actions.append(self._move(d, ph["x"], ph["y"], HUB_DOCK_RADIUS, f"pitstop_{ph['id']}"))
                    continue
                if dock is not None and d["battery"] < d["max_battery"] and dock["power_status"] != "OUTAGE":
                    actions.append({"type": "CHARGE", "drone_id": did, "hub_id": dock["id"], "debug_label": "chg_pitstop"})
                    continue
                self.pitstop_plan.pop(did, None)

            if carried and dock is None:
                actions.append(self._continue(d, carried))
            else:
                free.append((idx, d, dock, carried))

        def pools_for(idx: int, dock: dict | None) -> dict[str, list[dict]]:
            if dock is None or not same_tick_unloaded[dock["id"]]:
                return pools
            extras = [oc for uidx, oc in same_tick_unloaded[dock["id"]] if uidx < idx]
            if not extras:
                return pools
            p2 = dict(pools)
            p2[dock["id"]] = pools[dock["id"]] + extras
            return p2

        # Count free Scouts per hub for class-affinity specialization.
        self.hub_free_scouts = {h["id"]: 0 for h in self.hubs}
        for _, d, dock, carried in free:
            if dock is not None and not carried and d["drone_class"] == "SCOUT" and d["battery"] >= 35.0:
                self.hub_free_scouts[dock["id"]] += 1

        # Hand out tours best-first; deduplicate identical idle docked drones and only re-plan conflicts.
        claimed_recons: set[str] = set()
        jobs: dict[str, Tour | None] = {}
        memo_jobs: dict[tuple, Tour | None] = {}
        for idx, d, dock, carried in free:
            has_handoff = bool(dock is not None and same_tick_unloaded[dock["id"]])
            mkey = (d["drone_class"], dock["id"], round(d["battery"], 1)) if (dock is not None and not carried and not has_handoff) else None
            if mkey is not None and mkey in memo_jobs:
                jobs[d["id"]] = memo_jobs[mkey]
            else:
                j = self._best_job(d, dock, carried, pools_for(idx, dock), claimed_recons)
                jobs[d["id"]] = j
                if mkey is not None:
                    memo_jobs[mkey] = j
        while free:
            pick = max(
                free,
                key=lambda f: (
                    jobs[f[1]["id"]].score if jobs[f[1]["id"]] else -1e9,
                    1 if f[1]["drone_class"] == "SCOUT" else 0,
                    -f[0],
                ),
            )
            free.remove(pick)
            idx, d, dock, carried = pick
            job = jobs[d["id"]]
            if dock is not None and not carried and d["drone_class"] == "SCOUT":
                self.hub_free_scouts[dock["id"]] = max(0, self.hub_free_scouts[dock["id"]] - 1)
            actions.append(self._start(d, dock, carried, job))
            if job is None:
                continue
            taken = {o["id"] for o in job.stops}
            taken_rz = job.recon_zone["id"] if job.recon_zone is not None else None
            if taken_rz is not None:
                claimed_recons.add(taken_rz)
            if taken:
                for hid in pools:
                    pools[hid] = [o for o in pools[hid] if o["id"] not in taken]
                for hid in same_tick_unloaded:
                    same_tick_unloaded[hid] = [(u, oc) for u, oc in same_tick_unloaded[hid] if oc["id"] not in taken]
            memo_re: dict[tuple, Tour | None] = {}
            for oidx, other, odock, ocarried in free:
                ojob = jobs[other["id"]]
                conflict = bool(ojob and (
                    (taken and any(o["id"] in taken for o in ojob.stops))
                    or (taken_rz is not None and ojob.recon_zone is not None and ojob.recon_zone["id"] == taken_rz)
                ))
                if conflict:
                    has_h = bool(odock is not None and same_tick_unloaded[odock["id"]])
                    mkey = (other["drone_class"], odock["id"], round(other["battery"], 1)) if (odock is not None and not ocarried and not has_h) else None
                    if mkey is not None and mkey in memo_re:
                        jobs[other["id"]] = memo_re[mkey]
                    else:
                        j = self._best_job(other, odock, ocarried, pools_for(oidx, odock), claimed_recons)
                        jobs[other["id"]] = j
                        if mkey is not None:
                            memo_re[mkey] = j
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
        """Docked, or airborne and empty: begin the chosen job, charge, or wait safely."""
        if job is not None and job.recon_zone is not None:
            if job.wait == 0:
                rz = job.recon_zone
                reach = max(10.0, float(d["sensor_radius"]) - 4.0)
                return self._move(d, rz["x"], rz["y"], reach, f"recon_{rz['id']}")
            if dock is not None and d["battery"] < d["max_battery"] and dock["power_status"] != "OUTAGE":
                return {"type": "CHARGE", "drone_id": d["id"], "hub_id": dock["id"], "debug_label": "charge_recon"}
            if dock is not None:
                return {"type": "IDLE", "drone_id": d["id"], "debug_label": "wait_recon"}
        if job is not None and job.via is not None:
            return self._move(d, job.via["x"], job.via["y"], HUB_DOCK_RADIUS, f"fetch_{job.via['id']}")
        if dock is None:
            return self._go_home(d)
        if job is not None and job.stops and job.wait == 0:
            held = {o["id"] for o in carried}
            fresh = [o["id"] for o in job.stops if o["id"] not in held]
            if fresh:
                if job.relay_hub is not None:
                    self.relay_plan[d["id"]] = (job.relay_hub["id"], set(fresh))
                    return {"type": "LOAD", "drone_id": d["id"], "hub_id": dock["id"], "order_ids": fresh,
                            "debug_label": f"rel_{job.relay_hub['id']}_x{len(fresh)}"}
                if job.pitstop_hub is not None:
                    self.pitstop_plan[d["id"]] = job.pitstop_hub["id"]
                    return {"type": "LOAD", "drone_id": d["id"], "hub_id": dock["id"], "order_ids": fresh,
                            "debug_label": f"pit_{job.pitstop_hub['id']}_x{len(fresh)}"}
                return {"type": "LOAD", "drone_id": d["id"], "hub_id": dock["id"], "order_ids": fresh,
                        "debug_label": f"load_x{len(fresh)}"}
            return self._deliver_or_move(d, job.stops[0])
        if d["battery"] < d["max_battery"] and dock["power_status"] != "OUTAGE":
            return {"type": "CHARGE", "drone_id": d["id"], "hub_id": dock["id"], "debug_label": "charge"}
        return {"type": "IDLE", "drone_id": d["id"], "debug_label": "wait"}

    def _go_home(self, d: dict) -> dict:
        """Head for the best safe hub, or hover only if safer/cheaper than docking at endgame."""
        hover_safe = (
            d["battery"] > self.left * HOVER_DRAIN * STORM_BATTERY_MULT + 1.0
            and not any(self.fc.in_nfz(d["x"], d["y"], k) for k in range(min(self.left, MAX_LEG_TICKS + 1)))
        )
        hover_cost = self.left * HOVER_DRAIN * self.fc.storm_mult(d["x"], d["y"], 0)

        best_h = None
        best_leg = None
        best_key = None
        for h in self.hubs:
            leg = self.fc.fly(d["drone_class"], d["x"], d["y"], 0, h["x"], h["y"], HUB_DOCK_RADIUS, d["payload_weight"])
            if leg is None:
                continue
            left = d["battery"] - leg.energy
            wait = self._wait_for(h, leg.ticks, d["max_battery"] - left)
            safe = 0 if left > 0.5 * self._reserve(leg.energy, leg.ticks) else (1 if left > 0.2 else 2)
            key = (safe, leg.energy if safe else leg.ticks + wait + 30 * leg.hits, h["id"])
            if best_key is None or key < best_key:
                best_key = key
                best_h = h
                best_leg = leg

        if hover_safe and (best_leg is None or best_key[0] >= 1 or (self.left <= 30 and hover_cost < best_leg.energy)):
            return {"type": "IDLE", "drone_id": d["id"], "debug_label": "hover_end"}
        if best_h is None:
            best_h = min(self.hubs, key=lambda h: math.hypot(d["x"] - h["x"], d["y"] - h["y"]))
        return self._move(d, best_h["x"], best_h["y"], HUB_DOCK_RADIUS, f"home_{best_h['id']}")

    def _deliver_or_move(self, d: dict, o: dict) -> dict:
        if math.hypot(d["x"] - o["x"], d["y"] - o["y"]) <= DELIVERY_RADIUS - 0.005:
            return {"type": "DELIVER", "drone_id": d["id"], "order_id": o["id"], "debug_label": f"drop_{o['id']}"}
        return self._move(d, o["x"], o["y"], DELIVERY_RADIUS, f"to_{o['id']}_{o['priority'][:4]}")

    def _move(self, d: dict, x: float, y: float, reach: float, label: str) -> dict:
        mx, my = self.fc.steer(d["drone_class"], d["x"], d["y"], 0, x, y, reach)
        return {"type": "MOVE", "drone_id": d["id"], "x": mx, "y": my, "debug_label": label}
