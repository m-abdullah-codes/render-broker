"""Pick GPUs and machine counts for a render job. Pure functions, no I/O.

Cost of one machine  = price/s x (paid boot + scene download + Blender load + its share of the work / speed + linger
                                  + what the provider still bills after the destroy call: Vast ~3.5 min)
                     + bandwidth fees.
Wall clock           = free waiting (image pull) + paid boot + download + load + its work / speed.

VRAM is a gate (offer.vram >= need), never a speed factor. Speed comes from the GPU chip and from
running many machines at once: with per-second billing, 10 machines x 6 min costs the same as
1 machine x 60 min, apart from each machine's fixed boot/download cost.

Modes - a speed ladder; every mode is still cost-optimised:
  cheapest  (default) lowest cost; finishes within 8 h. Preemptible machines allowed.
  medium    lowest cost that finishes within 60 min. Preemptible allowed (with a risk penalty).
  fast      lowest cost that finishes within 20 min. No preemptible machines.
  ultrafast shortest finish time within max_usd; among plans within 10% of the fastest, the cheapest.
Deadlines are configurable (RB_DEADLINE_MIN_*) or per job. Near-ties go the other way too: a plan within
0.5% (+0.5 cent) of the cheapest (3% +2 cents in the other modes) counts as the same price, and the fastest
of those wins.
Old names still work: balanced -> medium, fastest -> ultrafast.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import gpus

# name: (objective, default deadline in minutes or None, preemptible machines allowed)
MODES: dict[str, tuple[str, float | None, bool]] = {
    "cheapest": ("cost", 480, True),
    "medium": ("cost", 60, True),
    "fast": ("cost", 20, False),
    "ultrafast": ("time", None, False),
}
MODE_ALIASES = {"balanced": "medium", "standard": "medium", "normal": "medium", "fastest": "ultrafast",
                "ultra": "ultrafast", "rush": "ultrafast", "cheap": "cheapest", "economy": "cheapest"}


def normalize_mode(mode: str | None, default: str = "cheapest") -> str:
    m = (mode or default).strip().lower().replace("-", "").replace("_", "").replace(" ", "")
    m = MODE_ALIASES.get(m, m)
    if m not in MODES:
        raise ValueError(f"mode must be one of {list(MODES)} (aliases: {sorted(MODE_ALIASES)})")
    return m


@dataclass
class Offer:
    provider: str
    offer_id: str
    gpu_name: str             # name as the provider spells it (stored on the pool, used in allowed_gpus)
    vram_mb: int
    price_hr: float           # all-in $/hour for the machine
    inet_down_mbps: float = 500.0
    inet_up_mbps: float = 200.0
    bw_down_usd_per_gb: float = 0.0
    bw_up_usd_per_gb: float = 0.0
    reliability: float = 1.0
    interruptible: bool = False
    boot_unbilled_s: float = 60.0   # waiting you do not pay for (the image pull on Salad and Vast; RunPod bills it)
    boot_billed_s: float = 15.0     # container start + bootstrap you do pay for
    teardown_billed_s: float = 0.0  # still billed after the destroy call succeeds (Vast: ~210 s, measured)
    available: int = 1              # identical machines obtainable with this offer
    location: str = ""
    extra: dict = field(default_factory=dict)
    backend: str = "optix"          # optix | cuda: Salad's containers cannot load OptiX (~0.67x speed)

    @property
    def canonical(self) -> str:
        return gpus.canonical(self.gpu_name)

    @property
    def speed(self) -> float:
        return gpus.speed(self.gpu_name, self.backend)

    @property
    def cost_per_work_hr(self) -> float:
        """$ to do one RTX-5090-hour of rendering on this machine (ignoring fixed costs)."""
        return self.price_hr / self.speed if self.speed > 0 else float("inf")

    def label(self) -> str:
        tag = f" {self.extra.get('tier')}" if self.extra.get("tier") else ""
        return f"{self.provider}:{self.gpu_name}{tag} ${self.price_hr:.3f}/h"


@dataclass
class TaskEst:
    name: str
    work_s: float          # seconds of render on an RTX 5090
    out_bytes: int = 15_000_000


@dataclass
class Job:
    tasks: list[TaskEst]
    vram_need_mb: int
    scene_bytes: int
    mode: str = "cheapest"
    deadline_s: float = 8 * 3600
    max_usd: float = 5.0
    max_machines: int = 40
    linger_s: float = 60
    load_s: float = 20.0          # Blender start + scene load + BVH, per machine
    allow_interruptible: bool = True


@dataclass
class Machine:
    offer: Offer
    tasks: list[str]
    work_s: float           # on this machine (already divided by speed)
    billed_s: float
    wall_s: float
    cost: float


@dataclass
class Plan:
    mode: str
    machines: list[Machine]
    cost: float
    makespan_s: float
    feasible: bool
    notes: list[str]
    vram_need_mb: int

    def summary(self) -> dict:
        groups: dict[str, dict] = {}
        for m in self.machines:
            g = groups.setdefault(m.offer.label(), {"machines": 0, "views": 0, "est_usd": 0.0, "gpu": m.offer.gpu_name,
                                                    "provider": m.offer.provider, "price_hr": m.offer.price_hr,
                                                    "vram_gb": round(m.offer.vram_mb / 1024, 1),
                                                    "backend": m.offer.backend,
                                                    "speed_vs_5090": round(m.offer.speed, 2)})
            g["machines"] += 1
            g["views"] += len(m.tasks)
            g["est_usd"] += m.cost
        for g in groups.values():
            g["est_usd"] = round(g["est_usd"], 3)
        return {
            "mode": self.mode,
            "est_cost_usd": round(self.cost, 3),
            "est_minutes": round(self.makespan_s / 60, 1),
            "machines": len(self.machines),
            "feasible": self.feasible,
            "vram_need_gb": round(self.vram_need_mb / 1024, 1),
            "fleet": list(groups.values()),
            "notes": self.notes,
        }


def eligible(offers: list[Offer], job: Job, min_reliability: float = 0.0) -> list[Offer]:
    out = []
    for o in offers:
        if o.vram_mb < job.vram_need_mb or o.speed <= 0 or o.price_hr <= 0 and o.provider != "local":
            continue
        if o.available <= 0:
            continue
        if o.provider == "vast" and o.reliability < min_reliability:
            continue  # host reliability is a marketplace concept; Salad/RunPod reschedule for you
        if o.interruptible and (not job.allow_interruptible or not MODES[normalize_mode(job.mode)][2]):
            continue  # fast / ultrafast never gamble a deadline on preemptible machines
        out.append(o)
    return out


def _fixed(o: Offer, job: Job) -> tuple[float, float, float]:
    """(billed fixed seconds, unbilled seconds, fixed bandwidth $) for one machine of this offer."""
    dl_s = job.scene_bytes * 8 / max(1.0, o.inet_down_mbps * 1e6 * 0.6)
    billed = o.boot_billed_s + dl_s + job.load_s
    bw = job.scene_bytes / 1e9 * o.bw_down_usd_per_gb
    return billed, o.boot_unbilled_s, bw


def _simulate(machines: list[Offer], job: Job, tasks: list[TaskEst]) -> tuple[list[Machine], float, float]:
    """Longest-task-first assignment onto heterogeneous machines. Returns (machines used, cost, makespan)."""
    n = len(machines)
    fixed = [_fixed(o, job) for o in machines]
    finish = [f[0] + f[1] for f in fixed]
    billed = [f[0] for f in fixed]
    assigned: list[list[TaskEst]] = [[] for _ in range(n)]
    risk = [1.25 if o.interruptible else 1.0 for o in machines]  # requeue risk on preemptible machines
    for t in sorted(tasks, key=lambda t: -t.work_s):
        best, best_end = 0, float("inf")
        for i, o in enumerate(machines):
            end = finish[i] + t.work_s / o.speed * risk[i]
            if end < best_end:
                best, best_end = i, end
        dur = t.work_s / machines[best].speed
        finish[best] = best_end
        billed[best] += dur * (1.1 if machines[best].interruptible else 1.0)
        assigned[best].append(t)
    used: list[Machine] = []
    cost = 0.0
    makespan = 0.0
    for i, o in enumerate(machines):
        if not assigned[i]:
            continue
        b = billed[i] + job.linger_s + o.teardown_billed_s  # costs money, not wall clock
        up =sum(t.out_bytes for t in assigned[i]) / 1e9 * o.bw_up_usd_per_gb
        c = o.price_hr / 3600 * b + fixed[i][2] + up
        used.append(Machine(o, [t.name for t in assigned[i]], sum(t.work_s for t in assigned[i]) / o.speed, b, finish[i], c))
        cost += c
        makespan = max(makespan, finish[i])
    return used, cost, makespan


def _expand(offers: list[Offer], limit: int) -> list[Offer]:
    out: list[Offer] = []
    for o in offers:
        out.extend([o] * max(1, min(o.available, limit)))
    return out


def plan(job: Job, offers: list[Offer], min_reliability: float = 0.0) -> Plan:
    cands = eligible(offers, job, min_reliability)
    if not job.tasks:
        return Plan(job.mode, [], 0.0, 0.0, True, ["nothing to render"], job.vram_need_mb)
    if not cands:
        return Plan(job.mode, [], 0.0, 0.0, False,
                    [f"no offer has >= {job.vram_need_mb/1024:.1f} GB VRAM at the required reliability"], job.vram_need_mb)
    limit = max(1, min(len(job.tasks), job.max_machines))

    def fixed_cost(o: Offer) -> float:
        b, _, bw = _fixed(o, job)
        return o.price_hr / 3600 * (b + job.linger_s + o.teardown_billed_s) + bw

    avg_work = sum(t.work_s for t in job.tasks) / len(job.tasks)

    def cost_at(k: float):
        # rank by the cost of a machine that ends up doing k views: with few machines the boot is spread
        # over many views, so the per-work rate matters most; with many machines the fixed cost does.
        return lambda o: (o.cost_per_work_hr * avg_work * k / 3600 + fixed_cost(o), -o.speed)

    by_cost = sorted(cands, key=cost_at(1))
    by_speed = sorted(cands, key=lambda o: (-o.speed, o.price_hr))
    by_finish = sorted(cands, key=lambda o: (_fixed(o, job)[0] + _fixed(o, job)[1] + avg_work / o.speed, o.price_hr))
    orderings = [_expand(by_cost, limit), _expand(by_speed, limit), _expand(by_finish, limit)]
    for k in sorted({3, 8, 20, len(job.tasks)} - {1}):
        if k <= len(job.tasks):
            orderings.append(_expand(sorted(cands, key=cost_at(k)), limit))
    # "fast enough, then cheapest": fleets of near-top-speed cards bought cheapest first
    top = max(o.speed for o in cands)
    for thr in (0.85, 0.65, 0.45):
        fast = [o for o in by_cost if o.speed >= thr * top]
        if fast and len(fast) < len(by_cost):
            orderings.append(_expand(fast, limit) + _expand([o for o in by_cost if o.speed < thr * top], limit))
    # Fleets of ONE machine type (e.g. "2 x RTX 5070 Ti"): mixed orderings above can miss these, and for the
    # cheapest plans they are usually the winners. The 12 best types by cost per unit of work are tried.
    groups: dict[tuple, list[Offer]] = {}
    for o in cands:
        groups.setdefault((o.provider, o.canonical, o.extra.get("tier"), o.interruptible, o.backend), []).append(o)
    ranked = sorted(groups.values(), key=lambda g: min(x.cost_per_work_hr for x in g))[:12]
    for g in ranked:
        g = sorted(g, key=lambda o: (o.price_hr, -o.reliability))
        orderings.append(_expand(g, limit))

    # Provider-wide limits (e.g. Salad's org replica quota) apply across all of that provider's offers.
    caps: dict[str, int] = {}
    for o in cands:
        cap = o.extra.get("provider_cap")
        if cap is not None:
            caps[o.provider] = min(caps.get(o.provider, cap), int(cap))
    if caps:
        def capped(order: list[Offer]) -> list[Offer]:
            used: dict[str, int] = {}
            out = []
            for o in order:
                if o.provider in caps:
                    if used.get(o.provider, 0) >= caps[o.provider]:
                        continue
                    used[o.provider] = used.get(o.provider, 0) + 1
                out.append(o)
            return out

        orderings = [capped(o) for o in orderings]

    results: list[tuple[float, float, list[Machine]]] = []
    seen: set[tuple] = set()
    for order in orderings:
        top_n = min(limit, len(order))
        sizes = sorted(set(range(1, min(12, top_n) + 1)) | set(range(12, top_n + 1, 2)) | {top_n})
        for n in sizes:
            sig = tuple(sorted(id(o) for o in order[:n]))
            if sig in seen:
                continue
            seen.add(sig)
            used, cost, span = _simulate(order[:n], job, job.tasks)
            results.append((cost, span, used))

    # Near-ties: neither money nor time is wasted for nothing.
    #  * cheapest mode: within 0.5% (+0.5 cent) of the cheapest counts as "same price" -> fastest of those
    #  * other modes:   within 3% (+2 cents)
    #  * finish within 10% (+60 s) of the fastest counts as "same time" -> take the cheapest of those
    rel, absl = (0.005, 0.005) if normalize_mode(job.mode) == "cheapest" else (0.03, 0.02)

    def cheapest_then_fast(rs):
        mn = min(r[0] for r in rs)
        return min((r for r in rs if r[0] <= mn * (1 + rel) + absl), key=lambda r: (r[1], r[0]))

    def fastest_then_cheap(rs):
        ms = min(r[1] for r in rs)
        return min((r for r in rs if r[1] <= ms * 1.10 + 60), key=lambda r: (r[0], r[1]))

    notes: list[str] = []
    within_budget = [r for r in results if r[0] <= job.max_usd]
    if MODES[normalize_mode(job.mode)][0] == "time":
        best = fastest_then_cheap(within_budget or results)
        feasible = bool(within_budget)
    else:
        ok = [r for r in within_budget if r[1] <= job.deadline_s]
        if ok:
            best = cheapest_then_fast(ok)
            feasible = True
        elif within_budget:
            best = fastest_then_cheap(within_budget)
            feasible = False
            notes.append(f"cannot finish within {job.deadline_s/60:.0f} min under ${job.max_usd:.2f}; picked the fastest plan within budget")
        else:
            best = min(results, key=lambda r: r[0])
            feasible = False
            notes.append(f"even the cheapest plan (${best[0]:.2f}) exceeds max_usd ${job.max_usd:.2f}")
    cost, span, used = best
    if any(m.offer.interruptible for m in used):
        notes.append("uses interruptible machines: a preempted view is re-queued automatically")
    return Plan(job.mode, used, cost, span, feasible, notes, job.vram_need_mb)


def market_table(offers: list[Offer], min_vram_mb: int, top: int = 15) -> list[dict]:
    rows = []
    seen = set()
    for o in sorted((o for o in offers if o.vram_mb >= min_vram_mb and o.speed > 0), key=lambda o: o.cost_per_work_hr):
        key = (o.provider, o.canonical, o.extra.get("tier"), round(o.price_hr, 3))
        if key in seen:
            continue
        seen.add(key)
        rows.append({
            "provider": o.provider,
            "gpu": o.gpu_name,
            "tier": o.extra.get("tier"),
            "vram_gb": round(o.vram_mb / 1024, 1),
            "price_hr": round(o.price_hr, 3),
            "backend": o.backend,
            "speed_vs_5090": round(o.speed, 2),
            "usd_per_5090_hour_of_work": round(o.cost_per_work_hr, 3),
            "interruptible": o.interruptible,
            "inet_down_mbps": round(o.inet_down_mbps),
            "bandwidth_usd_per_tb": round(o.bw_down_usd_per_gb * 1000, 2),
            "location": o.location,
        })
        if len(rows) >= top:
            break
    return rows
