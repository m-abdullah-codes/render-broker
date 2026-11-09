"""Unit tests for GPU naming, the planner and calibration. No network.  uv run pytest -q"""
from render_broker import gpus, planner
from render_broker.calibration import Calibration, eff_samples
from render_broker.planner import Job, Offer, TaskEst


def offer(gpu, price, vram_gb, provider="vast", interruptible=False, n=1, oid=None):
    return Offer(provider=provider, offer_id=oid or f"{gpu}-{price}", gpu_name=gpu, vram_mb=vram_gb * 1024,
                 price_hr=price, inet_down_mbps=1000, interruptible=interruptible, available=n,
                 boot_unbilled_s=60, boot_billed_s=10)


MARKET = [
    offer("RTX 5090", 0.46, 32, n=1, oid="a"), offer("RTX 5090", 0.50, 32, oid="b"), offer("RTX 5090", 0.52, 32, oid="c"),
    offer("RTX 4090", 0.32, 24, oid="d"), offer("RTX 4090", 0.34, 24, oid="e"),
    offer("RTX 5070 Ti", 0.16, 16, oid="f"), offer("RTX 5070 Ti", 0.17, 16, oid="g"),
    offer("H100 PCIE", 1.99, 80, oid="h"), offer("RTX PRO 6000 WS", 1.40, 96, oid="i"),
    offer("RTX 4080 (16 GB)", 0.11, 16, provider="salad", interruptible=True, n=20, oid="s1"),
]
TASKS = [TaskEst(f"pano{i}", 360) for i in range(12)]


def job(mode, vram_gb=14, deadline_min=45, max_usd=10):
    return Job(tasks=TASKS, vram_need_mb=vram_gb * 1024, scene_bytes=500_000_000, mode=mode,
               deadline_s=deadline_min * 60, max_usd=max_usd, linger_s=30)


def test_canonical_names():
    assert gpus.canonical("NVIDIA GeForce RTX 4090") == "RTX 4090"
    assert gpus.canonical("RTX 4080S") == "RTX 4080 SUPER"
    assert gpus.canonical("RTX 4070S Ti") == "RTX 4070 TI SUPER"
    assert gpus.canonical("RTX 6000Ada") == "RTX 6000 ADA"
    assert gpus.canonical("NVIDIA RTX PRO 6000 Blackwell Workstation Edition") == "RTX PRO 6000"
    assert gpus.canonical("H100 PCIE") == "H100"
    assert gpus.canonical("RTX 5090 (32 GB)") == "RTX 5090"
    assert abs(gpus.speed("RTX 5090") - 1.0) < 1e-9
    assert gpus.speed("H100 SXM") < 0.5  # no RT cores


def test_vram_is_a_gate_not_a_speed_factor():
    p = planner.plan(job("balanced", vram_gb=28), MARKET)
    assert p.machines and all(m.offer.vram_mb >= 28 * 1024 for m in p.machines)
    assert planner.plan(job("balanced", vram_gb=200), MARKET).machines == []


def test_never_picks_datacenter_ai_cards_when_rtx_fits():
    for mode in ("fastest", "balanced", "cheapest"):
        p = planner.plan(job(mode, vram_gb=20), MARKET)
        assert not any(m.offer.canonical in ("H100", "A100") for m in p.machines), mode


def test_modes_trade_money_for_time():
    fast = planner.plan(job("fastest"), MARKET)
    bal = planner.plan(job("balanced"), MARKET)
    cheap = planner.plan(job("cheapest", deadline_min=600), MARKET)
    assert fast.makespan_s <= bal.makespan_s + 1
    assert cheap.cost <= bal.cost + 1e-9
    assert not any(m.offer.interruptible for m in fast.machines)  # fastest avoids preemptible machines
    assert bal.makespan_s <= 45 * 60


def test_budget_respected():
    p = planner.plan(job("fastest", max_usd=0.5), MARKET)
    assert p.cost <= 0.5 or not p.feasible


def test_every_task_assigned_once():
    p = planner.plan(job("balanced"), MARKET)
    names = [n for m in p.machines for n in m.tasks]
    assert sorted(names) == sorted(t.name for t in TASKS)


def test_provider_wide_cap_is_respected():
    # Salad org quota of 10 replicas shared by two GPU classes that each report 40 machines online
    cap = {"provider_cap": 10}
    market = [
        Offer("salad", "a|low", "RTX 5070 Ti (16 GB)", 16 * 1024, 0.157, interruptible=True, available=40, extra=dict(cap)),
        Offer("salad", "b|low", "RTX 4080 (16 GB)", 16 * 1024, 0.163, interruptible=True, available=40, extra=dict(cap)),
        Offer("salad", "c|medium", "RTX 4090 (24 GB)", 24 * 1024, 0.347, available=0, extra=dict(cap)),  # nobody online
    ]
    tasks = [TaskEst(f"pano{i}", 360) for i in range(45)]
    for mode in ("fastest", "balanced", "cheapest"):
        j = Job(tasks=tasks, vram_need_mb=14 * 1024, scene_bytes=500_000_000, mode=mode, deadline_s=3600, max_usd=10)
        p = planner.plan(j, market)
        salad = [m for m in p.machines if m.offer.provider == "salad"]
        assert len(salad) <= 10, (mode, len(salad))
        assert not any(m.offer.offer_id == "c|medium" for m in p.machines)  # offers with 0 online are never used


def test_mode_names_and_aliases():
    assert planner.normalize_mode(None) == "cheapest"  # the default
    assert planner.normalize_mode("balanced") == "medium"
    assert planner.normalize_mode("fastest") == "ultrafast"
    assert planner.normalize_mode("Ultra-Fast") == "ultrafast"
    try:
        planner.normalize_mode("warp9")
        raise AssertionError("invalid mode accepted")
    except ValueError:
        pass


def test_speed_ladder_is_cost_optimised():
    plans = {}
    for mode, dl in (("cheapest", 480), ("medium", 60), ("fast", 20), ("ultrafast", None)):
        j = Job(tasks=TASKS, vram_need_mb=14 * 1024, scene_bytes=500_000_000, mode=mode,
                deadline_s=(dl or 24 * 60) * 60, max_usd=10, linger_s=30)
        plans[mode] = planner.plan(j, MARKET)
    c, m, f, u = (plans[k] for k in ("cheapest", "medium", "fast", "ultrafast"))
    tol = lambda x: x * 1.03 + 0.02  # near-tie allowance
    assert c.cost <= tol(m.cost) and m.cost <= tol(f.cost) and f.cost <= tol(u.cost)  # faster never cheaper
    assert m.makespan_s <= 60 * 60 and f.makespan_s <= 20 * 60  # each mode meets its time limit
    assert u.makespan_s <= f.makespan_s * 1.10 + 60  # ultrafast is (near-)fastest
    for p in (f, u):
        assert not any(x.offer.interruptible for x in p.machines)  # fast modes never risk preemption


def test_cuda_only_hosts_count_as_slower():
    optix = Offer("vast", "o", "RTX 5090", 32 * 1024, 0.40, available=5)
    cuda = Offer("salad", "c", "RTX 5090 (32 GB)", 32 * 1024, 0.40, available=5, backend="cuda")
    assert abs(cuda.speed - 0.66) < 0.01 and optix.speed == 1.0
    p = planner.plan(job("fast"), [cuda, optix])
    assert all(x.offer.backend == "optix" for x in p.machines)  # same price, OptiX does the work faster


def test_calibration_learns_backend(tmp_path):
    c = Calibration(tmp_path / "cal.json")
    assert c.provider_backend("salad") is None
    for b in ("cuda", "cuda", "optix"):
        c.record_backend("salad", b)
    assert c.provider_backend("salad") == "cuda"
    # a CUDA render is normalised with CUDA speed: the scene constant must not look 1.5x heavier
    c.record("s", [{"render_s": 100, "gpu_name": "RTX 5090", "backend": "cuda", "mp": 10, "eff": 100}])
    c.record("s2", [{"render_s": 66, "gpu_name": "RTX 5090", "backend": "optix", "mp": 10, "eff": 100}])
    assert abs(c.k("s")[0] - c.k("s2")[0]) / c.k("s2")[0] < 0.05


def test_calibration_learns_boot_time(tmp_path):
    c = Calibration(tmp_path / "cal.json")
    assert c.boot_estimate("vast", "python:3.12-slim-bookworm") is None
    for s in (258.1, 240.0, 300.0):
        c.record_boot("vast", "python:3.12-slim-bookworm", s)
    assert c.boot_estimate("vast", "python:3.12-slim-bookworm") == 258.1
    assert c.boot_estimate("vast", "ghcr.io/x/rb-worker:blender-5.2.2") is None  # new image: learn again


def test_calibration_learns(tmp_path):
    c = Calibration(tmp_path / "cal.json")
    before = c.work_s("scene", 33.5, eff_samples(512, 0.02))
    # measured: an RTX 4090 took 200 s for that view -> faster than the prior assumed
    c.record("scene", [{"render_s": 200, "gpu_name": "RTX 4090", "mp": 33.5, "eff": eff_samples(512, 0.02),
                        "peak_vram_mb": 9000}])
    after = c.work_s("scene", 33.5, eff_samples(512, 0.02))
    assert after < before
    assert abs(after - 200 * gpus.speed("RTX 4090")) < 5
    assert c.peak_vram_mb("scene") == 9000


def test_cheapest_finds_single_type_fleets():
    # Many slightly cheaper-to-boot but worse-value machines must not crowd out "2 x best-value card".
    market = [offer("RTX 5070 Ti", 0.168, 16, oid=f"v{i}") for i in range(4)]
    for i in range(10):
        market.append(Offer("salad", f"s{i}", "RTX 5090 (32 GB)", 32 * 1024, 0.25, interruptible=True, available=1,
                            boot_unbilled_s=300, boot_billed_s=56, backend="cuda"))
    tasks = [TaskEst(f"pano{i}", 363) for i in range(45)]
    j = Job(tasks=tasks, vram_need_mb=14 * 1024, scene_bytes=500_000_000, mode="cheapest", deadline_s=480 * 60,
            max_usd=20, linger_s=60, load_s=22.5)
    for o in market:
        if o.provider == "vast":
            o.boot_unbilled_s, o.boot_billed_s = 0, 293
    p = planner.plan(j, market)
    floor = min(planner._simulate([market[0]] * n, j, tasks)[1] for n in (2, 3))
    assert p.cost <= floor + 1e-9, (p.cost, floor)


def test_fast_modes_never_use_interruptible_vast():
    market = [offer("RTX 4090", 0.37, 24, oid="od"), offer("RTX 4090", 0.17, 24, interruptible=True, oid="bid:1")]
    for mode in ("fast", "ultrafast"):
        p = planner.plan(job(mode), market)
        assert p.machines and not any(m.offer.interruptible for m in p.machines), mode
    assert any(m.offer.interruptible for m in planner.plan(job("cheapest", deadline_min=600), market).machines)


def test_cheapest_tie_rule_is_tight():
    # a plan 2 cents dearer is not "the same price" in cheapest mode any more
    a = offer("RTX 5070 Ti", 0.168, 16, oid="a")
    b = offer("RTX 5090", 0.60, 32, oid="b")
    p = planner.plan(job("cheapest", deadline_min=600), [a, b])
    alone = planner._simulate([a], job("cheapest", deadline_min=600), TASKS)[1]
    assert p.cost <= alone * 1.005 + 0.005


def test_tiny_test_renders_do_not_move_the_global_prior(tmp_path):
    from render_broker.calibration import PRIOR_K
    c = Calibration(tmp_path / "cal.json")
    c.record("tiny", [{"render_s": 2.6, "gpu_name": "RTX 5090", "mp": 0.02, "eff": 8}])
    assert c.data["global_k"] == PRIOR_K
    c2 = Calibration(tmp_path / "cal2.json")
    c2.data["global_k"] = 0.35  # polluted by an older version
    c2._save()
    assert Calibration(tmp_path / "cal2.json").data["global_k"] == PRIOR_K


def test_teardown_tail_costs_money_not_time():
    # billed after shutdown (Vast: ~30 s stopped, 1-4 min on a plain delete): every machine pays it, nobody waits
    base = [offer("RTX 5090", 0.46, 32, oid=f"t{i}") for i in range(4)]
    tail = [offer("RTX 5090", 0.46, 32, oid=f"u{i}") for i in range(4)]
    for o in tail:
        o.teardown_billed_s = 210
    j = job("medium")
    used0, cost0, span0 = planner._simulate(base, j, TASKS)
    used1, cost1, span1 = planner._simulate(tail, j, TASKS)
    assert span1 == span0
    assert abs((cost1 - cost0) - len(used1) * 210 * 0.46 / 3600) < 1e-9


def test_teardown_tail_favours_fewer_machines():
    def fleet(tail_s):
        offers = [offer("RTX 5090", 0.46, 32, oid=f"m{i}") for i in range(12)]
        for o in offers:
            o.teardown_billed_s = tail_s
        return planner.plan(job("medium", deadline_min=60), offers)
    without, with_tail = fleet(0), fleet(210)
    assert with_tail.feasible and len(with_tail.machines) < len(without.machines)
    assert with_tail.cost <= without.cost + len(without.machines) * 210 * 0.46 / 3600
