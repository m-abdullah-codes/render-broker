"""The broker: turns "render these cameras" into uploaded files, a plan, a queued job and machines.

One Broker lives in each MCP server process (one per agent session). Sessions never wait for each
other: every job gets its own machines, and a background supervisor in every process keeps each
active job supplied (re-launching after preemption, OOM or a dead host). Jobs are claimed with a
short lease in the control plane, so exactly one live process supervises each job, and a job is
adopted automatically if the session that submitted it goes away.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import secrets
import socket
import subprocess
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import blender_local, gpus, planner, statefile
from .calibration import Calibration, eff_samples, scene_key
from .config import Config, get_config
from .cpclient import CPClient, CPError
from .providers import enabled_providers, get_provider
from .providers.base import LaunchSpec, boot_command
from .storage import UploadIndex, get_storage

SETUP_URL = "https://github.com/m-abdullah-codes/render-broker#setup"

FORMATS = {"jpg": "JPEG", "jpeg": "JPEG", "png": "PNG", "exr": "OPEN_EXR", "webp": "WEBP"}
EXT = {"JPEG": "jpg", "PNG": "png", "OPEN_EXR": "exr", "WEBP": "webp"}
FINISHED = {"done", "partial", "cancelled", "over_budget", "failed"}
PRESETS = {
    "preview": {"max_side": 1024, "samples": 16, "threshold": 0.1, "denoise": True, "quality": 80},
    "draft": {"max_side": 2048, "samples": 48, "threshold": 0.05, "denoise": True, "quality": 85},
    "final": {"max_side": None, "samples": None, "threshold": None, "denoise": None, "quality": 92},
}
log = logging.getLogger("render_broker")  # stderr only: stdout belongs to the MCP protocol
VRAM_OVERHEAD_MB = 1400        # CUDA/OptiX context + kernels
LAUNCH_GRACE_S = 20 * 60       # a launched machine counts as "coming" for this long
BOOT_PROFILE = "pkg1"          # bump when the boot procedure changes: learned boot times start again


def now() -> int:
    return int(time.time())


def _still_booting(pool: dict) -> int:
    """Machines of a pool that were launched but have not registered yet.
    Salad launches ONE container group with max_workers replicas (one pool_instances row, and the
    control plane also records each machine id as it registers), so count replicas there; everywhere
    else every launched instance has its own row."""
    expected = int(pool["max_workers"]) if pool["provider"] == "salad" else int(pool["launched"])
    return max(0, expected - int(pool["registered"]))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class JobStore:
    def __init__(self, root: Path):
        self.root = root
        self.lock = threading.Lock()

    def path(self, job_id: str) -> Path:
        return self.root / f"{job_id}.json"

    def load(self, job_id: str) -> dict | None:
        try:
            return self._read(job_id)
        except Exception:
            return None

    def _read(self, job_id: str) -> dict | None:
        """None only when there is no (readable JSON) file. A file that stays locked raises: it is not "no job"."""
        try:
            return json.loads(statefile.read_text(self.path(job_id)))
        except (FileNotFoundError, ValueError):
            return None

    def save(self, st: dict) -> None:
        with self.lock:
            statefile.write_text(self.path(st["id"]), json.dumps(st, indent=1))

    def update(self, job_id: str, **kw) -> dict:
        st = self._read(job_id) or {"id": job_id}
        st.update(kw)
        self.save(st)
        return st

    def recent(self, n: int = 20) -> list[dict]:
        files = sorted(self.root.glob("j*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:n]
        out = []
        for f in files:
            try:
                out.append(json.loads(statefile.read_text(f)))
            except Exception:
                pass
        return out


class Broker:
    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or get_config()
        self.cp = CPClient(self.cfg)
        self.store = JobStore(self.cfg.state_dir("jobs"))
        self.calib = Calibration(self.cfg.state_dir() / "calibration.json")
        self.uploads = UploadIndex(self.cfg.state_dir() / "uploaded.json")
        self.owner = f"{socket.gethostname()}-{os.getpid()}-{secrets.token_hex(3)}"
        self._offer_cache: dict[tuple, tuple[float, list, list]] = {}
        self._sup: threading.Thread | None = None
        self._stop = threading.Event()
        self._launch_lock = threading.Lock()
        self._storage = None

    @property
    def storage(self):
        if self._storage is None:
            self._storage = get_storage(self.cfg)
        return self._storage

    # ------------------------------------------------------------ market

    def disk_for(self, scene_bytes: int) -> int:
        """Disk per machine: Blender (~2 GB unpacked) + the scene ~3x (download, unpack, outputs) + headroom.
        Vast bills disk by the hour, so it is sized to the job instead of a flat 30 GB."""
        return int(max(self.cfg.disk_gb, -(-(scene_bytes * 3 / 1e9 + 6) // 1)))

    def boot_key(self) -> str:
        return f"{self.cfg.image}|{BOOT_PROFILE}"

    def _bad_hosts(self) -> set[tuple[str, str]]:
        """Hosts the control plane killed for a slow image download or boot in the last 7 days."""
        hit = getattr(self, "_bad_cache", None)
        if hit and time.time() - hit[0] < 300:
            return hit[1]
        bad: set[tuple[str, str]] = set()
        try:
            for h in self.cp.bad_hosts().get("hosts", []):
                bad.add((h["provider"], str(h["host_ref"])))
        except Exception:
            pass
        self._bad_cache = (time.time(), bad)
        return bad

    def offers(self, min_vram_mb: int, max_age_s: float = 60, disk_gb: int | None = None
               ) -> tuple[list[planner.Offer], list[str]]:
        disk_gb = disk_gb or self.cfg.disk_gb
        key = (min_vram_mb // 1024, disk_gb, tuple(self.cfg.providers))
        hit = self._offer_cache.get(key)
        if hit and time.time() - hit[0] < max_age_s:
            return hit[1], hit[2]
        offers: list[planner.Offer] = []
        errors: list[str] = []
        provs = enabled_providers(self.cfg)
        if not provs:
            errors.append("no provider can launch: set VAST_API_KEY / SALAD_* / RUNPOD_API_KEY, or RB_PROVIDERS=local")

        def one(p):
            try:
                return p.search(min_vram_mb, disk_gb), None
            except Exception as e:
                return [], f"{p.name}: {type(e).__name__}: {e}"[:300]

        with ThreadPoolExecutor(max_workers=4) as ex:
            for res, err in ex.map(one, provs):
                offers.extend(res)
                if err:
                    errors.append(err)
        bad = self._bad_hosts()
        if bad:
            offers = [o for o in offers if (o.provider, str(o.extra.get("machine_id"))) not in bad]
        self._apply_backends(offers)
        self._offer_cache[key] = (time.time(), offers, errors)
        return offers, errors

    def backend_for(self, provider: str) -> str:
        """GPU backend Blender really gets on this provider: learned from finished renders, else configured."""
        return self.calib.provider_backend(provider) or self.cfg.provider_backend.get(provider, "optix")

    def _apply_backends(self, offers: list[planner.Offer]) -> None:
        """Replace provider assumptions with what finished jobs measured: GPU backend and paid boot time."""
        boots: dict[str, float | None] = {}
        for o in offers:
            o.backend = self.backend_for(o.provider)
            if o.provider not in boots:
                boots[o.provider] = self.calib.boot_estimate(o.provider, self.boot_key())
            if boots[o.provider]:
                o.boot_billed_s = boots[o.provider]

    def market(self, min_vram_gb: float = 16, top: int = 15, include_unconfigured: bool = True) -> dict:
        """Cheapest cost per unit of render work right now. Providers without keys show public/list prices."""
        need = int(min_vram_gb * 1024)
        rows, errors = [], []
        names = set(self.cfg.providers) | ({"vast", "salad", "runpod"} if include_unconfigured else set())
        for n in sorted(names - {"local"}):
            p = get_provider(n, self.cfg)
            try:
                rows.extend(p.search(need, self.cfg.disk_gb))
            except Exception as e:
                errors.append(f"{n}: {e}"[:200])
        self._apply_backends(rows)
        return {"min_vram_gb": min_vram_gb, "offers": planner.market_table(rows, need, top), "errors": errors,
                "note": "usd_per_5090_hour_of_work = price / speed: what it costs to do one RTX-5090-hour of rendering "
                        "(speed includes the backend: CUDA-only hosts such as Salad run ~0.67x of OptiX)."}

    # ------------------------------------------------------------ views & estimates

    def build_views(self, info: dict, cameras: list[str] | None, quality: str, width: int | None, height: int | None,
                    samples: int | None, panorama: bool | None, output_format: str, denoise: bool | None,
                    adaptive_threshold: float | None, max_texture: int, frame: int | None) -> list[dict]:
        if quality not in PRESETS:
            raise ValueError(f"quality must be one of {list(PRESETS)}")
        preset = PRESETS[quality]
        cams = info.get("cameras", [])
        if cameras:
            byname = {c["name"]: c for c in cams}
            unknown = [c for c in cameras if c not in byname]
            if unknown:
                raise ValueError(f"cameras not in scene: {unknown}. Available: {[c['name'] for c in cams]}")
            cams = [byname[c] for c in cameras]
        else:
            cams = [c for c in cams if not c.get("hide_render")]
        if not cams:
            raise ValueError("the scene has no cameras to render")
        if len(cams) > 300:
            raise ValueError("more than 300 views in one job; split it")
        fmt = FORMATS.get(output_format.lower().lstrip("."))
        if not fmt:
            raise ValueError(f"output_format must be one of {sorted(set(FORMATS))}")
        rx, ry, pct = info["resolution"]
        views = []
        for c in cams:
            pano = panorama if panorama is not None else (c.get("type") == "PANO")
            W = int(width) if width else int(rx * pct / 100)
            H = int(height) if height else int(ry * pct / 100)
            if pano and (c.get("panorama_type") in (None, "EQUIRECTANGULAR")) and not (width and height):
                H = W // 2  # equirectangular is always 2:1
            if preset["max_side"] and max(W, H) > preset["max_side"]:
                s = preset["max_side"] / max(W, H)
                W, H = max(16, int(W * s)), max(16, int(H * s))
            spp = samples or preset["samples"] or info.get("samples") or 256
            spp = min(int(spp), self.cfg.max_samples)
            thr = adaptive_threshold if adaptive_threshold is not None else preset["threshold"]
            if thr is None:
                thr = info.get("adaptive_threshold") if info.get("adaptive") else 0.02
                thr = thr or 0.02
            dn = denoise if denoise is not None else preset["denoise"]
            if dn is None:
                dn = info.get("denoise", True)
            params = {"camera": c["name"], "scene": info.get("scene"), "width": W, "height": H, "samples": spp,
                      "adaptive_threshold": thr, "denoise": bool(dn), "format": fmt, "quality": preset["quality"],
                      "panorama": bool(pano)}
            if max_texture:
                params["texture_limit"] = max_texture
            elif info.get("texture_limit"):
                params["texture_limit"] = info["texture_limit"]
            if frame is not None:
                params["frame"] = int(frame)
            mp = W * H / 1e6
            views.append({"name": c["name"], "params": params, "mp": round(mp, 3),
                          "eff": round(eff_samples(spp, thr), 2)})
        return views

    def vram_need_mb(self, info: dict, views: list[dict], calib_key: str) -> int:
        v = info.get("vram", {})
        scene_mb = v.get("textures_mb", 0) + v.get("geometry_mb", 0) + v.get("volumes_mb", 0)
        px = max(min(x["params"]["width"] * x["params"]["height"], 2048 * 2048) for x in views)
        fb_mb = px * 64 / 2**20
        need = scene_mb * 1.15 + fb_mb + VRAM_OVERHEAD_MB
        seen = self.calib.peak_vram_mb(calib_key)
        if seen:
            need = max(need, seen * 1.1)
        return int(max(6 * 1024, -(-need // 1024) * 1024))

    def _download_bytes(self, info: dict) -> int:
        blend = Path(info.get("file") or "")
        n = blend.stat().st_size if blend.exists() else 0
        seen = set()
        for e in info.get("external", []):
            if e.get("exists") and e["path"] not in seen:
                seen.add(e["path"])
                n += int(e.get("size") or 0)
        return n

    def _plan_job(self, tasks: list[planner.TaskEst], vram: int, scene_bytes: int, mode: str,
                  deadline_s: float | None, max_usd: float, max_machines: int | None = None) -> planner.Job:
        mode = planner.normalize_mode(mode, self.cfg.default_mode)
        minutes = {"cheapest": self.cfg.deadline_min_cheapest, "medium": self.cfg.deadline_min_medium,
                   "fast": self.cfg.deadline_min_fast, "ultrafast": None}[mode]
        dl = deadline_s or (minutes * 60 if minutes else 24 * 3600)
        return planner.Job(tasks=tasks, vram_need_mb=vram, scene_bytes=scene_bytes, mode=mode, deadline_s=dl,
                           max_usd=max_usd, max_machines=max_machines or self.cfg.max_machines,
                           linger_s=self.cfg.linger_s, load_s=20 + scene_bytes / 2e8,
                           allow_interruptible=self.cfg.allow_interruptible)

    def estimate(self, blend_path: str, cameras: list[str] | None = None, quality: str = "final", width: int | None = None,
                 height: int | None = None, samples: int | None = None, panorama: bool | None = None,
                 max_usd: float | None = None, deadline_minutes: float | None = None, max_texture: int = 0) -> dict:
        info = blender_local.inspect(self.cfg, blend_path, wait_s=40)
        if info.get("pending") or not info.get("ok"):
            return info
        views = self.build_views(info, cameras, quality, width, height, samples, panorama, "jpg", None, None, max_texture, None)
        key = scene_key(blend_path, info["scene"])
        tasks = [planner.TaskEst(v["name"], self.calib.work_s(key, v["mp"], v["eff"])) for v in views]
        vram = self.vram_need_mb(info, views, key)
        dl = self._download_bytes(info)
        offers, errors = self.offers(vram, disk_gb=self.disk_for(dl))
        budget = max_usd or self.cfg.max_usd_per_job
        plans = {}
        for mode in planner.MODES:  # cheapest -> medium -> fast -> ultrafast: the full price/speed ladder
            job = self._plan_job(tasks, vram, dl, mode, deadline_minutes * 60 if deadline_minutes else None, budget)
            plans[mode] = planner.plan(job, offers, self.cfg.min_reliability).summary()
        _, calibrated = self.calib.k(key)
        return {
            "ok": True, "views": len(views), "resolution": [views[0]["params"]["width"], views[0]["params"]["height"]],
            "samples": views[0]["params"]["samples"], "total_work_5090_minutes": round(sum(t.work_s for t in tasks) / 60, 1),
            "vram_need_gb": round(vram / 1024, 1), "download_gb": round(dl / 1e9, 2),
            "calibrated": calibrated,
            "accuracy": "measured on this scene before" if calibrated else
                        "first estimate for this scene (+/- 2x); it self-corrects after the first render",
            "plans": plans, "offer_errors": errors, "warnings": info.get("warnings", []),
            "missing_files": info.get("missing", []),
        }

    # ------------------------------------------------------------ submit

    def submit(self, blend_path: str, cameras: list[str] | None = None, quality: str = "final", mode: str | None = None,
               max_usd: float | None = None, deadline_minutes: float | None = None, width: int | None = None,
               height: int | None = None, samples: int | None = None, panorama: bool | None = None,
               output_format: str = "jpg", denoise: bool | None = None, adaptive_threshold: float | None = None,
               max_texture: int = 0, frame: int | None = None, title: str | None = None, output_dir: str | None = None,
               dry_run: bool = False, allow_missing: bool = False, wait_s: float = 40) -> dict:
        probs = self.cfg.problems()
        if probs:
            return {"ok": False, "error": "render-broker is not configured", "problems": probs}
        blend = Path(blend_path).expanduser()
        if not blend.is_file():
            return {"ok": False, "error": f"no such file: {blend}"}
        try:
            mode = planner.normalize_mode(mode, self.cfg.default_mode)
        except ValueError as e:
            return {"ok": False, "error": str(e)}
        job_id = "j" + secrets.token_hex(5)
        out_dir = Path(output_dir) if output_dir else blend.parent / "renders" / f"{time.strftime('%Y%m%d-%H%M')}-{quality}-{job_id}"
        st = {
            "id": job_id, "created": now(), "stage": "preparing", "blend": str(blend.resolve()), "title": title or blend.stem,
            "quality": quality, "mode": mode, "max_usd": max_usd or self.cfg.max_usd_per_job,
            "deadline_minutes": deadline_minutes, "output_dir": str(out_dir), "dry_run": dry_run, "log": [],
        }
        self.store.save(st)
        opts = dict(cameras=cameras, quality=quality, width=width, height=height, samples=samples, panorama=panorama,
                    output_format=output_format, denoise=denoise, adaptive_threshold=adaptive_threshold,
                    max_texture=max_texture, frame=frame, allow_missing=allow_missing)
        t = threading.Thread(target=self._pipeline, args=(job_id, opts), daemon=True)
        t.start()
        t.join(timeout=wait_s)
        self.start_supervisor()
        return self.status(job_id)

    def _log(self, job_id: str, msg: str, **kw) -> dict:
        st = self.store.load(job_id) or {"id": job_id, "log": []}
        st.setdefault("log", []).append(f"{time.strftime('%H:%M:%S')} {msg}")
        st["log"] = st["log"][-40:]
        st.update(kw)
        self.store.save(st)
        return st

    def _pipeline(self, job_id: str, o: dict) -> None:
        st = self.store.load(job_id)
        assert st
        try:
            self._log(job_id, "reading scene in local Blender", stage="preparing")
            info = blender_local.inspect(self.cfg, st["blend"], prepare=True, max_texture=o["max_texture"])
            if not info.get("ok"):
                raise RuntimeError(f"scene inspection failed: {info.get('error')}\n{info.get('log', '')[-1500:]}")
            if info.get("missing") and not o["allow_missing"]:
                raise RuntimeError(f"missing files (fix them or pass allow_missing=true): {info['missing'][:10]}")
            if info.get("engine") != "CYCLES":
                self._log(job_id, f"scene engine is {info.get('engine')}; rendering with Cycles")
            views = self.build_views(info, o["cameras"], o["quality"], o["width"], o["height"], o["samples"],
                                     o["panorama"], o["output_format"], o["denoise"], o["adaptive_threshold"],
                                     o["max_texture"], o["frame"])
            key = scene_key(st["blend"], info["scene"])
            vram = self.vram_need_mb(info, views, key)
            for v in views:
                v["work_s"] = round(self.calib.work_s(key, v["mp"], v["eff"]), 1)

            self._log(job_id, f"{len(views)} views, needs ~{vram/1024:.1f} GB VRAM; uploading", stage="uploading")
            scene_obj, scene_sha, total_bytes, assets = self._upload(info["prepared"])

            offers, errors = self.offers(vram, max_age_s=30, disk_gb=self.disk_for(total_bytes))
            tasks = [planner.TaskEst(v["name"], v["work_s"]) for v in views]
            job = self._plan_job(tasks, vram, total_bytes, st["mode"],
                                 st["deadline_minutes"] * 60 if st["deadline_minutes"] else None, st["max_usd"])
            pl = planner.plan(job, offers, self.cfg.min_reliability)
            summary = pl.summary()
            self._log(job_id, f"plan: {summary['machines']} machines, ~${summary['est_cost_usd']}, ~{summary['est_minutes']} min",
                      plan=summary, offer_errors=errors, views=[{k: v[k] for k in ("name", "mp", "eff", "work_s")} for v in views],
                      vram_need_mb=vram, calib_key=key, download_bytes=total_bytes, warnings=info.get("warnings", []))
            if not pl.machines:
                raise RuntimeError("no machine can run this job: " + "; ".join(summary["notes"] + errors))
            if st.get("dry_run"):
                self._log(job_id, "dry run: nothing launched", stage="planned")
                return
            deadline_s = job.deadline_s
            self.cp.create_job({
                "id": job_id, "owner": self.owner, "mode": st["mode"], "title": st["title"],
                "blender_version": info["blender_version"], "scene_key": scene_obj, "scene_sha": scene_sha,
                "scene_bytes": total_bytes, "assets": assets, "min_vram_mb": vram, "max_usd": st["max_usd"],
                "deadline_at": now() + int(deadline_s) + 900,
                "tasks": [{"name": v["name"], "params": v["params"], "min_vram_mb": vram, "est_work_s": v["work_s"]} for v in views],
                "spec": {"blend": st["blend"], "scene": info["scene"], "quality": st["quality"], "plan": summary,
                         "calib_key": key, "views": [{k: v[k] for k in ("name", "mp", "eff")} for v in views],
                         "output_dir": st["output_dir"]},
            })
            self._log(job_id, "job queued in control plane; launching machines", stage="launching",
                      initial_machines=len(pl.machines), launched_total=0, blender_version=info["blender_version"])
            res = self.ensure_capacity(job_id, initial_plan=pl)
            self._log(job_id, f"launched {res.get('launched', 0)} machine(s)", stage="running")
        except Exception as e:
            traceback.print_exc()
            self._log(job_id, f"failed: {e}", stage="failed", error=str(e)[:3000])

    def _upload(self, prepared: dict) -> tuple[str, str, int, list[dict]]:
        blend = Path(prepared["blend"])
        scene_sha = sha256_file(blend)
        scene_obj = f"scenes/{scene_sha}.blend"
        todo: list[tuple[str, Path, str]] = []
        if not self.uploads.has(scene_obj):
            todo.append((scene_obj, blend, "application/x-blender"))
        assets = []
        total = blend.stat().st_size
        for a in prepared.get("assets", []):
            assets.append({"key": a["key"], "rel": a["rel"], "size": a["size"], "sha": a.get("sha")})
            total += int(a["size"])
            if not self.uploads.has(a["key"]):
                todo.append((a["key"], Path(a["src"]), "application/octet-stream"))

        def up(item):
            key, path, ctype = item
            if not self.storage.exists(key):
                self.storage.put_file(key, path, ctype)
            self.uploads.add(key, path.stat().st_size, str(path))

        with ThreadPoolExecutor(max_workers=6) as ex:
            list(ex.map(up, todo))
        return scene_obj, scene_sha, total, assets

    # ------------------------------------------------------------ capacity

    def ensure_capacity(self, job_id: str, d: dict | None = None, initial_plan: planner.Plan | None = None) -> dict:
        with self._launch_lock:
            d = d or self.cp.get_job(job_id)
            j = d["job"]
            if j["status"] != "active":
                return {"skipped": j["status"]}
            st = self.store.load(job_id) or {"id": job_id, "adopted": True, "launched_total": 0}
            queued = [t for t in d["tasks"] if t["status"] == "queued"]
            if not queued:
                return {"launched": 0, "reason": "nothing queued"}
            if initial_plan is None and now() - int(st.get("last_launch_at", 0)) < 45:
                return {"launched": 0, "reason": "throttled"}
            alive = [w for w in d["workers"] if w["status"] in ("idle", "busy")]
            need_vram = max(int(t["min_vram_mb"] or 0) for t in queued)
            capable = [w for w in alive if (w.get("vram_mb") or 0) >= need_vram or w["provider"] == "local"]
            booting = 0
            for p in d.get("pools", []):
                if p["status"] == "open" and now() - int(p["created_at"]) < LAUNCH_GRACE_S:
                    booting += _still_booting(p)
            other_idle = 0
            try:
                cap = self.cp.capacity(need_vram, j["blender_series"])
                own_idle = sum(1 for w in capable if w["status"] == "idle")
                other_idle = max(0, int(cap.get("idle_workers", 0)) - own_idle)
            except Exception:
                pass
            have = len(capable) + booting + other_idle

            if initial_plan is not None:
                pl = initial_plan
            else:
                deadline_left = max(600, (j.get("deadline_at") or now() + 2700) - now() - 600)
                budget_left = max(0.0, float(j["max_usd"]) - float(j.get("live_cost_usd", j["spent_usd"])))
                tasks = [planner.TaskEst(t["name"], float(t["est_work_s"] or 60)) for t in queued]
                offers, _ = self.offers(need_vram, disk_gb=self.disk_for(int(j["scene_bytes"] or 0)))
                job = self._plan_job(tasks, need_vram, int(j["scene_bytes"]), j["mode"], deadline_left, budget_left,
                                     max(1, self.cfg.max_machines - len(alive)))
                pl = planner.plan(job, offers, self.cfg.min_reliability)
            want = pl.machines[have:] if have < len(pl.machines) else []
            limit = 3 * max(1, int(st.get("initial_machines") or len(pl.machines) or 1)) + 4
            if int(st.get("launched_total", 0)) >= limit:
                self.store.update(job_id, warning="launch limit reached: machines keep failing; check the job events")
                return {"launched": 0, "reason": "launch limit reached"}
            if not want:
                return {"launched": 0, "have": have, "planned": len(pl.machines)}

            groups: dict[tuple, list[planner.Machine]] = {}
            for m in want:
                groups.setdefault((m.offer.provider, m.offer.offer_id), []).append(m)
            launched, errors = 0, []
            used_offers = {k[1] for k in groups}
            for (prov, _), ms in groups.items():
                offer = ms[0].offer
                est = max(m.billed_s for m in ms)
                try:
                    launched += self._launch(job_id, j, offer, len(ms), est)
                except Exception as e:
                    errors.append(f"{offer.label()}: {e}"[:300])
                    # marketplace offer vanished: try the next cheapest offer for the same GPU
                    p = get_provider(prov, self.cfg)
                    if isinstance(e, p.retryable_launch_errors):
                        offers, _ = self.offers(need_vram, max_age_s=0, disk_gb=self.disk_for(int(j["scene_bytes"] or 0)))
                        alts = sorted((o for o in offers if o.provider == prov and o.canonical == offer.canonical
                                       and o.interruptible == offer.interruptible
                                       and o.offer_id not in used_offers and o.vram_mb >= need_vram
                                       and o.price_hr <= offer.price_hr * 1.25), key=lambda o: o.price_hr)
                        for alt in alts[: 3 * len(ms)]:
                            if launched >= len(want):
                                break
                            used_offers.add(alt.offer_id)
                            try:
                                launched += self._launch(job_id, j, alt, 1, est)
                            except Exception as e2:
                                errors.append(f"{alt.label()}: {e2}"[:200])
            self.store.update(job_id, last_launch_at=now(), launched_total=int(st.get("launched_total", 0)) + launched,
                              last_launch_errors=errors[-5:])
            return {"launched": launched, "errors": errors, "have": have, "planned": len(pl.machines)}

    def _launch(self, job_id: str, j: dict, offer: planner.Offer, count: int, est_billed_s: float) -> int:
        ttl = int(min(6 * 3600, max(1800, est_billed_s * 2.5 + 1200)))
        # Ski-rental rule: waiting idle for the next job is only worth it up to the cost of one paid boot
        # (bootstrap + scene download). Stock image -> ~60 s, baked image -> ~10-15 s. RB_LINGER_S caps it.
        dl_s = int(j.get("scene_bytes") or 0) * 8 / max(1.0, offer.inet_down_mbps * 1e6 * 0.6)
        linger = int(min(self.cfg.linger_s, max(10, offer.boot_billed_s + dl_s)))
        pool = self.cp.create_pool(job_id=job_id, provider=offer.provider, gpu_name=offer.gpu_name,
                                   price_hr=round(offer.price_hr, 5), max_workers=count, ttl_s=ttl, linger_s=linger)
        env = {"CP_URL": self.cfg.cp_url, "POOL_TOKEN": pool["pool_token"], "PROVIDER": offer.provider,
               "BLENDER_VERSION": j["blender_version"], "NVIDIA_DRIVER_CAPABILITIES": "all", "PYTHONUNBUFFERED": "1"}
        scene_gb = int(j.get("scene_bytes") or 0) / 1e9
        spec = LaunchSpec(label=pool["label"], image=self.cfg.image, env=env,
                          command=boot_command(self.cfg.cp_url, self.cfg.image_is_baked),
                          disk_gb=self.disk_for(int(j.get("scene_bytes") or 0)), image_login=self.cfg.image_login,
                          memory_mb=int(min(65536, max(16384, scene_gb * 4096 + 12288))), cpus=8)
        prov = get_provider(offer.provider, self.cfg)
        try:
            ids = prov.launch(offer, count, spec)
        except Exception:
            try:
                self.cp.patch_pool(pool["pool_id"], status="closed")
            except Exception:
                pass
            raise
        host = offer.extra.get("machine_id")
        for iid in ids:
            self.cp.add_pool_instance(pool["pool_id"], iid, str(host) if host is not None else None)
        if offer.provider == "salad" and ids:
            self.cp.patch_pool(pool["pool_id"], provider_ref=ids[0])
            return count
        return len(ids)

    # ------------------------------------------------------------ status / results

    def status(self, job_id: str | None = None) -> dict:
        if not job_id:
            jobs = []
            for st in self.store.recent(15):
                jobs.append({k: st.get(k) for k in ("id", "title", "stage", "quality", "mode", "created", "error", "result")})
            return {"jobs": jobs}
        st = self.store.load(job_id) or {}
        out: dict = {"job_id": job_id, "stage": st.get("stage"), "title": st.get("title"), "plan": st.get("plan"),
                     "output_dir": st.get("output_dir"), "log": st.get("log", [])[-6:]}
        if st.get("error"):
            out["error"] = st["error"]
        if st.get("warning"):
            out["warning"] = st["warning"]
        if st.get("stage") in ("preparing", "uploading", "planned", "failed") and not st.get("result"):
            return out
        try:
            d = self.cp.get_job(job_id)
        except CPError as e:
            out["control_plane"] = str(e)
            return out
        j, tasks, workers = d["job"], d["tasks"], d["workers"]
        counts: dict[str, int] = {}
        for t in tasks:
            counts[t["status"]] = counts.get(t["status"], 0) + 1
        alive = [w for w in workers if w["status"] in ("idle", "busy")]
        speed = sum(gpus.speed(w.get("gpu_name") or "") for w in alive) or 0
        remaining = sum(float(t["est_work_s"] or 0) for t in tasks if t["status"] in ("queued", "leased"))
        out.update({
            "status": j["status"],
            "views": {"total": len(tasks), **counts},
            "cost_usd": round(float(j.get("live_cost_usd", 0)), 4),
            "max_usd": j["max_usd"],
            "elapsed_min": round((d["now"] - j["created_at"]) / 60, 1),
            "eta_min": round(remaining / speed / 60, 1) if speed and remaining else (None if remaining else 0),
            "machines": [{"provider": w["provider"], "gpu": w["gpu_name"], "status": w["status"],
                          "price_hr": w["price_hr"], "id": w["id"]} for w in alive],
            "machines_ended": sum(1 for w in workers if w["status"] == "dead"),
            "booting": sum(_still_booting(p) for p in d.get("pools", [])
                           if p["status"] == "open"),
            "failed_views": [{"name": t["name"], "error": (t["error"] or "")[:300]} for t in tasks if t["status"] == "failed"],
            "done_views": [{"name": t["name"], "render_s": t["render_s"], "gpu": t["gpu_name"],
                            "cost_usd": round(t["cost_usd"] or 0, 4)} for t in tasks if t["status"] == "done"][-50:],
            "events": [f"{time.strftime('%H:%M:%S', time.localtime(e['at']))} {e['kind']} {e['detail'][:160]}"
                       for e in d.get("events", [])[:8]],
        })
        if st.get("fetched"):
            out["files"] = st["fetched"]
        return out

    def fetch(self, job_id: str, dest_dir: str | None = None) -> dict:
        d = self.cp.get_job(job_id)
        st = self.store.load(job_id) or {}
        dest = Path(dest_dir or st.get("output_dir") or (d["job"]["spec"] or {}).get("output_dir") or
                    (self.cfg.state_dir("results") / job_id))
        dest.mkdir(parents=True, exist_ok=True)
        files, missing = [], []
        for t in d["tasks"]:
            if t["status"] != "done" or not t["output_key"]:
                missing.append(t["name"])
                continue
            ext = t["output_key"].rsplit(".", 1)[-1]
            name = re.sub(r"[^A-Za-z0-9._-]+", "_", t["name"]) + "." + ext
            target = dest / name
            if not target.exists() or target.stat().st_size != int(t["output_bytes"] or -1):
                self.storage.get_file(t["output_key"], target)
            files.append(str(target))
        self.store.update(job_id, fetched=files, output_dir=str(dest))
        return {"job_id": job_id, "dir": str(dest), "files": files, "not_ready": missing}

    def cancel(self, job_id: str) -> dict:
        r = self.cp.cancel_job(job_id)
        # belt and braces: destroy this job's own machines directly too. Warm machines that belong to
        # other jobs are told to drop the view on their next heartbeat and stay available.
        d = self.cp.get_job(job_id)
        killed = 0
        for w in d["workers"]:
            if w.get("job_id") == job_id and w.get("instance_id") and w["status"] != "dead" and w["provider"] != "salad":
                try:
                    killed += int(get_provider(w["provider"], self.cfg).destroy(w["instance_id"]))
                except Exception:
                    pass
        self.store.update(job_id, stage="finished", result="cancelled")
        return {"ok": True, "control_plane_destroyed": r.get("destroyed", 0), "also_destroyed": killed}

    def spend(self, days: int = 7) -> dict:
        return self.cp.spend(days)

    def health(self) -> dict:
        out: dict = {"problems": self.cfg.problems(), "providers": {}, "image": self.cfg.image,
                     "image_baked": self.cfg.image_is_baked, "storage": self.cfg.storage, "state_dir": str(self.cfg.home)}
        try:
            v = subprocess.run([self.cfg.blender_exe, "--version"], capture_output=True, text=True, timeout=60)
            out["blender"] = (v.stdout.splitlines() or ["?"])[0]
        except Exception as e:
            out["blender"] = f"not runnable: {e}"
            out["problems"].append(f"Blender not runnable at {self.cfg.blender_exe}")
        try:
            if not self.cfg.cp_url:
                out["control_plane"] = f"not set up yet: follow {SETUP_URL}, then put its address in RB_CP_URL"
                h = None
            elif not self.cfg.cp_url.startswith(("http://", "https://")):
                out["control_plane"] = "not checked: RB_CP_URL must start with https://"
                h = None
            else:
                h = out["control_plane"] = self.cp.health()
            for p in self.cfg.providers:
                if h is not None and p != "local" and not h.get("reaper", {}).get(p):
                    out["problems"].append(f"control plane has no {p} API key: launches on {p} will be refused")
        except Exception as e:
            out["control_plane"] = f"unreachable: {e}"
        for p in self.cfg.providers:
            out["providers"][p] = "ready" if get_provider(p, self.cfg).can_launch() else "no API key"
        if not self.cfg.image_is_baked:
            out["tip"] = ("Stock image: each machine installs Blender on paid time. Publish the prepared package "
                          "(worker/pack_blender.sh + render-broker publish-blender) to keep that short.")
        return out

    # ------------------------------------------------------------ supervisor

    def start_supervisor(self) -> None:
        if self._sup and self._sup.is_alive():
            return
        self._sup = threading.Thread(target=self._supervise, daemon=True, name="rb-supervisor")
        self._sup.start()

    def _supervise(self) -> None:
        while not self._stop.is_set():
            try:
                self.supervise_once()
            except Exception:
                traceback.print_exc()
            self._stop.wait(15)

    def supervise_once(self) -> None:
        if not (self.cfg.cp_url and self.cfg.admin_token):
            return
        if "local" in self.cfg.providers and time.time() - getattr(self, "_last_reap", 0) > 30:
            # `wrangler dev` does not fire cron triggers; in production the 1-minute cron does this
            self._last_reap = time.time()
            try:
                self.cp.reap()
            except Exception:
                pass
        jobs = self.cp.list_jobs(50).get("jobs", [])
        for j in jobs:
            jid = j["id"]
            st = self.store.load(jid)
            if j["status"] == "active":
                if not self.cp.claim_job(jid, self.owner):
                    continue
                try:
                    self.ensure_capacity(jid)
                except Exception as e:
                    log.warning("ensure_capacity %s: %s", jid, e)
            elif st and st.get("stage") not in ("finished",) and j["status"] in FINISHED | {"paused_budget"}:
                self._finalize(jid, j["status"])

    def _finalize(self, job_id: str, result: str) -> None:
        d = self.cp.get_job(job_id)
        spec = d["job"].get("spec") or {}
        meta = {v["name"]: v for v in spec.get("views", [])}
        obs = [{"render_s": t["render_s"], "gpu_name": t["gpu_name"], "peak_vram_mb": t["peak_vram_mb"],
                "backend": (t.get("backend") or "").lower() or None,
                "mp": meta.get(t["name"], {}).get("mp"), "eff": meta.get(t["name"], {}).get("eff")}
               for t in d["tasks"] if t["status"] == "done"]
        if spec.get("calib_key") and obs:
            self.calib.record(spec["calib_key"], obs)
        for t in d["tasks"]:  # which backend each provider really gave Blender (e.g. Salad: CUDA, no OptiX)
            if t["status"] == "done" and t.get("provider") and t.get("backend"):
                self.calib.record_backend(t["provider"], t["backend"].lower())
        for w in d["workers"]:  # real paid boot per provider (billing start -> ready, image download included)
            if w.get("job_id") != job_id or w.get("provider") == "local" or w.get("end_reason") in (
                    "boot_failed", "rejected_after_boot"):
                continue
            paid = (w["ready_at"] - w["registered_at"]) if w.get("ready_at") and w.get("registered_at") else w.get("boot_s")
            if paid:
                self.calib.record_boot(w["provider"], self.boot_key(), float(paid))
        fetched = None
        if any(t["status"] == "done" for t in d["tasks"]):
            try:
                fetched = self.fetch(job_id)
            except Exception as e:
                log.warning("auto-fetch %s failed: %s", job_id, e)
        self.store.update(job_id, stage="finished", result=result, cost_usd=round(float(d["job"]["live_cost_usd"]), 4),
                          fetched=(fetched or {}).get("files"))
