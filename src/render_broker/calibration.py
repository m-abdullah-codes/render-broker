"""Learns how long your scenes really take, so estimates get better after every job.

Work model: seconds on an RTX 5090  =  k x megapixels x effective_samples + 3
  effective_samples = samples x 0.5 with adaptive sampling (threshold >= 0.01), x 0.7 below that, x 1.0 off
  k prior = 0.042  (an 8K x 4K equirect interior at 512 adaptive samples ~ 6 min on a 5090)
After each job, k is re-fitted per scene from the measured render seconds (normalised by GPU speed)
and the global prior moves toward what your scenes actually do. Peak VRAM is remembered per scene.
"""
from __future__ import annotations

import hashlib
import json
import statistics
import threading
from pathlib import Path

from . import gpus

PRIOR_K = 0.042
CONST_S = 3.0
MIN_GLOBAL_WORK_S = 30.0          # renders shorter than this (in RTX 5090 seconds) never move the global prior
GLOBAL_K_MIN, GLOBAL_K_MAX = 0.005, 0.2


def eff_samples(samples: int, adaptive_threshold: float | None) -> float:
    if adaptive_threshold is None or adaptive_threshold <= 0:
        return float(samples)
    return samples * (0.5 if adaptive_threshold >= 0.01 else 0.7)


def scene_key(blend_path: str, scene: str) -> str:
    return hashlib.sha1(f"{str(Path(blend_path).resolve()).lower()}|{scene}".encode()).hexdigest()[:16]


class Calibration:
    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        try:
            self.data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            self.data = {"global_k": PRIOR_K, "scenes": {}}
        if not GLOBAL_K_MIN <= float(self.data.get("global_k", PRIOR_K)) <= GLOBAL_K_MAX or not self.data.get("prior_v2"):
            # prior from before v2 was moved by tiny test renders: start again from the default
            self.data["global_k"] = PRIOR_K
            self.data["prior_v2"] = True

    def _save(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=1), encoding="utf-8")
        tmp.replace(self.path)

    def k(self, key: str) -> tuple[float, bool]:
        s = self.data["scenes"].get(key)
        if s and s.get("k"):
            return float(s["k"]), True
        return float(self.data.get("global_k", PRIOR_K)), False

    def work_s(self, key: str, megapixels: float, eff: float) -> float:
        k, _ = self.k(key)
        return k * megapixels * eff + CONST_S

    def peak_vram_mb(self, key: str) -> int:
        return int(self.data["scenes"].get(key, {}).get("peak_vram_mb") or 0)

    def record(self, key: str, observations: list[dict]) -> dict | None:
        """observations: [{render_s, gpu_name, backend, mp, eff, peak_vram_mb}] from finished views.
        The backend (optix/cuda) matters: a CUDA render is slower on the same card, so it is normalised
        with the CUDA speed and k stays a property of the scene, not of the provider."""
        ks, peaks, big = [], [], []
        for o in observations:
            if (o.get("backend") or "optix") == "cpu":
                continue  # local simulator: says nothing about GPU render time
            sp = gpus.speed(o.get("gpu_name") or "", o.get("backend") or "optix")
            if not o.get("render_s") or sp <= 0 or not o.get("mp") or not o.get("eff"):
                if o.get("peak_vram_mb"):
                    peaks.append(int(o["peak_vram_mb"]))
                continue
            k = max(0.0, (float(o["render_s"]) * sp - CONST_S)) / (float(o["mp"]) * float(o["eff"]))
            ks.append(k)
            if float(o["render_s"]) * sp >= MIN_GLOBAL_WORK_S:
                big.append(k)
            if o.get("peak_vram_mb"):
                peaks.append(int(o["peak_vram_mb"]))
        if not ks and not peaks:
            return None
        with self.lock:
            s = self.data["scenes"].setdefault(key, {})
            if ks:
                med = statistics.median(ks)
                n_old = int(s.get("n", 0))
                s["k"] = med if not n_old else (s["k"] * min(n_old, 20) + med * len(ks)) / (min(n_old, 20) + len(ks))
                s["n"] = n_old + len(ks)
            if big:
                # Only real renders move the prior for NEW scenes: a 3-second test render is mostly fixed
                # overhead and once pushed it 8x too high, which made the planner launch extra machines.
                g = float(self.data.get("global_k", PRIOR_K))
                self.data["global_k"] = min(GLOBAL_K_MAX, max(GLOBAL_K_MIN, 0.7 * g + 0.3 * statistics.median(big)))
            if peaks:
                s["peak_vram_mb"] = max(int(s.get("peak_vram_mb") or 0), max(peaks))
            self._save()
            return dict(s)

    # ---- which GPU backend each provider really delivers (OptiX can be missing, e.g. Salad's containers)

    def record_backend(self, provider: str, backend: str) -> None:
        if backend not in ("optix", "cuda"):
            return
        with self.lock:
            hist = self.data.setdefault("backends", {}).setdefault(provider, [])
            hist.append(backend)
            del hist[:-20]  # last 20 renders
            self._save()

    def provider_backend(self, provider: str) -> str | None:
        """Majority backend over the last renders on this provider, None if never observed."""
        hist = self.data.get("backends", {}).get(provider) or []
        if not hist:
            return None
        return "optix" if hist.count("optix") * 2 >= len(hist) else "cuda"

    # ---- real paid boot time (start of billing -> ready), per provider and boot profile (image + procedure).
    # Start of billing: container start on Vast and Salad (the image download is not billed), rental on RunPod.

    def record_boot(self, provider: str, image: str, boot_s: float) -> None:
        if not boot_s or boot_s <= 0:
            return
        with self.lock:
            hist = self.data.setdefault("paid_boots", {}).setdefault(f"{provider}|{image}", [])
            hist.append(round(float(boot_s), 1))
            del hist[:-20]
            self._save()

    def boot_estimate(self, provider: str, image: str) -> float | None:
        """Median measured paid boot seconds for this provider + image, None if never measured."""
        hist = self.data.get("paid_boots", {}).get(f"{provider}|{image}") or []
        return float(statistics.median(hist)) if hist else None
