"""SaladCloud: consumer GPUs, the lowest price per unit of work. Allocation, image download and
cold start are free; only running seconds are billed. Lower priorities can be preempted (the
control plane re-queues the view). Machines are launched as a container group with N replicas."""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor

import httpx

from .. import gpus
from ..planner import Offer
from .base import LaunchSpec, Provider

API = "https://api.salad.com/api/public"

# Fallback $/GPU-hour by priority (salad.com/pricing, read 2026-11-07): high, medium, low, batch(lowest)
STATIC = {
    "RTX 5090 (32 GB)": (0.600, 0.483, 0.367, 0.250),
    "RTX 4090 (24 GB)": (0.440, 0.347, 0.253, 0.160),
    "RTX 5080 (16 GB)": (0.320, 0.263, 0.207, 0.150),
    "RTX 5070 Ti (16 GB)": (0.270, 0.213, 0.157, 0.100),
    "RTX 4080 (16 GB)": (0.270, 0.217, 0.163, 0.110),
    "RTX 4070 Ti Super (16 GB)": (0.240, 0.190, 0.140, 0.090),
    "RTX 3090 Ti (24 GB)": (0.220, 0.180, 0.140, 0.100),
    "RTX 3090 (24 GB)": (0.200, 0.163, 0.127, 0.090),
    "RTX 5060 Ti (16 GB)": (0.155, 0.127, 0.098, 0.070),
    "RTX 4060 Ti (16 GB)": (0.140, 0.120, 0.100, 0.080),
}
PRIORITIES = ("high", "medium", "low", "batch")


def _vram_gb(name: str) -> int:
    m = re.search(r"(\d+)\s*GB", name, re.I)
    return int(m.group(1)) if m else gpus.GPUS.get(gpus.canonical(name), (0, 0, 0))[1]


class SaladProvider(Provider):
    name = "salad"

    def _h(self) -> dict:
        return {"Salad-Api-Key": self.cfg.salad_api_key}

    def _base(self) -> str:
        return f"{API}/organizations/{self.cfg.salad_org}"

    def can_launch(self) -> bool:
        return bool(self.cfg.salad_api_key and self.cfg.salad_org and self.cfg.salad_project)

    def _classes(self) -> list[tuple[str, str, dict[str, float]]]:
        """(class id, name, {priority: price})"""
        if self.can_launch():
            try:
                r = httpx.get(f"{self._base()}/gpu-classes", headers=self._h(), timeout=30)
                r.raise_for_status()
                out = []
                for c in r.json().get("items", []):
                    prices = {p["priority"]: float(p["price"]) for p in c.get("prices", []) if p.get("price")}
                    out.append((c["id"], c["name"], prices))
                if out:
                    return out
            except Exception:
                pass
        return [(f"static:{n}", n, dict(zip(PRIORITIES, p))) for n, p in STATIC.items()]

    def quota_remaining(self) -> int | None:
        """Replicas this organization may still start (quota minus replicas already used), None if unknown."""
        try:
            r = httpx.get(f"{self._base()}/quotas", headers=self._h(), timeout=20)
            r.raise_for_status()
            q = r.json()
            q = q.get("container_groups_quotas", q)
            return max(0, int(q["container_replicas_quota"]) - int(q.get("container_replicas_used", 0)))
        except Exception:
            return None

    def availability(self, class_id: str, memory_mb: int, disk_gb: int) -> dict[str, int] | None:
        """Machines online right now per priority for one GPU class and our resource request."""
        try:
            r = httpx.post(f"{self._base()}/availability/sce-gpu-availability", headers=self._h(), timeout=20,
                           json={"gpu_classes": [class_id], "memory": memory_mb, "storage_amount": disk_gb * 1024 ** 3})
            r.raise_for_status()
            a = r.json()
            return {p: int(a.get(f"available_gpu_{p}") or 0) for p in PRIORITIES}
        except Exception:
            return None

    def search(self, min_vram_mb: int, disk_gb: int) -> list[Offer]:
        baked = self.cfg.image_is_baked
        classes = [(cid, name, prices) for cid, name, prices in self._classes()
                   if gpus.known(name) and _vram_gb(name) * 1024 >= min_vram_mb]
        live = self.can_launch() and classes and not classes[0][0].startswith("static:")
        remaining = self.quota_remaining() if live else None
        if remaining == 0:
            return []  # every replica in the quota is already in use
        counts: dict[str, dict[str, int] | None] = {}
        if live:
            # same resources launch() asks for, so the counts are machines that can really take the job
            with ThreadPoolExecutor(max_workers=6) as ex:
                for cid, res in zip([c[0] for c in classes],
                                    ex.map(lambda c: self.availability(c[0], 16384, disk_gb), classes)):
                    counts[cid] = res
        out = []
        for cid, name, prices in classes:
            for prio in self.cfg.salad_priorities:
                price = prices.get(prio)
                if not price:
                    continue
                if live:
                    seen = (counts.get(cid) or {}).get(prio) if counts.get(cid) is not None else 3  # unknown: be modest
                    available = min(seen, remaining) if remaining is not None else seen
                    if available <= 0:
                        continue  # nobody online at this priority: planning on it would only stall the job
                else:
                    seen, available = None, 20  # list prices only (no API key): market display, never launched
                extra = {"tier": prio, "class_id": cid, "online": seen}
                if remaining is not None:
                    extra["provider_cap"] = remaining  # shared by all Salad offers: org-wide replica quota
                out.append(Offer(
                    provider="salad", offer_id=f"{cid}|{prio}", gpu_name=name, vram_mb=_vram_gb(name) * 1024,
                    price_hr=price,
                    inet_down_mbps=250, inet_up_mbps=60,           # home connections
                    reliability=0.9 if prio in ("low", "batch") else 0.95,
                    interruptible=prio in ("low", "batch"),
                    boot_unbilled_s=300,                           # allocation + download are free, but slow
                    boot_billed_s=8 if baked else 70,
                    available=available, extra=extra,
                ))
        return out

    def launch(self, offer: Offer, count: int, spec: LaunchSpec) -> list[str]:
        cid, prio = offer.offer_id.split("|", 1)
        if cid.startswith("static:"):
            raise RuntimeError("Salad GPU class ids unavailable (check SALAD_API_KEY/SALAD_ORG)")
        name = spec.label[:63]
        body = {
            "name": name,
            "display_name": name,
            "container": {
                "image": spec.image,
                "command": spec.command,
                "environment_variables": spec.env,
                "priority": prio,
                "image_caching": True,
                "resources": {
                    "cpu": spec.cpus,
                    "memory": spec.memory_mb,
                    "gpu_classes": [cid],
                    "storage_amount": spec.disk_gb * 1024 ** 3,
                    "shm_size": 2048,
                },
            },
            "replicas": count,
            "restart_policy": "never",
            "autostart_policy": True,
            "country_codes": [],
        }
        r = httpx.post(f"{self._base()}/projects/{self.cfg.salad_project}/containers", json=body, headers=self._h(), timeout=60)
        if r.status_code >= 400:
            raise RuntimeError(f"salad create failed: {r.status_code} {r.text[:400]}")
        return [name]

    def destroy(self, instance_id: str) -> bool:
        base = f"{self._base()}/projects/{self.cfg.salad_project}/containers/{instance_id}"
        httpx.post(f"{base}/stop", headers=self._h(), timeout=30)
        r = httpx.delete(base, headers=self._h(), timeout=30)
        return r.status_code in (200, 202, 204, 404)

    def list_ours(self) -> list[dict]:
        r = httpx.get(f"{self._base()}/projects/{self.cfg.salad_project}/containers", headers=self._h(), timeout=30)
        r.raise_for_status()
        return [{"id": g["name"], "label": g["name"], "status": (g.get("current_state") or {}).get("status"),
                 "replicas": g.get("replicas")} for g in r.json().get("items", []) if g["name"].startswith("rb-")]
