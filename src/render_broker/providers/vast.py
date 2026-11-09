"""Vast.ai marketplace. Per-second billing, no GPU charge while the image downloads ("Loading"),
and each machine gets a per-instance key so it can destroy itself."""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor

import httpx

from .. import gpus
from ..planner import Offer
from .base import LaunchSpec, Provider

API = "https://console.vast.ai/api/v0"

# gpu_name strings as Vast spells them (only models with a known Cycles score are worth asking for)
VAST_GPU_NAMES = [
    "RTX 5090", "RTX 4090", "RTX 3090", "RTX 3090 Ti", "RTX 5080", "RTX 4080", "RTX 4080S", "RTX 5070 Ti",
    "RTX 4070S Ti", "RTX 5070", "RTX 5060 Ti", "RTX 4060 Ti", "RTX 3080", "RTX A6000", "RTX A5000", "RTX A4000",
    "RTX 6000Ada", "RTX 5000Ada", "RTX 4000Ada", "RTX 2000Ada", "L40S", "L40", "L4", "A40", "A10",
    "RTX PRO 6000 WS", "RTX PRO 6000 S", "RTX PRO 6000 Max-Q", "RTX PRO 5000", "RTX PRO 4500", "RTX PRO 4000",
    "H100 PCIE", "H100 SXM", "H100 NVL", "H200", "A100 PCIE", "A100 SXM4",
]
DATACENTER_AI = {"H100 PCIE", "H100 SXM", "H100 NVL", "H200", "A100 PCIE", "A100 SXM4", "A10", "L4"}


class OfferGone(Exception):
    pass


class VastProvider(Provider):
    name = "vast"
    retryable_launch_errors = (OfferGone,)

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.cfg.vast_api_key}"} if self.cfg.vast_api_key else {}

    def can_launch(self) -> bool:
        return bool(self.cfg.vast_api_key)

    def _query(self, gpu_name: str, disk_gb: int) -> list[dict]:
        # The bundles API returns at most 64 offers per query, so we ask once per GPU model.
        # (cuda_max_good is filtered client-side: the server-side filter drops valid RTX 50xx hosts.)
        q = {
            "rentable": {"eq": True},
            "verified": {"eq": True},
            "num_gpus": {"eq": 1},
            "gpu_name": {"eq": gpu_name},
            "reliability2": {"gte": self.cfg.min_reliability},
            "inet_down": {"gte": self.cfg.min_inet_mbps},
            "disk_space": {"gte": disk_gb},
            "type": "on-demand",
            "allocated_storage": disk_gb,
            "order": [["dph_total", "asc"]],
            "limit": 64,
        }
        for attempt in range(4):
            r = httpx.get(f"{API}/bundles/", params={"q": json.dumps(q)}, headers=self._headers(), timeout=40)
            if r.status_code == 429:
                time.sleep(1.5 * 2 ** attempt)
                continue
            r.raise_for_status()
            return r.json().get("offers", [])
        return []

    def search(self, min_vram_mb: int, disk_gb: int) -> list[Offer]:
        names = []
        for n in VAST_GPU_NAMES:
            vram_gb = gpus.GPUS.get(gpus.canonical(n), (0, 0, 0))[1]
            if vram_gb * 1024 < min_vram_mb * 0.9:
                continue
            if n in DATACENTER_AI and min_vram_mb <= 48 * 1024:
                continue  # no RT cores: never the best value for Cycles unless the scene needs > 48 GB
            names.append(n)
        rows: list[dict] = []
        with ThreadPoolExecutor(max_workers=3) as ex:
            for res in ex.map(lambda n: self._query(n, disk_gb), names):
                rows.extend(res)
        out: list[Offer] = []
        max_bw = self.cfg.max_bandwidth_usd_per_tb / 1000
        for x in rows:
            name = x.get("gpu_name", "")
            if not gpus.known(name):
                continue
            vram = int(x.get("gpu_ram") or 0)
            if vram < min_vram_mb:
                continue
            if float(x.get("cuda_max_good") or 0) < gpus.min_cuda(name):
                continue
            down_cost = float(x.get("inet_down_cost") or 0)
            up_cost = float(x.get("inet_up_cost") or 0)
            if down_cost > max_bw or up_cost > max_bw:
                continue
            baked = self.cfg.image_is_baked
            out.append(Offer(
                provider="vast",
                offer_id=str(x["id"]),
                gpu_name=name,
                vram_mb=vram,
                price_hr=float(x.get("dph_total") or 0),
                inet_down_mbps=float(x.get("inet_down") or 100),
                inet_up_mbps=float(x.get("inet_up") or 50),
                bw_down_usd_per_gb=down_cost,
                bw_up_usd_per_gb=up_cost,
                reliability=float(x.get("reliability2") or x.get("reliability") or 0.9),
                interruptible=False,
                boot_unbilled_s=90,                      # image pull is free on Vast
                boot_billed_s=8 if baked else 70,        # stock image installs Blender on paid time
                available=1,
                location=str(x.get("geolocation") or ""),
                extra={"machine_id": x.get("machine_id"), "host_id": x.get("host_id")},
            ))
        return out

    def launch(self, offer: Offer, count: int, spec: LaunchSpec) -> list[str]:
        if count != 1:
            raise ValueError("a Vast offer is one machine")
        env_flags = " ".join(f"-e {k}={v}" for k, v in spec.env.items())
        body = {
            "client_id": "me",
            "image": spec.image,
            "disk": spec.disk_gb,
            "label": spec.label,
            "env": env_flags,
            "runtype": "args",
            "args": spec.command,
            "cancel_unavail": True,
            "target_state": "running",
        }
        if spec.image_login:
            body["image_login"] = spec.image_login
        r = httpx.put(f"{API}/asks/{offer.offer_id}/", json=body, headers=self._headers(), timeout=60)
        if r.status_code in (400, 404, 410) or (r.status_code == 200 and not r.json().get("success")):
            raise OfferGone(f"vast offer {offer.offer_id} not available: {r.text[:300]}")
        r.raise_for_status()
        return [str(r.json()["new_contract"])]

    def destroy(self, instance_id: str) -> bool:
        r = httpx.delete(f"{API}/instances/{instance_id}/", headers=self._headers(), timeout=30)
        return r.status_code in (200, 204, 404)

    def list_ours(self) -> list[dict]:
        # v0 GET /instances/ is retired (410 Gone); v1 is paginated (max 25 per page).
        out, token = [], None
        for _ in range(40):
            params = {"limit": 25}
            if token:
                params["after_token"] = token
            r = httpx.get("https://console.vast.ai/api/v1/instances/", params=params, headers=self._headers(), timeout=40)
            r.raise_for_status()
            data = r.json()
            for i in data.get("instances", []):
                if str(i.get("label") or "").startswith("rb-"):
                    out.append({"id": str(i["id"]), "label": i.get("label") or "", "status": i.get("actual_status"),
                                "gpu": i.get("gpu_name"), "dph": i.get("dph_total")})
            token = data.get("next_token")
            if not token:
                break
        return out
