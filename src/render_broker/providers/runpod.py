"""RunPod pods (Community or Secure cloud). Per-millisecond billing; the image pull is probably billed,
so RunPod is the fallback when Vast/Salad are short of stock."""
from __future__ import annotations

import httpx

from .. import gpus
from ..planner import Offer
from .base import LaunchSpec, Provider

REST = "https://rest.runpod.io/v1"
GQL = "https://api.runpod.io/graphql"

# Fallback community/secure $/h (runpod.io/pricing, read 2026-11-07) when the live query fails.
STATIC = {
    "NVIDIA GeForce RTX 5090": (32, 0.69, 1.19),
    "NVIDIA GeForce RTX 4090": (24, 0.34, 0.89),
    "NVIDIA GeForce RTX 3090": (24, 0.22, 0.50),
    "NVIDIA RTX A5000": (24, 0.16, 0.27),
    "NVIDIA RTX A6000": (48, 0.33, 0.59),
    "NVIDIA A40": (48, 0.35, 0.59),
    "NVIDIA L40S": (48, 0.79, 1.09),
    "NVIDIA L40": (48, 0.69, 0.82),
    "NVIDIA RTX 6000 Ada Generation": (48, 0.74, 0.99),
    "NVIDIA RTX PRO 6000 Blackwell Workstation Edition": (96, 1.69, 2.49),
    "NVIDIA L4": (24, 0.44, 0.59),
}

_QUERY = """
query GpuTypes {
  gpuTypes {
    id displayName memoryInGb communityPrice securePrice
    community: lowestPrice(input: {gpuCount: 1, secureCloud: false}) { uninterruptablePrice stockStatus }
    secure: lowestPrice(input: {gpuCount: 1, secureCloud: true}) { uninterruptablePrice stockStatus }
  }
}"""


class RunPodProvider(Provider):
    name = "runpod"

    def _h(self) -> dict:
        return {"Authorization": f"Bearer {self.cfg.runpod_api_key}"}

    def can_launch(self) -> bool:
        return bool(self.cfg.runpod_api_key)

    def search(self, min_vram_mb: int, disk_gb: int) -> list[Offer]:
        rows: list[tuple[str, int, dict[str, float | None]]] = []
        try:
            r = httpx.post(GQL, json={"query": _QUERY}, headers=self._h(), timeout=30)
            r.raise_for_status()
            for g in r.json()["data"]["gpuTypes"]:
                prices = {}
                for cloud, key in (("COMMUNITY", "community"), ("SECURE", "secure")):
                    lp = g.get(key) or {}
                    if lp.get("stockStatus") and lp.get("uninterruptablePrice"):
                        prices[cloud] = float(lp["uninterruptablePrice"])
                rows.append((g["id"], int(g.get("memoryInGb") or 0), prices))
        except Exception:
            rows = [(gid, mem, {"COMMUNITY": c, "SECURE": s}) for gid, (mem, c, s) in STATIC.items()]
        out = []
        baked = self.cfg.image_is_baked
        for gid, mem_gb, prices in rows:
            if not gpus.known(gid) or mem_gb * 1024 < min_vram_mb:
                continue
            for cloud in self.cfg.runpod_clouds:
                p = prices.get(cloud)
                if not p:
                    continue
                out.append(Offer(
                    provider="runpod", offer_id=f"{gid}|{cloud}", gpu_name=gid, vram_mb=mem_gb * 1024, price_hr=p,
                    inet_down_mbps=800, inet_up_mbps=400, reliability=0.99 if cloud == "SECURE" else 0.97,
                    boot_unbilled_s=0, boot_billed_s=60 if baked else 130,  # image pull likely billed on RunPod
                    available=10, extra={"cloud": cloud, "tier": cloud.lower()},
                ))
        return out

    def launch(self, offer: Offer, count: int, spec: LaunchSpec) -> list[str]:
        gid, cloud = offer.offer_id.split("|", 1)
        ids = []
        for i in range(count):
            body = {
                "name": f"{spec.label}-{i}",
                "imageName": spec.image,
                "gpuTypeIds": [gid],
                "gpuCount": 1,
                "cloudType": cloud,
                "containerDiskInGb": spec.disk_gb,
                "volumeInGb": 0,
                "env": spec.env,
                "dockerStartCmd": spec.command,
                "minDownloadMbps": int(self.cfg.min_inet_mbps),
                "interruptible": False,
            }
            r = httpx.post(f"{REST}/pods", json=body, headers=self._h(), timeout=60)
            if r.status_code >= 400:
                if ids:
                    break  # partial capacity is fine
                raise RuntimeError(f"runpod create failed: {r.status_code} {r.text[:300]}")
            ids.append(str(r.json()["id"]))
        return ids

    def destroy(self, instance_id: str) -> bool:
        r = httpx.delete(f"{REST}/pods/{instance_id}", headers=self._h(), timeout=30)
        return r.status_code in (200, 204, 404)

    def list_ours(self) -> list[dict]:
        r = httpx.get(f"{REST}/pods", headers=self._h(), timeout=30)
        r.raise_for_status()
        data = r.json()
        pods = data if isinstance(data, list) else data.get("pods", [])
        return [{"id": p["id"], "label": p.get("name", ""), "status": p.get("desiredStatus"), "dph": p.get("costPerHr")}
                for p in pods if str(p.get("name", "")).startswith("rb-")]
