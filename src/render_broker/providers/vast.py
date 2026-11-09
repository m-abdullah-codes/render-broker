"""Vast.ai marketplace. Per-second billing, checked against Vast's own per-instance charges (2026-11-09):
  * GPU time is billed from container start; not while the image downloads ("Loading"). Disk is billed from
    rental, but costs next to nothing. Slow hosts are still killed early: waiting for them costs time.
  * Shutdown: a plain DELETE kept the GPU billed 59-227 s after the call (5 machines); STOPPING first ended
    it ~26 s after the call (2026-11-10). So machines are stopped, and deleted once down (control plane
    reaper). The planner counts the remaining ~30 s per machine (RB_VAST_TEARDOWN_S).
Each machine gets a per-instance key so it can destroy itself.

Two kinds of offers:
  on-demand      fixed price, never taken away.
  interruptible  you bid; 25-55% cheaper, but a renter paying more (or any on-demand renter) can stop the
                 machine. The view in progress is then re-rendered elsewhere. Only cheapest/medium use them."""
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

    def _query(self, gpu_name: str, disk_gb: int, kind: str = "on-demand") -> list[dict]:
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
            "type": kind,                      # "on-demand" | "bid" (interruptible)
            "allocated_storage": disk_gb,
            "order": [["min_bid" if kind == "bid" else "dph_total", "asc"]],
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
        out = self._offers(rows, min_vram_mb, interruptible=False)
        if self.cfg.vast_interruptible and self.cfg.allow_interruptible and out:
            # Interruptible prices for the GPU models that are good value on-demand (saves API calls).
            best: dict[str, float] = {}
            for o in out:
                best[o.gpu_name] = min(best.get(o.gpu_name, 9e9), o.cost_per_work_hr)
            floor = min(best.values())
            bid_names = [n for n, c in sorted(best.items(), key=lambda kv: kv[1]) if c <= floor * 2.0][:12]
            bid_rows: list[dict] = []
            with ThreadPoolExecutor(max_workers=3) as ex:
                for res in ex.map(lambda n: self._query(n, disk_gb, "bid"), bid_names):
                    bid_rows.extend(res)
            out += self._offers(bid_rows, min_vram_mb, interruptible=True)
        return out

    def _offers(self, rows: list[dict], min_vram_mb: int, interruptible: bool) -> list[Offer]:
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
            if interruptible:
                # bid a little above the current minimum so we are not the first to be outbid
                bid = round(float(x.get("min_bid") or 0) * self.cfg.vast_bid_margin, 4)
                if bid <= 0:
                    continue
                price = bid + float(x.get("storage_total_cost") or 0)
            else:
                bid, price = 0.0, float(x.get("dph_total") or 0)
            out.append(Offer(
                provider="vast",
                offer_id=("bid:" if interruptible else "") + str(x["id"]),
                gpu_name=name,
                vram_mb=vram,
                price_hr=price,
                inet_down_mbps=float(x.get("inet_down") or 100),
                inet_up_mbps=float(x.get("inet_up") or 50),
                bw_down_usd_per_gb=down_cost,
                bw_up_usd_per_gb=up_cost,
                reliability=float(x.get("reliability2") or x.get("reliability") or 0.9),
                interruptible=interruptible,
                # image pull: GPU not billed yet (small stock image ~25 s; a 1 GB+ baked image ~120 s)
                boot_unbilled_s=120 if baked else 25,
                # paid boot = bootstrap + prepared Blender package (~20 s measured; 45 s assumed until the
                # first job is measured, then the measured median replaces it)
                boot_billed_s=8 if baked else 45,
                teardown_billed_s=self.cfg.vast_teardown_s,
                available=1,
                location=str(x.get("geolocation") or ""),
                extra={"machine_id": x.get("machine_id"), "host_id": x.get("host_id"), "bid": bid},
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
        ask_id = offer.offer_id.removeprefix("bid:")
        if offer.interruptible:
            body["price"] = offer.extra["bid"]       # interruptible: our bid in $/hour for the machine
        r = httpx.put(f"{API}/asks/{ask_id}/", json=body, headers=self._headers(), timeout=60)
        if r.status_code in (400, 404, 410) or (r.status_code == 200 and not r.json().get("success")):
            raise OfferGone(f"vast offer {offer.offer_id} not available: {r.text[:300]}")
        r.raise_for_status()
        return [str(r.json()["new_contract"])]

    def destroy(self, instance_id: str) -> bool:
        """STOP the machine; the control plane's reaper deletes it once it is down. A stop ends GPU billing
        ~26 s after the call, a plain DELETE 59-227 s after (measured against Vast's charges, 2026-11-10).
        If the stop is refused, delete instead."""
        r = httpx.put(f"{API}/instances/{instance_id}/", json={"state": "stopped"}, headers=self._headers(), timeout=30)
        if r.status_code == 404:
            return True
        if r.status_code == 200:
            try:
                ok = r.json().get("success", True)
            except Exception:
                ok = True
            if ok:
                return True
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
