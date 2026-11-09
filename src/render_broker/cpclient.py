"""Client for the control plane admin API."""
from __future__ import annotations

import httpx

from .config import Config


class CPError(RuntimeError):
    def __init__(self, status: int, msg: str):
        super().__init__(f"control plane {status}: {msg}")
        self.status = status


class CPClient:
    def __init__(self, cfg: Config):
        self.base = cfg.cp_url
        self.h = {"Authorization": f"Bearer {cfg.admin_token}"}

    def _req(self, method: str, path: str, **kw) -> dict:
        r = httpx.request(method, self.base + path, headers=self.h, timeout=kw.pop("timeout", 45), **kw)
        if r.status_code >= 400:
            try:
                msg = r.json().get("error", r.text)
            except Exception:
                msg = r.text
            raise CPError(r.status_code, str(msg)[:500])
        return r.json() if r.content else {}

    def health(self) -> dict:
        return self._req("GET", "/v1/health")

    def create_job(self, body: dict) -> dict:
        return self._req("POST", "/v1/jobs", json=body)

    def get_job(self, job_id: str) -> dict:
        return self._req("GET", f"/v1/jobs/{job_id}")

    def list_jobs(self, limit: int = 20) -> dict:
        return self._req("GET", "/v1/jobs", params={"limit": limit})

    def cancel_job(self, job_id: str) -> dict:
        return self._req("POST", f"/v1/jobs/{job_id}/cancel")

    def claim_job(self, job_id: str, owner: str) -> bool:
        return bool(self._req("POST", f"/v1/jobs/{job_id}/claim", json={"owner": owner}).get("owned"))

    def create_pool(self, **body) -> dict:
        return self._req("POST", "/v1/pools", json=body)

    def add_pool_instance(self, pool_id: str, instance_id: str, host_ref: str | None = None) -> dict:
        return self._req("POST", f"/v1/pools/{pool_id}/instances", json={"instance_id": instance_id, "host_ref": host_ref})

    def bad_hosts(self) -> dict:
        return self._req("GET", "/v1/bad_hosts")

    def patch_pool(self, pool_id: str, **body) -> dict:
        return self._req("PATCH", f"/v1/pools/{pool_id}", json=body)

    def capacity(self, vram_mb: int, series: str) -> dict:
        return self._req("GET", "/v1/capacity", params={"vram_mb": vram_mb, "series": series})

    def spend(self, days: int = 7) -> dict:
        return self._req("GET", "/v1/spend", params={"days": days})

    def reap(self) -> dict:
        return self._req("POST", "/v1/reap", timeout=120)
