"""Object storage for scenes, textures and results.

r2 : direct to Cloudflare R2 over the S3 API (no size limits, free egress). Production default.
cp : through the control plane Worker (no extra keys; uploads limited to 100 MB per file by Cloudflare).
     Used by the local test setup.

Keys are content-addressed (assets/<sha256><ext>, scenes/<sha256>.blend), so a texture is uploaded
once, ever, no matter how many projects use it.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from urllib.parse import quote

import httpx

from .config import Config


class Storage:
    def exists(self, key: str) -> bool: ...
    def put_file(self, key: str, path: Path, content_type: str = "application/octet-stream") -> None: ...
    def get_file(self, key: str, dest: Path) -> int: ...


class R2Storage(Storage):
    def __init__(self, cfg: Config):
        import boto3
        from botocore.config import Config as BotoConfig

        self.bucket = cfg.r2_bucket
        self.s3 = boto3.client(
            "s3",
            endpoint_url=f"https://{cfg.r2_account_id}.r2.cloudflarestorage.com",
            aws_access_key_id=cfg.r2_access_key_id,
            aws_secret_access_key=cfg.r2_secret_access_key,
            region_name="auto",
            config=BotoConfig(retries={"max_attempts": 5, "mode": "standard"}, max_pool_connections=16),
        )

    def exists(self, key: str) -> bool:
        try:
            self.s3.head_object(Bucket=self.bucket, Key=key)
            return True
        except Exception:
            return False

    def put_file(self, key: str, path: Path, content_type: str = "application/octet-stream") -> None:
        from boto3.s3.transfer import TransferConfig

        self.s3.upload_file(str(path), self.bucket, key, ExtraArgs={"ContentType": content_type},
                            Config=TransferConfig(multipart_threshold=64 << 20, max_concurrency=8))

    def get_file(self, key: str, dest: Path) -> int:
        dest.parent.mkdir(parents=True, exist_ok=True)
        self.s3.download_file(self.bucket, key, str(dest))
        return dest.stat().st_size

    def ensure_lifecycle(self, days: int = 14) -> None:
        """Delete job outputs/logs after `days` so storage never grows without bound. Assets/scenes are kept."""
        self.s3.put_bucket_lifecycle_configuration(
            Bucket=self.bucket,
            LifecycleConfiguration={"Rules": [
                {"ID": "rb-expire-jobs", "Status": "Enabled", "Filter": {"Prefix": "jobs/"}, "Expiration": {"Days": days}},
                {"ID": "rb-expire-scenes", "Status": "Enabled", "Filter": {"Prefix": "scenes/"}, "Expiration": {"Days": 60}},
            ]},
        )


class CPStorage(Storage):
    def __init__(self, cfg: Config):
        self.base = cfg.cp_url + "/v1/admin/blob/"
        self.h = {"Authorization": f"Bearer {cfg.admin_token}"}

    def _url(self, key: str) -> str:
        return self.base + quote(key, safe="/")

    def exists(self, key: str) -> bool:
        return httpx.head(self._url(key), headers=self.h, timeout=30).status_code == 200

    def put_file(self, key: str, path: Path, content_type: str = "application/octet-stream") -> None:
        size = path.stat().st_size
        if size > 95 * 1024 * 1024:
            raise RuntimeError(f"{path.name} is {size/1e6:.0f} MB; RB_STORAGE=cp is limited to ~95 MB per file. Use RB_STORAGE=r2.")
        with open(path, "rb") as f:
            r = httpx.put(self._url(key), content=f, headers={**self.h, "content-type": content_type,
                                                              "content-length": str(size)}, timeout=600)
        r.raise_for_status()

    def get_file(self, key: str, dest: Path) -> int:
        dest.parent.mkdir(parents=True, exist_ok=True)
        n = 0
        with httpx.stream("GET", self._url(key), headers=self.h, timeout=600) as r:
            r.raise_for_status()
            with open(str(dest) + ".part", "wb") as f:
                for chunk in r.iter_bytes(1 << 20):
                    f.write(chunk)
                    n += len(chunk)
        Path(str(dest) + ".part").replace(dest)
        return n


class UploadIndex:
    """Remembers which content-addressed keys are already uploaded, so we skip even the HEAD request."""

    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        try:
            self.data: dict[str, dict] = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            self.data = {}

    def has(self, key: str) -> bool:
        return key in self.data

    def add(self, key: str, size: int, src: str) -> None:
        with self.lock:
            self.data[key] = {"size": size, "src": src}
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data), encoding="utf-8")
            tmp.replace(self.path)


def get_storage(cfg: Config) -> Storage:
    return R2Storage(cfg) if cfg.storage == "r2" else CPStorage(cfg)
