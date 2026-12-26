"""Configuration: environment variables, optionally loaded from a .env file.

Lookup order for the .env file: $RB_ENV_FILE, ./.env, <repo>/.env, ~/.render-broker/.env.
Real environment variables always win over the file.
"""
from __future__ import annotations

import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _find_asset_dir(name: str) -> Path:
    # works both from a source checkout and from an installed wheel
    for base in (REPO_ROOT, Path(__file__).resolve().parent):
        p = base / name
        if p.exists():
            return p
    return REPO_ROOT / name


BLENDER_SCRIPTS = _find_asset_dir("blender_scripts")
WORKER_DIR = _find_asset_dir("worker")


def _load_env_file() -> dict[str, str]:
    candidates = [os.environ.get("RB_ENV_FILE"), Path.cwd() / ".env", REPO_ROOT / ".env",
                  Path.home() / ".render-broker" / ".env"]
    for c in candidates:
        if not c:
            continue
        p = Path(c)
        if p.is_file():
            out: dict[str, str] = {}
            for line in p.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                v = v.strip()
                if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
                    v = v[1:-1]
                else:
                    v = re.sub(r"\s+#.*$", "", v)  # inline comment: KEY=value   # note
                    if v.startswith("#"):
                        v = ""
                out[k.strip()] = v
            return out
    return {}


_FILE = _load_env_file()


def env(name: str, default: str = "") -> str:
    v = os.environ.get(name)
    if v is None:
        v = _FILE.get(name, default)
    return v


def env_float(name: str, default: float) -> float:
    try:
        return float(env(name, str(default)))
    except ValueError:
        return default


def env_int(name: str, default: int) -> int:
    return int(env_float(name, default))


def _default_blender() -> str:
    for c in (env("RB_BLENDER_EXE"), shutil.which("blender")):
        if c:
            return c
    for root in (r"C:\Program Files\Blender Foundation", r"D:\Program Files\Blender Foundation"):
        p = Path(root)
        if p.exists():
            exes = sorted(p.glob("Blender */blender.exe"))
            if exes:
                return str(exes[-1])
    for c in ("/Applications/Blender.app/Contents/MacOS/Blender", "/usr/bin/blender"):
        if Path(c).exists():
            return c
    return "blender"


@dataclass
class Config:
    cp_url: str = field(default_factory=lambda: env("RB_CP_URL").rstrip("/"))
    admin_token: str = field(default_factory=lambda: env("RB_ADMIN_TOKEN"))
    storage: str = field(default_factory=lambda: env("RB_STORAGE", "r2"))  # r2 | cp
    r2_account_id: str = field(default_factory=lambda: env("R2_ACCOUNT_ID"))
    r2_access_key_id: str = field(default_factory=lambda: env("R2_ACCESS_KEY_ID"))
    r2_secret_access_key: str = field(default_factory=lambda: env("R2_SECRET_ACCESS_KEY"))
    r2_bucket: str = field(default_factory=lambda: env("R2_BUCKET", "render-broker"))
    providers: list[str] = field(
        default_factory=lambda: [p.strip() for p in env("RB_PROVIDERS", "vast,salad,runpod").split(",") if p.strip()]
    )
    vast_api_key: str = field(default_factory=lambda: env("VAST_API_KEY"))
    runpod_api_key: str = field(default_factory=lambda: env("RUNPOD_API_KEY"))
    runpod_clouds: list[str] = field(
        default_factory=lambda: [c.strip().upper() for c in env("RUNPOD_CLOUDS", "COMMUNITY").split(",") if c.strip()]
    )
    salad_api_key: str = field(default_factory=lambda: env("SALAD_API_KEY"))
    salad_org: str = field(default_factory=lambda: env("SALAD_ORG"))
    salad_project: str = field(default_factory=lambda: env("SALAD_PROJECT"))
    salad_priorities: list[str] = field(
        default_factory=lambda: [p.strip() for p in env("SALAD_PRIORITIES", "batch,low,medium,high").split(",") if p.strip()]
    )
    blender_exe: str = field(default_factory=_default_blender)
    image: str = field(default_factory=lambda: env("RB_IMAGE", "python:3.12-slim-bookworm"))
    image_login: str = field(default_factory=lambda: env("RB_IMAGE_LOGIN"))
    image_is_baked: bool = field(default_factory=lambda: env("RB_IMAGE_BAKED", "auto") == "1"
                                 or (env("RB_IMAGE_BAKED", "auto") == "auto" and "rb-worker" in env("RB_IMAGE", "")))
    # Disk per machine is sized to the scene (Vast bills disk by the hour). RB_DISK_GB, if set, is the minimum.
    disk_gb: int = field(default_factory=lambda: env_int("RB_DISK_GB", 10))
    max_usd_per_job: float = field(default_factory=lambda: env_float("RB_MAX_USD_PER_JOB", 5.0))
    max_machines: int = field(default_factory=lambda: env_int("RB_MAX_MACHINES", 40))
    default_mode: str = field(default_factory=lambda: env("RB_DEFAULT_MODE", "cheapest"))
    # per-mode deadlines (minutes); ultrafast has none. Old names (BALANCED/FASTEST) still read.
    deadline_min_cheapest: float = field(default_factory=lambda: env_float("RB_DEADLINE_MIN_CHEAPEST", 480))
    deadline_min_medium: float = field(
        default_factory=lambda: env_float("RB_DEADLINE_MIN_MEDIUM", env_float("RB_DEADLINE_MIN_BALANCED", 60)))
    deadline_min_fast: float = field(
        default_factory=lambda: env_float("RB_DEADLINE_MIN_FAST", env_float("RB_DEADLINE_MIN_FASTEST", 20)))
    # GPU backend each provider gives Blender (optix | cuda). Learned from finished renders; these are the
    # starting assumptions. Salad: OptiX fails to load in its containers (seen 2026-11-09).
    provider_backend: dict = field(default_factory=lambda: dict(
        p.split("=", 1) for p in env("RB_PROVIDER_BACKEND", "salad=cuda,vast=optix,runpod=optix,local=cpu").split(",")
        if "=" in p))
    linger_s: int = field(default_factory=lambda: env_int("RB_LINGER_S", 60))
    min_reliability: float = field(default_factory=lambda: env_float("RB_MIN_RELIABILITY", 0.97))
    min_inet_mbps: float = field(default_factory=lambda: env_float("RB_MIN_INET_MBPS", 300))
    max_bandwidth_usd_per_tb: float = field(default_factory=lambda: env_float("RB_MAX_BANDWIDTH_USD_PER_TB", 20))
    allow_interruptible: bool = field(default_factory=lambda: env("RB_ALLOW_INTERRUPTIBLE", "1") == "1")
    # Vast interruptible (bid) machines for cheapest/medium; bid = current minimum x margin
    vast_interruptible: bool = field(default_factory=lambda: env("RB_VAST_INTERRUPTIBLE", "1") == "1")
    vast_bid_margin: float = field(default_factory=lambda: env_float("RB_VAST_BID_MARGIN", 1.15))
    # Seconds Vast still bills after we shut a machine down. Machines are STOPPED (then deleted): billing ended
    # ~26 s after the stop call; a plain DELETE kept it going 59-227 s (Vast's own per-instance charges,
    # 2026-11-10). 40 s leaves a margin. Must match the control plane's VAST_TEARDOWN_SECONDS.
    vast_teardown_s: float = field(default_factory=lambda: env_float("RB_VAST_TEARDOWN_S", 40))
    max_samples: int = field(default_factory=lambda: env_int("RB_MAX_SAMPLES", 4096))
    home: Path = field(default_factory=lambda: Path(env("RB_HOME", str(Path.home() / ".render-broker"))).expanduser())

    def state_dir(self, *parts: str) -> Path:
        p = self.home.joinpath(*parts)
        p.mkdir(parents=True, exist_ok=True)
        return p

    def problems(self) -> list[str]:
        out = []
        if not self.cp_url:
            out.append("RB_CP_URL is not set (deploy controlplane/ and put its URL here)")
        elif not self.cp_url.startswith(("http://", "https://")):
            out.append(f"RB_CP_URL must start with https:// (it is {self.cp_url!r})")
        if not self.admin_token:
            out.append("RB_ADMIN_TOKEN is not set (same value as the control plane's ADMIN_TOKEN secret)")
        if self.storage == "r2" and not (self.r2_account_id and self.r2_access_key_id and self.r2_secret_access_key):
            out.append("RB_STORAGE=r2 needs R2_ACCOUNT_ID, R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY")
        live = [p for p in self.providers if p != "local"]
        keyed = {"vast": self.vast_api_key, "runpod": self.runpod_api_key,
                 "salad": self.salad_api_key and self.salad_org and self.salad_project}
        if live and not any(keyed.get(p) for p in live):
            out.append("no provider API key set (VAST_API_KEY / SALAD_API_KEY+SALAD_ORG+SALAD_PROJECT / RUNPOD_API_KEY)")
        return out


_CFG: Config | None = None


def get_config() -> Config:
    global _CFG
    if _CFG is None:
        _CFG = Config()
    return _CFG
