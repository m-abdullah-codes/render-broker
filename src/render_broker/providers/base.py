from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from ..config import Config
from ..planner import Offer


@dataclass
class LaunchSpec:
    """Everything a machine needs to boot. No storage or provider credentials are ever passed to machines."""

    label: str                      # rb-<pool_id>; the reaper only ever touches machines with this prefix
    image: str
    env: dict[str, str]
    command: list[str]
    disk_gb: int = 30
    image_login: str = ""
    memory_mb: int = 16384          # Salad only
    cpus: int = 8                   # Salad only
    extra: dict = field(default_factory=dict)


def boot_command(cp_url: str, baked: bool) -> list[str]:
    """Command a machine runs at start. Stock images fetch bootstrap.py from the control plane."""
    if baked:
        return ["python3", "/opt/rb/bootstrap.py"]
    # explicit User-Agent: Cloudflare answers 403 to the default "Python-urllib" one
    fetch = (
        "import os,urllib.request as u;"
        "r=u.Request(os.environ['CP_URL']+'/v1/agent/bootstrap.py',headers={'User-Agent':'render-broker-agent/1.0'});"
        "open('/tmp/rb_bootstrap.py','wb').write(u.urlopen(r,timeout=60).read())"
    )
    return ["bash", "-c", f'python3 -c "{fetch}" && exec python3 -u /tmp/rb_bootstrap.py']


class Provider(ABC):
    name = "base"

    def __init__(self, cfg: Config):
        self.cfg = cfg

    @abstractmethod
    def can_launch(self) -> bool: ...

    @abstractmethod
    def search(self, min_vram_mb: int, disk_gb: int) -> list[Offer]: ...

    @abstractmethod
    def launch(self, offer: Offer, count: int, spec: LaunchSpec) -> list[str]:
        """Start `count` machines. Returns provider instance ids (Salad: the container group name)."""

    @abstractmethod
    def destroy(self, instance_id: str) -> bool: ...

    def list_ours(self) -> list[dict]:
        return []

    # Offers on marketplaces can vanish between search and launch.
    retryable_launch_errors: tuple[type[BaseException], ...] = ()
