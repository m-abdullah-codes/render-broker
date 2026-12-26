"""Command line for setup and for using the broker without an AI agent.

  render-broker health
  render-broker market --vram 16
  render-broker estimate scene.blend --quality final
  render-broker submit scene.blend --quality draft --wait
  render-broker status [JOB]
  render-broker fetch JOB
  render-broker cancel JOB
  render-broker spend --days 7
  render-broker reap                    # run the control plane reaper now
  render-broker instances               # list rb-* machines on every provider (direct API)
  render-broker gen-token               # a random ADMIN_TOKEN
  render-broker r2-lifecycle            # auto-delete old job outputs in R2
  render-broker export-assets --out worker/assets   # bake your uploaded asset library into the image
"""
from __future__ import annotations

import argparse
import json
import secrets
import shutil
import sys
import time
from pathlib import Path


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, default=str))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="render-broker")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("health")
    m = sub.add_parser("market")
    m.add_argument("--vram", type=float, default=16)
    m.add_argument("--top", type=int, default=15)
    for name in ("estimate", "submit"):
        s = sub.add_parser(name)
        s.add_argument("blend")
        s.add_argument("--cameras", nargs="*")
        s.add_argument("--quality", default="draft" if name == "submit" else "final")
        s.add_argument("--mode", help="cheapest (default) | medium | fast | ultrafast")
        s.add_argument("--max-usd", type=float)
        s.add_argument("--deadline-min", type=float)
        s.add_argument("--width", type=int)
        s.add_argument("--height", type=int)
        s.add_argument("--samples", type=int)
        s.add_argument("--max-texture", type=int, default=0)
        if name == "submit":
            s.add_argument("--format", default="jpg")
            s.add_argument("--dry-run", action="store_true")
            s.add_argument("--wait", action="store_true", help="block until finished and download results")
            s.add_argument("--out")
    st = sub.add_parser("status")
    st.add_argument("job", nargs="?")
    f = sub.add_parser("fetch")
    f.add_argument("job")
    f.add_argument("--out")
    c = sub.add_parser("cancel")
    c.add_argument("job")
    sp = sub.add_parser("spend")
    sp.add_argument("--days", type=int, default=7)
    sub.add_parser("reap")
    sub.add_parser("instances")
    sub.add_parser("gen-token")
    lc = sub.add_parser("r2-lifecycle")
    lc.add_argument("--days", type=int, default=14)
    pb = sub.add_parser("publish-blender", help="upload a package built by worker/pack_blender.sh")
    pb.add_argument("dir")
    ea = sub.add_parser("export-assets")
    ea.add_argument("--out", default="worker/assets")
    ea.add_argument("--min-uses", type=int, default=1)
    a = ap.parse_args(argv)

    if a.cmd == "gen-token":
        print(secrets.token_urlsafe(32))
        return

    from .broker import Broker
    from .config import get_config

    cfg = get_config()
    b = Broker(cfg)
    if a.cmd == "health":
        _print(b.health())
    elif a.cmd == "market":
        _print(b.market(a.vram, a.top))
    elif a.cmd == "estimate":
        _print(b.estimate(a.blend, a.cameras, a.quality, a.width, a.height, a.samples, None, a.max_usd,
                          a.deadline_min, a.max_texture))
    elif a.cmd == "submit":
        r = b.submit(a.blend, cameras=a.cameras, quality=a.quality, mode=a.mode, max_usd=a.max_usd,
                     deadline_minutes=a.deadline_min, width=a.width, height=a.height, samples=a.samples,
                     output_format=a.format, max_texture=a.max_texture, dry_run=a.dry_run, output_dir=a.out,
                     wait_s=600 if a.wait else 40)
        _print(r)
        if r.get("stage") == "failed" or not r.get("job_id"):
            sys.exit(1)
        if a.wait and not a.dry_run:
            job = r["job_id"]
            while True:
                time.sleep(15)
                s = b.status(job)
                print(f"{time.strftime('%H:%M:%S')} {s.get('stage')} {s.get('status')} views={s.get('views')} "
                      f"cost=${s.get('cost_usd')} eta={s.get('eta_min')}min machines={len(s.get('machines') or [])}",
                      flush=True)
                if s.get("stage") == "failed" or s.get("status") in ("done", "partial", "cancelled", "over_budget", "failed"):
                    break
            b.supervise_once()
            _print(b.fetch(job, a.out))
    elif a.cmd == "status":
        _print(b.status(a.job))
    elif a.cmd == "fetch":
        _print(b.fetch(a.job, a.out))
    elif a.cmd == "cancel":
        _print(b.cancel(a.job))
    elif a.cmd == "spend":
        _print(b.spend(a.days))
    elif a.cmd == "reap":
        _print(b.cp.reap())
    elif a.cmd == "instances":
        from .providers import get_provider

        out = {}
        for p in cfg.providers:
            prov = get_provider(p, cfg)
            try:
                out[p] = prov.list_ours() if prov.can_launch() else "no API key"
            except Exception as e:
                out[p] = f"error: {e}"
        _print(out)
    elif a.cmd == "r2-lifecycle":
        from .storage import R2Storage

        R2Storage(cfg).ensure_lifecycle(a.days)
        print(f"R2 lifecycle set: jobs/ expire after {a.days} days, scenes/ after 60 days (assets kept)")
    elif a.cmd == "publish-blender":
        d = Path(a.dir)
        man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        for part in man["parts"]:
            b.storage.put_file(f"pkg/{man['name']}/{part['name']}", d / part["name"])
            print(f"uploaded {part['name']} ({part['size']/1e6:.0f} MB)", flush=True)
        b.storage.put_file(f"pkg/{man['name']}/manifest.json", d / "manifest.json", "application/json")
        print(f"published {man['name']}: {man['bytes']/1e6:.0f} MB; machines with Blender {man['blender_version']} use it now")
    elif a.cmd == "export-assets":
        idx = json.loads((cfg.home / "uploaded.json").read_text(encoding="utf-8"))
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        n = size = 0
        for key, meta in idx.items():
            if not key.startswith("assets/"):
                continue
            src = Path(meta["src"])
            if not src.exists():
                continue
            dest = out / key[len("assets/"):]
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                shutil.copy2(src, dest)
            n += 1
            size += dest.stat().st_size
        print(f"exported {n} assets ({size/1e9:.2f} GB) to {out}. Rebuild the worker image to bake them in.")
    else:
        ap.print_help()
        sys.exit(2)


if __name__ == "__main__":
    main()
