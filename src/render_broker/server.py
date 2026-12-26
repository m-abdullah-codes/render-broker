"""MCP server: the tools an AI agent (any MCP client) uses to render on rented GPUs.

Run:  uv run --directory <repo> render-broker-mcp
"""
from __future__ import annotations

import functools

import anyio

try:  # MCP Python SDK 2.x
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:  # 1.x
    from mcp.server.fastmcp import FastMCP as _Server

from .broker import Broker

INSTRUCTIONS = """\
Render Blender scenes on rented cloud GPUs that are billed per second and destroyed automatically.

Speed modes (every one is cost-optimised; default cheapest):
  cheapest  lowest cost, may take hours, may use preemptible GPUs
  medium    cheapest that finishes within ~60 min
  fast      cheapest that finishes within ~20 min, no preemptible GPUs
  ultrafast shortest possible time; among near-equally fast plans the cheapest
Use the default unless the user is waiting for the result; pass deadline_minutes for a custom limit.

How to work cheaply:
1. Save the .blend first (the Blender MCP edits a live session; this server renders the saved file).
2. estimate_render shows cost/time for all four modes before spending anything.
3. Render quality="draft" (or "preview") first, look at the images (fetch_results gives local paths you
   can open), fix problems in the scene, and only then render quality="final". Re-rendering finals is
   where money is wasted.
4. submit_render returns immediately; poll render_status every 30-60 s. Results are downloaded to
   output_dir automatically when the job finishes.
5. Many agent sessions can submit at the same time; each job gets its own machines. Nobody waits.
Machines shut themselves down when there is no work; you never need to stop them yourself, but
cancel_render stops a job and its machines immediately.
"""

mcp = _Server("render-broker", instructions=INSTRUCTIONS)
_broker: Broker | None = None


def broker() -> Broker:
    global _broker
    if _broker is None:
        _broker = Broker()
        _broker.start_supervisor()
    return _broker


async def _run(fn, *a, **kw):
    try:
        return await anyio.to_thread.run_sync(functools.partial(fn, *a, **kw))
    except Exception as e:  # tools return errors as data so the agent can react
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


@mcp.tool()
async def inspect_scene(blend_path: str) -> dict:
    """Read a saved .blend headlessly: cameras (incl. 360 panoramas), resolution, samples, external files,
    missing textures and a VRAM estimate. No cost."""
    from . import blender_local

    return await _run(blender_local.inspect, broker().cfg, blend_path, False, 0, 40)


@mcp.tool()
async def estimate_render(blend_path: str, cameras: list[str] | None = None, quality: str = "final",
                          width: int | None = None, height: int | None = None, samples: int | None = None,
                          panorama: bool | None = None, max_usd: float | None = None,
                          deadline_minutes: float | None = None, max_texture: int = 0) -> dict:
    """Price a render before running it, using live GPU offers. Returns a plan (cost, minutes, GPUs) for
    each mode: cheapest (default) | medium (<=60 min) | fast (<=20 min) | ultrafast (minimum time).
    Every mode picks the cheapest fleet that meets its speed target. No cost.

    cameras: camera object names (default: all renderable cameras). quality: preview | draft | final.
    panorama: force 360 equirectangular (default: cameras whose type is Panoramic). max_texture: cap
    texture size in px (e.g. 4096) so the scene fits cheaper 16 GB cards."""
    return await _run(broker().estimate, blend_path, cameras, quality, width, height, samples, panorama, max_usd,
                      deadline_minutes, max_texture)


@mcp.tool()
async def submit_render(blend_path: str, cameras: list[str] | None = None, quality: str = "draft",
                        mode: str | None = None, max_usd: float | None = None, deadline_minutes: float | None = None,
                        width: int | None = None, height: int | None = None, samples: int | None = None,
                        panorama: bool | None = None, output_format: str = "jpg", denoise: bool | None = None,
                        max_texture: int = 0, title: str | None = None, output_dir: str | None = None,
                        dry_run: bool = False, allow_missing: bool = False) -> dict:
    """Render cameras of a saved .blend on rented GPUs. Returns a job_id right away; poll render_status.

    quality: preview (1K, 16 spp) | draft (2K, 48 spp) | final (scene settings). Start with draft.
    mode: cheapest (default) | medium (<=60 min) | fast (<=20 min) | ultrafast (minimum time).
    deadline_minutes overrides the mode's time limit (e.g. mode="medium", deadline_minutes=30).
    max_usd: hard budget for this job (default RB_MAX_USD_PER_JOB); the control plane stops at it.
    output_format: jpg | png | exr | webp. dry_run=true plans and uploads but launches nothing."""
    return await _run(broker().submit, blend_path, cameras=cameras, quality=quality, mode=mode, max_usd=max_usd,
                      deadline_minutes=deadline_minutes, width=width, height=height, samples=samples,
                      panorama=panorama, output_format=output_format, denoise=denoise, max_texture=max_texture,
                      title=title, output_dir=output_dir, dry_run=dry_run, allow_missing=allow_missing)


@mcp.tool()
async def render_status(job_id: str | None = None) -> dict:
    """Progress, cost so far, ETA, machines and failures of a job. Without job_id: recent jobs."""
    return await _run(broker().status, job_id)


@mcp.tool()
async def fetch_results(job_id: str, dest_dir: str | None = None) -> dict:
    """Download finished images of a job (default: next to the .blend in renders/). Returns local file
    paths; open them to check the renders."""
    return await _run(broker().fetch, job_id, dest_dir)


@mcp.tool()
async def cancel_render(job_id: str) -> dict:
    """Stop a job now: queued views are cancelled and its machines are destroyed."""
    return await _run(broker().cancel, job_id)


@mcp.tool()
async def gpu_market(min_vram_gb: float = 16, top: int = 15) -> dict:
    """Live GPU offers ranked by cost per unit of render work (not per hour). No cost."""
    return await _run(broker().market, min_vram_gb, top)


@mcp.tool()
async def spend_report(days: int = 7) -> dict:
    """Money spent per day, provider and GPU, plus per-job totals."""
    return await _run(broker().spend, days)


@mcp.tool()
async def broker_health() -> dict:
    """Check configuration: control plane, reaper keys, storage, providers, local Blender."""
    return await _run(broker().health)


def main() -> None:
    import logging

    logging.getLogger("httpx").setLevel(logging.WARNING)  # keep stderr readable
    mcp.run()


if __name__ == "__main__":
    main()
