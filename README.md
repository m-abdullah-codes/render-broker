# Render Broker

**Works with any AI agent that supports [MCP](https://modelcontextprotocol.io)**: Claude Code, Codex, Cursor,
Gemini CLI, VS Code, or your own. It also has a plain command line, so you can use it with no agent at all.

Render Broker lets your agent render Blender scenes (360° virtual-tour panoramas, stills) on the
**cheapest rented GPUs that fit the scene**, billed per second, with machines that **destroy
themselves** the moment there is no work. Many agent sessions can render at once; each job gets
its own machines, so nobody waits for a turn.

```
 Agent session 1  ─┐  each session runs its own local MCP (stdio); sessions share nothing
 Agent session 2  ─┼─► render-broker MCP (your PC, Python)
 Agent session N  ─┘     inspect scene in local Blender → hash & upload only new files ─────► Cloudflare R2
                         live offers from Vast / Salad / RunPod → cost model → launch       (free egress)
                                     │ admin API                                                ▲  │
                                     ▼                                                          │  │
        Control plane: Cloudflare Worker + D1 + cron (runs while your PC is off; ~$0)          │  │
        • task queue, one task per camera view, leased to one machine at a time               │  │
        • spend ledger, per-job and per-day caps   • the reaper, every minute                  │  │
                                     │ worker API                                               │  ▼
        GPU machine: bootstrap → agent → warm Blender: lease view → download (cached) → render → upload
                     → next view …  nothing to do for linger_s → bye → destroys itself
```

## Why it is cheap

| Lever | What it does |
|---|---|
| Cost per **work**, not per hour | Every card is scored with Blender Open Data (OptiX). A $0.10/h RTX 5070 Ti at 0.51× a 5090 beats a $0.46/h 5090 on cost; an H100 (0.40×, no RT cores) never wins. |
| VRAM is a gate only | The scene's VRAM need is estimated (textures from file headers, geometry from the evaluated depsgraph, + framebuffer + 1.4 GB). Any card with enough VRAM is eligible; more VRAM buys nothing. |
| Parallel = same price | Per-second billing: 20 machines × 3 min = 1 machine × 60 min. The planner fans out until fixed costs (boot, download) start to matter. |
| Speed ladder, all cost-optimised | `cheapest` (**default**, lowest cost within 8 h, preemptible allowed) · `medium` (cheapest within 60 min) · `fast` (cheapest within 20 min, no preemptible) · `ultrafast` (minimum time; cheapest of the near-fastest plans). Near-ties: in `cheapest` only plans within 0.5% (+0.5 cent) of the minimum count as the same price; in the other modes 3% (+2 cents). `deadline_minutes` overrides any mode's limit. The planner also tries fleets of a single GPU type (e.g. 2 × RTX 5070 Ti), which mixed fleets used to miss. |
| Vast interruptible | `cheapest` and `medium` also bid on Vast's interruptible machines (25-55% cheaper; bid = current minimum × `RB_VAST_BID_MARGIN`, 1.15). If one is taken away, the view in progress is re-rendered elsewhere. `fast` and `ultrafast` never use them. |
| Real speed per provider | Speeds include the GPU backend: Salad's containers can't load OptiX, so Blender runs CUDA there (~0.67× on the same card). The broker learns each provider's backend from finished renders. |
| Short paid boot | Vast bills GPU time from container start (not the image download). A plain delete kept a machine billed for 1-4 more minutes, so machines are **stopped** first (billing ends ~26 s later) and deleted once down; the planner and the ledger count the remaining ~30 s (all measured against Vast's own per-instance charges). The worker image stays small (python:3.12-slim) and Blender comes from a prepared package served by the control plane: AMD/Intel GPU code and translations stripped, the system libraries bundled (no apt-get), parallel download, gzip. Hosts that take > 3 min to download the image or > 7 min to boot are killed and skipped for 7 days. Each machine's disk is sized to the scene (Vast bills disk by the hour). |
| Upload once, ever | Files are content-addressed (`assets/<sha256>`); a texture library is uploaded once for all projects. R2 egress is free. |
| Warm Blender | One machine renders several views of a scene in one Blender process (persistent data: BVH and textures loaded once). A view writes only the render settings that differ, so from the second view on it only switches the camera (a no-op `render.engine` write used to throw the persistent data away). |
| Warm pool | After a job, at most `WARM_POOL_MAX` (2) idle machines wait for the next job from any session; the rest leave immediately. The wait is about one paid boot (~60 s with the stock image, ~10-15 s baked), so waiting never costs more than starting over. |
| Honest ledger | Cost is counted from the moment of rental on Vast and RunPod, from container start on Salad; failed, rejected, cancelled and killed boots are booked too. |
| Learns | Measured render seconds and peak VRAM per scene correct the next estimate (calibration.json). |

`uv run render-broker estimate <scene.blend>` (or the `estimate_render` tool) prices all four modes
against the live market before anything is spent.

## Kill switches (five independent layers)

1. **Agent**: idle longer than `linger_s` → `bye` → destroys itself (Vast: per-instance key; RunPod: `runpodctl`; control plane also destroys).
2. **Agent watchdog**: hard TTL (≈2.5× the planned work) and "control plane unreachable for 3 min" → self-destroy.
3. **Boot failure**: if bootstrap fails, the machine asks the control plane to destroy it at once.
4. **Reaper (cron, every minute, in Cloudflare)**: expires leases, ends lost / idle / over-TTL machines (a machine that holds a lease is never idle: it renders one view while it uploads the previous one), kills launches that never registered (no "started" ping within `PULL_TIMEOUT_SECONDS`, 180 s; not ready `BOOT_TIMEOUT_SECONDS`, 420 s, after starting; or still booting when their job is over), and sweeps every provider for `rb-*` machines it doesn't know. It never touches machines without the `rb-` label.
5. **Money**: per-job `max_usd` and per-day `MAX_USD_PER_DAY` stop leasing work. The control plane refuses to launch on a provider whose API key it doesn't have, because its reaper couldn't kill those machines. Keep provider balances prepaid with auto-recharge off.

## Setup

You need: a Cloudflare account (free plan is enough), and an account with at least one of
Vast.ai / SaladCloud / RunPod with some prepaid credit. On your PC: Blender, [uv](https://docs.astral.sh/uv/)
and Node.js 22 or newer.

```bash
git clone https://github.com/m-abdullah-codes/render-broker.git
cd render-broker
```
Run all commands from this folder. The agent side is also on [PyPI](https://pypi.org/project/render-broker/)
(`render-broker`), but the control plane in step 2 is deployed from this folder.

### 1. Python side
```bash
uv sync
uv run render-broker gen-token          # copy the output: this is your ADMIN_TOKEN
```

### 2. Control plane (Cloudflare)
```bash
cd controlplane
npm ci
npx wrangler login
npx wrangler d1 create render-broker     # paste the printed database_id into wrangler.jsonc
npx wrangler r2 bucket create render-broker
npx wrangler secret put ADMIN_TOKEN      # the token from step 1
npx wrangler secret put VAST_API_KEY     # for every provider you will use (the reaper needs them)
npx wrangler secret put SALAD_API_KEY ; npx wrangler secret put SALAD_ORG ; npx wrangler secret put SALAD_PROJECT
npx wrangler secret put RUNPOD_API_KEY
# optional, lets machines talk to R2 directly instead of through the Worker:
npx wrangler secret put R2_ACCOUNT_ID ; npx wrangler secret put R2_ACCESS_KEY_ID ; npx wrangler secret put R2_SECRET_ACCESS_KEY
npm run migrate:remote
npm run deploy                           # prints https://render-broker-cp.<you>.workers.dev
```
Create an R2 API token (Cloudflare dashboard → R2 → Manage API tokens, "Object Read & Write" on
the bucket) for the MCP's uploads.

### 3. Configure
Copy `.env.example` to `.render-broker/.env` in your home folder, where it is found from anywhere (or to `.env` in
this folder), and fill in the URL, token, R2 keys and provider keys. Then:
```bash
uv run render-broker health              # everything should say ready, problems: []
uv run render-broker r2-lifecycle        # auto-delete job outputs after 14 days
uv run render-broker market --vram 16    # live cost-per-work ranking
```

### 4. Add it to your AI agent
Render Broker is a standard local (stdio) MCP server. Whatever the agent, the command it has to start is:
```bash
uvx --from render-broker render-broker-mcp
```
It reads `.render-broker/.env` in your home folder. To run your own copy of the code instead, use
`uv run --directory "<full path to this folder>" python -m render_broker.server`. (On Windows,
`render-broker-mcp` can't be updated while a session has it open, and new sessions then fail to start.)

**Claude Code**
```bash
claude mcp add render-broker -s user -- uvx --from render-broker render-broker-mcp
```

**Codex**
```bash
codex mcp add render-broker -- uvx --from render-broker render-broker-mcp
```

**Cursor, Gemini CLI and most other agents**: add this to the agent's MCP settings file (for example
`~/.cursor/mcp.json` or `~/.gemini/settings.json`):
```json
{
  "mcpServers": {
    "render-broker": {
      "command": "uvx",
      "args": ["--from", "render-broker", "render-broker-mcp"]
    }
  }
}
```
VS Code uses the same entry in `.vscode/mcp.json`, under `"servers"` instead of `"mcpServers"`.

**No agent**: `uvx render-broker submit scene.blend --quality draft --wait` does the same from a terminal.

### 5. (Recommended) prepared Blender package
Machines install Blender at boot. Without a package they download the official tarball from blender.org and
apt-get its libraries (~4 min of paid time measured on Vast). With the package they download a slimmed
Blender with its libraries bundled from your control plane. Build it once per Blender version (needs Docker,
e.g. in WSL), then upload it:

```bash
bash worker/pack_blender.sh 5.2.2 pkg            # or run the blender-package workflow and download its artifact
uv run render-broker publish-blender pkg
```

Machines pick it up automatically (`pkg/blender-<version>-linux-x64-rb1/`); if it is missing they fall back
to blender.org. The Blender version must match your local Blender.

The baked image (`worker-image` workflow) has Blender inside the image. That only pays off where the image
download is free and fast; on Vast the 1 GB+ download was slow (12 minutes on one host).

## Using it from your agent

1. Build the scene with the Blender MCP and **save the .blend**.
2. `estimate_render` → cost/time for each mode before spending anything. Jobs run in `cheapest` mode
   unless you ask for `medium`, `fast` or `ultrafast` (e.g. "render the finals fast, a client is waiting").
3. `submit_render(quality="draft")` → check the images → fix → `submit_render(quality="final")`.
   Re-rendering finals is where money goes.
4. `render_status` every 30–60 s. Results land in `<blend folder>/renders/<job>/` automatically.
5. `cancel_render` stops a job and its machines at once. `spend_report` shows what you spent.

Panoramic cameras are rendered as 2:1 equirectangular automatically. `max_texture=4096` caps
textures so a scene fits cheaper 16 GB cards.

## Local test (no accounts, no cost)

The `local` provider "rents" machines by starting `worker/agent.py` with your own Blender on the CPU,
and `wrangler dev` runs the control plane on your PC.
```bash
cd controlplane && cp .dev.vars.example .dev.vars && npm ci
npx wrangler d1 migrations apply render-broker --local
npx wrangler dev --local --test-scheduled --port 8787
# second terminal, repo root:
blender -b --factory-startup --python tests/make_test_scene.py -- %TEMP%/rb-fixture   # test_room, long_view, views_bench
uv run pytest -q                                   # planner + render server in headless Blender (persistent data)
uv run python tests/cp_lease_check.py              # lease / reaper rules against the local control plane (seconds)
uv run python tests/e2e_local.py %TEMP%/rb-fixture/test_room.blend      # A-D, ~12 min; --only c,d picks some
uv run python tests/mcp_stdio_check.py %TEMP%/rb-fixture/test_room.blend  # the MCP tools over stdio
```
The end-to-end checks: (A) 2 sessions at once, (B) a machine killed mid-render, (C) a 170 s view right after
another view on the same machine is not reaped, (D) from the second view on, a view only switches the camera.
Keep this folder at a short path on Windows: tools fail beyond the 260-character path limit
(`workerd.exe`, `cryptography` DLLs).

## Deploying an update

Machines download `agent.py`, `render_server.py` and `bootstrap.py` from the control plane when they boot
(`wrangler deploy` embeds them from `worker/`), so a control-plane deploy also ships worker changes; the worker
image and the Blender package only need a rebuild when the Dockerfile or `pack_blender.sh` change.
```bash
cd controlplane
npm run typecheck
npx wrangler d1 migrations list render-broker --remote   # only if migrations/ changed: then npm run migrate:remote
npm run deploy
cd .. && uv run render-broker health                      # ready, problems: []
```
A deploy does not interrupt running jobs: requests in flight finish on the old version, machines that are
already up keep their agent files and talk to the new control plane, new machines boot with the new files.
The MCP servers only need a restart when `src/render_broker/` changes (restart the agent sessions that use it).

## Limits

- Cycles only (EEVEE needs a display server on the GPU host).
- Linked libraries are packed if Blender can; image sequences, Alembic/USD caches and movie clips are reported, not uploaded.
- Salad cannot remove one specific machine; the control plane shrinks or stops the whole container group.
- Salad: before every plan the broker reads your organization's replica quota and the live number of machines
  online per GPU class and priority, and never plans more machines than both allow. New organizations start
  with a quota of 10 machines at once; request more on the portal's Quotas page. The Lowest (`batch`) tier is
  often nearly empty, so `cheapest` mode with a long deadline may run on very few machines; use `medium`
  or `fast` (or `deadline_minutes`) to trade a few cents for speed.
- Salad: OptiX is not available in its containers (Blender error 7804), so renders use CUDA (~0.67×).
  The worker searches for the driver's OptiX library at boot and uses it if found; the result is logged
  in the `worker_registered` event.
- RunPod bills the image pull (assumed), Vast does not. Vast machines are stopped, then deleted by the
  reaper once down: billing ends ~26 s after the stop, against 1-4 min after a plain delete
  (`RB_VAST_TEARDOWN_S` / `VAST_TEARDOWN_SECONDS`, 40 s). RunPod is the fallback provider.
- Vast interruptible machines can be taken away by someone paying more; a long `cheapest` job may see a
  few views re-rendered (they are requeued automatically, at most `MAX_ATTEMPTS` times).
- Estimates start from a prior (~6 min per 8K panorama at 512 adaptive samples on a 5090) and become accurate after the first render of each scene.

## Files

| Path | What |
|---|---|
| `src/render_broker/server.py` | MCP tools |
| `src/render_broker/broker.py` | prepare → upload → plan → launch; supervisor, status, fetch, cancel |
| `src/render_broker/planner.py` | cost model and fleet selection |
| `src/render_broker/gpus.py` | Blender benchmark scores, GPU name matching |
| `src/render_broker/providers/` | Vast.ai, SaladCloud, RunPod, local simulator |
| `blender_scripts/inspect_prepare.py` | runs in your Blender: cameras, VRAM estimate, content-addressed copy |
| `worker/` | `bootstrap.py`, `agent.py`, `render_server.py`, `Dockerfile` |
| `controlplane/` | Cloudflare Worker: queue, leases, accounting, reaper |

## License

[MIT](https://github.com/m-abdullah-codes/render-broker/blob/main/LICENSE). Blender is separate software under the GNU GPL: the prepared package and the baked image contain it,
so if you share either of them with others, follow [Blender's license](https://www.blender.org/about/license/).
