"""Talks to the MCP server over stdio exactly like an AI agent (MCP client) does (needs the local control plane, see e2e_local.py).

  uv run python tests/mcp_stdio_check.py <scene.blend>
"""
import asyncio
import json
import os
import sys
import tempfile

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

BLEND = sys.argv[1]
ENV = dict(os.environ, RB_STORAGE="cp", RB_PROVIDERS="local", RB_LINGER_S="15",
           RB_HOME=os.path.join(tempfile.gettempdir(), "rb-mcp-home"))
ENV.setdefault("RB_CP_URL", "http://127.0.0.1:8787")           # export RB_CP_URL / RB_ADMIN_TOKEN to test a
ENV.setdefault("RB_ADMIN_TOKEN", "local-test-admin-token")     # deployed control plane instead


async def call(s: ClientSession, name: str, **args) -> dict:
    r = await s.call_tool(name, args)
    text = r.content[0].text if r.content else "{}"
    try:
        return json.loads(text)
    except Exception:
        return {"raw": text}


async def main():
    params = StdioServerParameters(command="uv", args=["run", "render-broker-mcp"], env=ENV)
    async with stdio_client(params) as (r, w), ClientSession(r, w) as s:
        init = await s.initialize()
        tools = await s.list_tools()
        info = getattr(init, "server_info", None) or getattr(init, "serverInfo", None)
        print("server:", info.name, "| tools:", [t.name for t in tools.tools])
        h = await call(s, "broker_health")
        print("health problems:", h.get("problems"), "| blender:", h.get("blender"))
        e = await call(s, "estimate_render", blend_path=BLEND, quality="draft")
        print("estimate:", {k: e.get(k) for k in ("views", "resolution", "vram_need_gb", "total_work_5090_minutes")},
              {m: (p["est_cost_usd"], p["est_minutes"]) for m, p in e.get("plans", {}).items()})
        sub = await call(s, "submit_render", blend_path=BLEND, quality="preview", title="mcp-check")
        job = sub["job_id"]
        print("submitted:", job, sub.get("stage"))
        for _ in range(100):
            st = await call(s, "render_status", job_id=job)
            if st.get("status") in ("done", "partial", "failed") or st.get("stage") == "failed":
                break
            await asyncio.sleep(3)
        print("status:", st.get("status"), st.get("views"), "cost", st.get("cost_usd"))
        f = await call(s, "fetch_results", job_id=job)
        print("files:", [os.path.basename(x) for x in f.get("files", [])])
        assert st.get("status") == "done" and len(f.get("files", [])) == 2

        # cancel a slow job right after it starts
        sub2 = await call(s, "submit_render", blend_path=BLEND, quality="final", samples=4000, width=1600, height=800,
                          title="cancel-check")
        print("submit2:", json.dumps(sub2)[:1500])
        job2 = sub2["job_id"]
        await asyncio.sleep(12)
        c = await call(s, "cancel_render", job_id=job2)
        await asyncio.sleep(2)
        st2 = await call(s, "render_status", job_id=job2)
        print("cancel:", c, "->", st2.get("status"), st2.get("views"), "alive machines:", len(st2.get("machines") or []))
        assert st2.get("status") == "cancelled"
        sp = await call(s, "spend_report", days=1)
        print("spend today: $", sp.get("today_usd"), "| jobs:", len(sp.get("jobs", [])))
        print("MCP CHECK PASSED")


asyncio.run(main())
