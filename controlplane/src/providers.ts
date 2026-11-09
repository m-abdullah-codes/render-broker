// Provider calls the control plane needs for the reaper: list our instances and destroy them.
// Launching is done by the local MCP (it owns GPU selection); the cloud side only ever kills.

export interface ProviderEnv {
  VAST_API_KEY?: string;
  RUNPOD_API_KEY?: string;
  SALAD_API_KEY?: string;
  SALAD_ORG?: string;
  SALAD_PROJECT?: string;
}

export interface RemoteInstance {
  provider: string;
  id: string;          // provider instance id (Salad: container group name)
  label: string;       // our naming: rb-<pool_id>[-n]
  createdAt: number;   // epoch seconds, 0 if unknown
  state: string;
}

export const LABEL_PREFIX = "rb-";

export function reaperReady(env: ProviderEnv): Record<string, boolean> {
  return {
    vast: !!env.VAST_API_KEY,
    runpod: !!env.RUNPOD_API_KEY,
    salad: !!(env.SALAD_API_KEY && env.SALAD_ORG && env.SALAD_PROJECT),
    local: true,
  };
}

const SALAD_BASE = "https://api.salad.com/api/public";

function saladGroupUrl(env: ProviderEnv, name?: string): string {
  const base = `${SALAD_BASE}/organizations/${env.SALAD_ORG}/projects/${env.SALAD_PROJECT}/containers`;
  return name ? `${base}/${encodeURIComponent(name)}` : base;
}

async function fetchJson(url: string, init: RequestInit): Promise<any> {
  const r = await fetch(url, init);
  const text = await r.text();
  if (!r.ok) throw new Error(`${init.method || "GET"} ${url} -> ${r.status}: ${text.slice(0, 300)}`);
  return text ? JSON.parse(text) : {};
}

export async function listInstances(env: ProviderEnv, provider: string): Promise<RemoteInstance[]> {
  if (provider === "vast" && env.VAST_API_KEY) {
    const out: RemoteInstance[] = [];
    const headers = { Authorization: `Bearer ${env.VAST_API_KEY}` };
    let token: string | undefined;
    for (let page = 0; page < 40; page++) {
      const u = new URL("https://console.vast.ai/api/v1/instances/");
      u.searchParams.set("limit", "25");
      u.searchParams.set("select_cols", JSON.stringify(["id", "label", "start_date", "actual_status"]));
      if (token) u.searchParams.set("after_token", token);
      let data: any;
      try {
        data = await fetchJson(u.toString(), { headers });
      } catch (e) {
        if (page > 0) throw e;
        data = await fetchJson("https://console.vast.ai/api/v0/instances/", { headers }); // legacy, unpaginated
      }
      for (const i of data.instances || []) {
        out.push({
          provider,
          id: String(i.id),
          label: String(i.label || ""),
          createdAt: Math.floor(Number(i.start_date || 0)),
          state: String(i.actual_status || ""),
        });
      }
      token = data.next_token;
      if (!token) break;
    }
    return out;
  }
  if (provider === "runpod" && env.RUNPOD_API_KEY) {
    const data = await fetchJson("https://rest.runpod.io/v1/pods", {
      headers: { Authorization: `Bearer ${env.RUNPOD_API_KEY}` },
    });
    const pods: any[] = Array.isArray(data) ? data : data.pods || data.items || [];
    return pods.map((p) => ({
      provider,
      id: String(p.id),
      label: String(p.name || ""),
      createdAt: p.createdAt ? Math.floor(Date.parse(p.createdAt) / 1000) : 0,
      state: String(p.desiredStatus || ""),
    }));
  }
  if (provider === "salad" && env.SALAD_API_KEY && env.SALAD_ORG && env.SALAD_PROJECT) {
    const data = await fetchJson(saladGroupUrl(env), { headers: { "Salad-Api-Key": env.SALAD_API_KEY } });
    return (data.items || []).map((g: any) => ({
      provider,
      id: String(g.name),
      label: String(g.name),
      createdAt: g.create_time ? Math.floor(Date.parse(g.create_time) / 1000) : 0,
      state: String(g.current_state?.status || ""),
    }));
  }
  return [];
}

/** Destroy one instance. Returns true if the provider accepted (or it was already gone). */
export async function destroyInstance(env: ProviderEnv, provider: string, id: string): Promise<boolean> {
  try {
    if (provider === "vast" && env.VAST_API_KEY) {
      const r = await fetch(`https://console.vast.ai/api/v0/instances/${encodeURIComponent(id)}/`, {
        method: "DELETE",
        headers: { Authorization: `Bearer ${env.VAST_API_KEY}` },
      });
      return r.ok || r.status === 404;
    }
    if (provider === "runpod" && env.RUNPOD_API_KEY) {
      const r = await fetch(`https://rest.runpod.io/v1/pods/${encodeURIComponent(id)}`, {
        method: "DELETE",
        headers: { Authorization: `Bearer ${env.RUNPOD_API_KEY}` },
      });
      return r.ok || r.status === 404;
    }
    if (provider === "salad" && env.SALAD_API_KEY && env.SALAD_ORG && env.SALAD_PROJECT) {
      const headers = { "Salad-Api-Key": env.SALAD_API_KEY };
      // Stop first (stops billing immediately), then delete the group.
      await fetch(`${saladGroupUrl(env, id)}/stop`, { method: "POST", headers });
      const r = await fetch(saladGroupUrl(env, id), { method: "DELETE", headers });
      return r.ok || r.status === 404;
    }
  } catch (e) {
    console.log(`destroy ${provider}/${id} failed: ${e}`);
    return false;
  }
  return false; // local or unconfigured provider
}

/** Salad only: change replica count of a container group. */
export async function saladSetReplicas(env: ProviderEnv, group: string, replicas: number): Promise<boolean> {
  if (!(env.SALAD_API_KEY && env.SALAD_ORG && env.SALAD_PROJECT)) return false;
  const r = await fetch(saladGroupUrl(env, group), {
    method: "PATCH",
    headers: { "Salad-Api-Key": env.SALAD_API_KEY, "Content-Type": "application/merge-patch+json" },
    body: JSON.stringify({ replicas }),
  });
  return r.ok;
}
