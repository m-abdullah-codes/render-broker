// Render Broker control plane — Cloudflare Worker + D1 + R2 + Cron.
//
// Responsibilities (things that must keep working while your PC is off):
//   * task queue with leases (one task = one camera view)
//   * worker registry, heartbeats, warm reuse across jobs
//   * spend accounting, per-job and per-day budget caps
//   * the reaper: every minute, kill anything lost, idle, past its TTL, unknown or over budget
//
// GPU selection and launching live in the local MCP (Python). This side only ever destroys.

import { AwsClient } from "aws4fetch";
import { AGENT_FILES } from "./generated/agent_files";
import { destroyInstance, LABEL_PREFIX, listInstances, reaperReady, saladSetReplicas, VAST_DOWN } from "./providers";

export interface Env {
  DB: D1Database;
  BUCKET: R2Bucket;
  ADMIN_TOKEN: string;
  BLOB_SIGNING_KEY?: string;
  R2_ACCOUNT_ID?: string;
  R2_ACCESS_KEY_ID?: string;
  R2_SECRET_ACCESS_KEY?: string;
  R2_BUCKET_NAME: string;
  VAST_API_KEY?: string;
  RUNPOD_API_KEY?: string;
  SALAD_API_KEY?: string;
  SALAD_ORG?: string;
  SALAD_PROJECT?: string;
  LEASE_SECONDS: string;
  LINGER_SECONDS: string;
  MAX_USD_PER_DAY: string;
  WORKER_LOST_SECONDS: string;
  LAUNCH_TIMEOUT_SECONDS: string;
  PULL_TIMEOUT_SECONDS?: string;
  BOOT_TIMEOUT_SECONDS?: string;
  VAST_TEARDOWN_SECONDS?: string;
  MAX_ATTEMPTS: string;
  WARM_POOL_MAX?: string;
}

// ---------------------------------------------------------------- helpers

const now = () => Math.floor(Date.now() / 1000);
const enc = new TextEncoder();

function json(data: unknown, status = 200): Response {
  return new Response(JSON.stringify(data), { status, headers: { "content-type": "application/json" } });
}
function fail(status: number, message: string): Response {
  return json({ error: message }, status);
}
class HttpError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

function hex(buf: ArrayBuffer): string {
  return [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, "0")).join("");
}
async function sha256(s: string): Promise<string> {
  return hex(await crypto.subtle.digest("SHA-256", enc.encode(s)));
}
async function hmac(key: string, msg: string): Promise<string> {
  const k = await crypto.subtle.importKey("raw", enc.encode(key), { name: "HMAC", hash: "SHA-256" }, false, ["sign"]);
  return hex(await crypto.subtle.sign("HMAC", k, enc.encode(msg)));
}
function safeEqual(a: string, b: string): boolean {
  if (a.length !== b.length) return false;
  let r = 0;
  for (let i = 0; i < a.length; i++) r |= a.charCodeAt(i) ^ b.charCodeAt(i);
  return r === 0;
}
function randHex(bytes: number): string {
  const b = new Uint8Array(bytes);
  crypto.getRandomValues(b);
  return [...b].map((x) => x.toString(16).padStart(2, "0")).join("");
}
function num(v: string | undefined, d: number): number {
  const n = Number(v);
  return Number.isFinite(n) && v !== undefined && v !== "" ? n : d;
}
function bearer(req: Request): string {
  const h = req.headers.get("authorization") || "";
  return h.toLowerCase().startsWith("bearer ") ? h.slice(7).trim() : "";
}
async function body<T = any>(req: Request): Promise<T> {
  try {
    return (await req.json()) as T;
  } catch {
    throw new HttpError(400, "invalid JSON body");
  }
}
function encodeKey(key: string): string {
  return key.split("/").map(encodeURIComponent).join("/");
}
function safeName(s: string): string {
  return s.replace(/[^A-Za-z0-9._-]+/g, "_").slice(0, 80) || "view";
}
async function logEvent(env: Env, kind: string, jobId: string | null, detail: unknown) {
  await env.DB.prepare("INSERT INTO events (at, kind, job_id, detail) VALUES (?, ?, ?, ?)")
    .bind(now(), kind, jobId, typeof detail === "string" ? detail : JSON.stringify(detail))
    .run();
}

// ---------------------------------------------------------------- blob URLs

function signingKey(env: Env): string {
  return env.BLOB_SIGNING_KEY || `blob:${env.ADMIN_TOKEN}`;
}
function presignMode(env: Env): boolean {
  return !!(env.R2_ACCOUNT_ID && env.R2_ACCESS_KEY_ID && env.R2_SECRET_ACCESS_KEY);
}

/** URL a worker can GET/PUT without credentials. Direct-to-R2 presigned when S3 keys are set, else via this Worker. */
async function blobUrl(env: Env, origin: string, method: "GET" | "PUT", key: string, ttl: number): Promise<string> {
  if (presignMode(env)) {
    const aws = new AwsClient({
      accessKeyId: env.R2_ACCESS_KEY_ID!,
      secretAccessKey: env.R2_SECRET_ACCESS_KEY!,
      service: "s3",
      region: "auto",
    });
    const u = new URL(`https://${env.R2_ACCOUNT_ID}.r2.cloudflarestorage.com/${env.R2_BUCKET_NAME}/${encodeKey(key)}`);
    u.searchParams.set("X-Amz-Expires", String(Math.min(ttl, 7 * 86400)));
    const signed = await aws.sign(new Request(u.toString(), { method }), { aws: { signQuery: true } });
    return signed.url;
  }
  const exp = now() + ttl;
  const sig = await hmac(signingKey(env), `${method}\n${key}\n${exp}`);
  return `${origin}/v1/blob/${encodeKey(key)}?m=${method}&exp=${exp}&sig=${sig}`;
}

async function handleSignedBlob(req: Request, env: Env, key: string, url: URL): Promise<Response> {
  const method = url.searchParams.get("m") || "";
  const exp = Number(url.searchParams.get("exp") || 0);
  const sig = url.searchParams.get("sig") || "";
  if (method !== req.method || exp < now()) return fail(403, "expired or wrong method");
  const want = await hmac(signingKey(env), `${method}\n${key}\n${exp}`);
  if (!safeEqual(want, sig)) return fail(403, "bad signature");
  return blobIO(req, env, key);
}

async function blobIO(req: Request, env: Env, key: string): Promise<Response> {
  if (req.method === "GET") {
    const obj = await env.BUCKET.get(key);
    if (!obj) return fail(404, "not found");
    return new Response(obj.body, {
      headers: { "content-length": String(obj.size), "content-type": obj.httpMetadata?.contentType || "application/octet-stream" },
    });
  }
  if (req.method === "HEAD") {
    const obj = await env.BUCKET.head(key);
    if (!obj) return new Response(null, { status: 404 });
    return new Response(null, { headers: { "content-length": String(obj.size) } });
  }
  if (req.method === "PUT") {
    if (!req.body) return fail(400, "empty body");
    const len = req.headers.get("content-length");
    // R2 binding needs a known length for streams; fall back to buffering small bodies.
    const put = len
      ? await env.BUCKET.put(key, req.body, { httpMetadata: { contentType: req.headers.get("content-type") || undefined } })
      : await env.BUCKET.put(key, await req.arrayBuffer());
    return json({ ok: true, key, size: put?.size ?? 0 });
  }
  if (req.method === "DELETE") {
    await env.BUCKET.delete(key);
    return json({ ok: true });
  }
  return fail(405, "method not allowed");
}

// ---------------------------------------------------------------- auth

function requireAdmin(req: Request, env: Env) {
  const t = bearer(req);
  if (!env.ADMIN_TOKEN || !t || !safeEqual(t, env.ADMIN_TOKEN)) throw new HttpError(401, "admin token required");
}

interface WorkerRow {
  id: string;
  ram_mb?: number; // container RAM limit (0/undefined = unknown)
  token_hash: string;
  pool_id: string;
  job_id: string;
  provider: string;
  instance_id: string | null;
  gpu_name: string | null;
  vram_mb: number | null;
  blender_series: string | null;
  price_hr: number;
  status: string;
  registered_at: number;
  last_seen: number;
  idle_since: number | null;
  ttl_at: number;
  cached_scene: string | null;
  task_cost_usd: number;
}

async function requireWorker(req: Request, env: Env): Promise<WorkerRow> {
  const t = bearer(req);
  const id = t.split(".")[0];
  if (!id) throw new HttpError(401, "worker token required");
  const w = await env.DB.prepare("SELECT * FROM workers WHERE id = ?").bind(id).first<WorkerRow>();
  if (!w || !safeEqual(w.token_hash, await sha256(t))) throw new HttpError(401, "bad worker token");
  if (w.status === "dead" || w.status === "exiting") throw new HttpError(410, "worker ended");
  await env.DB.prepare("UPDATE workers SET last_seen = ? WHERE id = ?").bind(now(), id).run();
  return w;
}

// ---------------------------------------------------------------- accounting

/** Seconds a provider keeps billing after we shut a machine down. Vast machines are STOPPED (then deleted):
 *  billing ended ~26 s after the stop call; a plain DELETE kept it going 59-227 s (Vast's own per-instance
 *  charges, 2026-11-10). Every machine pays it once, so live costs include it before it happens: budget caps
 *  then hold against the real bill. */
function teardownS(env: Env, provider: string): number {
  return provider === "vast" ? num(env.VAST_TEARDOWN_SECONDS, 40) : 0;
}

function workerCostSoFar(env: Env, w: { registered_at: number; price_hr: number; provider: string }, at = now()): number {
  return ((Math.max(0, at - w.registered_at) + teardownS(env, w.provider)) * w.price_hr) / 3600;
}

async function spentToday(env: Env): Promise<number> {
  const day0 = Math.floor(now() / 86400) * 86400;
  const ended = await env.DB.prepare("SELECT COALESCE(SUM(cost_usd),0) AS s FROM workers WHERE ended_at >= ?")
    .bind(day0)
    .first<{ s: number }>();
  const live = await env.DB.prepare(
    "SELECT registered_at, price_hr, provider FROM workers WHERE status IN ('idle','busy')",
  ).all<{ registered_at: number; price_hr: number; provider: string }>();
  let s = ended?.s || 0;
  for (const w of live.results)
    s += ((Math.max(0, now() - Math.max(w.registered_at, day0)) + teardownS(env, w.provider)) * w.price_hr) / 3600;
  return s;
}

/** End a worker: settle its cost, charge unattributed overhead to its home job, destroy the machine. */
async function endWorker(env: Env, w: WorkerRow, reason: string, endAt = now()): Promise<boolean> {
  const total = workerCostSoFar(env, w, endAt);
  const overhead = Math.max(0, total - (w.task_cost_usd || 0));
  const res = await env.DB.prepare(
    "UPDATE workers SET status = 'dead', ended_at = ?, end_reason = ?, cost_usd = ? WHERE id = ? AND status NOT IN ('dead')",
  )
    .bind(endAt, reason, total, w.id)
    .run();
  if (!res.meta.changes) return false; // already ended by someone else
  await env.DB.prepare("UPDATE jobs SET spent_usd = spent_usd + ?, updated_at = ? WHERE id = ?")
    .bind(overhead, now(), w.job_id)
    .run();
  // Requeue anything it still held (or cancel it, if its job is no longer active).
  await env.DB.prepare(
    `UPDATE tasks SET status = CASE WHEN (SELECT status FROM jobs WHERE jobs.id = tasks.job_id) = 'active'
       THEN 'queued' ELSE 'cancelled' END, lease_worker = NULL, lease_expires = NULL
     WHERE lease_worker = ? AND status = 'leased'`,
  )
    .bind(w.id)
    .run();
  let destroyed = false;
  if (w.instance_id && w.provider !== "salad") {
    destroyed = await destroyInstance(env, w.provider, w.instance_id);
    if (destroyed) {
      await env.DB.prepare("UPDATE pool_instances SET destroyed_at = ? WHERE provider = ? AND instance_id = ?")
        .bind(now(), w.provider, w.instance_id)
        .run();
    }
  }
  await logEvent(env, "worker_end", w.job_id, { worker: w.id, reason, cost: round(total), destroyed });
  return destroyed;
}

function round(x: number, d = 4): number {
  const f = 10 ** d;
  return Math.round(x * f) / f;
}

/** SQL: the worker in column `col` still holds a leased task. The agent leases its next view as soon as a
 *  render ends and uploads + completes the previous one in the background, so /complete (and /fail) arrive
 *  while the next view is already rendering. A worker holding a lease is working: it stays 'busy', and the
 *  reaper never ends it as idle (it used to be marked idle there and killed linger_s + 90 s later, mid-render). */
const holdsLease = (col: string) =>
  `EXISTS (SELECT 1 FROM tasks hl WHERE hl.lease_worker = ${col} AND hl.status = 'leased')`;

/** SQL SET clause for a worker whose own task just ended or that found nothing to lease: idle unless it still
 *  holds another lease. `idleSince` is the SQL expression for idle_since when it does become idle. */
const idleUnlessLeased = (idleSince: string) =>
  `status = CASE WHEN ${holdsLease("workers.id")} THEN 'busy' ELSE 'idle' END,
   idle_since = CASE WHEN ${holdsLease("workers.id")} THEN NULL ELSE ${idleSince} END`;

async function maybeFinishJob(env: Env, jobId: string) {
  const j = await env.DB.prepare("SELECT status, total_tasks FROM jobs WHERE id = ?").bind(jobId).first<any>();
  if (!j || j.status !== "active") return;
  const c = await env.DB.prepare(
    "SELECT SUM(status='done') AS done, SUM(status='failed') AS failed, SUM(status IN ('queued','leased')) AS open FROM tasks WHERE job_id = ?",
  )
    .bind(jobId)
    .first<any>();
  await env.DB.prepare("UPDATE jobs SET done_tasks = ?, failed_tasks = ?, updated_at = ? WHERE id = ?")
    .bind(c.done || 0, c.failed || 0, now(), jobId)
    .run();
  if ((c.open || 0) === 0) {
    const status = (c.failed || 0) > 0 ? "partial" : "done";
    await env.DB.prepare("UPDATE jobs SET status = ?, updated_at = ? WHERE id = ? AND status = 'active'")
      .bind(status, now(), jobId)
      .run();
    await logEvent(env, "job_" + status, jobId, { done: c.done, failed: c.failed });
  }
}

// ---------------------------------------------------------------- admin routes

async function createJob(req: Request, env: Env): Promise<Response> {
  const b = await body<any>(req);
  const id: string = b.id || "j" + randHex(6);
  if (!/^[a-z0-9]{4,40}$/.test(id)) throw new HttpError(400, "job id must be lowercase alphanumeric");
  if (!b.scene_key || !b.scene_sha || !Array.isArray(b.tasks) || b.tasks.length === 0)
    throw new HttpError(400, "scene_key, scene_sha and a non-empty tasks array are required");
  if (!b.blender_version) throw new HttpError(400, "blender_version required");
  const existing = await env.DB.prepare("SELECT id FROM jobs WHERE id = ?").bind(id).first();
  if (existing) return json({ job_id: id, existing: true });
  const t = now();
  const series = String(b.blender_version).split(".").slice(0, 2).join(".");
  const stmts: D1PreparedStatement[] = [
    env.DB.prepare(
      `INSERT INTO jobs (id, created_at, updated_at, owner, owner_seen, status, mode, title, blender_series, blender_version,
        scene_key, scene_sha, scene_bytes, assets, allowed_gpus, min_vram_mb, max_usd, deadline_at, total_tasks, spec)
       VALUES (?, ?, ?, ?, ?, 'active', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
    ).bind(
      id, t, t, b.owner || null, t, b.mode || "balanced", b.title || null, series, String(b.blender_version),
      b.scene_key, b.scene_sha, Number(b.scene_bytes || 0), JSON.stringify(b.assets || []),
      b.allowed_gpus ? JSON.stringify(b.allowed_gpus) : null, Number(b.min_vram_mb || 0),
      Number(b.max_usd || 5), b.deadline_at || null, b.tasks.length, JSON.stringify(b.spec || {}),
    ),
  ];
  b.tasks.forEach((task: any, i: number) => {
    stmts.push(
      env.DB.prepare(
        `INSERT INTO tasks (id, job_id, idx, name, params, status, min_vram_mb, est_work_s, min_ram_mb)
         VALUES (?, ?, ?, ?, ?, 'queued', ?, ?, ?)`,
      ).bind(
        `${id}-${i}`, id, i, String(task.name || `view${i}`), JSON.stringify(task.params || {}),
        Number(task.min_vram_mb ?? b.min_vram_mb ?? 0), Number(task.est_work_s || 0),
        Number(task.min_ram_mb ?? b.min_ram_mb ?? 0),
      ),
    );
  });
  await env.DB.batch(stmts);
  await logEvent(env, "job_created", id, { tasks: b.tasks.length, mode: b.mode, max_usd: b.max_usd });
  return json({ job_id: id });
}

async function liveJobCost(env: Env, jobId: string, spent: number): Promise<number> {
  const t = now();
  let live = spent;
  // away_s: this job's machine is working on another job's picture right now; that job shows (and pays) this time
  const ws = await env.DB.prepare(
    `SELECT w.registered_at, w.price_hr, w.provider, w.task_cost_usd,
            (SELECT COALESCE(SUM(? - x.started_at), 0) FROM tasks x
              WHERE x.lease_worker = w.id AND x.status = 'leased' AND x.job_id != w.job_id) AS away_s
     FROM workers w WHERE w.job_id = ? AND w.status IN ('idle','busy')`,
  )
    .bind(t, jobId)
    .all<any>();
  for (const w of ws.results)
    live += Math.max(0, workerCostSoFar(env, w, t) - (w.task_cost_usd || 0) - ((w.away_s || 0) * w.price_hr) / 3600);
  const leased = await env.DB.prepare(
    `SELECT t.started_at, w.price_hr, w.job_id AS home FROM tasks t JOIN workers w ON w.id = t.lease_worker
     WHERE t.job_id = ? AND t.status = 'leased'`,
  )
    .bind(jobId)
    .all<any>();
  for (const l of leased.results) {
    // tasks of this job leased by another job's worker are not yet in that worker's home overhead
    if (l.home !== jobId) live += (Math.max(0, t - (l.started_at || t)) * l.price_hr) / 3600;
  }
  return live;
}

async function getJob(env: Env, id: string): Promise<Response> {
  const j = await env.DB.prepare("SELECT * FROM jobs WHERE id = ?").bind(id).first<any>();
  if (!j) return fail(404, "no such job");
  const tasks = await env.DB.prepare(
    `SELECT id, idx, name, status, attempts, min_vram_mb, est_work_s, started_at, finished_at, render_s,
            peak_vram_mb, gpu_name, provider, backend, denoiser, lost, cost_usd, output_key, output_bytes, error, lease_worker
     FROM tasks WHERE job_id = ? ORDER BY idx`,
  )
    .bind(id)
    .all();
  const workers = await env.DB.prepare(
    `SELECT id, pool_id, job_id, provider, instance_id, gpu_name, vram_mb, price_hr, status, registered_at, last_seen,
            ttl_at, task_cost_usd, cost_usd, ended_at, end_reason, boot_s, optix, ready_at, cached_scene
     FROM workers WHERE job_id = ? OR id IN (SELECT lease_worker FROM tasks WHERE job_id = ? AND status='leased')`,
  )
    .bind(id, id)
    .all();
  const pools = await env.DB.prepare(
    `SELECT p.id, p.provider, p.gpu_name, p.price_hr, p.max_workers, p.status, p.created_at, p.provider_ref,
            (SELECT COUNT(*) FROM pool_instances i WHERE i.pool_id = p.id) AS launched,
            (SELECT COUNT(*) FROM workers w WHERE w.pool_id = p.id) AS registered
     FROM pools p WHERE p.job_id = ?`,
  )
    .bind(id)
    .all();
  const events = await env.DB.prepare("SELECT at, kind, detail FROM events WHERE job_id = ? ORDER BY id DESC LIMIT 30")
    .bind(id)
    .all();
  j.assets = JSON.parse(j.assets || "[]").length;
  j.spec = JSON.parse(j.spec || "{}");
  j.allowed_gpus = j.allowed_gpus ? JSON.parse(j.allowed_gpus) : null;
  j.live_cost_usd = round(await liveJobCost(env, id, j.spent_usd));
  return json({ job: j, tasks: tasks.results, workers: workers.results, pools: pools.results, events: events.results, now: now() });
}

async function cancelJob(env: Env, id: string): Promise<Response> {
  const j = await env.DB.prepare("SELECT id FROM jobs WHERE id = ?").bind(id).first();
  if (!j) return fail(404, "no such job");
  await env.DB.batch([
    env.DB.prepare("UPDATE jobs SET status = 'cancelled', updated_at = ? WHERE id = ?").bind(now(), id),
    env.DB.prepare("UPDATE tasks SET status = 'cancelled' WHERE job_id = ? AND status = 'queued'").bind(id),
  ]);
  // Kill this job's own machines right away unless they are busy on another job's task.
  const ws = await env.DB.prepare(
    `SELECT * FROM workers w WHERE w.job_id = ? AND w.status IN ('idle','busy')
       AND NOT EXISTS (SELECT 1 FROM tasks t WHERE t.lease_worker = w.id AND t.status = 'leased' AND t.job_id != ?)`,
  )
    .bind(id, id)
    .all<WorkerRow>();
  let destroyed = 0;
  for (const w of ws.results) if (await endWorker(env, w, "job_cancelled")) destroyed++;
  // Machines launched but not yet registered.
  const pending = await env.DB.prepare(
    `SELECT i.provider, i.instance_id FROM pool_instances i JOIN pools p ON p.id = i.pool_id
     WHERE p.job_id = ? AND i.destroyed_at IS NULL
       AND NOT EXISTS (SELECT 1 FROM workers w WHERE w.instance_id = i.instance_id AND w.provider = i.provider AND w.status != 'dead')`,
  )
    .bind(id)
    .all<any>();
  for (const p of pending.results) {
    if (await killUnregistered(env, p.provider, p.instance_id, "job_cancelled")) destroyed++;
  }
  await closeSaladPools(env, id);
  await env.DB.prepare("UPDATE pools SET status = 'closed' WHERE job_id = ?").bind(id).run();
  await logEvent(env, "job_cancelled", id, { destroyed });
  return json({ ok: true, destroyed });
}

async function closeSaladPools(env: Env, jobId: string) {
  const ps = await env.DB.prepare(
    "SELECT id, provider_ref FROM pools WHERE job_id = ? AND provider = 'salad' AND status = 'open' AND provider_ref IS NOT NULL",
  )
    .bind(jobId)
    .all<any>();
  for (const p of ps.results) {
    if (await destroyInstance(env, "salad", p.provider_ref)) {
      await env.DB.prepare("UPDATE pools SET status = 'closed' WHERE id = ?").bind(p.id).run();
    }
  }
}

async function createPool(req: Request, env: Env): Promise<Response> {
  const b = await body<any>(req);
  const job = await env.DB.prepare("SELECT status FROM jobs WHERE id = ?").bind(b.job_id).first<any>();
  if (!job) throw new HttpError(404, "no such job");
  if (job.status !== "active") throw new HttpError(409, `job is ${job.status}`);
  if (!["vast", "runpod", "salad", "local"].includes(b.provider)) throw new HttpError(400, "unknown provider");
  if (b.provider !== "local" && !reaperReady(env)[b.provider])
    throw new HttpError(412, `control plane has no ${b.provider} API key; refusing to launch machines the reaper cannot kill`);
  const id = "p" + randHex(6);
  const secret = randHex(24);
  const token = `${id}.${secret}`;
  await env.DB.prepare(
    `INSERT INTO pools (id, token_hash, job_id, provider, gpu_name, price_hr, max_workers, ttl_s, linger_s, provider_ref, status, created_at)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'open', ?)`,
  )
    .bind(
      id, await sha256(token), b.job_id, b.provider, b.gpu_name || null, Number(b.price_hr || 0),
      Math.max(1, Number(b.max_workers || 1)), Math.max(300, Number(b.ttl_s || 7200)),
      Math.max(0, Number(b.linger_s ?? num(env.LINGER_SECONDS, 60))), b.provider_ref || null, now(),
    )
    .run();
  await logEvent(env, "pool_created", b.job_id, { pool: id, provider: b.provider, gpu: b.gpu_name, n: b.max_workers, price: b.price_hr });
  return json({ pool_id: id, pool_token: token, label: `${LABEL_PREFIX}${id}` });
}

async function addPoolInstance(req: Request, env: Env, poolId: string): Promise<Response> {
  const b = await body<any>(req);
  const p = await env.DB.prepare("SELECT provider FROM pools WHERE id = ?").bind(poolId).first<any>();
  if (!p) throw new HttpError(404, "no such pool");
  await env.DB.prepare(
    "INSERT OR IGNORE INTO pool_instances (provider, instance_id, pool_id, created_at, host_ref) VALUES (?, ?, ?, ?, ?)",
  )
    .bind(p.provider, String(b.instance_id), poolId, now(), b.host_ref ? String(b.host_ref) : null)
    .run();
  return json({ ok: true });
}

async function patchPool(req: Request, env: Env, poolId: string): Promise<Response> {
  const b = await body<any>(req);
  if (b.provider_ref !== undefined)
    await env.DB.prepare("UPDATE pools SET provider_ref = ? WHERE id = ?").bind(b.provider_ref, poolId).run();
  if (b.status === "closed") await env.DB.prepare("UPDATE pools SET status = 'closed' WHERE id = ?").bind(poolId).run();
  return json({ ok: true });
}

/** Hosts of the last 7 days that were too slow to download the image or to boot, or could not get a scene's files:
 *  the planner skips them. */
async function badHosts(env: Env): Promise<Response> {
  const rows = await env.DB.prepare(
    `SELECT provider, host_ref, COUNT(*) AS n, MAX(destroyed_at) AS last FROM pool_instances
     WHERE host_ref IS NOT NULL AND end_reason IN ('slow_pull','slow_boot','launch_timeout','bad_files') AND destroyed_at > ?
     GROUP BY provider, host_ref`,
  )
    .bind(now() - 7 * 86400)
    .all<any>();
  return json({ hosts: rows.results });
}

async function capacity(env: Env, url: URL): Promise<Response> {
  const vram = Number(url.searchParams.get("vram_mb") || 0);
  const series = url.searchParams.get("series") || "";
  const idle = await env.DB.prepare(
    `SELECT gpu_name, COUNT(*) AS n FROM workers
     WHERE status = 'idle' AND vram_mb >= ? AND (? = '' OR blender_series = ?) GROUP BY gpu_name`,
  )
    .bind(vram, series, series)
    .all<any>();
  const booting = await env.DB.prepare(
    `SELECT COUNT(*) AS n FROM pool_instances i JOIN pools p ON p.id = i.pool_id
     WHERE i.destroyed_at IS NULL AND p.status = 'open'
       AND NOT EXISTS (SELECT 1 FROM workers w WHERE w.provider = i.provider AND w.instance_id = i.instance_id)`,
  ).first<any>();
  const byGpu: Record<string, number> = {};
  let total = 0;
  for (const r of idle.results) {
    byGpu[r.gpu_name] = r.n;
    total += r.n;
  }
  return json({ idle_workers: total, idle_by_gpu: byGpu, booting: booting?.n || 0 });
}

async function spend(env: Env, url: URL): Promise<Response> {
  const days = Math.min(90, Math.max(1, Number(url.searchParams.get("days") || 7)));
  const since = Math.floor(now() / 86400) * 86400 - (days - 1) * 86400;
  const rows = await env.DB.prepare(
    `SELECT (ended_at / 86400) * 86400 AS day, provider, gpu_name, SUM(cost_usd) AS usd, COUNT(*) AS machines,
            SUM(ended_at - registered_at) AS seconds
     FROM workers WHERE ended_at >= ? GROUP BY day, provider, gpu_name ORDER BY day`,
  )
    .bind(since)
    .all<any>();
  const jobs = await env.DB.prepare(
    "SELECT id, title, status, spent_usd, done_tasks, total_tasks, created_at FROM jobs WHERE created_at >= ? ORDER BY created_at DESC LIMIT 100",
  )
    .bind(since)
    .all<any>();
  return json({
    today_usd: round(await spentToday(env)),
    max_usd_per_day: num(env.MAX_USD_PER_DAY, 20),
    by_day: rows.results.map((r) => ({ ...r, day: new Date(r.day * 1000).toISOString().slice(0, 10), usd: round(r.usd) })),
    jobs: jobs.results.map((j) => ({ ...j, spent_usd: round(j.spent_usd) })),
  });
}

// ---------------------------------------------------------------- worker routes

async function registerWorker(req: Request, env: Env): Promise<Response> {
  const t = bearer(req);
  const poolId = t.split(".")[0];
  const pool = poolId ? await env.DB.prepare("SELECT * FROM pools WHERE id = ?").bind(poolId).first<any>() : null;
  if (!pool || !safeEqual(pool.token_hash, await sha256(t))) throw new HttpError(401, "bad pool token");
  const b = await body<any>(req);
  const job = await env.DB.prepare("SELECT status FROM jobs WHERE id = ?").bind(pool.job_id).first<any>();
  const count = await env.DB.prepare("SELECT COUNT(*) AS n FROM workers WHERE pool_id = ?").bind(poolId).first<any>();
  const bootS = Math.max(0, Math.min(1800, Number(b.boot_s || 0)));
  if (pool.status !== "open" || (count?.n || 0) >= pool.max_workers || job?.status !== "active") {
    // Over-allocated (Salad) or job already over: tell the machine to go away immediately.
    // Its boot was still billed by the provider, so it goes in the ledger.
    if (bootS > 0) await chargeUnregistered(env, pool, bootS, "rejected_after_boot", b.instance_id);
    return json({ reject: true, shutdown: true, reason: pool.status !== "open" ? "pool closed" : "pool full or job ended" });
  }
  const id = "w" + randHex(6);
  const token = `${id}.${randHex(24)}`;
  const t0 = now();
  const instanceId = b.instance_id ? String(b.instance_id) : null;
  // The provider bills before registration: Salad and Vast from container start (the image download is not
  // billed; on Vast the bootstrap's "started" ping marks it), RunPod from the moment of rental.
  let billedFrom = t0 - Math.round(bootS);
  if (instanceId && pool.provider !== "salad") {
    const inst = await env.DB.prepare(
      "SELECT created_at, started_at FROM pool_instances WHERE provider = ? AND instance_id = ?",
    )
      .bind(pool.provider, instanceId)
      .first<any>();
    const from = billingStart(pool.provider, inst);
    if (from) billedFrom = Math.min(billedFrom, from);
  }
  await env.DB.prepare(
    `INSERT INTO workers (id, token_hash, pool_id, job_id, provider, instance_id, gpu_name, vram_mb, blender_series,
       price_hr, status, registered_at, last_seen, idle_since, ttl_at, boot_s, optix, ready_at, ram_mb)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'idle', ?, ?, ?, ?, ?, ?, ?, ?)`,
  )
    .bind(
      // the market name the planner used (matches jobs.allowed_gpus); nvidia-smi's name is only logged
      id, await sha256(token), poolId, pool.job_id, pool.provider, instanceId, pool.gpu_name || b.gpu_detected || null,
      Number(b.vram_mb || 0), b.blender_series || null, pool.price_hr, billedFrom, t0, t0, t0 + pool.ttl_s,
      bootS || null, b.optix === undefined || b.optix === null ? null : b.optix ? 1 : 0, t0,
      Math.max(0, Math.floor(Number(b.ram_mb || 0))),
    )
    .run();
  // Salad: the launched "instance" is the container group (already recorded); machine ids would only
  // inflate the pool's launched count.
  if (instanceId && pool.provider !== "salad") {
    await env.DB.prepare(
      "INSERT OR IGNORE INTO pool_instances (provider, instance_id, pool_id, created_at) VALUES (?, ?, ?, ?)",
    )
      .bind(pool.provider, instanceId, poolId, t0)
      .run();
  }
  await logEvent(env, "worker_registered", pool.job_id, {
    worker: id, gpu: b.gpu_detected, vram_mb: b.vram_mb, instance: instanceId, boot_s: bootS,
    optix: b.optix ?? null, optix_diag: b.optix_diag ? String(b.optix_diag).slice(0, 200) : undefined,
  });
  return json({
    worker_id: id,
    worker_token: token,
    ttl_at: t0 + pool.ttl_s,
    linger_s: pool.linger_s,
    lease_s: num(env.LEASE_SECONDS, 120),
    heartbeat_s: 15,
  });
}

/** Book the paid boot time of a machine that never became a worker (boot failed / rejected), so the ledger
 *  matches the provider's bill. Recorded as an already-ended worker row. */
async function chargeUnregistered(env: Env, pool: any, bootS: number, reason: string, instanceId?: string) {
  const t = now();
  if (instanceId && pool.provider !== "salad") {
    const inst = await env.DB.prepare(
      "SELECT created_at, started_at FROM pool_instances WHERE provider = ? AND instance_id = ?",
    )
      .bind(pool.provider, String(instanceId))
      .first<any>();
    const from = billingStart(pool.provider, inst);
    if (from) bootS = Math.max(bootS, t - from);
  }
  // Also what the provider bills after the destroy (it is being destroyed now). On Vast a machine that never
  // left "Loading" may not pay this; booking it anyway errs on the side of the real bill being lower.
  const cost = ((bootS + teardownS(env, pool.provider)) * pool.price_hr) / 3600;
  await env.DB.batch([
    env.DB.prepare(
      `INSERT INTO workers (id, token_hash, pool_id, job_id, provider, instance_id, gpu_name, price_hr, status,
         registered_at, last_seen, ttl_at, cost_usd, ended_at, end_reason, boot_s)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'dead', ?, ?, ?, ?, ?, ?, ?)`,
    ).bind("w" + randHex(6), randHex(16), pool.id, pool.job_id, pool.provider, instanceId ? String(instanceId) : null,
      pool.gpu_name, pool.price_hr, t - Math.round(bootS), t, t, cost, t, reason, bootS),
    env.DB.prepare("UPDATE jobs SET spent_usd = spent_usd + ?, updated_at = ? WHERE id = ?").bind(cost, t, pool.job_id),
  ]);
}

/** When the provider starts billing a machine. RunPod: at rental (assumed - image download included).
 *  Vast: at container start - GPU time is not billed while "Loading" (checked against its charges); the
 *  bootstrap's "started" ping comes a few seconds after that. Salad: handled by the boot time it reports. */
function billingStart(provider: string, inst: { created_at?: number; started_at?: number } | null): number | null {
  if (!inst) return null;
  if (provider === "runpod") return inst.created_at || null;
  if (provider === "vast") return inst.started_at ? inst.started_at - 5 : null;
  return null;
}

/** Prepared Blender package (pkg/<name>/<file> in R2) for booting machines: faster and more predictable than
 *  blender.org, and Cloudflare does not charge for the download. Needs a valid pool token. */
async function pkgGet(req: Request, env: Env, path: string): Promise<Response> {
  const t = bearer(req);
  const poolId = t.split(".")[0];
  const pool = poolId ? await env.DB.prepare("SELECT token_hash FROM pools WHERE id = ?").bind(poolId).first<any>() : null;
  if (!pool || !safeEqual(pool.token_hash, await sha256(t))) throw new HttpError(401, "bad pool token");
  if (!/^[A-Za-z0-9._-]+\/[A-Za-z0-9._-]+$/.test(path)) throw new HttpError(400, "bad package path");
  return blobIO(req, env, `pkg/${path}`);
}

/** The bootstrap's first call: the container is running, so the image download is over. */
async function bootStarted(req: Request, env: Env): Promise<Response> {
  const t = bearer(req);
  const poolId = t.split(".")[0];
  const pool = poolId ? await env.DB.prepare("SELECT * FROM pools WHERE id = ?").bind(poolId).first<any>() : null;
  if (!pool || !safeEqual(pool.token_hash, await sha256(t))) throw new HttpError(401, "bad pool token");
  const b = await body<any>(req);
  const job = await env.DB.prepare("SELECT status FROM jobs WHERE id = ?").bind(pool.job_id).first<any>();
  if (b.instance_id) {
    await env.DB.prepare(
      "UPDATE pool_instances SET started_at = COALESCE(started_at, ?) WHERE provider = ? AND instance_id = ? AND pool_id = ?",
    )
      .bind(now(), pool.provider, String(b.instance_id), poolId)
      .run();
  }
  // Job already over: tell the machine to stop instead of paying for the rest of its boot.
  return json({ ok: true, shutdown: pool.status !== "open" || job?.status !== "active" });
}

/** Destroy a machine that never became a worker and book what the provider billed for it (once). */
async function killUnregistered(env: Env, provider: string, instanceId: string, reason: string): Promise<boolean> {
  if (provider === "local" || provider === "salad") return false;
  const st = await env.DB.prepare("SELECT started_at FROM pool_instances WHERE provider = ? AND instance_id = ?")
    .bind(provider, instanceId)
    .first<any>();
  // Still downloading its image (no "started" ping): nothing runs or bills yet, so delete at once.
  if (!(await destroyInstance(env, provider, instanceId, { hard: !st?.started_at }))) return false;
  await env.DB.prepare(
    "UPDATE pool_instances SET destroyed_at = ?, end_reason = COALESCE(end_reason, ?) WHERE provider = ? AND instance_id = ?",
  )
    .bind(now(), reason, provider, instanceId)
    .run();
  const charged = await env.DB.prepare("SELECT 1 FROM workers WHERE provider = ? AND instance_id = ?")
    .bind(provider, instanceId)
    .first();
  if (!charged && (provider === "vast" || provider === "runpod")) {
    const inst = await env.DB.prepare(
      "SELECT p.* FROM pool_instances i JOIN pools p ON p.id = i.pool_id WHERE i.provider = ? AND i.instance_id = ?",
    )
      .bind(provider, instanceId)
      .first<any>();
    // chargeUnregistered works out the billed time from the instance's rental / start time
    if (inst) await chargeUnregistered(env, inst, 0, reason, instanceId);
  }
  return true;
}

/** A machine whose bootstrap failed asks to be destroyed right away (instead of waiting for the launch timeout). */
async function bootFailed(req: Request, env: Env): Promise<Response> {
  const t = bearer(req);
  const poolId = t.split(".")[0];
  const pool = poolId ? await env.DB.prepare("SELECT * FROM pools WHERE id = ?").bind(poolId).first<any>() : null;
  if (!pool || !safeEqual(pool.token_hash, await sha256(t))) throw new HttpError(401, "bad pool token");
  const b = await body<any>(req);
  await logEvent(env, "boot_failed", pool.job_id, { pool: poolId, instance: b.instance_id, error: String(b.error || "").slice(0, 1500) });
  const bootS = Math.max(0, Math.min(1800, Number(b.boot_s || 0)));
  if (bootS > 0) await chargeUnregistered(env, pool, bootS, "boot_failed", b.instance_id);
  if (!b.instance_id || pool.provider === "salad") return json({ destroyed: false });
  const known = await env.DB.prepare("SELECT 1 FROM pool_instances WHERE provider = ? AND instance_id = ? AND pool_id = ?")
    .bind(pool.provider, String(b.instance_id), poolId)
    .first();
  if (!known) return json({ destroyed: false, reason: "instance not registered to this pool" });
  const destroyed = await destroyInstance(env, pool.provider, String(b.instance_id));
  if (destroyed)
    await env.DB.prepare("UPDATE pool_instances SET destroyed_at = ? WHERE provider = ? AND instance_id = ?")
      .bind(now(), pool.provider, String(b.instance_id))
      .run();
  return json({ destroyed });
}

/** What a machine has loaded: the .blend and the content of its files. With only the .blend's checksum a machine kept an
 *  old texture when a new job sent the same .blend with a changed one. */
async function sceneTag(job: { scene_sha: string; assets: string | null }): Promise<string> {
  return `${job.scene_sha}:${(await sha256(job.assets || "[]")).slice(0, 12)}`;
}

async function lease(req: Request, env: Env, origin: string): Promise<Response> {
  const w = await requireWorker(req, env);
  const b = await body<any>(req);
  const t = now();
  if (b.cached_scene !== undefined)
    await env.DB.prepare("UPDATE workers SET cached_scene = ? WHERE id = ?").bind(b.cached_scene || null, w.id).run();
  if (t >= w.ttl_at) return json({ task: null, shutdown: true, reason: "ttl" });
  if ((await spentToday(env)) >= num(env.MAX_USD_PER_DAY, 20)) {
    return json({ task: null, shutdown: true, reason: "daily budget reached" });
  }
  const cached: string = (b.cached_scene === undefined ? w.cached_scene : b.cached_scene) || "";
  const leaseS = num(env.LEASE_SECONDS, 120);
  const vram = w.vram_mb || 0;
  const gpuQuoted = JSON.stringify(w.gpu_name || "");
  for (let attempt = 0; attempt < 4; attempt++) {
    const cand = await env.DB.prepare(
      `SELECT t.id, t.job_id, t.idx, t.name, t.params, j.scene_key, j.scene_sha, j.scene_bytes, j.assets
       FROM tasks t JOIN jobs j ON j.id = t.job_id
       WHERE t.status = 'queued' AND j.status = 'active' AND t.min_vram_mb <= ?
         AND (? = 0 OR t.min_ram_mb = 0 OR t.min_ram_mb <= ?)
         AND (? IS NULL OR j.blender_series = ?)
         AND (j.allowed_gpus IS NULL OR instr(j.allowed_gpus, ?) > 0)
         AND j.spent_usd < j.max_usd
       ORDER BY (t.job_id = ?) DESC, (t.lost > 0) ASC, (j.scene_sha = ?) DESC, j.created_at ASC, t.lost ASC, t.idx ASC
       LIMIT 1`,
    )
      .bind(vram, Number(w.ram_mb || 0), Number(w.ram_mb || 0), w.blender_series, w.blender_series, gpuQuoted, w.job_id,
            cached.split(":")[0])
      .first<any>();
    if (!cand) break;
    const upd = await env.DB.prepare(
      `UPDATE tasks SET status = 'leased', lease_worker = ?, lease_expires = ?, attempts = attempts + 1,
         started_at = ?, gpu_name = ?, provider = ? WHERE id = ? AND status = 'queued'`,
    )
      .bind(w.id, t + leaseS, t, w.gpu_name, w.provider, cand.id)
      .run();
    if (!upd.meta.changes) continue; // someone else got it
    await env.DB.prepare("UPDATE workers SET status = 'busy', idle_since = NULL WHERE id = ?").bind(w.id).run();
    const params = JSON.parse(cand.params || "{}");
    const ext = ({ JPEG: "jpg", PNG: "png", OPEN_EXR: "exr", WEBP: "webp" } as Record<string, string>)[params.format || "JPEG"] || "jpg";
    const outKey = `jobs/${cand.job_id}/out/${String(cand.idx).padStart(3, "0")}_${safeName(cand.name)}.${ext}`;
    const logKey = `jobs/${cand.job_id}/logs/${cand.id}.txt`;
    const urlTtl = Math.max(3600, w.ttl_at - t + 600);
    const assets = JSON.parse(cand.assets || "[]") as { key: string; rel: string; size: number; sha?: string }[];
    const tag = await sceneTag(cand);
    const sameScene = cached === tag;
    return json({
      task: {
        task_id: cand.id,
        job_id: cand.job_id,
        name: cand.name,
        params,
        lease_expires: t + leaseS,
        scene: { key: cand.scene_key, sha: cand.scene_sha, tag, bytes: cand.scene_bytes, url: sameScene ? null : await blobUrl(env, origin, "GET", cand.scene_key, urlTtl) },
        assets: sameScene
          ? []
          : await Promise.all(assets.map(async (a) => ({ ...a, url: await blobUrl(env, origin, "GET", a.key, urlTtl) }))),
        output: { key: outKey, url: await blobUrl(env, origin, "PUT", outKey, urlTtl) },
        log: { key: logKey, url: await blobUrl(env, origin, "PUT", logKey, urlTtl) },
      },
      shutdown: false,
    });
  }
  // Nothing to do. Mark idle (unless the previous view is still uploading under its lease); the agent lingers
  // `linger_s` then says bye.
  await env.DB.prepare(`UPDATE workers SET ${idleUnlessLeased("COALESCE(idle_since, ?)")} WHERE id = ?`)
    .bind(t, w.id)
    .run();
  const home = await env.DB.prepare("SELECT status FROM jobs WHERE id = ?").bind(w.job_id).first<any>();
  const homeOver = home && home.status !== "active";
  const otherWork = await env.DB.prepare(
    `SELECT COUNT(*) AS n FROM tasks t JOIN jobs j ON j.id = t.job_id
     WHERE t.status = 'queued' AND j.status = 'active' AND t.min_vram_mb <= ?`,
  )
    .bind(vram)
    .first<any>();
  let shutdown = false;
  if (homeOver && !(otherWork?.n > 0)) {
    // Warm pool: keep at most WARM_POOL_MAX idle machines lingering for the next job from any session
    // (worth it when a new job arrives within ~boot time); everyone else leaves now.
    const warm = await env.DB.prepare(
      "SELECT COUNT(*) AS n FROM workers WHERE status = 'idle' AND id != ? AND idle_since IS NOT NULL AND idle_since < ?",
    )
      .bind(w.id, (w.idle_since ?? t) + 1)
      .first<any>();
    shutdown = (warm?.n || 0) >= num(env.WARM_POOL_MAX, 2);
  }
  return json({ task: null, shutdown, retry_after_s: 5 });
}

async function heartbeat(req: Request, env: Env): Promise<Response> {
  const w = await requireWorker(req, env);
  const b = await body<any>(req);
  const t = now();
  let cancel = false;
  if (b.task_id) {
    const task = await env.DB.prepare(
      "SELECT t.status, t.lease_worker, j.status AS job_status FROM tasks t JOIN jobs j ON j.id = t.job_id WHERE t.id = ?",
    )
      .bind(b.task_id)
      .first<any>();
    if (!task || task.lease_worker !== w.id || task.status !== "leased" || task.job_status !== "active") cancel = true;
    else
      await env.DB.prepare("UPDATE tasks SET lease_expires = ? WHERE id = ?")
        .bind(t + num(env.LEASE_SECONDS, 120), b.task_id)
        .run();
  }
  return json({ ok: true, cancel, shutdown: t >= w.ttl_at });
}

async function completeTask(req: Request, env: Env): Promise<Response> {
  const w = await requireWorker(req, env);
  const b = await body<any>(req);
  const task = await env.DB.prepare("SELECT * FROM tasks WHERE id = ?").bind(b.task_id).first<any>();
  if (!task || task.lease_worker !== w.id || task.status !== "leased") return fail(409, "task not leased by this worker");
  const t = now();
  const cost = (Math.max(1, t - (task.started_at || t)) * w.price_hr) / 3600;
  await env.DB.batch([
    env.DB.prepare(
      `UPDATE tasks SET status = 'done', finished_at = ?, render_s = ?, peak_vram_mb = ?, cost_usd = ?, output_key = ?,
         output_bytes = ?, backend = ?, denoiser = ?, lease_worker = NULL, lease_expires = NULL, error = NULL WHERE id = ?`,
    ).bind(t, Number(b.render_s || 0), b.peak_vram_mb ?? null, cost, b.output_key || null, Number(b.output_bytes || 0),
      b.backend ? String(b.backend).slice(0, 16) : null, b.denoiser === undefined || b.denoiser === null ? null
        : String(b.denoiser).slice(0, 80), task.id),
    env.DB.prepare("UPDATE jobs SET spent_usd = spent_usd + ?, updated_at = ? WHERE id = ?").bind(cost, t, task.job_id),
    // runs after the task row above released its lease: only the worker's OTHER leases (its next view) count
    env.DB.prepare(
      `UPDATE workers SET ${idleUnlessLeased("?")}, task_cost_usd = task_cost_usd + ?, cached_scene = ? WHERE id = ?`,
    ).bind(t, cost, b.scene_sha || w.cached_scene, w.id),
  ]);
  await maybeFinishJob(env, task.job_id);
  return json({ ok: true, cost_usd: round(cost) });
}

async function failTask(req: Request, env: Env): Promise<Response> {
  const w = await requireWorker(req, env);
  const b = await body<any>(req);
  const task = await env.DB.prepare("SELECT * FROM tasks WHERE id = ?").bind(b.task_id).first<any>();
  if (!task || task.lease_worker !== w.id) return fail(409, "task not leased by this worker");
  const t = now();
  const cost = (Math.max(1, t - (task.started_at || t)) * w.price_hr) / 3600;
  const maxAttempts = num(env.MAX_ATTEMPTS, 3);
  let status = "queued";
  let minVram = task.min_vram_mb;
  if (b.reason === "cancelled") status = "cancelled";
  else if (b.oom) {
    minVram = Math.max(minVram, (w.vram_mb || 0) + 1024); // needs a bigger card next time
    if (task.attempts >= maxAttempts + 1) status = "failed";
  } else if (task.attempts >= maxAttempts) status = "failed";
  const job = await env.DB.prepare("SELECT status FROM jobs WHERE id = ?").bind(task.job_id).first<any>();
  if (status === "queued" && job?.status === "cancelled") status = "cancelled";
  await env.DB.batch([
    env.DB.prepare(
      `UPDATE tasks SET status = ?, min_vram_mb = ?, error = ?, cost_usd = COALESCE(cost_usd,0) + ?,
         lease_worker = NULL, lease_expires = NULL WHERE id = ?`,
    ).bind(status, minVram, String(b.reason || "error").slice(0, 2000), cost, task.id),
    env.DB.prepare("UPDATE jobs SET spent_usd = spent_usd + ?, updated_at = ? WHERE id = ?").bind(cost, t, task.job_id),
    // a failed upload is reported from the background while the next view renders: stay busy then
    env.DB.prepare(`UPDATE workers SET ${idleUnlessLeased("?")}, task_cost_usd = task_cost_usd + ? WHERE id = ?`).bind(
      t, cost, w.id,
    ),
  ]);
  await logEvent(env, "task_failed", task.job_id, {
    task: task.id, reason: b.reason, oom: !!b.oom, next: status, gpu: w.gpu_name,
    // the log file in the storage is written over by the next try
    log: String(b.log_tail || "").slice(-1500) || undefined,
  });
  await maybeFinishJob(env, task.job_id);
  return json({ ok: true, next_status: status });
}

async function bye(req: Request, env: Env): Promise<Response> {
  const w = await requireWorker(req, env);
  const b = await body<any>(req);
  const reason = String(b.reason || "bye");
  if (reason === "bad_files" && w.instance_id)        // could not get a scene's files twice: skip this host for 7 days
    await env.DB.prepare("UPDATE pool_instances SET end_reason = ? WHERE provider = ? AND instance_id = ?")
      .bind(reason, w.provider, w.instance_id).run();
  const destroyed = await endWorker(env, w, reason);
  if (w.provider === "salad") await saladMaybeScaleDown(env, w.pool_id);
  return json({ ok: true, destroyed });
}

/** Salad cannot delete a specific instance, so shrink/stop the group when its work is gone. */
async function saladMaybeScaleDown(env: Env, poolId: string) {
  const pool = await env.DB.prepare("SELECT * FROM pools WHERE id = ?").bind(poolId).first<any>();
  if (!pool || pool.status !== "open" || !pool.provider_ref) return;
  const alive = await env.DB.prepare("SELECT COUNT(*) AS n FROM workers WHERE pool_id = ? AND status IN ('idle','busy')")
    .bind(poolId)
    .first<any>();
  const busy = await env.DB.prepare("SELECT COUNT(*) AS n FROM workers WHERE pool_id = ? AND status = 'busy'")
    .bind(poolId)
    .first<any>();
  const queued = await env.DB.prepare(
    "SELECT COUNT(*) AS n FROM tasks t JOIN jobs j ON j.id = t.job_id WHERE t.status = 'queued' AND j.status = 'active'",
  ).first<any>();
  const total = await env.DB.prepare("SELECT COUNT(*) AS n FROM workers WHERE pool_id = ?").bind(poolId).first<any>();
  const aliveN = alive?.n || 0;
  const booting = Math.max(0, pool.max_workers - (total?.n || 0)); // replicas not registered yet
  if ((queued?.n || 0) === 0 && aliveN === 0) {
    // Nobody working or waiting (a lingering warm machine keeps the group until it says bye).
    if (await destroyInstance(env, "salad", pool.provider_ref)) {
      await env.DB.prepare("UPDATE pools SET status = 'closed' WHERE id = ?").bind(poolId).run();
      await logEvent(env, "salad_group_stopped", pool.job_id, { pool: poolId, group: pool.provider_ref });
    }
  } else {
    // Shrink to the machines still useful: alive ones plus replicas still booting (if work is queued).
    const target = Math.max(busy?.n || 0, aliveN + ((queued?.n || 0) > 0 ? booting : 0));
    if (target < pool.max_workers) {
      if (await saladSetReplicas(env, pool.provider_ref, target))
        await env.DB.prepare("UPDATE pools SET max_workers = ? WHERE id = ?").bind(Math.max(1, target), poolId).run();
    }
  }
}

// ---------------------------------------------------------------- reaper (cron)

async function reap(env: Env): Promise<Record<string, unknown>> {
  const t = now();
  const report: Record<string, unknown> = { at: t };
  const maxAttempts = num(env.MAX_ATTEMPTS, 3);

  // 1. Expired leases -> back to queue (or failed after too many attempts).
  const expired = await env.DB.prepare(
    `SELECT t.id, t.name, t.job_id, t.attempts, t.lost, t.gpu_name, j.status AS job_status,
            (SELECT vram_mb FROM workers WHERE id = t.lease_worker) AS vram_mb
     FROM tasks t JOIN jobs j ON j.id = t.job_id WHERE t.status = 'leased' AND t.lease_expires < ?`,
  )
    .bind(t)
    .all<any>();
  for (const e of expired.results) {
    // Machines are lost all the time (about one an hour each), so one loss says nothing: of 44 pictures that needed a
    // third try in December 2026, 23 were finished by it. But three in a row means the picture is too much for them.
    const next = e.job_status !== "active" ? "cancelled" : e.attempts >= maxAttempts ? "failed" : "queued";
    const lostN = Number(e.lost || 0) + 1;
    const why = next === "failed" && lostN >= 2
      ? `stopped: ${lostN} machines were lost while rendering this view (last: ${e.gpu_name}, ` +
        `${Math.round((e.vram_mb || 0) / 1024)} GB); probably too much for their graphics or main memory`
      : "machine lost while rendering this view";
    await env.DB.prepare(
      "UPDATE tasks SET status = ?, lost = ?, lease_worker = NULL, lease_expires = NULL, error = ? WHERE id = ? AND status = 'leased'",
    )
      .bind(next, lostN, why, e.id)
      .run();
    if (next === "failed") await logEvent(env, "view_stopped", e.job_id, { view: e.name, why });
    await maybeFinishJob(env, e.job_id);
  }
  report.leases_expired = expired.results.length;

  // 2. Workers that are lost, past TTL, or idle past linger (backup for their own self-destroy). A worker that
  //    holds a lease is never idle, whatever its status says: it is rendering (heartbeats keep the lease) or
  //    uploading. A dead machine still goes: its lease expires (step 1) and it stops being seen ("lost").
  const lost = num(env.WORKER_LOST_SECONDS, 180);
  const ws = await env.DB.prepare(
    `SELECT w.*, p.linger_s, ${holdsLease("w.id")} AS holds_lease FROM workers w JOIN pools p ON p.id = w.pool_id
     WHERE w.status IN ('idle','busy','exiting')`,
  ).all<WorkerRow & { linger_s: number; holds_lease: number }>();
  let killed = 0;
  for (const w of ws.results) {
    let reason = "";
    if (w.last_seen < t - lost) reason = "lost";
    else if (t > w.ttl_at + 60) reason = "ttl";
    else if (w.status === "idle" && !w.holds_lease && w.idle_since && t - w.idle_since > w.linger_s + 90) reason = "idle";
    else if (w.status === "exiting") reason = "exiting";
    if (reason) {
      await endWorker(env, w, `reaper:${reason}`, reason === "lost" ? w.last_seen : t);
      if (w.provider === "salad") await saladMaybeScaleDown(env, w.pool_id);
      killed++;
    }
  }
  report.workers_ended = killed;

  // 2b. Salad groups of ended jobs. A container that Salad restarted (OOM-killed, moved node) never re-registers, so
  //     step 2 cannot see it, and saladMaybeScaleDown keeps a group while any other job has queued work.
  //     Step 5 catches such a group too, but only after its launch timeout; an ended job needs no wait. Groups with a
  //     live worker are left alone: workers lease tasks from every active job.
  const endedPools = await env.DB.prepare(
    `SELECT p.id, p.job_id, p.provider_ref FROM pools p JOIN jobs j ON j.id = p.job_id
     WHERE p.status = 'open' AND p.provider = 'salad' AND p.provider_ref IS NOT NULL
       AND j.status IN ('done','partial','cancelled','failed','over_budget')
       AND NOT EXISTS (SELECT 1 FROM workers w WHERE w.pool_id = p.id AND w.status IN ('idle','busy'))`,
  ).all<any>();
  let orphaned = 0;
  for (const o of endedPools.results) {
    if (await destroyInstance(env, "salad", o.provider_ref)) {
      await env.DB.prepare("UPDATE pools SET status = 'closed' WHERE id = ?").bind(o.id).run();
      await logEvent(env, "salad_group_orphan_stopped", o.job_id, { pool: o.id, group: o.provider_ref });
      orphaned++;
    }
  }
  report.salad_orphans_stopped = orphaned;

  // 3. Over budget.
  const today = await spentToday(env);
  report.today_usd = round(today);
  if (today >= num(env.MAX_USD_PER_DAY, 20)) {
    const act = await env.DB.prepare("SELECT id FROM jobs WHERE status = 'active'").all<any>();
    for (const j of act.results) {
      await env.DB.prepare("UPDATE jobs SET status = 'paused_budget', updated_at = ? WHERE id = ?").bind(t, j.id).run();
      await logEvent(env, "daily_budget_reached", j.id, { today });
    }
  }
  const active = await env.DB.prepare("SELECT id, spent_usd, max_usd FROM jobs WHERE status = 'active'").all<any>();
  for (const j of active.results) {
    const live = await liveJobCost(env, j.id, j.spent_usd);
    // Above its limit a job gets no more pictures out (see lease). Up to 1.05x it used to stay "active" for ever, with
    // pictures nobody could take: once nothing of it is being rendered, it has to say so.
    const used = j.spent_usd >= j.max_usd && !(await env.DB.prepare(
      "SELECT 1 FROM tasks WHERE job_id = ? AND status = 'leased' LIMIT 1").bind(j.id).first());
    if (live >= j.max_usd * 1.05 || used) {
      await env.DB.prepare("UPDATE jobs SET status = 'over_budget', updated_at = ? WHERE id = ?").bind(t, j.id).run();
      await logEvent(env, "job_over_budget", j.id, { live, max: j.max_usd });
    }
  }
  // Jobs that stopped being active: their idle machines go now - except a small warm pool (WARM_POOL_MAX,
  // the earliest-idle ones, same rule the lease endpoint uses) that may wait out its linger_s for the next
  // job from any session. Linger is sized to about one paid boot, so waiting never costs more than a reboot.
  // (A machine still holding a lease - e.g. a view of another job - is working, not idle: never part of this.)
  const stale = await env.DB.prepare(
    `SELECT w.*, p.linger_s FROM workers w JOIN jobs j ON j.id = w.job_id JOIN pools p ON p.id = w.pool_id
     WHERE w.status = 'idle' AND j.status != 'active' AND NOT ${holdsLease("w.id")}
       AND NOT EXISTS (SELECT 1 FROM tasks t JOIN jobs j2 ON j2.id = t.job_id
                       WHERE t.status = 'queued' AND j2.status = 'active' AND t.min_vram_mb <= COALESCE(w.vram_mb,0))
     ORDER BY w.idle_since ASC`,
  ).all<WorkerRow & { linger_s: number }>();
  const warmMax = num(env.WARM_POOL_MAX, 2);
  let warmKept = 0;
  for (const w of stale.results) {
    const lingering = w.idle_since !== null && t - w.idle_since < w.linger_s;
    if (lingering && warmKept < warmMax) {
      warmKept++;
      continue;
    }
    await endWorker(env, w, "reaper:job_over");
    if (w.provider === "salad") await saladMaybeScaleDown(env, w.pool_id);
  }
  report.warm_pool_kept = warmKept;

  // 4. Launched machines that never registered. A Vast host that is slow to download the image (no "started"
  //    ping yet) or slow to boot is killed within minutes (time is money once it runs), and machines
  //    still booting for a job that is already over are killed at once.
  const launchTimeout = num(env.LAUNCH_TIMEOUT_SECONDS, 1500);
  const pullTimeout = num(env.PULL_TIMEOUT_SECONDS, 180);
  const bootTimeout = num(env.BOOT_TIMEOUT_SECONDS, 420);
  const pendingLaunch = await env.DB.prepare(
    `SELECT i.provider, i.instance_id, i.pool_id, i.created_at, i.started_at,
            (SELECT status FROM jobs j WHERE j.id = p.job_id) AS job_status,
            (SELECT w.status FROM workers w WHERE w.provider = i.provider AND w.instance_id = i.instance_id
              ORDER BY (w.status IN ('idle','busy')) DESC LIMIT 1) AS wstatus
     FROM pool_instances i JOIN pools p ON p.id = i.pool_id
     WHERE i.destroyed_at IS NULL AND i.provider NOT IN ('salad','local') AND i.created_at < ?`,
  )
    .bind(t - 45)
    .all<any>();
  let stuckKilled = 0;
  for (const s of pendingLaunch.results) {
    if (s.wstatus === "idle" || s.wstatus === "busy") continue;
    const age = t - s.created_at;
    let reason = "";
    if (s.wstatus === "dead") reason = age > 120 ? "retry_destroy" : ""; // it ended, but the destroy call failed
    else if (s.job_status !== "active") reason = "job_over";
    else if (!s.started_at && age > pullTimeout) reason = "slow_pull";
    else if (s.started_at && t - s.started_at > bootTimeout) reason = "slow_boot";
    else if (age > launchTimeout) reason = "launch_timeout";
    if (!reason) continue;
    if (await killUnregistered(env, s.provider, s.instance_id, reason)) {
      stuckKilled++;
      if (reason !== "retry_destroy") await logEvent(env, "launch_killed", null, { ...s, reason, age });
    }
  }
  report.stuck_launches_killed = stuckKilled;

  // 5. Orphan sweep: any machine on a provider that carries our label but is not accounted for.
  const ready = reaperReady(env);
  let orphans = 0;
  for (const provider of ["vast", "runpod", "salad"]) {
    if (!ready[provider]) continue;
    let remote;
    try {
      remote = await listInstances(env, provider);
    } catch (e) {
      report[`${provider}_list_error`] = String(e).slice(0, 200);
      continue;
    }
    for (const r of remote) {
      if (!r.label.startsWith(LABEL_PREFIX)) continue; // never touch machines we did not start
      const poolId = r.label.slice(LABEL_PREFIX.length).split("-")[0];
      const pool = await env.DB.prepare("SELECT status, created_at FROM pools WHERE id = ?").bind(poolId).first<any>();
      const age = r.createdAt ? t - r.createdAt : 0;
      let orphan = false;
      let known: any = null;
      if (provider === "salad") {
        // a group is an orphan once its pool is closed or unknown
        orphan = !pool || pool.status === "closed";
        if (!orphan && pool) {
          const alive = await env.DB.prepare(
            "SELECT COUNT(*) AS n FROM workers WHERE pool_id = ? AND status IN ('idle','busy')",
          )
            .bind(poolId)
            .first<any>();
          if ((alive?.n || 0) === 0 && t - pool.created_at > launchTimeout) orphan = true;
        }
      } else {
        const alive = await env.DB.prepare(
          "SELECT 1 FROM workers WHERE provider = ? AND instance_id = ? AND status IN ('idle','busy')",
        )
          .bind(provider, r.id)
          .first();
        known = await env.DB.prepare(
          "SELECT destroyed_at FROM pool_instances WHERE provider = ? AND instance_id = ?",
        )
          .bind(provider, r.id)
          .first<any>();
        if (alive) orphan = false;
        else if (known && known.destroyed_at) orphan = true; // we already tried; try again
        else if (!pool) orphan = age > 300 || !r.createdAt; // unknown pool
        else if (pool.status === "closed") orphan = true;
        else orphan = age > launchTimeout || (!known && age > 900);
      }
      if (!orphan) continue;
      // Vast machines are shut down by STOPPING them (billing ends within ~30 s; see destroyInstance). Here they
      // are deleted for good once down, or if they ignored the stop for 3 minutes, or never got past loading.
      const firstAt = Number(known?.destroyed_at || 0);
      const hard = provider === "vast" &&
        (VAST_DOWN.has(r.state) || r.state === "loading" || r.state === "created" || (firstAt > 0 && t - firstAt > 180));
      if (await destroyInstance(env, provider, r.id, { hard })) {
        orphans++;
        await env.DB.prepare(
          "UPDATE pool_instances SET destroyed_at = COALESCE(destroyed_at, ?) WHERE provider = ? AND instance_id = ?",
        )
          .bind(t, provider, r.id)
          .run();
        // a machine we already shut down is routine cleanup, not an orphan
        await logEvent(env, firstAt ? "machine_deleted" : "orphan_destroyed", null,
          { provider, id: r.id, label: r.label, age, state: r.state, hard });
      }
    }
  }
  report.orphans_destroyed = orphans;

  // 6. Close pools whose job is over and which have nobody left.
  await env.DB.prepare(
    `UPDATE pools SET status = 'closed' WHERE status = 'open' AND provider != 'salad'
       AND job_id IN (SELECT id FROM jobs WHERE status != 'active')
       AND NOT EXISTS (SELECT 1 FROM workers w WHERE w.pool_id = pools.id AND w.status IN ('idle','busy'))`,
  ).run();
  const saladOpen = await env.DB.prepare(
    "SELECT p.id, p.job_id FROM pools p JOIN jobs j ON j.id = p.job_id WHERE p.provider = 'salad' AND p.status = 'open' AND j.status != 'active'",
  ).all<any>();
  for (const p of saladOpen.results) await saladMaybeScaleDown(env, p.id);

  // 7. Housekeeping: events older than 30 days.
  await env.DB.prepare("DELETE FROM events WHERE at < ?").bind(t - 30 * 86400).run();
  return report;
}

// ---------------------------------------------------------------- router

async function route(req: Request, env: Env): Promise<Response> {
  const url = new URL(req.url);
  const p = url.pathname.replace(/\/+$/, "") || "/";
  const m = req.method;
  const origin = url.origin;

  if (p === "/v1/health" && m === "GET") {
    // can: what the broker on the user's computer may rely on (Broker._farm_can)
    return json({ ok: true, time: now(), storage: presignMode(env) ? "r2-presigned" : "worker-proxy", reaper: reaperReady(env),
      can: ["scene_filter", "scene_files"] });
  }
  if (p.startsWith("/v1/agent/") && m === "GET") {
    const f = p.slice("/v1/agent/".length);
    const text = AGENT_FILES[f];
    return text ? new Response(text, { headers: { "content-type": "text/plain; charset=utf-8" } }) : fail(404, "no such file");
  }
  if (p.startsWith("/v1/blob/")) return handleSignedBlob(req, env, decodeURIComponent(p.slice("/v1/blob/".length)), url);

  // worker API
  if (p === "/v1/w/register" && m === "POST") return registerWorker(req, env);
  if (p === "/v1/w/boot_failed" && m === "POST") return bootFailed(req, env);
  if (p === "/v1/w/started" && m === "POST") return bootStarted(req, env);
  if (p.startsWith("/v1/w/pkg/") && m === "GET") return pkgGet(req, env, decodeURIComponent(p.slice("/v1/w/pkg/".length)));
  if (p === "/v1/w/lease" && m === "POST") return lease(req, env, origin);
  if (p === "/v1/w/heartbeat" && m === "POST") return heartbeat(req, env);
  if (p === "/v1/w/complete" && m === "POST") return completeTask(req, env);
  if (p === "/v1/w/fail" && m === "POST") return failTask(req, env);
  if (p === "/v1/w/bye" && m === "POST") return bye(req, env);

  // admin API
  requireAdmin(req, env);
  if (p.startsWith("/v1/admin/blob/")) return blobIO(req, env, decodeURIComponent(p.slice("/v1/admin/blob/".length)));
  if (p === "/v1/jobs" && m === "POST") return createJob(req, env);
  if (p === "/v1/jobs" && m === "GET") {
    const limit = Math.min(100, Number(url.searchParams.get("limit") || 20));
    const r = await env.DB.prepare(
      "SELECT id, title, status, mode, created_at, total_tasks, done_tasks, failed_tasks, spent_usd, max_usd FROM jobs ORDER BY created_at DESC LIMIT ?",
    )
      .bind(limit)
      .all();
    return json({ jobs: r.results });
  }
  let mm = p.match(/^\/v1\/jobs\/([a-z0-9]+)$/);
  if (mm && m === "GET") return getJob(env, mm[1]);
  mm = p.match(/^\/v1\/jobs\/([a-z0-9]+)\/cancel$/);
  if (mm && m === "POST") return cancelJob(env, mm[1]);
  // Raise (or lower) a job's cap while it runs. 2026-12-14: a pano at $0.139 of $0.14 could not be saved.
  // An over_budget job whose new cap is above its spend becomes active again; its unfinished tasks are queued.
  mm = p.match(/^\/v1\/jobs\/([a-z0-9]+)\/budget$/);
  if (mm && m === "POST") {
    const b = await body<any>(req);
    const v = Number(b.max_usd);
    if (!(v > 0)) return fail(400, "max_usd must be a positive number");
    const j = await env.DB.prepare("SELECT status, spent_usd FROM jobs WHERE id = ?").bind(mm[1]).first<any>();
    if (!j) return fail(404, "no such job");
    if (!["active", "over_budget", "paused_budget"].includes(j.status)) return fail(409, `job is ${j.status}`);
    const reopen = j.status === "over_budget" && v > Number(j.spent_usd || 0);
    await env.DB.prepare("UPDATE jobs SET max_usd = ?, status = ?, updated_at = ? WHERE id = ?")
      .bind(v, reopen ? "active" : j.status, now(), mm[1]).run();
    if (reopen) {
      await env.DB.prepare("UPDATE tasks SET status = 'queued' WHERE job_id = ? AND status = 'cancelled'").bind(mm[1]).run();
    }
    await logEvent(env, "budget_changed", mm[1], { max_usd: v, reopened: reopen });
    return json({ ok: true, max_usd: v, status: reopen ? "active" : j.status });
  }
  mm = p.match(/^\/v1\/jobs\/([a-z0-9]+)\/claim$/);
  if (mm && m === "POST") {
    const b = await body<any>(req);
    const r = await env.DB.prepare(
      "UPDATE jobs SET owner = ?, owner_seen = ? WHERE id = ? AND (owner IS NULL OR owner = ? OR owner_seen < ?)",
    )
      .bind(b.owner, now(), mm[1], b.owner, now() - 120)
      .run();
    return json({ owned: r.meta.changes > 0 });
  }
  if (p === "/v1/pools" && m === "POST") return createPool(req, env);
  mm = p.match(/^\/v1\/pools\/([a-z0-9]+)\/instances$/);
  if (mm && m === "POST") return addPoolInstance(req, env, mm[1]);
  mm = p.match(/^\/v1\/pools\/([a-z0-9]+)$/);
  if (mm && m === "PATCH") return patchPool(req, env, mm[1]);
  if (p === "/v1/capacity" && m === "GET") return capacity(env, url);
  if (p === "/v1/bad_hosts" && m === "GET") return badHosts(env);
  if (p === "/v1/spend" && m === "GET") return spend(env, url);
  if (p === "/v1/reap" && m === "POST") return json(await reap(env));
  return fail(404, "not found");
}

export default {
  async fetch(req: Request, env: Env): Promise<Response> {
    try {
      return await route(req, env);
    } catch (e: any) {
      if (e instanceof HttpError) return fail(e.status, e.message);
      console.log("error", e?.stack || e);
      return fail(500, String(e?.message || e));
    }
  },
  async scheduled(_event: ScheduledEvent, env: Env, ctx: ExecutionContext) {
    ctx.waitUntil(
      reap(env).then(
        (r) => console.log("reap", JSON.stringify(r)),
        (e) => console.log("reap failed", e?.stack || e),
      ),
    );
  },
};
