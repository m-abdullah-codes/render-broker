-- Render Broker control plane schema (Cloudflare D1 / SQLite)
-- All timestamps are UNIX epoch seconds (UTC).

CREATE TABLE IF NOT EXISTS jobs (
  id              TEXT PRIMARY KEY,
  created_at      INTEGER NOT NULL,
  updated_at      INTEGER NOT NULL,
  owner           TEXT,                 -- MCP process that supervises the job
  owner_seen      INTEGER,              -- last time the owner touched the job
  status          TEXT NOT NULL,        -- active | done | partial | cancelled | over_budget | paused_budget | failed
  mode            TEXT NOT NULL,        -- cheapest | balanced | fastest
  title           TEXT,
  blender_series  TEXT NOT NULL,        -- "5.2" (major.minor) - workers must match
  blender_version TEXT NOT NULL,        -- "5.2.2"
  scene_key       TEXT NOT NULL,        -- R2 key of the prepared .blend
  scene_sha       TEXT NOT NULL,
  scene_bytes     INTEGER NOT NULL DEFAULT 0,
  assets          TEXT NOT NULL,        -- JSON [{key, rel, size}]
  allowed_gpus    TEXT,                 -- JSON array of GPU names, NULL = any that fits
  min_vram_mb     INTEGER NOT NULL DEFAULT 0,
  max_usd         REAL NOT NULL,
  deadline_at     INTEGER,
  spent_usd       REAL NOT NULL DEFAULT 0,  -- settled spend (finished tasks + ended workers' overhead)
  total_tasks     INTEGER NOT NULL DEFAULT 0,
  done_tasks      INTEGER NOT NULL DEFAULT 0,
  failed_tasks    INTEGER NOT NULL DEFAULT 0,
  spec            TEXT NOT NULL         -- JSON: free-form planning info for status display
);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status);

CREATE TABLE IF NOT EXISTS tasks (
  id            TEXT PRIMARY KEY,
  job_id        TEXT NOT NULL,
  idx           INTEGER NOT NULL,
  name          TEXT NOT NULL,          -- camera / view name, used for output naming
  params        TEXT NOT NULL,          -- JSON render parameters for the worker
  status        TEXT NOT NULL,          -- queued | leased | done | failed | cancelled
  attempts      INTEGER NOT NULL DEFAULT 0,
  min_vram_mb   INTEGER NOT NULL DEFAULT 0,
  est_work_s    REAL NOT NULL DEFAULT 0,  -- estimated seconds on an RTX 5090
  lease_worker  TEXT,
  lease_expires INTEGER,
  started_at    INTEGER,
  finished_at   INTEGER,
  render_s      REAL,
  peak_vram_mb  INTEGER,
  gpu_name      TEXT,
  cost_usd      REAL,
  output_key    TEXT,
  output_bytes  INTEGER,
  error         TEXT
);
CREATE INDEX IF NOT EXISTS idx_tasks_job ON tasks(job_id, status);
CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks(status, lease_expires);

-- A pool = one launch batch on one provider for one job (N identical machines).
CREATE TABLE IF NOT EXISTS pools (
  id            TEXT PRIMARY KEY,
  token_hash    TEXT NOT NULL,
  job_id        TEXT NOT NULL,
  provider      TEXT NOT NULL,          -- vast | runpod | salad | local
  gpu_name      TEXT,
  price_hr      REAL NOT NULL,
  max_workers   INTEGER NOT NULL,
  ttl_s         INTEGER NOT NULL,       -- hard lifetime per machine
  linger_s      INTEGER NOT NULL,
  provider_ref  TEXT,                   -- salad container group name, etc.
  status        TEXT NOT NULL,          -- open | closed
  created_at    INTEGER NOT NULL
);

-- Instances the MCP launched for a pool (known before the machine boots).
CREATE TABLE IF NOT EXISTS pool_instances (
  provider      TEXT NOT NULL,
  instance_id   TEXT NOT NULL,
  pool_id       TEXT NOT NULL,
  created_at    INTEGER NOT NULL,
  destroyed_at  INTEGER,
  PRIMARY KEY (provider, instance_id)
);

CREATE TABLE IF NOT EXISTS workers (
  id            TEXT PRIMARY KEY,
  token_hash    TEXT NOT NULL,
  pool_id       TEXT NOT NULL,
  job_id        TEXT NOT NULL,          -- home job (pays boot/idle overhead)
  provider      TEXT NOT NULL,
  instance_id   TEXT,
  gpu_name      TEXT,
  vram_mb       INTEGER,
  blender_series TEXT,
  price_hr      REAL NOT NULL,
  status        TEXT NOT NULL,          -- idle | busy | exiting | dead
  registered_at INTEGER NOT NULL,
  last_seen     INTEGER NOT NULL,
  idle_since    INTEGER,
  ttl_at        INTEGER NOT NULL,
  cached_scene  TEXT,
  task_cost_usd REAL NOT NULL DEFAULT 0,  -- cost already attributed to tasks
  cost_usd      REAL,                     -- final total cost when ended
  ended_at      INTEGER,
  end_reason    TEXT
);
CREATE INDEX IF NOT EXISTS idx_workers_status ON workers(status);
CREATE INDEX IF NOT EXISTS idx_workers_job ON workers(job_id);

CREATE TABLE IF NOT EXISTS events (
  id     INTEGER PRIMARY KEY AUTOINCREMENT,
  at     INTEGER NOT NULL,
  kind   TEXT NOT NULL,
  job_id TEXT,
  detail TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_job ON events(job_id, at);
