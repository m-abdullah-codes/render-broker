-- RAM-aware leasing (2026-12-14). Workers lease tasks from every active job, but containers are sized per job:
-- a worker in a small-RAM container took another job's heavy task and Blender was OOM-killed in a loop.
-- min_ram_mb: host RAM a task needs (0 = unknown, any worker). ram_mb: the worker's container limit (0 = unknown).
ALTER TABLE tasks ADD COLUMN min_ram_mb INTEGER NOT NULL DEFAULT 0;
ALTER TABLE workers ADD COLUMN ram_mb INTEGER NOT NULL DEFAULT 0;
