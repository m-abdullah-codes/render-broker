-- Paid-boot tracking: Vast bills from the moment of rental, including the image download.
-- started_at: the container is running (bootstrap pinged); NULL while the provider is still pulling the image.
-- host_ref:   provider host/machine id, so hosts that were too slow can be skipped next time.
-- end_reason: why the control plane destroyed a machine that never registered (slow_pull, slow_boot, ...).
ALTER TABLE pool_instances ADD COLUMN started_at INTEGER;
ALTER TABLE pool_instances ADD COLUMN host_ref TEXT;
ALTER TABLE pool_instances ADD COLUMN end_reason TEXT;
-- ready_at: when the machine registered; registered_at stays the start of billing.
ALTER TABLE workers ADD COLUMN ready_at INTEGER;
