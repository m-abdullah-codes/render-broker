-- lost: how many machines vanished while rendering this picture (it then goes to the end of the queue).
-- denoiser: which noise filter the finished picture got ("optix" | "oidn" | "" = none).
ALTER TABLE tasks ADD COLUMN lost INTEGER NOT NULL DEFAULT 0;
ALTER TABLE tasks ADD COLUMN denoiser TEXT;
