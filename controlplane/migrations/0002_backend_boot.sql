-- Which GPU backend each render used (optix | cuda | cpu) and on which provider, so the planner can learn
-- that e.g. Salad's containers only give Blender CUDA. Boot time and OptiX status per machine.
ALTER TABLE tasks ADD COLUMN backend TEXT;
ALTER TABLE tasks ADD COLUMN provider TEXT;
ALTER TABLE workers ADD COLUMN boot_s REAL;
ALTER TABLE workers ADD COLUMN optix INTEGER;
