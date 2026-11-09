#!/usr/bin/env bash
# Builds the slim Blender package that booting machines download from the control plane
# (GET /v1/w/pkg/<name>/...), instead of the official tarball from blender.org + apt-get.
#
#   bash worker/pack_blender.sh 5.2.2 out      (needs docker; run by .github/workflows/blender-package.yml)
#
# What it does:
#   * strips what an NVIDIA render node never loads: AMD (HIP) GPU kernel files and translations
#     (the oneAPI and HIP-RT libraries stay: the blender executable links them)
#   * bundles the system libraries Blender links against, taken from Debian bookworm - the same base as
#     the worker image python:3.12-slim-bookworm - into lib/rb-syslibs, so no apt-get at boot
#   * checks in a CLEAN python:3.12-slim-bookworm container that Blender starts and renders with Cycles
#   * gzips it (fast to unpack) and splits it into <= 90 MB parts (the control plane's upload limit is 100 MB)
#     plus manifest.json with a sha256 per part
set -euo pipefail
VER="${1:?usage: pack_blender.sh <blender version> [out dir]}"
OUT="${2:-out}"
NAME="blender-${VER}-linux-x64-rb1"
SERIES="${VER%.*}"
IMG="python:3.12-slim-bookworm"
APT_LIBS="libx11-6 libxi6 libxxf86vm1 libxfixes3 libxrender1 libxkbcommon0 libsm6 libice6 libxext6 libgl1 libegl1 \
libglu1-mesa libwayland-client0 libwayland-cursor0 libwayland-egl1 libdbus-1-3 libfontconfig1 libfreetype6 libxt6"

rm -rf work "$OUT"
mkdir -p work/b "$OUT"
echo "== download Blender $VER"
curl -fL --retry 3 -o work/blender.tar.xz \
  "https://download.blender.org/release/Blender${SERIES}/blender-${VER}-linux-x64.tar.xz"
tar -xJf work/blender.tar.xz -C work/b --strip-components=1
rm work/blender.tar.xz
echo "official: $(du -sh work/b | cut -f1)"

echo "== strip AMD GPU kernels and translations"
find work/b -path '*cycles/lib/*' \( -name '*gfx*' -o -name '*hip*' -o -name '*metal*' \) -print -delete | sed 's/^/  /'
rm -fv work/b/lib/libOpenImageDenoise_device_hip* | sed 's/^/  /'   # loaded at run time, AMD GPUs only
rm -rf work/b/*/datafiles/locale
echo "stripped: $(du -sh work/b | cut -f1)"

echo "== bundle system libraries from $IMG"
docker rm -f rbpack-builder rbpack-clean >/dev/null 2>&1 || true
docker run -d --name rbpack-builder -v "$PWD/work:/w" "$IMG" sleep infinity >/dev/null
docker run -d --name rbpack-clean -v "$PWD/work:/w" "$IMG" sleep infinity >/dev/null
trap 'docker rm -f rbpack-builder rbpack-clean >/dev/null 2>&1 || true' EXIT
docker exec rbpack-builder bash -c "apt-get update -qq && DEBIAN_FRONTEND=noninteractive \
  apt-get install -y -qq --no-install-recommends $APT_LIBS >/dev/null"
mkdir -p work/b/lib/rb-syslibs
MISSING_CMD='cd /w/b; export LD_LIBRARY_PATH=/w/b/lib/rb-syslibs
  (ldd ./blender; for f in lib/*.so* lib/rb-syslibs/*; do [ -f "$f" ] && ldd "$f" 2>/dev/null; done) \
  | awk "/not found/{print \$1}" | sort -u | grep -v -E "^(libcuda|libnvoptix|libze_loader)\.so" || true'
# (libcuda/libnvoptix come from the NVIDIA driver at run time; libze_loader is only for Intel GPUs)
for round in 1 2 3 4 5 6 7 8; do
  miss=$(docker exec rbpack-clean bash -c "$MISSING_CMD")
  [ -z "$miss" ] && break
  echo "round $round, missing: $(echo $miss)"
  for lib in $miss; do
    docker exec rbpack-builder bash -c "p=\$(ldconfig -p | awk -v l='$lib' '\$1==l && /x86-64/ {print \$NF; exit}');
      if [ -n \"\$p\" ]; then cp -L \"\$p\" /w/b/lib/rb-syslibs/'$lib'; else echo '  not in bookworm: $lib'; fi"
  done
done
miss=$(docker exec rbpack-clean bash -c "$MISSING_CMD")
if [ -n "$miss" ]; then echo "still missing: $miss"; exit 1; fi
echo "bundled: $(ls work/b/lib/rb-syslibs | wc -l) libraries, $(du -sh work/b/lib/rb-syslibs | cut -f1)"

echo "== test in a clean container: start + a small Cycles render"
cat > work/test_render.py <<'EOF'
import bpy
s = bpy.context.scene
s.render.engine = "CYCLES"
s.cycles.device = "CPU"
s.cycles.samples = 4
s.render.resolution_x, s.render.resolution_y, s.render.resolution_percentage = 64, 32, 100
bpy.ops.mesh.primitive_monkey_add()
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
s.collection.objects.link(cam)
cam.location = (0, -4, 0)
cam.rotation_euler = (1.5708, 0, 0)
s.camera = cam
s.render.filepath = "/tmp/rbtest.png"
bpy.ops.render.render(write_still=True)
print("RB_RENDER_OK")
EOF
docker exec rbpack-clean bash -c 'export LD_LIBRARY_PATH=/w/b/lib/rb-syslibs; cd /w/b && ./blender --version | head -1 &&
  ./blender -b --factory-startup -noaudio --python /w/test_render.py 2>&1 | tail -5' | tee work/test.log
grep -q RB_RENDER_OK work/test.log

echo "== pack"
rm -f work/test_render.py work/test.log
tar -C work/b --owner=0 --group=0 -cf - . | gzip -6 > "work/$NAME.tar.gz"
split -b 90m -d -a 3 "work/$NAME.tar.gz" "$OUT/part-"
python3 - "$OUT" "$NAME" "$VER" <<'EOF'
import hashlib, json, os, sys
out, name, ver = sys.argv[1:4]
parts = []
for f in sorted(os.listdir(out)):
    if f.startswith("part-"):
        p = os.path.join(out, f)
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        parts.append({"name": f, "size": os.path.getsize(p), "sha256": h.hexdigest()})
man = {"name": name, "blender_version": ver, "format": "tar.gz", "bytes": sum(x["size"] for x in parts), "parts": parts}
json.dump(man, open(os.path.join(out, "manifest.json"), "w"), indent=1)
print(f"{name}: {man['bytes']/1e6:.0f} MB in {len(parts)} parts")
EOF
