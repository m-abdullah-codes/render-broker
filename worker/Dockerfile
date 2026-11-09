# Render Broker worker image: Blender + agent baked in, so paid boot time is only a few seconds.
# The provider pulls this image during its free "loading" phase (Vast.ai, Salad).
#
#   docker build --build-arg BLENDER_VERSION=5.2.2 -t ghcr.io/<you>/rb-worker:blender-5.2.2 worker/
#
# Or let GitHub Actions build it: .github/workflows/worker-image.yml
FROM ubuntu:24.04

ARG BLENDER_VERSION=5.2.2
ENV DEBIAN_FRONTEND=noninteractive \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=all \
    BLENDER_VERSION=${BLENDER_VERSION} \
    PYTHONUNBUFFERED=1 \
    WORK_DIR=/work \
    RB_DIR=/opt/rb

RUN apt-get update && apt-get install -y --no-install-recommends \
      python3 ca-certificates curl xz-utils \
      libx11-6 libxi6 libxxf86vm1 libxfixes3 libxrender1 libxkbcommon0 libsm6 libice6 libxext6 \
      libgl1 libegl1 libglu1-mesa libwayland-client0 libwayland-cursor0 libwayland-egl1 libdbus-1-3 \
      libfontconfig1 libfreetype6 \
    && rm -rf /var/lib/apt/lists/*

RUN series=$(echo "$BLENDER_VERSION" | cut -d. -f1,2) \
 && mkdir -p /opt/blender-${BLENDER_VERSION} \
 && curl -fsSL "https://download.blender.org/release/Blender${series}/blender-${BLENDER_VERSION}-linux-x64.tar.xz" \
    | tar -xJ -C /opt/blender-${BLENDER_VERSION} --strip-components=1 \
 && ln -s /opt/blender-${BLENDER_VERSION}/blender /usr/local/bin/blender \
 && blender --version

COPY agent.py render_server.py bootstrap.py /opt/rb/

# Optional: bake your shared asset library (furniture, HDRIs, materials) into the image.
# Files are content-addressed, so the agent finds them and skips the paid download.
# Fill it with:  uv run render-broker export-assets --out worker/assets
COPY assets/ /work/blend/assets/

WORKDIR /work
CMD ["python3", "/opt/rb/bootstrap.py"]
