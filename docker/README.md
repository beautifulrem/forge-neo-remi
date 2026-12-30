# Remi WebUI (Docker)

> [!WARNING]
> Requires an **NVIDIA** GPU + NVIDIA Container Toolkit (`docker/Dockerfile`, CUDA 13.0 PyTorch wheels, driver `580+`) or an **AMD** GPU with ROCm (`docker/Dockerfile.rocm`, ROCm 7.2 wheels).

Images build directly from this local checkout without Gradio. `.dockerignore` excludes models, outputs, virtualenvs, `webui/node_modules`, and `webui/dist` from the build context.

## Build

Run from the repository root (the build context must be the whole checkout):

```bash
# NVIDIA
docker build --build-arg REMI_REVISION="$(git rev-parse HEAD)" -f docker/Dockerfile -t remi-webui .
# AMD (ROCm)
docker build --build-arg REMI_REVISION="$(git rev-parse HEAD)" -f docker/Dockerfile.rocm -t remi-webui-rocm .
```

- Stage `webui` compiles `webui/dist` via Node.js (`pnpm install --frozen-lockfile && pnpm build`).
- The runtime stage installs Python 3.13 (`uv`), PyTorch, `requirements.txt`, copies the checkout and `webui/dist`, and runs built-in extension installers once (`launch.py --exit`). Node.js is omitted from the final image (`REMI_SKIP_WEBUI_BUILD=1`).
- `REMI_REVISION` stamps the `org.opencontainers.image.revision` label (`unknown` if omitted because `.git` is excluded).

Build arguments: `CUDA_VERSION` (default `13.0.0`), `BASE_IMAGE` (default `nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu22.04`, or `ubuntu:22.04` for ROCm), `NODE_VERSION` (`24`), `PNPM_VERSION` (`12`), `TORCH_INDEX_URL`, and `TORCH_PACKAGES` (matching the launcher's Linux PyTorch build). Changing `CUDA_VERSION` requires matching `TORCH_INDEX_URL` (`…/whl/cuXY` for CUDA X.Y) and `TORCH_PACKAGES` (`+cuXY` builds). The ROCm Dockerfile takes `TORCH_INDEX` (default `rocm7.2`) and matching `+rocmX.Y` builds in `TORCH_PACKAGES` (`torch==2.14.0+rocm7.2 torchvision==0.29.0+rocm7.2`).

To pin an exact base image digest instead of a floating tag (`docker buildx imagetools inspect <image>`):

```bash
docker build --build-arg BASE_IMAGE=nvidia/cuda:13.0.0-runtime-ubuntu22.04@sha256:<digest> \
    --build-arg REMI_REVISION="$(git rev-parse HEAD)" -f docker/Dockerfile -t remi-webui .
```

## Run

```bash
# NVIDIA
docker run --gpus all -p 127.0.0.1:7860:7860 -v remi-data:/home/remi/data remi-webui
# AMD (ROCm)
docker run --device /dev/kfd --device /dev/dri --group-add video \
    -p 127.0.0.1:7860:7860 -v remi-data:/home/remi/data remi-webui-rocm
```

Open `http://localhost:7860/`. Pass extra flags after the image name or via `COMMANDLINE_ARGS` (shell-quoted); the entrypoint always adds `--listen` and `--data-dir "$REMI_DATA_DIR"` ([Data](#data)).

- **Network exposure & auth:** Commands above bind `127.0.0.1` only because the container listens on `0.0.0.0` with no login. Before exposing it on the LAN, read [Security and Remote Access](../docs/remi-webui/usage.md#security-and-remote-access) and mount a login file readable by UID 99 (`-v ./logins.txt:/run/remi/logins.txt:ro ... --auth-file /run/remi/logins.txt`); avoid passing passwords in `--auth` or `COMMANDLINE_ARGS`.
- **Extensions:** Because `--listen` is active, UI extension installs/updates are blocked. Clone extensions into the volume's `extensions/` directory and restart, or pass `--enable-insecure-extension-access` alongside `--auth-file` (allows any signed-in user to execute code in the container).

The image's health check probes `http://localhost:7860/internal/ping`. Changing `--port`, using `--nowebui` (defaults to 7861), setting `--server-name` (no longer listening on `localhost`), or enabling `--tls-keyfile` / `--tls-certfile` makes the check fail even when the server works: keep HTTP on port 7860 behind a TLS reverse proxy, or pass `--no-healthcheck` to `docker run`.

## Data

All persistent state lives in `REMI_DATA_DIR` (default `/home/remi/data`, passed as `--data-dir`). To relocate it inside the container, set `-e REMI_DATA_DIR=/mnt/remi -v /srv/remi:/mnt/remi` rather than passing `--data-dir` (though an explicit `--data-dir` still wins and the entrypoint initializes subfolders in whichever directory the launcher uses).

| Path in volume | Purpose |
| --- | --- |
| `models/` | `Stable-diffusion`, `text_encoder`, `VAE`, `Lora`, `ControlNet`, `ESRGAN`, `embeddings` |
| `output/` | Generated images |
| `extensions/` | User-installed extensions |
| `extension-data/` | Presets, templates, and lists saved by built-in extensions |
| `config_states/` | Extension version backups |
| `config.json`, `styles.csv`, `user.css`, `notification.mp3` | Settings, prompt styles, custom CSS, completion sound |
| `remi-data/` | Queue, history, gallery stars, boards, recipes, prompt tools DB |

Bind individual subfolders when stored separately (e.g. `-v /mnt/models:/home/remi/data/models`). The container runs as **UID 99 / GID 100** (`nobody:users`), so bound host directories must be writable by UID 99.

## Image Details

| Property | Value |
| --- | --- |
| Base | `nvidia/cuda:13.0.0-runtime-ubuntu22.04` (ROCm: `ubuntu:22.04`) |
| Python | `3.13` via **uv** |
| PyTorch | Launcher Linux pin (`torch==2.14.0+cu130`; ROCm: `torch==2.14.0+rocm7.2`) |
| User / Port | `remi` (UID 99 / GID 100) · `7860` |

### Base Image Lifecycle (Ubuntu 24.04 Migration)

Both default server base images (`nvidia/cuda:13.0.0-runtime-ubuntu22.04` and `ubuntu:22.04`) are based on Ubuntu 22.04 LTS, whose standard security support ends in **April 2027** (Ubuntu 24.04 LTS standard support runs through May 2029). Dependabot's `docker` ecosystem monitors literal image references (such as `ghcr.io/astral-sh/uv`), but cannot resolve parameterized `FROM ${BASE_IMAGE}` lines automatically, so the base-image transition is tracked explicitly here.

You can already opt into Ubuntu 24.04 at build time by overriding `BASE_IMAGE` with `--build-arg BASE_IMAGE=nvidia/cuda:13.0.0-runtime-ubuntu24.04` (NVIDIA) or `--build-arg BASE_IMAGE=ubuntu:24.04` (ROCm).

Checklist before switching the default `BASE_IMAGE` to Ubuntu 24.04 (target: before April 2027):

- Verify `apt-get` package names on Ubuntu 24.04 (for example, `libglib2.0-0` was renamed to `libglib2.0-0t64` with transitional provides).
- Verify CUDA (`nvidia/cuda:13.0.0-runtime-ubuntu24.04`) and ROCm (`ubuntu:24.04`) PyTorch wheel compatibility.
- Update the default `ARG BASE_IMAGE` in `docker/Dockerfile` and `docker/Dockerfile.rocm`, the defaults listed in `docker/README.md`, and the expected defaults in `tests/test_remi_docker.py`.
