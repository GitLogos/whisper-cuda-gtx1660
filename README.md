# whisper.cpp CUDA for GTX 1660

Builds [whisper.cpp](https://github.com/ggml-org/whisper.cpp) v1.8.2
(`4979e04f5dcaccb36057e059bbaed8a2f5288315`) into a Linux amd64 image
with CUDA 12.4.1. Includes `whisper-cli`, `whisper-server`, `quantize`,
FFmpeg, and a model downloader. Models are downloaded separately.

## GTX 1660 compatibility

The GTX 1660 is Turing (compute capability 7.5), but has **no Tensor Cores**.
Simply targeting `75` can select inappropriate or slow MMA paths.
This image follows the [upstream GTX 16-series recommendation](https://github.com/ggml-org/whisper.cpp/blob/v1.8.2/ggml/src/ggml-cuda/ggml-cuda.cu):

- `CMAKE_CUDA_ARCHITECTURES=61-virtual;80-virtual`: the GTX 1660 JIT-compiles
  Pascal-compatible PTX without Turing Tensor Core paths. Ampere and newer
  cards can use the separate compute_80 PTX.
- `GGML_CUDA_FORCE_MMQ=ON`: uses upstream's recommended custom quantized
  matrix kernels. Regular floating-point operations can still use cuBLAS;
  cuBLAS does not require Tensor Cores.
- `GGML_CUDA_FA=OFF`: disables CUDA Flash Attention. Do not pass `--flash-attn`.
- `GGML_CUDA_NO_VMM=ON`: uses the legacy GPU allocator and avoids a direct
  driver-library dependency during GPU-less image smoke tests.
- `GGML_NATIVE=OFF`: avoids specializing the CPU code for the CI runner.

PTX JIT compilation makes the first GPU run slower. Keep a persistent CUDA
cache if frequently recreating containers. CUDA 12 is intentional: it can
compile the Pascal PTX required by this compatibility approach.

## Build and publish

Pushes to `main` and **Actions > Build CUDA image > Run workflow** build and
publish to:

```text
ghcr.io/gitlogos/whisper-cuda-gtx1660:cuda-gtx1660
ghcr.io/gitlogos/whisper-cuda-gtx1660:sha-<full-git-commit>
```

Pull requests build and smoke-test without publishing. No registry secret is
needed: publishing uses `GITHUB_TOKEN` with `packages: write`.
GHCR packages can initially be private even for public repositories; set the
package visibility to public if anonymous pulls are needed, or authenticate
with a token having `read:packages`.

The workflow checks embedded PTX targets and runtime library dependencies,
runs CLI/server help, and transcribes the bundled JFK sample using tiny.en
on the CPU. Standard GitHub-hosted runners have **no NVIDIA GPU**: these
checks do not prove GPU execution or performance on a GTX 1660.

## Run on your NVIDIA host

Install a current NVIDIA driver supporting CUDA 12.4 (Linux 550.54.15+ is a
conservative baseline) and configure the NVIDIA Container Toolkit. On Windows,
use Docker Desktop's WSL2 Linux-container GPU support and a current Windows
NVIDIA driver. The host does not need the CUDA toolkit installed.

The commands below work in PowerShell and Bash:

```text
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
docker pull ghcr.io/gitlogos/whisper-cuda-gtx1660:cuda-gtx1660
docker volume create whisper-models
docker run --rm --user 0 -v whisper-models:/models --entrypoint download-ggml-model ghcr.io/gitlogos/whisper-cuda-gtx1660:cuda-gtx1660 base.en /models
docker run --rm --gpus all -v whisper-models:/models:ro ghcr.io/gitlogos/whisper-cuda-gtx1660:cuda-gtx1660 -m /models/ggml-base.en.bin -f /opt/whisper/samples/jfk.wav
```

For the GPU check, confirm the log names the GTX 1660 and shows a CUDA model
buffer / GPU backend, not just a successful transcript: CPU fallback alone
is not proof that CUDA works. No GPU execution is claimed until this check
is performed on actual hardware.

For your own audio in the current PowerShell directory:

```powershell
docker run --rm --gpus all -v whisper-models:/models:ro --mount "type=bind,source=$($PWD.Path),target=/audio,readonly" ghcr.io/gitlogos/whisper-cuda-gtx1660:cuda-gtx1660 -m /models/ggml-base.en.bin -f /audio/input.wav
```

Use 16 kHz, mono, 16-bit PCM WAV. Start with `base.en` or `small.en` on a
6 GB GTX 1660; larger models may exhaust VRAM depending on settings.
For multilingual audio, download `base` instead and pass `-l auto`.

To run the HTTP server on local port 8080:

```text
docker run --rm --gpus all -p 127.0.0.1:8080:8080 -v whisper-models:/models:ro --entrypoint whisper-server ghcr.io/gitlogos/whisper-cuda-gtx1660:cuda-gtx1660 --host 0.0.0.0 --port 8080 --public /opt/whisper/public -m /models/ggml-base.en.bin
```

Do not expose the example server directly to the Internet; it has no
authentication. It runs as a non-root user by default. This is the HTTP API;
the pinned upstream release does not include a browser UI.

## Build locally

```text
docker build -t whisper-cuda:local .
```

The build needs no GPU. CUDA compilation is limited to two concurrent jobs
to fit standard GitHub runners; a larger builder can pass
`--build-arg BUILD_JOBS=4`. The upstream revision is pinned in the Dockerfile;
review compatibility and rebuild before updating it.
