# syntax=docker/dockerfile:1
FROM nvidia/cuda:12.4.1-devel-ubuntu22.04 AS build

ARG WHISPER_COMMIT=4979e04f5dcaccb36057e059bbaed8a2f5288315
ARG BUILD_JOBS=2

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates cmake git ninja-build \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
RUN git init . \
    && git remote add origin https://github.com/ggml-org/whisper.cpp.git \
    && git fetch --depth 1 origin "${WHISPER_COMMIT}" \
    && git checkout --detach FETCH_HEAD \
    && test "$(git rev-parse HEAD)" = "${WHISPER_COMMIT}"

# GTX 16xx has no Tensor Cores. compute_61 PTX avoids Turing MMA paths,
# while compute_80 PTX preserves accelerated paths for Ampere and newer.
RUN cmake -S . -B build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        "-DCMAKE_CUDA_ARCHITECTURES=61-virtual;80-virtual" \
        -DGGML_CUDA=ON \
        -DGGML_CUDA_FORCE_MMQ=ON \
        -DGGML_CUDA_FA=OFF \
        -DGGML_CUDA_NO_VMM=ON \
        -DGGML_NATIVE=OFF \
        -DBUILD_SHARED_LIBS=OFF \
        -DWHISPER_BUILD_TESTS=OFF \
        -DWHISPER_BUILD_SERVER=ON \
    && cmake --build build --parallel "${BUILD_JOBS}" \
        --target whisper-cli whisper-server quantize \
    && cuobjdump --dump-ptx build/bin/whisper-cli > /tmp/whisper.ptx \
    && grep -q '\.target sm_61' /tmp/whisper.ptx \
    && grep -q '\.target sm_80' /tmp/whisper.ptx \
    && ! grep -q '\.target sm_75' /tmp/whisper.ptx \
    && rm /tmp/whisper.ptx

FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04 AS runtime

ARG WHISPER_COMMIT=4979e04f5dcaccb36057e059bbaed8a2f5288315
LABEL org.opencontainers.image.title="whisper.cpp CUDA for GTX 16-series" \
      org.opencontainers.image.description="CUDA 12.4; Pascal/Ampere PTX; no Tensor Cores required on GTX 1660" \
      org.opencontainers.image.source="https://github.com/GitLogos/whisper-cuda-gtx1660" \
      org.opencontainers.image.version="1.8.2" \
      whisper.cpp.revision="${WHISPER_COMMIT}"

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl ffmpeg libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 whisper \
    && mkdir -p /models /audio /opt/whisper \
    && chown whisper:whisper /models /audio

COPY --from=build /src/build/bin/whisper-cli /src/build/bin/whisper-server /src/build/bin/quantize /usr/local/bin/
COPY --from=build /src/models/download-ggml-model.sh /usr/local/bin/download-ggml-model
COPY --from=build /src/examples/server/public /opt/whisper/public
COPY --from=build /src/samples/jfk.wav /opt/whisper/samples/jfk.wav
COPY --from=build /src/LICENSE /opt/whisper/LICENSE

RUN chmod +x /usr/local/bin/download-ggml-model \
    && ldd /usr/local/bin/whisper-cli > /tmp/whisper.ldd \
    && ! grep -q 'not found' /tmp/whisper.ldd \
    && ldd /usr/local/bin/whisper-server > /tmp/server.ldd \
    && ! grep -q 'not found' /tmp/server.ldd \
    && rm /tmp/whisper.ldd /tmp/server.ldd

ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility
USER whisper
WORKDIR /audio
EXPOSE 8080
ENTRYPOINT ["whisper-cli"]
CMD ["--help"]
