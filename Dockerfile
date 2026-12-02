# syntax=docker/dockerfile:1

FROM rust:1.100.1-bookworm AS build
WORKDIR /src
# Install the tiny (~150 KB, libc-only) Vulkan loader so `docker run --gpus all`
# can auto-detect hardware GPUs while CPU-only hosts still fall back cleanly to CPU.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libvulkan1 nasm python3 \
    && rm -rf /var/lib/apt/lists/*
COPY . .
# .cargo/config.toml sets target-cpu=native; default to empty RUSTFLAGS so the
# published multi-arch image runs on any CPU of its architecture. Override on
# EC2/Graviton builds with e.g. `--build-arg RUSTFLAGS="-C target-cpu=neoverse-v2"`.
ARG RUSTFLAGS=""
ENV RUSTFLAGS="${RUSTFLAGS}"
RUN cargo build --release --locked -p cogzilla-server \
    && mkdir -p /out-lib /out-doc \
    && cp -a /usr/lib/*-linux-gnu/libvulkan.so.1* /out-lib/ \
    && cp LICENSE NOTICE /out-doc/ \
    && cp /usr/share/doc/libvulkan1/copyright /out-doc/libvulkan1.copyright \
    && python3 scripts/generate_third_party_licenses.py \
        --package cogzilla-server \
        --output /out-doc/THIRD-PARTY-LICENSES.txt

FROM gcr.io/distroless/cc-debian12:nonroot
ARG GIT_SHA=""
ENV COGZILLA_GIT_SHA="${GIT_SHA}"
COPY --from=build /out-lib/ /usr/lib/
COPY --from=build /out-doc/ /usr/share/doc/cogzilla/
COPY --from=build /src/target/release/cogzilla-server /usr/local/bin/cogzilla-server
EXPOSE 8080
# The server defaults to 127.0.0.1, which is unreachable from outside the
# container, so the bind address is fixed here. Remap the port with `-p`.
ENTRYPOINT ["cogzilla-server", "--bind", "0.0.0.0:8080"]
