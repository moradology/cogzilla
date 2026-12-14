# syntax=docker/dockerfile:1

FROM rust:1.100.1-bookworm AS chef
WORKDIR /src
# Install the tiny (~150 KB, libc-only) Vulkan loader so `docker run --gpus all`
# can auto-detect hardware GPUs while CPU-only hosts still fall back cleanly to CPU.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libvulkan1 nasm python3 \
    && rm -rf /var/lib/apt/lists/* \
    && cargo install cargo-chef --locked --version 0.1.78

FROM chef AS planner
COPY . .
RUN cargo chef prepare --recipe-path recipe.json

FROM chef AS build
# .cargo/config.toml sets target-cpu=native; default to empty RUSTFLAGS so the
# published multi-arch image runs on any CPU of its architecture. Override on
# EC2/Graviton builds with e.g. `--build-arg RUSTFLAGS="-C target-cpu=neoverse-v2"`.
ARG RUSTFLAGS=""
ENV RUSTFLAGS="${RUSTFLAGS}"
# Default to the full LTO `release` profile for published images. CI PR smoke
# builds pass `--build-arg CARGO_PROFILE=ci-release` to skip fat LTO.
ARG CARGO_PROFILE="release"
ENV CARGO_NET_GIT_FETCH_WITH_CLI=true

COPY --from=planner /src/recipe.json recipe.json
# Build and cache third-party dependencies in an exportable Docker layer so
# source edits do not recompile the dependency graph.
RUN --mount=type=secret,id=private_crates_token \
    set -e; \
    TOKEN=""; \
    if [ -s /run/secrets/private_crates_token ]; then \
        TOKEN="$(tr -d '\r\n' < /run/secrets/private_crates_token)"; \
    fi; \
    if [ -n "${TOKEN}" ]; then \
        export GIT_CONFIG_COUNT=2 \
               GIT_CONFIG_KEY_0="url.https://x-access-token:${TOKEN}@github.com/moradology/.insteadOf" \
               GIT_CONFIG_VALUE_0="ssh://git@github.com/moradology/" \
               GIT_CONFIG_KEY_1="url.https://x-access-token:${TOKEN}@github.com/moradology/.insteadOf" \
               GIT_CONFIG_VALUE_1="https://github.com/moradology/"; \
    fi; \
    cargo chef cook --profile "${CARGO_PROFILE}" --locked --package cogzilla-server --recipe-path recipe.json

COPY . .
RUN --mount=type=secret,id=private_crates_token \
    set -e; \
    TOKEN=""; \
    if [ -s /run/secrets/private_crates_token ]; then \
        TOKEN="$(tr -d '\r\n' < /run/secrets/private_crates_token)"; \
    fi; \
    if [ -n "${TOKEN}" ]; then \
        export GIT_CONFIG_COUNT=2 \
               GIT_CONFIG_KEY_0="url.https://x-access-token:${TOKEN}@github.com/moradology/.insteadOf" \
               GIT_CONFIG_VALUE_0="ssh://git@github.com/moradology/" \
               GIT_CONFIG_KEY_1="url.https://x-access-token:${TOKEN}@github.com/moradology/.insteadOf" \
               GIT_CONFIG_VALUE_1="https://github.com/moradology/"; \
    fi; \
    cargo build --profile "${CARGO_PROFILE}" --locked -p cogzilla-server \
    && mkdir -p /out-bin /out-lib /out-doc \
    && cp "/src/target/${CARGO_PROFILE}/cogzilla-server" /out-bin/cogzilla-server \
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
COPY --from=build /out-bin/cogzilla-server /usr/local/bin/cogzilla-server
EXPOSE 8080
# The server defaults to 127.0.0.1, which is unreachable from outside the
# container, so the bind address is fixed here. Remap the port with `-p`.
ENTRYPOINT ["cogzilla-server", "--bind", "0.0.0.0:8080"]
