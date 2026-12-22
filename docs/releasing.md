# Releasing `cogzilla`

`cogzilla` ships both prebuilt runtime artifacts (binaries, AWS Lambda zips, and multi-arch container images) and a workspace of publishable Rust crates on [crates.io](https://crates.io). Both release paths are driven from the same explicit semver git tag (`vX.Y.Z` or `vX.Y.Z-rc.N`).

## How the release workflows fit together

A semver tag identifies the source commit for two independently serialized GitHub Actions workflows.

| Workflow | Concurrency group | What it publishes |
| :--- | :--- | :--- |
| [`.github/workflows/release.yml`](../.github/workflows/release.yml) | `release` | On tag push, cross-platform `cogzilla-server` tarballs, `cogzilla-lambda` zips, `SHA256SUMS`, the GitHub Release, and multi-arch `ghcr.io/moradology/cogzilla` container images (floating tags managed by [`scripts/release_docker_tags.py`](../scripts/release_docker_tags.py)). |
| [`.github/workflows/publish-crates.yml`](../.github/workflows/publish-crates.yml) | `crates-io-release` | On manual dispatch, the explicitly selected wave or packages. The workflow checks the tagged SHA against main CI, verifies the packages, then publishes from that same SHA via OIDC when `dry_run=false`. |

Keeping crates.io publishing in its own workflow and concurrency group means:

- Binary/container releases are never blocked by crates.io rate limits or index propagation.
- Re-running or resuming a crates.io release via `workflow_dispatch` never re-runs binary builds or touches GitHub Release assets.
- `publish-crates.yml` pins Rust and Cargo `1.100.1`. Multi-package `cargo publish --dry-run` needs Cargo 1.90 or later. Building the pinned `cargo-semver-checks` requires Rust 1.93 or later. CI separately checks the workspace MSRV of Rust 1.88.

## Publish allowlist and topological order

The release scope is declared explicitly in root [`Cargo.toml`](../Cargo.toml) under `[workspace.metadata.publish]`:

- `allowlist`: the 18 publishable workspace crates (from leaf crates `cogzilla-rt` and `cogzilla-raster` up to `cogzilla-server`).
- `default_wave = "standalone"` / `waves.standalone`: the 9 standalone libraries, also the default for local `scripts/crates_release.py` commands without `--wave` or `--packages`.
- `waves.tiler-api` adds the seven tiler and HTTP libraries. `waves.cli` adds `cogzilla-server` and `cogzilla-ml`. Each wave includes all earlier crates so that optional and target-specific dependencies can be checked together. Already-live versions are skipped during upload.
- `excluded`: non-crates.io workspace members (`cogzilla-lambda`, `cogzilla-py`, `cogzilla-wasm`, `cogmark`), each required to set `publish = false`.

[`scripts/crates_release.py`](../scripts/crates_release.py) derives the exact topological publish order directly from `cargo metadata --no-deps --format-version 1`, covering **all** internal registry dependencies: normal, build, optional, target-specific (`cfg(...)`), and versioned dev-dependencies. It fails fast if:

- The release tag (`vX.Y.Z`) disagrees with `[workspace.package].version`, any allowlisted crate's version, or any internal dependency's version requirement.
- Any workspace member is missing from `[workspace.metadata.publish]`.
- Any allowlisted crate sets `publish = false`, or any excluded crate omits `publish = false`.
- Any allowlisted crate depends on an excluded crate, or a dependency cycle exists.

## One-time crates.io Trusted Publishing setup

`publish-crates.yml` authenticates using [crates.io Trusted Publishing](https://crates.io/docs/trusted-publishing) via `rust-lang/crates-io-auth-action@v1` — no long-lived `CARGO_REGISTRY_TOKEN` secret is stored in GitHub. The `id-token: write` permission is scoped strictly to the `publish` job (never the `verify` job), and the action automatically revokes the short-lived token when the job finishes.

1. In GitHub, create a repository environment named **`crates-io`** (Settings → Environments → New environment). Optionally add required reviewers or deployment branch/tag rules (`v*`).
2. On [crates.io](https://crates.io), configure a Trusted Publisher for each released crate with these exact values:

| Field | Exact value |
| :--- | :--- |
| **Publisher** | GitHub |
| **Repository owner** | `moradology` |
| **Repository name** | `cogzilla` |
| **Workflow filename** | `publish-crates.yml` |
| **Environment** | `crates-io` |

### Bootstrap a new crate

1. Check out the release tag in a clean checkout. Dispatch the credential-free verification below for that tag and wave and wait for success. Confirm the pending crate names and intended owners.
2. Create a short-lived crates.io API token under the maintainer account with the `publish-new` scope. Limit it to the intended names where supported. Supply it locally through `CARGO_REGISTRY_TOKEN` using your secret manager.
3. First publish any already-registered lower-wave dependencies at the new version (for example, dispatch `wave=standalone` at `v0.16.0` via OIDC so `cogzilla-kernel` etc. satisfy `^0.16.0`). Then, from the verified checkout, run `python3 scripts/crates_release.py publish --tag v0.16.0 --wave tiler-api --packages <new-crates>`, substituting the tag and comma-separated names verified above. New crate registrations allow a burst of five followed by one every ten minutes. On HTTP 429, wait until the registry's retry time and rerun the same selection from the same tag. The helper checks the registry and skips accepted versions.
4. Configure the Trusted Publisher above for each new crate, verify the owners, revoke the bootstrap token on crates.io and unset `CARGO_REGISTRY_TOKEN`. Subsequent updates use the OIDC workflow.

## Release procedure

### Before bumping the workspace

Check the extracted `moradology/*` dependencies in `[workspace.dependencies]` and `Cargo.lock`. All 15 resolve from crates.io (`blosc-decode` `0.3`, `cmaps` `0.3`, `cog-header` `0.5`, `deltiff` `0.4`, `exactcover` `0.3.4`, `isoline` `0.2`, `jxlite` `0.4`, `parqour` `0.2.1`, `pnjet` `0.2`, `pure-proj` / `pure-proj-core` / `pure-proj-sensor` `0.2`, `rastermath` `0.3`, `tifflzw` `0.1.2`, `zarr-virtual` `0.3`). There are no Git revision pins to replace.

If the release needs unreleased changes in one of those crates, publish it from its own repository first. Wait for the version to appear in the crates.io index, update the workspace requirement to cover the minimum version needed, and refresh `Cargo.lock`. Confirm `cargo metadata --locked --format-version 1` resolves the intended registry versions before tagging. Cogzilla's waves only publish workspace members.

### 1. Bump versions and verify coherence

Update `[workspace.package].version` and all internal crate version entries under `[workspace.dependencies]` in root [`Cargo.toml`](../Cargo.toml) to the new version (for example `0.16.0`), refresh `Cargo.lock`, and validate the workspace:

```bash
cargo metadata --format-version 1 > /dev/null
python3 scripts/crates_release.py check --tag v0.16.0 --wave standalone
```

`check` validates the allowlist, `publish` flags, tag/version/dependency agreement, and prints the derived topological layers.

### 2. Run a credential-free dry run locally

```bash
# Full multi-package packaging + compile verification (uses Cargo >= 1.90):
python3 scripts/crates_release.py verify --tag v0.16.0 --wave standalone

# Per-crate packaging without compilation (auto fallback below Cargo 1.90):
python3 scripts/crates_release.py verify --tag v0.16.0 --wave standalone --mode package
```

You can also inspect crates.io registry state without uploading anything:

```bash
python3 scripts/crates_release.py publish --tag v0.16.0 --wave standalone --dry-run
```

### 3. Tag and push

Once the version-bump PR is merged to `main` and CI is green:

```bash
git checkout main && git pull --ff-only
git tag -a v0.16.0 -m "Release v0.16.0"
git push origin v0.16.0
```

Pushing the tag starts the binary and container release. Dispatch crates.io verification or publishing separately.

### 4. Run or dry-run manually in GitHub Actions

You can trigger `publish-crates.yml` on any existing release tag via `workflow_dispatch`. `dry_run` defaults to `true` so manual runs are safe by default:

```bash
# Credential-free verification in CI (no upload, no OIDC token):
gh workflow run publish-crates.yml --ref v0.16.0 -f tag=v0.16.0 -f wave=tiler-api -f dry_run=true

# Publish (or resume) from an existing tag:
gh workflow run publish-crates.yml --ref v0.16.0 -f tag=v0.16.0 -f wave=tiler-api -f dry_run=false
```

The workflow reads wave definitions from the tagged manifest. For older tags such as the original `v0.15.0`, supply the intended crate names with `-f packages=...`.

Supply a `wave` (a key under `[workspace.metadata.publish.waves]`) or `packages` (comma-separated allowlisted crate names). To narrow a wave, supply both. The optional `semver_baseline_rev` and `semver_baseline_version` inputs select the compatibility baseline.

## Semver compatibility checks (`cargo-semver-checks`)

The `verify` job in [`.github/workflows/publish-crates.yml`](../.github/workflows/publish-crates.yml) runs [`scripts/check_semver.py`](../scripts/check_semver.py) using a pinned [`cargo-semver-checks`](https://github.com/obi1kenobi/cargo-semver-checks) release (`cargo-semver-checks@0.51.0`, supports rustdoc JSON format 61 emitted by the pinned Rust 1.100.1 toolchain) installed via `taiki-e/install-action@v2`. The pinned version in `scripts/check_semver.py` (`PINNED_CARGO_SEMVER_CHECKS_VERSION`) is checked by [`scripts/test_check_semver.py`](../scripts/test_check_semver.py) so the script and workflow stay in sync.

### Checked crates and feature matrix

`cargo-semver-checks` defaults to an all-non-unstable feature heuristic when no feature flags are passed, and uses `--default-features` / `--only-explicit-features` (rather than Cargo's `--no-default-features`) to lock exact feature sets. `scripts/check_semver.py` checks both advertised **default** and **slim** configurations for `cogzilla-tiler` and `cogzilla-api`:

| Crate | Profile | Exact feature flags | Purpose |
| :--- | :--- | :--- | :--- |
| `cogzilla-tiler` | `default` | `--default-features` | Full default surface (`native`, `zarr`, `pmtiles`, `stac`, `mosaic`, `zones`, `zonal`, `parquet`, `vector`, `expr-vm`, `writer`, `jxl-encode`) |
| `cogzilla-tiler` | `slim` | `--only-explicit-features` | Pure-Rust COG core (`--no-default-features`) |
| `cogzilla-tiler` | `slim-native-io` | `--only-explicit-features --features native-io` | Async native COG reader without Zarr/PMTiles/STAC/mosaic |
| `cogzilla-api` | `default` | `--default-features` | Full default HTTP surface (`gpu`, `pgstac`, `avif-encode`, `jxl-encode`) |
| `cogzilla-api` | `slim` | `--only-explicit-features` | CPU-only HTTP core (`--no-default-features`) |
| `cogzilla-api` | `slim-tower` | `--only-explicit-features --features tower` | Slim HTTP core with the Axum/Tower adapter |

### Baseline pinning and transition to crates.io

1. **Before the first crates.io publish** (initial baseline): `scripts/check_semver.py` defaults to `--baseline-rev <DEFAULT_BASELINE_REV>`, a pinned Git commit SHA recording the agreed public surface for `cogzilla-tiler` and `cogzilla-api` (currently `feef734794c672b5fa6ae466be2f755593930126`). The `verify` job checks out with `fetch-depth: 0` so Git revision baselines resolve reliably.
2. **After `cogzilla-tiler` and `cogzilla-api` are published to crates.io**: compare against the latest published registry version using `--baseline-version <X.Y.Z>` (or `semver_baseline_version` in `workflow_dispatch`), and update the default baseline when cutting a new minor/major release line.

### Running locally and in GitHub Actions

```bash
# Preview the exact cargo-semver-checks commands without executing them:
python3 scripts/check_semver.py --dry-run

# Check against the pinned initial Git revision baseline (requires cargo-semver-checks 0.51.0):
python3 scripts/check_semver.py

# Check against a specific Git revision or tag:
python3 scripts/check_semver.py --baseline-rev v0.15.0

# Use a registry baseline only if both checked crates were published at that version:
python3 scripts/check_semver.py --baseline-version 0.15.0

# Verify the v0.16.0 tag against the previous release tag in GitHub Actions:
gh workflow run publish-crates.yml --ref v0.16.0 -f tag=v0.16.0 -f wave=tiler-api -f dry_run=true -f semver_baseline_rev=v0.15.0
```

The verification job also compares two versions of a small library with the pinned tool. Removing a public function must fail a patch-release check and report the `function_missing` lint.

## Partial-release recovery

`scripts/crates_release.py publish` is idempotent and designed for resuming partially published releases from the **same tag**:

1. **Pre-flight registry inspection**: Before uploading, it queries `https://crates.io/api/v1/crates/<crate>/<version>` for every crate in the plan and skips crates that are already live at that version.
2. **Sparse-index visibility wait**: After uploading a crate that has pending downstream dependents, it polls the crates.io sparse index (`https://index.crates.io/...`) until the new version is visible before invoking `cargo publish` on dependents.
3. **Clear interruption / rate-limit reporting**: If a publish is interrupted or hits HTTP 429, the script exits non-zero and prints the exact lists of `Skipped (already live)`, `Published (this run)`, `Failed`, and `Pending (remaining)` crates along with the resume command.

To resume a partially published release in GitHub Actions, re-run the workflow against the same tag and original wave or package selection:

```bash
gh workflow run publish-crates.yml -f tag=v0.16.0 -f wave=tiler-api -f dry_run=false
```

To resume locally with a crates.io token:

```bash
python3 scripts/crates_release.py publish --tag v0.16.0 --wave tiler-api
```
