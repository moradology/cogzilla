# Releasing `cogzilla`

`cogzilla` ships both prebuilt runtime artifacts (binaries, AWS Lambda zips, and multi-arch container images) and a workspace of publishable Rust crates on [crates.io](https://crates.io). Both release paths are driven from the same explicit semver git tag (`vX.Y.Z` or `vX.Y.Z-rc.N`).

## How the release workflows fit together

Pushing a semver tag like `v0.14.0` triggers two independent, serialized GitHub Actions workflows:

| Workflow | Concurrency group | What it publishes |
| :--- | :--- | :--- |
| [`.github/workflows/release.yml`](../.github/workflows/release.yml) | `release` | Cross-platform `cogzilla-server` tarballs, `cogzilla-lambda` zips, `SHA256SUMS`, the GitHub Release, and multi-arch `ghcr.io/moradology/cogzilla` container images (floating tags managed by [`scripts/release_docker_tags.py`](../scripts/release_docker_tags.py)). |
| [`.github/workflows/publish-crates.yml`](../.github/workflows/publish-crates.yml) | `crates-io-release` | The crates in `workspace.metadata.publish.waves.standalone`, verified credential-free first and then published to crates.io in dependency order via OIDC Trusted Publishing. |

Keeping crates.io publishing in its own workflow and concurrency group means:

- Binary/container releases are never blocked by crates.io rate limits or index propagation.
- Re-running or resuming a crates.io release via `workflow_dispatch` never re-runs binary builds or touches GitHub Release assets.
- `publish-crates.yml` uses Rust stable (`Cargo >= 1.90`) for multi-package `cargo publish --dry-run` verification, while the advertised MSRV (`workspace.package.rust-version = "1.88"`) continues to be enforced in CI as a downstream build check.

## Publish allowlist and topological order

The release scope is declared explicitly in root [`Cargo.toml`](../Cargo.toml) under `[workspace.metadata.publish]`:

- `allowlist`: the 20 publishable workspace crates (from leaf crates `cogzilla-lz4`, `cogzilla-rt`, and `cogzilla-raster` up to `cogzilla-server`).
- `default_wave = "standalone"` / `waves.standalone`: the default selection for tag pushes, manual workflow runs, and local `scripts/crates_release.py` commands without `--wave` or `--packages`.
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

> [!NOTE]
> For the first upload of a new crate, use a scoped, short-lived `publish-new` token from the release tag with an explicit `--packages` selection. Configure Trusted Publishing after the crate exists and revoke the bootstrap token.
>
> Brand-new crates on crates.io are subject to stricter burst rate limits than version updates to existing crates. If an initial publish hits HTTP 429, wait for the cooldown window and resume from the exact same tag (see [Partial-release recovery](#partial-release-recovery)).

## Release procedure

### 1. Bump versions and verify coherence

Update `[workspace.package].version` and all internal crate version entries under `[workspace.dependencies]` in root [`Cargo.toml`](../Cargo.toml) to the new version (for example `0.15.1`), refresh `Cargo.lock`, and validate the workspace:

```bash
cargo metadata --format-version 1 > /dev/null
python3 scripts/crates_release.py check --tag v0.15.1 --wave standalone
```

`check` validates the allowlist, `publish` flags, tag/version/dependency agreement, and prints the derived topological layers.

### 2. Run a credential-free dry run locally

```bash
# Full multi-package packaging + compile verification (uses Cargo >= 1.90):
python3 scripts/crates_release.py verify --tag v0.15.1 --wave standalone

# Fast tarball-only check (works offline and on older Cargo versions):
python3 scripts/crates_release.py verify --tag v0.15.1 --wave standalone --mode package
```

You can also inspect crates.io registry state without uploading anything:

```bash
python3 scripts/crates_release.py publish --tag v0.15.1 --wave standalone --dry-run
```

### 3. Tag and push

Once the version-bump PR is merged to `main` and CI is green:

```bash
git checkout main && git pull --ff-only
git tag -a v0.15.1 -m "Release v0.15.1"
git push origin v0.15.1
```

Pushing the tag automatically triggers both `release.yml` (binaries, container image, GitHub Release) and `publish-crates.yml` (`verify` → `publish`).

### 4. Run or dry-run manually in GitHub Actions

You can trigger `publish-crates.yml` on any existing release tag via `workflow_dispatch`. `dry_run` defaults to `true` so manual runs are safe by default:

```bash
# Credential-free verification in CI (no upload, no OIDC token):
gh workflow run publish-crates.yml -f tag=v0.15.1 -f dry_run=true

# Publish (or resume) from an existing tag:
gh workflow run publish-crates.yml -f tag=v0.15.1 -f dry_run=false
```

The workflow reads wave definitions from the tagged manifest. For older tags such as the original `v0.15.0`, supply the intended crate names with `-f packages=...`.

Optional `wave` (matching `[workspace.metadata.publish.waves.<name>]`), `packages` (comma-separated allowlisted crate names), `semver_baseline_rev`, or `semver_baseline_version` inputs can be supplied to verify or promote a subset of crates in topological order and control the `cargo-semver-checks` baseline.

## Semver compatibility checks (`cargo-semver-checks`)

The `verify` job in [`.github/workflows/publish-crates.yml`](../.github/workflows/publish-crates.yml) runs [`scripts/check_semver.py`](../scripts/check_semver.py) using a pinned [`cargo-semver-checks`](https://github.com/obi1kenobi/cargo-semver-checks) release (`cargo-semver-checks@0.51.0`, compatible with Rust `>= 1.93` rustdoc) installed via `taiki-e/install-action@v2`. The pinned version in `scripts/check_semver.py` (`PINNED_CARGO_SEMVER_CHECKS_VERSION`) is checked by [`scripts/test_check_semver.py`](../scripts/test_check_semver.py) so the script and workflow stay in sync.

### Checked crates and feature matrix

`cargo-semver-checks` defaults to an all-non-unstable feature heuristic when no feature flags are passed, and uses `--default-features` / `--only-explicit-features` (rather than Cargo's `--no-default-features`) to lock exact feature sets. `scripts/check_semver.py` checks both advertised **default** and **slim** configurations for `cogzilla-tiler` and `cogzilla-api`:

| Crate | Profile | Exact feature flags | Purpose |
| :--- | :--- | :--- | :--- |
| `cogzilla-tiler` | `default` | `--default-features` | Full default surface (`native`, `zarr`, `pmtiles`, `stac`, `mosaic`) |
| `cogzilla-tiler` | `slim` | `--only-explicit-features` | Pure-Rust COG core (`--no-default-features`) |
| `cogzilla-tiler` | `slim-native-io` | `--only-explicit-features --features native-io` | Async native COG reader without Zarr/PMTiles/STAC/mosaic |
| `cogzilla-api` | `default` | `--default-features` | Full default HTTP surface (`gpu`, `pgstac`) |
| `cogzilla-api` | `slim` | `--only-explicit-features` | CPU-only HTTP core (`--no-default-features`) |
| `cogzilla-api` | `slim-tower` | `--only-explicit-features --features tower` | Slim HTTP core with the Axum/Tower adapter |

### Baseline pinning and transition to crates.io

1. **Before the first crates.io publish** (initial baseline): `scripts/check_semver.py` defaults to `--baseline-rev <DEFAULT_BASELINE_REV>`, a pinned Git commit SHA recording the agreed public surface for `cogzilla-tiler` and `cogzilla-api` (currently `21e81b8e415e74827135243e810b7e3ad7794dcb`). The `verify` job checks out with `fetch-depth: 0` so Git revision baselines resolve reliably.
2. **After `cogzilla-tiler` and `cogzilla-api` are published to crates.io**: compare against the latest published registry version using `--baseline-version <X.Y.Z>` (or `semver_baseline_version` in `workflow_dispatch`), and update the default baseline when cutting a new minor/major release line.

### Running locally and in GitHub Actions

```bash
# Preview the exact cargo-semver-checks commands without executing them:
python3 scripts/check_semver.py --dry-run

# Check against the pinned initial Git revision baseline (requires cargo-semver-checks 0.51.0):
python3 scripts/check_semver.py

# Check against a specific Git revision or tag:
python3 scripts/check_semver.py --baseline-rev v0.14.0

# Check against a published crates.io version (after first publish):
python3 scripts/check_semver.py --baseline-version 0.14.0

# Verify in GitHub Actions with an explicit crates.io baseline version (dry run):
gh workflow run publish-crates.yml -f tag=v0.15.1 -f dry_run=true -f semver_baseline_version=0.14.0
```

To confirm breaking-change detection locally before a release, temporarily remove or change a `pub` item in `crates/cogzilla-tiler/src/lib.rs` or `crates/cogzilla-api/src/lib.rs` and run `python3 scripts/check_semver.py --baseline-rev HEAD`; `cargo-semver-checks` should report the violation and exit non-zero.

## Partial-release recovery

`scripts/crates_release.py publish` is idempotent and designed for resuming partially published releases from the **same tag**:

1. **Pre-flight registry inspection**: Before uploading, it queries `https://crates.io/api/v1/crates/<crate>/<version>` for every crate in the plan and skips crates that are already live at that version.
2. **Sparse-index visibility wait**: After uploading a crate that has pending downstream dependents, it polls the crates.io sparse index (`https://index.crates.io/...`) until the new version is visible before invoking `cargo publish` on dependents.
3. **Clear interruption / rate-limit reporting**: If a publish is interrupted or hits HTTP 429, the script exits non-zero and prints the exact lists of `Skipped (already live)`, `Published (this run)`, `Failed`, and `Pending (remaining)` crates along with the resume command.

To resume a partially published release in GitHub Actions, re-run the workflow against the same tag:

```bash
gh workflow run publish-crates.yml -f tag=v0.15.1 -f dry_run=false
```

To resume locally with a crates.io token:

```bash
CARGO_REGISTRY_TOKEN=<token> python3 scripts/crates_release.py publish --tag v0.15.1 --wave standalone
```
