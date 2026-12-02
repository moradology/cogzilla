# Releasing `cogzilla`

`cogzilla` ships both prebuilt runtime artifacts (binaries, AWS Lambda zips, and multi-arch container images) and a workspace of publishable Rust crates on [crates.io](https://crates.io). Both release paths are driven from the same explicit semver git tag (`vX.Y.Z` or `vX.Y.Z-rc.N`).

## How the release workflows fit together

Pushing a semver tag like `v0.14.0` triggers two independent, serialized GitHub Actions workflows:

| Workflow | Concurrency group | What it publishes |
| :--- | :--- | :--- |
| [`.github/workflows/release.yml`](../.github/workflows/release.yml) | `release` | Cross-platform `cogzilla-server` tarballs, `cogzilla-lambda` zips, `SHA256SUMS`, the GitHub Release, and multi-arch `ghcr.io/moradology/cogzilla` container images (floating tags managed by [`scripts/release_docker_tags.py`](../scripts/release_docker_tags.py)). |
| [`.github/workflows/publish-crates.yml`](../.github/workflows/publish-crates.yml) | `crates-io-release` | All allowlisted Rust crates in `[workspace.metadata.publish]`, verified credential-free first and then published to crates.io in dependency order via OIDC Trusted Publishing. |

Keeping crates.io publishing in its own workflow and concurrency group means:

- Binary/container releases are never blocked by crates.io rate limits or index propagation.
- Re-running or resuming a crates.io release via `workflow_dispatch` never re-runs binary builds or touches GitHub Release assets.
- `publish-crates.yml` uses Rust stable (`Cargo >= 1.90`) for multi-package `cargo publish --dry-run` verification, while the advertised MSRV (`workspace.package.rust-version = "1.88"`) continues to be enforced in CI as a downstream build check.

## Publish allowlist and topological order

The release scope is declared explicitly in root [`Cargo.toml`](../Cargo.toml) under `[workspace.metadata.publish]`:

- `allowlist`: the 19 publishable workspace crates (from leaf crates `cogzilla-lz4` and `cogzilla-raster` up to `cogzilla-server`).
- `excluded`: non-crates.io workspace members (`cogzilla-lambda`, `cogzilla-py`, `cogzilla-wasm`, `cogmark`), each required to set `publish = false`.

[`scripts/crates_release.py`](../scripts/crates_release.py) derives the exact topological publish order directly from `cargo metadata --no-deps --format-version 1`, covering **all** internal registry dependencies: normal, build, optional, target-specific (`cfg(...)`), and versioned dev-dependencies. It fails fast if:

- The release tag (`vX.Y.Z`) disagrees with `[workspace.package].version`, any allowlisted crate's version, or any internal dependency's version requirement.
- Any workspace member is missing from `[workspace.metadata.publish]`.
- Any allowlisted crate sets `publish = false`, or any excluded crate omits `publish = false`.
- Any allowlisted crate depends on an excluded crate, or a dependency cycle exists.

## One-time crates.io Trusted Publishing setup

`publish-crates.yml` authenticates using [crates.io Trusted Publishing](https://crates.io/docs/trusted-publishing) via `rust-lang/crates-io-auth-action@v1` — no long-lived `CARGO_REGISTRY_TOKEN` secret is stored in GitHub. The `id-token: write` permission is scoped strictly to the `publish` job (never the `verify` job), and the action automatically revokes the short-lived token when the job finishes.

1. In GitHub, create a repository environment named **`crates-io`** (Settings → Environments → New environment). Optionally add required reviewers or deployment branch/tag rules (`v*`).
2. On [crates.io](https://crates.io), configure a Trusted Publisher for each allowlisted crate with these exact values:

| Field | Exact value |
| :--- | :--- |
| **Publisher** | GitHub |
| **Repository owner** | `moradology` |
| **Repository name** | `cogzilla` |
| **Workflow filename** | `publish-crates.yml` |
| **Environment** | `crates-io` |

> [!NOTE]
> Brand-new crates on crates.io are subject to stricter burst rate limits than version updates to existing crates. If an initial publish hits HTTP 429, wait for the cooldown window and resume from the exact same tag (see [Partial-release recovery](#partial-release-recovery)).

## Release procedure

### 1. Bump versions and verify coherence

Update `[workspace.package].version` and all internal crate version entries under `[workspace.dependencies]` in root [`Cargo.toml`](../Cargo.toml) to the new version (for example `0.15.0`), refresh `Cargo.lock`, and validate the workspace:

```bash
cargo metadata --format-version 1 > /dev/null
python3 scripts/crates_release.py check --tag v0.15.0
```

`check` validates the allowlist, `publish` flags, tag/version/dependency agreement, and prints the derived topological layers.

### 2. Run a credential-free dry run locally

```bash
# Full multi-package packaging + compile verification (uses Cargo >= 1.90):
python3 scripts/crates_release.py verify --tag v0.15.0

# Fast tarball-only check (works offline and on older Cargo versions):
python3 scripts/crates_release.py verify --tag v0.15.0 --mode package
```

You can also inspect crates.io registry state without uploading anything:

```bash
python3 scripts/crates_release.py publish --tag v0.15.0 --dry-run
```

### 3. Tag and push

Once the version-bump PR is merged to `main` and CI is green:

```bash
git checkout main && git pull --ff-only
git tag -a v0.15.0 -m "Release v0.15.0"
git push origin v0.15.0
```

Pushing the tag automatically triggers both `release.yml` (binaries, container image, GitHub Release) and `publish-crates.yml` (`verify` → `publish`).

### 4. Run or dry-run manually in GitHub Actions

You can trigger `publish-crates.yml` on any existing release tag via `workflow_dispatch`. `dry_run` defaults to `true` so manual runs are safe by default:

```bash
# Credential-free verification in CI (no upload, no OIDC token):
gh workflow run publish-crates.yml -f tag=v0.15.0 -f dry_run=true

# Publish (or resume) from an existing tag:
gh workflow run publish-crates.yml -f tag=v0.15.0 -f dry_run=false
```

Optional `wave` (matching `[workspace.metadata.publish.waves.<name>]`) or `packages` (comma-separated allowlisted crate names) inputs can be supplied to verify or promote a subset of crates in topological order.

## Partial-release recovery

`scripts/crates_release.py publish` is idempotent and designed for resuming partially published releases from the **same tag**:

1. **Pre-flight registry inspection**: Before uploading, it queries `https://crates.io/api/v1/crates/<crate>/<version>` for every crate in the plan and skips crates that are already live at that version.
2. **Sparse-index visibility wait**: After uploading a crate that has pending downstream dependents, it polls the crates.io sparse index (`https://index.crates.io/...`) until the new version is visible before invoking `cargo publish` on dependents.
3. **Clear interruption / rate-limit reporting**: If a publish is interrupted or hits HTTP 429, the script exits non-zero and prints the exact lists of `Skipped (already live)`, `Published (this run)`, `Failed`, and `Pending (remaining)` crates along with the resume command.

To resume a partially published release in GitHub Actions, re-run the workflow against the same tag:

```bash
gh workflow run publish-crates.yml -f tag=v0.15.0 -f dry_run=false
```

To resume locally with a crates.io token:

```bash
CARGO_REGISTRY_TOKEN=<token> python3 scripts/crates_release.py publish --tag v0.15.0
```
