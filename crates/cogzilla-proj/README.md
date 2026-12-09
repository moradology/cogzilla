# cogzilla-proj

Cogzilla's projection layer: a thin facade over the external [`pure-proj`](https://github.com/moradology/pure-proj) pure-Rust CRS / EPSG / WKT / geodesic / RPC / GCP engine, plus the Cogzilla-specific `CoordPlan` tile reprojection planner and TiTiler-compatible TMS zoom-range estimators.

Everything `pure-proj` exports is re-exported unchanged; the CRS engine's own tests live in that crate.

## Main Public Entry Points

- `CrsModel` (`from_epsg`, `from_user_str`, `transform_point`, `from_lonlat_deg`, `to_lonlat_deg`, `is_web_mercator`), `LonDomain` — CRS representation and point transformation.
- `parse_coord_crs_with_epsg`, `extract_epsg_from_wkt`, `validate_wkt_against_epsg`, `lookup_epsg`, `EpsgDef` — EPSG and WKT CRS resolution and validation.
- `CrsZoomExt`, `RpcZoomExt` — TiTiler-compatible `(minzoom, maxzoom)` estimation for `CrsModel` / `RpcModel`.
- `ProjErrorExt::error_kind` — bridge from `pure_proj::ErrorKind` to the workspace-wide `cogzilla_rt::ErrorKind`.
- `CoordPlan`, `RpcPlanSpec`, `fill_adaptive_grid`, `AdaptiveGridConfig` — tile, bounding-box, and RPC reprojection coordinate plans.
- `TransverseMercator`, `LambertConformalConic`, `AlbersEqualArea`, `PolarStereographic`, `HotineObliqueMercator`, `HotineObliqueMercatorParams`, `Krovak`, `KrovakParams`, `Ellipsoid`, `HelmertTransform` — closed-form projections and datum transforms.
- `geodesic_inverse`, `geodesic_direct` — WGS84 ellipsoidal geodesics.
- `RpcModel`, `ElevationSampler`, `fit_gcps`, `GcpPoly` — RPC orthorectification and Ground Control Point warps.

## Installation

```sh
cargo add cogzilla-proj
```

Requires Rust **1.88+**.

## Usage

```rust
use cogzilla_proj::CrsModel;

let mercator = CrsModel::from_epsg(3857)?;
assert!(mercator.is_web_mercator());

let (x, y) = CrsModel::Geographic
    .transform_point(&mercator, -122.4194, 37.7749)
    .expect("valid WGS84 coordinate");
let (lon, lat) = mercator.to_lonlat_deg(x, y);
assert!((lon - (-122.4194)).abs() < 1e-6);
assert!((lat - 37.7749).abs() < 1e-6);
# Ok::<(), cogzilla_proj::ProjError>(())
```

## Features & Toolchain Requirements

- **`projjson`**: forwards to `pure-proj/projjson` (PROJJSON parameter extraction). Pure Rust, `#![forbid(unsafe_code)]`, no `libproj` or C dependencies.
- **No native C toolchain required**: compiles cleanly on native targets and `wasm32-unknown-unknown`.

## Pre-1.0 Compatibility

`cogzilla-proj` is in the `0.x` pre-1.0 release series. Public APIs may change between minor `0.x` releases; pin to a minor series (for example `0.14`) when embedding.

## Links

- Documentation: https://docs.rs/cogzilla-proj
- Repository: https://github.com/moradology/cogzilla
- License: [MIT](https://github.com/moradology/cogzilla/blob/main/LICENSE)
