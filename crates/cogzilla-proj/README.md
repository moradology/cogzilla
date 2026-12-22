# cogzilla-proj

Cogzilla's projection layer: a thin facade over the external [`pure-proj`](https://github.com/moradology/pure-proj) pure-Rust CRS / EPSG / WKT / geodesic / RPC / GCP engine, plus the Cogzilla-specific `CoordPlan` tile reprojection planner and TiTiler-compatible TMS zoom-range estimators.

Everything `pure-proj` exports is re-exported unchanged; the CRS engine's own tests live in that crate.

## Main Public Entry Points

- `CrsModel` (`from_epsg`, `from_user_str`, `from_wkt`, `transformer_to`, `from_lonlat_deg_raw`, `to_lonlat_deg_raw`, `is_web_mercator`), `Transformer`, `LonDomain` — CRS representation and point transformation.
- `wkt::extract_epsg`, `wkt::DeclaredCrs`, `epsg_codes`, `crs_model_from_crs` — EPSG and WKT CRS resolution and validation.
- `CrsZoomExt`, `RpcZoomExt` — TiTiler-compatible `(minzoom, maxzoom)` estimation for `CrsModel` / `RpcModel`.
- `ProjErrorExt::error_kind` — bridge from `pure_proj::CrsError` / `TransformError` / `GeoKeyError` to the workspace-wide `cogzilla_rt::ErrorKind`.
- `CoordPlan`, `RpcPlanSpec`, `fill_adaptive_grid`, `AdaptiveGridConfig` — tile, bounding-box, and RPC reprojection coordinate plans.
- `edge_bounds::EdgeBoundsAcc`, `edge_bounds::walk_edge_bounds` — raster edge-walk bounding-box accumulation.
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

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mercator = CrsModel::from_epsg(3857)?;
    assert!(mercator.is_web_mercator());

    let (x, y) = CrsModel::WGS84
        .transformer_to(&mercator)
        .point(-122.4194, 37.7749)?;
    let (lon, lat) = mercator.to_lonlat_deg_raw(x, y);
    assert!((lon - (-122.4194)).abs() < 1e-6);
    assert!((lat - 37.7749).abs() < 1e-6);
    Ok(())
}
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
