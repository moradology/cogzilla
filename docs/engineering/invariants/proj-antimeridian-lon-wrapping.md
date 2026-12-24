---
title: Longitude domain wrapping and half-cell antimeridian clamping
kind: invariant
crates:
  - cogzilla-raster
  - cogzilla-tiler
  - cogzilla-proj
  - cogzilla-catalog
  - cogzilla-zarr
  - cogzilla-zonal
paths:
  - crates/cogzilla-raster/src/axis.rs
  - crates/cogzilla-tiler/src/zarr/grid_coords.rs
  - crates/cogzilla-zarr/src/geo.rs
  - crates/cogzilla-catalog/src/geoparquet/query.rs
  - crates/cogzilla-proj/src/lib.rs
  - crates/cogzilla-zonal/src/lift.rs
enforced_by:
  - crates/cogzilla-zonal/tests/antimeridian_polar.rs::unwrapped_wgs84_rings_keep_their_longitudes
  - crates/cogzilla-zonal/tests/antimeridian_polar.rs::north_polar_coverage_matches_samples
  - crates/cogzilla-zonal/tests/antimeridian_polar.rs::south_polar_coverage_matches_samples
  - crates/cogzilla-zonal/tests/antimeridian_polar.rs::hole_around_both_poles_leaves_an_annulus
  - crates/cogzilla-zonal/tests/antimeridian_polar.rs::holes_on_both_ends_of_a_gcp_grid_stay_within_the_ring_limit
  - crates/cogzilla-tiler/src/pgstac_ops/tms_ops/tests.rs::zones_burn_onto_grids_a_turn_away
  - crates/cogzilla-zonal/tests/antimeridian_polar.rs::geographic_gcp_grids_wrap
  - crates/cogzilla-tiler/tests/zarr_reader_tests_1021.rs::greenwich_sampling_3031
  - crates/cogzilla-tiler/src/zarr/grid_coords/tests.rs::periodic_stencils_and_bounded_longitude_controls
  - crates/cogzilla-zarr/src/geo/tests.rs::uneven_global_longitudes_meet_at_the_circular_midpoint_3281
  - crates/cogzilla-zarr/src/geo/tests.rs::regional_and_antimeridian_centred_axes_stay_bounded_3281
  - crates/cogzilla-zarr/src/geo/tests.rs::declared_bounds_own_their_cells_across_the_seam_3281
  - crates/cogzilla-zarr/src/geo/tests.rs::coarse_end_spacing_does_not_close_a_regional_axis_3281
  - crates/cogzilla-catalog/src/geoparquet/query/tests.rs::geographic_pruning_corrects_only_world_edge_roundoff
  - crates/cogzilla-server/tests/mosaic_stac_suite/geoparquet_mosaic_e2e.rs::partitioned_mosaic_full_route_parity_multi_asset_and_cql2_e2e
---

# Longitude domain wrapping and half-cell antimeridian clamping

Tile, bbox, point, Zarr, and statistics paths all rely on `LonDomain` (re-exported via [crates/cogzilla-proj/src/lib.rs](../../../crates/cogzilla-proj/src/lib.rs) from the external `pure-proj` crate, where the unit tests live) to map queries onto geographic rasters spanning `[-180, 180]`, `[0, 360]`, or shifted domains.

## Invariants

1. **Pixel-centered global grids clamp at the antimeridian instead of wrapping:** On a global 0.25° grid spanning `[-180.125, 179.875]`, a query at `179.96°` must clamp to `179.875 - ε` via the half-cell clamp rather than wrapping ±360° into column `0`, which creates a visible antimeridian seam (#862).
2. **Forward and inverse derivations must agree:** `lon_domain` (from `pixel_to_crs`) and `lon_domain_from_crs_to_pixel` (from `crs_to_pixel`) must produce identical `LonDomain` values for the same raster.
3. **Only geographic and rotated-pole CRSs have a longitude domain:** Projected CRSs must return `LonDomain::NONE`; wrapping projected meter coordinates by `360` is always invalid.
4. **Wrap only out-of-range longitudes:** On `[0, 360]` or `[-360, 0]` rasters, coordinates already inside the native grid extent (for example `[min_lon, 0)` on a shifted grid) must stay in their native column without wrapping.

## Sampling across Greenwich

`LonDomain` maps a query into native coordinates. `LongitudeAxis` then
determines which samples are adjacent. A regional grid in a shifted domain
has bounded edges. A full 0° to 360° grid connects its last unique column
to its first, in either storage direction. Count a duplicate endpoint only
once. Keep the half-cell clamp above for grids centred on the antimeridian.

Resolve the nearest cell before reducing coordinate precision. Measure
local footprints on one continuous branch and fetch the wrapped neighbours
needed by the interpolation kernel (#3031).

An uneven global Zarr axis cannot take its outer edges from its end spacings:
they overlap or leave a gap across the seam. `RectilinearAxis::close_longitude_seam`
puts the seam at the circular midpoint of the last and first centres, so the cells
span exactly 360° (#3281). Such axes have no half-cell clamp, even when centred on
±180°. Regional axes are never closed. Reaching 360° by extrapolation is not enough:
in `[0, 10, 20, 30, 270]` the 90° gap has no counterpart in the spacing at 0°, so
the axis stays bounded and its last cell stops at the circular midpoint.

Declared CF bounds own their cells. A declared gap stays a gap. If the end cells
overlap, the seam is the point of the overlap nearest to the circular midpoint, so
a longitude that only one cell declares belongs to that cell, even when the centre
across the seam is nearer. Nearest sampling and zonal coverage follow these cells.
Bilinear and cubic interpolate from centre to centre in the pixel coordinates the
cells define: integers are edges, halves are centres, and positions continue across
the seam. The exception is a duplicate endpoint (`0` and `360`): it always merges
into the first cell, whatever its bounds say.

## Zone geometries

Never wrap the vertices of a ring one by one: a ring from 178° to 182° turns inside
out when 182 becomes -178 (#3273). `PolygonMask` keeps WGS84 degrees as written, and
mapping between two geographic CRSs keeps each longitude's turn.

An inverse projection does return longitudes in [-180°, 180°]. For a projected
zone that crosses ±180° or encloses a pole, `lift.rs` follows the longitude along
the subdivided source edges instead. A ring that gains 360° on the way round
encloses a pole: it becomes one turn of a polar cap, closed along ±90° and centred
on the grid, and the engine repeats it a turn away. If cutting holes at the ends
of that turn exceeds the ring limit, it starts at the meridian that crosses the
fewest holes instead; if that is still too many, report the error and never drop
holes. Validate such a zone in its source CRS, since the corners of a square
around the pole all have the same latitude. Its WGS84 bounds span [-180°, 180°]
and reach the pole; those of a zone across ±180° extend beyond it.

A ring can also enclose both poles without coming near one or ±180° (#3273). Its image
then encloses what lies outside it, so the zone is the whole turn less that image. If a
hole does the same, the zone is the image of the hole less that of the exterior.

The pixel grid of a GCP warp does not wrap. Lay the zone out over the raster's own
longitudes first, one turn of it, so that no part is missing or counted twice. A
hole on ±180° then lies at both ends of a `[-180°, 180°]` raster. If such halves
exceed the ring limit, those along one end share a ring, joined along that
meridian.

Code that burns `PolygonMask::polygons()` itself, as `rings_on_grid` does for pgSTAC, must
place each polygon at every turn that reaches the grid, like the engine: a zone can span
[178°, 182°], and a polar cap any turn.

## GeoParquet partition pruning

Inverse Web Mercator can put a world-edge tile one representable step outside
±180°. After validating a query, the catalog restores that endpoint before
cache lookup and pruning. Wrap larger query excursions into
[-180°, 180°] and treat spans of at least 360° as global. Use the same bounds
for partitions, row groups and rows. For west > east, parqour tests both
antimeridian intervals in one scan. Stored bounds remain conservative.

## Verify

Enforced by `pure-proj` unit tests (`lon_domain_matches_between_pixel_to_crs_and_crs_to_pixel`, `geographic_0_360_wraps_western_hemisphere`, `west_antimeridian_neg190_geographic_raster_wraps_eastern_hemisphere_tiles`, `shifted_global_grid_wraps_to_native_column`).
