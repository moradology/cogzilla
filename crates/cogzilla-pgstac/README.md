# cogzilla-pgstac

Lightweight async PostgreSQL client for querying [pgSTAC](https://github.com/stac-utils/pgstac) spatial catalogs in [Cogzilla](https://github.com/moradology/cogzilla).

Owns PostgreSQL connection pooling (`deadpool-postgres` + `tokio-postgres`), `rustls` TLS verification, TTL caching, and pgSTAC SQL queries while leaving HTTP routing and response shaping to `cogzilla-api`. Requires read access to the `pgstac` schema and installs nothing in the database.

## Main Public Entry Points

- `PgStac` & `PgStacConfig` (`from_connection_string`, `PgStac::new`) — pooled async pgSTAC client and configuration.
- `PgStac::register_search`, `PgStac::items_for_geometry` — standard pgSTAC `search_query` / `geojsonsearch` compatibility path.
- `PgStac::items_for_pixels`, `SampleGrid`, `Lookup`, `LeanMode` — lean pixel-coverage path that fetches only the items needed to cover a tile grid, with automatic fallback.
- `SearchRecord`, `SearchLimits`, `MosaicItem`, `PgStacStats`, `PgStacError`.

## Installation

```sh
cargo add cogzilla-pgstac
```

Requires Rust **1.88+** and a Tokio runtime (`rt-multi-thread`, `time`, `io`).

## Usage

```rust,no_run
use cogzilla_pgstac::{Lookup, PgStac, PgStacConfig, SampleGrid, SearchLimits};

async fn run() -> Result<(), cogzilla_pgstac::PgStacError> {
    let cfg = PgStacConfig::from_connection_string(
        "postgresql://postgres@localhost:5432/postgis",
    )?;
    let pgstac = PgStac::new(cfg)?;

    let search = serde_json::json!({ "collections": ["sentinel-2-l2a"] });
    let record = pgstac.register_search(&search, &serde_json::json!({})).await?;

    let geom = serde_json::json!({
        "type": "Polygon",
        "coordinates": [[[-122.5, 37.5], [-122.0, 37.5], [-122.0, 38.0], [-122.5, 38.0], [-122.5, 37.5]]]
    });
    let grid = SampleGrid::for_image(256, 256, true);
    let items = pgstac
        .items_for_pixels(
            &geom,
            &record.hash,
            SearchLimits::default(),
            &["visual".to_string()],
            grid,
            Lookup::Configured,
        )
        .await?;
    println!("matched {} items", items.len());
    Ok(())
}
```

## Features & Toolchain Requirements

- **No optional Cargo features**.
- Uses `rustls` (`ring` crypto provider) with `webpki-roots` — **requires a C compiler** to build `ring` on native targets; no system `libpq` or OpenSSL required.

## Pre-1.0 Compatibility

`cogzilla-pgstac` is in the `0.x` pre-1.0 release series. Public APIs may change between minor `0.x` releases; pin to a minor series (for example `0.14`) when embedding.

## Links

- Documentation: https://docs.rs/cogzilla-pgstac
- Repository: https://github.com/moradology/cogzilla
- License: [MIT](https://github.com/moradology/cogzilla/blob/main/LICENSE)
