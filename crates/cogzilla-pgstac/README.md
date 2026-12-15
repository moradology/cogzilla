# cogzilla-pgstac

Lightweight async PostgreSQL client for querying [pgSTAC](https://github.com/stac-utils/pgstac) spatial catalogs in [Cogzilla](https://github.com/moradology/cogzilla).

Owns PostgreSQL connection pooling (`deadpool-postgres` + `tokio-postgres`), `rustls` TLS verification, bounded in-memory TTL caching, mosaic item href validation, and pgSTAC SQL queries while leaving HTTP routing and response shaping to higher-level crates. Read-only queries require only read access to the `pgstac` schema and install nothing in the database.

## Main Public Entry Points

- **Configuration & lazy pooling**: `PgStacConfig` (`from_connection_string`, `from_env`, `from_lookup`), `TlsVerify`, `PgStac` (`new`, `stats`, `clear_caches`), `PgStacStats`, `PgStacError`.
- **Search registration** writes to `pgstac.searches` and requires write permission (`PgStac::register_search`).
- **Read-only searches** use `PgStac::compile_search`, `PgStac::get_search`, `PgStac::list_searches`, `PgStac::items_for_geometry`, `PgStac::items_for_search_geometry` (plus `*_cached` variants).
- **Lean pixel-coverage path**: `PgStac::items_for_pixels`, `PgStac::items_for_search_pixels`, `SampleGrid`, `Lookup`, `LeanMode` — fetches only the items needed to cover a tile grid, with automatic fallback.
- **Query & mosaic domain types**: `SearchRecord`, `SearchLimits`, `SearchOrder`, `SearchField`, `MosaicItem` (`asset_href`, `check_asset_href_remote_policy`, `to_json`), `is_remote_uri`, `jsonb_key_order`.

## Offline vs. Live Database Usage

- **Works without a live PostgreSQL database**: parsing/validating connection strings and TLS modes (`PgStacConfig::from_connection_string`, `from_env`, `from_lookup`), constructing a lazy `PgStac` pool (`PgStac::new`, which opens no TCP/TLS connection until the first query), inspecting pool/cache stats (`PgStac::stats`, `clear_caches`), constructing `SearchLimits` / `SearchOrder` / `SampleGrid`, resolving and validating mosaic item hrefs (`MosaicItem::asset_href`, `check_asset_href_remote_policy`, `is_remote_uri`), and Postgres `jsonb` key sorting (`jsonb_key_order`).
- **Requires a live PostgreSQL/pgSTAC database**: executing `version`, search registration/compilation/lookup/listing, collection/item reads, and mosaic item queries (`items_for_geometry`, `items_for_pixels`, `items_for_search_*`).

## Installation

```sh
cargo add cogzilla-pgstac
```

Requires Rust **1.88+** and a Tokio runtime (`rt`, `time`, `net`).

## Usage

### Offline Configuration & Href Validation

```rust
use std::collections::BTreeMap;
use cogzilla_pgstac::{
    LeanMode, MosaicItem, PgStac, PgStacConfig, SampleGrid, SearchLimits, is_remote_uri,
};

let mut cfg = PgStacConfig::from_lookup(&|k| match k {
    "DATABASE_URL" => Some("postgresql://reader@db.example:5432/postgis?sslmode=verify-full".into()),
    "DB_MAX_CONN_SIZE" => Some("8".into()),
    _ => None,
})?
.expect("DATABASE_URL is configured");
cfg.lean = LeanMode::Auto;

// Lazy pool creation performs no network I/O until the first query.
let pgstac = PgStac::new(cfg)?;
assert_eq!(pgstac.stats().total_cache_entries(), 0);
let _limits = SearchLimits::default();
let _grid = SampleGrid::for_image(256, 256, true);

let mut assets = BTreeMap::new();
assets.insert("visual".into(), serde_json::json!({ "href": "./TCI.tif" }));
let item = MosaicItem {
    id: "S2B_example".into(),
    collection: Some("sentinel-2-l2a".into()),
    bbox: Some([-122.5, 37.5, -122.0, 38.0]),
    assets,
    self_href: Some("https://stac.example/items/S2B_example.json".into()),
};
let resolved = item.asset_href("visual").expect("relative href resolves against self_href");
assert!(is_remote_uri(&resolved));
item.check_asset_href_remote_policy(&resolved)?;
# Ok::<(), cogzilla_pgstac::PgStacError>(())
```

### Live Database Query

```rust,no_run
use cogzilla_pgstac::{Lookup, PgStac, PgStacConfig, SampleGrid, SearchLimits};

async fn run() -> Result<(), cogzilla_pgstac::PgStacError> {
    let cfg = PgStacConfig::from_connection_string(
        "postgresql://postgres@localhost:5432/postgis",
    )?;
    let pgstac = PgStac::new(cfg)?;

    let search = serde_json::json!({ "collections": ["sentinel-2-l2a"] });
    // Registration requires write permission on pgstac.searches.
    // For a read-only query, use compile_search and items_for_search_pixels instead.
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
