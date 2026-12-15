//! The lean item lookup: what `geometrysearch` does, without the plpgsql.
//!
//! pgSTAC lists the items of a tile by walking the search's time chunks in sort order,
//! one query per chunk, hydrating each row it keeps into a temporary table and deciding
//! what to keep with a growing `ST_Union`. This module walks the same chunks with the
//! same `WHERE` and `ORDER BY`, both taken from pgSTAC, but asks each row only for its
//! id, footprint and the hrefs of the assets wanted, and decides what to keep on a grid
//! of sample points ([`crate::coverage`]). It reads only, and installs nothing.
//!
//! It is never the only path: whatever it cannot answer, `geojsonsearch` answers.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use serde_json::Value;
use tokio_postgres::types::{Timestamp, ToSql, Type};

use crate::coverage::{Coverage, SampleGrid, polygons_from_geojson, polygons_from_wkb};
use crate::{MosaicItem, PgStacError, SearchLimits, SearchRecord};

/// Rows asked for by the first query of a walk. Most tiles are full well within them.
const FIRST_PAGE: i64 = 512;

/// The most rows read from a cursor at once. A walk holds one page in memory at a time and
/// looks at the clock between pages, whatever `scan_limit` the request came with.
const MAX_PAGE: i32 = 4096;

/// A bound of a chunk. pgSTAC's are infinite for a collection that is not partitioned by time.
type Bound = Timestamp<SystemTime>;

/// The hrefs of the assets named in `$3`, in that order; null where an item has none.
const HREFS: &str = "ARRAY(SELECT content->'assets'->u.k->>'href' \
                     FROM unnest($3::text[]) WITH ORDINALITY AS u(k, n) ORDER BY u.n)";

/// The item's `self` link href, if present in `content->'links'`, evaluated only when at least
/// one requested asset href in `$3` is relative (not a remote URI scheme or remote `/vsi(s3|gs|az|curl)/` path;
/// `file://` and local `/vsi*` such as `/vsimem/` count as relative so the remote-item policy sees them).
/// This avoids scanning `content->'links'` on the hot path where all asset hrefs are absolute.
const SELF_HREF_WHEN_RELATIVE: &str = "CASE WHEN EXISTS ( \
    SELECT 1 FROM unnest($3::text[]) AS u(k) \
    WHERE content->'assets'->u.k->>'href' IS NOT NULL \
      AND content->'assets'->u.k->>'href' !~* '^(https?|s3|gs|az|abfss?)://' \
      AND content->'assets'->u.k->>'href' !~ '^/vsi(s3|gs|az|curl)/' \
) THEN (SELECT l->>'href' \
        FROM jsonb_array_elements(COALESCE(content->'links', '[]'::jsonb)) AS l \
        WHERE l->>'rel' = 'self' LIMIT 1) END";

/// One of pgSTAC's time chunks: start, end, and whether any partition had a row in it.
type Chunk = (Bound, Bound, bool);

/// The inputs to chunker and its SQL ordering, independent of tile geometry.
#[derive(Clone, PartialEq, Eq, Hash)]
pub(super) struct PartitionCacheKey {
    where_clause: String,
    descending: bool,
}

/// A point-in-time list in SQL walk order. Zero rows is distinct from an
/// unbounded (non-time-ordered) search.
pub(super) struct PartitionTopology(Vec<Chunk>);

impl PartitionTopology {
    fn opens_empty(&self) -> bool {
        self.0.first().is_some_and(|c| !c.2)
    }
}

/// Long-lived SQL only. A walk borrows a separately discovered topology.
pub(crate) struct Plan {
    sql: String,
    /// The query listing pgSTAC's chunks in walk order, parameterized by
    /// `where_clause`. `None` when the search does not sort by time: one query, no bounds.
    chunker: Option<String>,
    where_clause: String,
    /// The walk runs from the newest chunk to the oldest.
    descending: bool,
}

/// Why the lean lookup stood aside for a request. Not an error: the reference path answers.
#[derive(Debug)]
pub(crate) enum Aside {
    /// The request's area holds no sample point, or the request came without a grid.
    Area,
    /// A footprint this does not read (a curve, a surface).
    Footprint,
    /// An item kept has no href for an asset asked for.
    Asset,
    /// The scan limit was reached in a walk whose newest chunk was thought empty: which
    /// chunk a row came from then decides the list, and that is not known here.
    Limit,
}

pub(crate) enum Outcome {
    Items(Vec<MosaicItem>),
    Aside(Aside),
}

/// Resolve a search's `(where_clause, orderby)` without writing to `pgstac.searches`.
/// Uses the fields already populated on `search` when available, otherwise evaluates
/// `search_query` inside a transaction with `pgstac.readonly = true`.
pub(crate) async fn resolve_where_orderby(
    client: &mut tokio_postgres::Client,
    search: &SearchRecord,
) -> Result<(String, String), PgStacError> {
    let shape = |e: tokio_postgres::Error| PgStacError::Shape(e.to_string());
    let (where_opt, orderby_opt) = match (&search.where_clause, &search.orderby) {
        (Some(w), Some(o)) if !o.trim().is_empty() => (Some(w.clone()), Some(o.clone())),
        _ => {
            let tx = client.transaction().await?;
            tx.execute("SELECT set_config('pgstac.readonly', 'true', true)", &[])
                .await?;
            let row = tx
                .query_one(
                    "SELECT s._where, s.orderby FROM search_query($1::jsonb, false, $2::jsonb) s",
                    &[&search.search, &search.metadata],
                )
                .await?;
            tx.commit().await?;
            (
                row.try_get(0).map_err(shape)?,
                row.try_get(1).map_err(shape)?,
            )
        }
    };
    let where_clause = where_opt
        .filter(|w| !w.trim().is_empty())
        .unwrap_or_else(|| " TRUE ".into());
    let orderby = orderby_opt
        .filter(|o| !o.trim().is_empty())
        .ok_or_else(|| PgStacError::Shape("search_query returned no ORDER BY".into()))?;
    Ok((where_clause, orderby))
}

/// Limits under which both lookups return no items without asking the database. `Walk`
/// keeps a row before it compares its counter, which starts at one, against the limits.
pub(super) fn selects_nothing(limits: &SearchLimits) -> bool {
    limits.items_limit <= 0 || limits.scan_limit <= 0
}

/// Evaluate an unregistered search with the exact PostGIS coverage semantics of pgSTAC's
/// `geojsonsearch`/`geometrysearch` (`st_intersection`, `st_union`, `st_area`, `content_hydrate`),
/// without inserting or updating any row in `pgstac.searches`.
pub(crate) async fn reference_items_for_search(
    client: &mut tokio_postgres::Client,
    search: &SearchRecord,
    geometry: &Value,
    limits: SearchLimits,
) -> Result<Vec<MosaicItem>, PgStacError> {
    if selects_nothing(&limits) {
        return Ok(Vec::new());
    }
    let shape = |e: tokio_postgres::Error| PgStacError::Shape(e.to_string());
    let (where_clause, orderby) = resolve_where_orderby(client, search).await?;
    let geometry_text = geometry.to_string();
    let fields = serde_json::json!({ "include": ["assets", "id", "bbox", "collection", "links"] });

    let meta_row = client
        .query_one(
            "SELECT ST_GeometryType(g) ~* 'polygon', COALESCE(st_area(g), 0.0) \
             FROM (SELECT st_setsrid(st_geomfromgeojson($1::text), 4326) AS g) t",
            &[&geometry_text],
        )
        .await?;
    let is_polygon: bool = meta_row.try_get(0).map_err(shape)?;
    let tile_area: f64 = meta_row.try_get(1).map_err(shape)?;

    let skip_covered = limits.skipcovered && is_polygon;
    let exit_when_full = (limits.exitwhenfull || skip_covered) && is_polygon;
    let needs_geom = exit_when_full || skip_covered;

    let lead = orderby.trim_start().to_ascii_lowercase();
    let direction = match () {
        _ if lead.starts_with("datetime d") => Some("DESC"),
        _ if lead.starts_with("datetime a") => Some("ASC"),
        _ => None,
    };

    let chunks: Option<Vec<(Bound, Bound)>> = match direction {
        Some(dir) => {
            let rows = client
                .query(
                    &format!("SELECT c.s, c.e FROM chunker($1::text) c ORDER BY 1 {dir}"),
                    &[&where_clause],
                )
                .await?;
            let mut out = Vec::with_capacity(rows.len());
            for row in rows {
                out.push((
                    row.try_get(0).map_err(shape)?,
                    row.try_get(1).map_err(shape)?,
                ));
            }
            Some(out)
        }
        None => None,
    };

    let started = Instant::now();
    let time_limit = Duration::from_secs(limits.time_limit_secs.max(0) as u64);
    let mut counter: i32 = 1;
    let mut scancounter: i32 = 1;
    let mut remaining_limit: i32 = limits.scan_limit;
    let mut union_wkb: Option<Vec<u8>> = None;
    let mut prev_area: f64 = 0.0;
    let mut out_items = Vec::new();
    let mut exit_flag = false;

    let tx = client.transaction().await?;
    let union_stmt = if needs_geom {
        Some(
            tx.prepare(
                "SELECT st_asbinary(u), COALESCE(st_area(u), 0.0) FROM (\
                    SELECT CASE \
                        WHEN $1::bytea IS NULL THEN st_intersection(st_setsrid(st_geomfromgeojson($2::text), 4326), st_geomfromwkb($3::bytea, 4326)) \
                        ELSE st_union(st_geomfromwkb($1::bytea, 4326), st_intersection(st_setsrid(st_geomfromgeojson($2::text), 4326), st_geomfromwkb($3::bytea, 4326))) \
                    END AS u\
                 ) t",
            )
            .await?,
        )
    } else {
        None
    };

    let geom_col = if needs_geom {
        ", st_asbinary(i.geometry)"
    } else {
        ""
    };
    let bounds_iter: Vec<Option<(Bound, Bound)>> = match chunks {
        Some(cs) => cs.into_iter().map(Some).collect(),
        None => vec![None],
    };

    let fetch_size: i32 = if needs_geom { 64 } else { 256 };
    for chunk in bounds_iter {
        if exit_flag || remaining_limit <= 0 {
            break;
        }
        let chunk_limit = i64::from(remaining_limit);
        let portal = match &chunk {
            Some((start, end)) => {
                let sql = format!(
                    "SELECT content_hydrate(i, $2::jsonb){geom_col} \
                     FROM items i \
                     WHERE datetime >= $3 AND datetime < $4 \
                       AND ({where_clause} AND st_intersects(geometry, st_setsrid(st_geomfromgeojson($1::text), 4326))) \
                     ORDER BY {orderby} LIMIT $5"
                );
                tx.bind(
                    sql.as_str(),
                    &[&geometry_text, &fields, start, end, &chunk_limit],
                )
                .await?
            }
            None => {
                let sql = format!(
                    "SELECT content_hydrate(i, $2::jsonb){geom_col} \
                     FROM items i \
                     WHERE ({where_clause} AND st_intersects(geometry, st_setsrid(st_geomfromgeojson($1::text), 4326))) \
                     ORDER BY {orderby} LIMIT $3"
                );
                tx.bind(sql.as_str(), &[&geometry_text, &fields, &chunk_limit])
                    .await?
            }
        };

        loop {
            let rows = tx.query_portal(&portal, fetch_size).await?;
            let page_len = rows.len() as i32;
            for row in rows {
                let mut union_area = prev_area;
                if let Some(ref ustmt) = union_stmt {
                    let item_wkb: Option<Vec<u8>> = row.try_get(1).map_err(shape)?;
                    if let Some(wkb) = item_wkb {
                        let urow = tx
                            .query_one(ustmt, &[&union_wkb, &geometry_text, &wkb])
                            .await?;
                        union_wkb = urow.try_get(0).map_err(shape)?;
                        union_area = urow.try_get(1).map_err(shape)?;
                    }
                    if skip_covered && prev_area == union_area {
                        scancounter += 1;
                        continue;
                    }
                    prev_area = union_area;
                }
                let feature: Option<Value> = row.try_get(0).map_err(shape)?;
                if let Some(feat) = feature
                    && let Some(item) = MosaicItem::from_feature(&feat)
                {
                    out_items.push(item);
                }
                if counter >= limits.items_limit
                    || scancounter > limits.scan_limit
                    || started.elapsed() > time_limit
                    || (exit_when_full && union_area >= tile_area)
                {
                    exit_flag = true;
                    break;
                }
                counter += 1;
                scancounter += 1;
            }
            if exit_flag || page_len < fetch_size {
                break;
            }
            if started.elapsed() > time_limit {
                exit_flag = true;
                break;
            }
        }
        remaining_limit = limits.scan_limit - scancounter;
    }

    tx.commit().await?;
    Ok(out_items)
}

impl Plan {
    pub(super) async fn cached(
        client: &mut tokio_postgres::Client,
        search: &SearchRecord,
        caches: Option<&crate::CacheSet>,
    ) -> Result<Arc<Self>, PgStacError> {
        let Some(caches) = caches else {
            return Self::build(client, search).await.map(Arc::new);
        };
        let key = crate::PlanCacheKey(Box::new(search.into()));
        if let Some(plan) = caches.plans.get(&key) {
            return Ok(plan);
        }
        let plan = Arc::new(Self::build(client, search).await?);
        caches.plans.put(key, plan.clone());
        Ok(plan)
    }

    /// Compile `search` with pgSTAC's own functions, without writing to `pgstac.searches`.
    pub(crate) async fn build(
        client: &mut tokio_postgres::Client,
        search: &SearchRecord,
    ) -> Result<Self, PgStacError> {
        let (where_clause, orderby) = resolve_where_orderby(client, search).await?;
        // `partition_queries` chooses by the same prefix test.
        let lead = orderby.trim_start().to_ascii_lowercase();
        let direction = match () {
            _ if lead.starts_with("datetime d") => Some("DESC"),
            _ if lead.starts_with("datetime a") => Some("ASC"),
            _ => None,
        };
        // `chunker` cuts time at every partition boundary, which leaves chunks no
        // partition has rows in (the month after the newest, always). Those are not
        // worth a query of their own, so each is marked and read along with a
        // neighbour. The check for a row is one index probe per chunk and does not
        // run the search's filter.
        let chunker = direction.map(|direction| {
            format!(
                "SELECT c.s, c.e, EXISTS (SELECT 1 FROM items WHERE datetime >= c.s AND datetime < c.e) \
                 FROM chunker($1::text) c ORDER BY 1 {direction}"
            )
        });
        // The filter is put together as `geometrysearch` and `partition_queries` do,
        // parenthesis for parenthesis. Without chunks the two times are not bounds, and are
        // compared with each other only so that both statements take the same parameters.
        let bounds = if chunker.is_some() {
            "datetime >= $5 AND datetime < $6 AND "
        } else {
            "$5::timestamptz <= $6::timestamptz AND "
        };
        // An item's document is large and stored out of line, so reading an href out of it
        // costs more than everything else a row needs. The first query of a walk reads
        // hrefs ($7), because most walks end in it; later ones leave them for the few rows kept.
        // Ensure a deterministic total order across OFFSET pagination so tied rows across
        // collections cannot shift between page 1 and continuation cursors.
        let orderby = deterministic_orderby(&orderby);
        let sql = format!(
            "SELECT id, collection, st_asbinary(geometry), CASE WHEN $7 THEN {HREFS} END, \
             tableoid::regclass::text, CASE WHEN $7 THEN {SELF_HREF_WHEN_RELATIVE} END \
             FROM items WHERE {bounds}({where_clause} AND st_intersects(geometry, st_geomfromgeojson($1::text))) \
             ORDER BY {orderby} LIMIT $2 OFFSET $4"
        );
        Ok(Self {
            sql,
            chunker,
            where_clause,
            descending: direction == Some("DESC"),
        })
    }

    pub(super) async fn partitions(
        &self,
        client: &tokio_postgres::Client,
        caches: Option<&crate::CacheSet>,
    ) -> Result<Option<Arc<PartitionTopology>>, PgStacError> {
        let Some(chunker) = &self.chunker else {
            return Ok(None);
        };
        let discover = || async {
            let rows = client.query(chunker, &[&self.where_clause]).await?;
            let shape = |e: tokio_postgres::Error| PgStacError::Shape(e.to_string());
            let mut chunks = Vec::with_capacity(rows.len());
            for row in rows {
                chunks.push((
                    row.try_get(0).map_err(shape)?,
                    row.try_get(1).map_err(shape)?,
                    row.try_get(2).map_err(shape)?,
                ));
            }
            Ok(Arc::new(PartitionTopology(chunks)))
        };
        let Some(cache) = caches.and_then(|c| c.partitions.as_ref()) else {
            return discover().await.map(Some);
        };
        let key = PartitionCacheKey {
            where_clause: self.where_clause.clone(),
            descending: self.descending,
        };
        cache
            .topologies
            .get_or_try_init(key, discover)
            .await
            .map(Some)
    }

    /// The items of the search that add to `geometry`, in the search's order.
    pub(super) async fn items_with_chunks(
        &self,
        client: &mut tokio_postgres::Client,
        geometry: &Value,
        limits: SearchLimits,
        assets: &[String],
        grid: Option<SampleGrid>,
        topology: Option<&PartitionTopology>,
    ) -> Result<Outcome, PgStacError> {
        if selects_nothing(&limits) {
            return Ok(Outcome::Items(Vec::new()));
        }
        // As in `geometrysearch`: no coverage arithmetic for a point or a line, and
        // skipping covered items implies stopping when full.
        let area = polygons_from_geojson(geometry);
        let skip_covered = limits.skipcovered && area.is_some();
        let exit_when_full = (limits.exitwhenfull || skip_covered) && area.is_some();
        let cover = match &area {
            Some(area) if exit_when_full => match grid.and_then(|grid| Coverage::new(area, grid)) {
                Some(cover) => Some(cover),
                None => return Ok(Outcome::Aside(Aside::Area)),
            },
            _ => None,
        };
        let mut walk = Walk {
            assets,
            cover,
            skip_covered,
            items_limit: limits.items_limit as i64,
            scan_limit: limits.scan_limit as i64,
            time_limit: Duration::from_secs(limits.time_limit_secs.max(0) as u64),
            started: Instant::now(),
            kept: Vec::new(),
            pending: HashMap::new(),
            counter: 1,
            scanned: 1,
            queries: 0,
            in_queries: Duration::ZERO,
        };
        let geometry_text = geometry.to_string();
        let asset_keys: Vec<&str> = assets.iter().map(String::as_str).collect();

        // pgSTAC opens a cursor per chunk and stops reading when it has enough. Here the
        // chunks are read in runs of one, two, four and so on, each run one query over its
        // whole stretch of time: the rows come in the same order, a tile that fills early
        // costs one small query, and one that never fills costs a handful, not one per chunk.
        let mut runs = Runs {
            chunks: topology.map_or(UNBOUNDED, |t| &t.0),
            descending: self.descending,
            next: 0,
            span: 1,
        };
        let mut step = Step::On;
        // pgSTAC gives its first chunk the whole scan limit and every later one what its
        // counter, which starts at one, leaves of it: one fewer. A first run that opens
        // with a chunk no partition has rows in takes its rows from a later chunk.
        // That chunk is known empty only as of when the chunks were listed. If a row has
        // come to it since, pgSTAC gives it the whole limit; the difference shows only when the
        // walk reads as many rows as it was allowed, and then the reference path answers.
        let opens_empty = topology.is_some_and(PartitionTopology::opens_empty);
        let first_limit = walk.scan_limit - i64::from(opens_empty);
        if let Some((start, end)) = runs.next()
            && first_limit > 0
        {
            // Run page 1, continuation cursors, and deferred href loading inside a single
            // REPEATABLE READ READ ONLY transaction so concurrent deletes cannot shift
            // OFFSET or drop rows between queries.
            let tx = client
                .build_transaction()
                .isolation_level(tokio_postgres::IsolationLevel::RepeatableRead)
                .read_only(true)
                .start()
                .await?;
            let (page, offset, with_hrefs) = (FIRST_PAGE.min(first_limit), 0i64, true);
            let params: [(&(dyn ToSql + Sync), Type); 7] = [
                (&geometry_text, Type::TEXT),
                (&page, Type::INT8),
                (&asset_keys, Type::TEXT_ARRAY),
                (&offset, Type::INT8),
                (start, Type::TIMESTAMPTZ),
                (end, Type::TIMESTAMPTZ),
                (&with_hrefs, Type::BOOL),
            ];
            let asked = Instant::now();
            let rows = tx.query_typed(&self.sql, &params).await?;
            walk.in_queries += asked.elapsed();
            walk.queries += 1;
            step = walk.take(&rows)?;
            let more_in_run = rows.len() as i64 == page && page < first_limit;
            if matches!(step, Step::On) && (more_in_run || runs.more()) {
                // The rest is read as pgSTAC reads it, through cursors: a page at a time,
                // nothing run twice, and no more held in memory than a page.
                let query = (geometry_text.as_str(), asset_keys.as_slice());
                if more_in_run {
                    let rest = first_limit - page;
                    step = self
                        .read(&tx, &mut walk, query, (start, end), page, rest)
                        .await?;
                }
                while matches!(step, Step::On) {
                    // As pgSTAC limits each chunk's query: what the counter leaves of the scan limit.
                    let remaining = walk.scan_limit - walk.scanned;
                    let Some(run) = runs.next().filter(|_| remaining > 0) else {
                        break;
                    };
                    step = self.read(&tx, &mut walk, query, run, 0, remaining).await?;
                }
            }
            if !matches!(step, Step::Aside(_))
                && !(opens_empty && walk.scanned >= first_limit)
                && !walk.pending.is_empty()
            {
                let asked = Instant::now();
                let found = owed_hrefs(&tx, &mut walk.kept, &mut walk.pending, assets).await?;
                walk.in_queries += asked.elapsed();
                walk.queries += 1;
                if !found {
                    step = Step::Aside(Aside::Asset);
                }
            }
            tx.commit().await?;
        }
        if let Step::Aside(why) = step {
            return Ok(Outcome::Aside(why));
        }
        if opens_empty && walk.scanned >= first_limit {
            return Ok(Outcome::Aside(Aside::Limit));
        }
        tracing::debug!(
            queries = walk.queries,
            scanned = walk.scanned - 1,
            kept = walk.kept.len(),
            ms = walk.started.elapsed().as_secs_f64() * 1e3,
            query_ms = walk.in_queries.as_secs_f64() * 1e3,
            "lean pgSTAC lookup"
        );
        Ok(Outcome::Items(walk.kept))
    }

    /// Read one run through a cursor, from `offset`, up to `limit` rows.
    async fn read(
        &self,
        tx: &tokio_postgres::Transaction<'_>,
        walk: &mut Walk<'_>,
        (geometry, asset_keys): (&str, &[&str]),
        (start, end): (&Bound, &Bound),
        offset: i64,
        limit: i64,
    ) -> Result<Step, PgStacError> {
        let mut asked = Instant::now();
        // Prepared afresh each time, so Postgres plans it for these bounds and prunes to
        // their partitions instead of reusing a plan over all of them.
        let portal = tx
            .bind(
                self.sql.as_str(),
                &[&geometry, &limit, &asset_keys, &offset, start, end, &false],
            )
            .await?;
        walk.queries += 1;
        loop {
            let rows = tx.query_portal(&portal, MAX_PAGE).await?;
            walk.in_queries += asked.elapsed();
            match walk.take(&rows)? {
                Step::On => {}
                other => return Ok(other),
            }
            if rows.len() < MAX_PAGE as usize {
                return Ok(Step::On);
            }
            // pgSTAC looks at the clock only when it keeps a row. Looking between pages as
            // well bounds a walk that keeps nothing.
            if walk.started.elapsed() > walk.time_limit {
                return Ok(Step::Done);
            }
            asked = Instant::now();
        }
    }
}

/// Append primary-key tie-breakers (`collection`, `id`) when absent so `OFFSET`
/// pagination across `REPEATABLE READ` queries has a deterministic total order.
fn deterministic_orderby(orderby: &str) -> String {
    let mut out = orderby.trim().to_string();
    let has_term = |col: &str| {
        orderby.split(',').any(|term| {
            term.split_whitespace()
                .next()
                .is_some_and(|head| head.trim_matches('"').eq_ignore_ascii_case(col))
        })
    };
    if !has_term("collection") {
        out.push_str(", collection ASC");
    }
    if !has_term("id") {
        out.push_str(", id ASC");
    }
    out
}

/// The one "chunk" of a search that does not sort by time: its bounds are not used.
const UNBOUNDED: &[Chunk] = &[(
    Timestamp::Value(SystemTime::UNIX_EPOCH),
    Timestamp::Value(SystemTime::UNIX_EPOCH),
    true,
)];

/// The runs of a walk's chunks: one chunk with rows, then two, then four, each with the
/// empty chunks around it. An empty chunk costs a run nothing and is still read, so a row
/// that has arrived in one since the chunks were listed is not missed.
struct Runs<'a> {
    chunks: &'a [Chunk],
    /// The walk runs from the newest chunk to the oldest.
    descending: bool,
    next: usize,
    span: usize,
}

impl<'a> Runs<'a> {
    fn more(&self) -> bool {
        self.next < self.chunks.len()
    }

    /// The time bounds of the next run.
    fn next(&mut self) -> Option<(&'a Bound, &'a Bound)> {
        let chunks = self.chunks;
        let from = self.next;
        let mut with_rows = 0;
        while self.next < chunks.len() && (with_rows < self.span || !chunks[self.next].2) {
            with_rows += usize::from(chunks[self.next].2);
            self.next += 1;
        }
        self.span *= 2;
        // Chunks follow one another in time, so a run's bounds are its two ends'.
        let (first, last) = (chunks.get(from)?, &chunks[self.next - 1]);
        Some(if self.descending {
            (&last.0, &first.1)
        } else {
            (&first.0, &last.1)
        })
    }
}

/// What the rows read so far did to a walk.
enum Step {
    /// Read on.
    On,
    /// The walk is over: full, or at a limit.
    Done,
    Aside(Aside),
}

/// (table, collection, id) of each item awaiting hrefs, mapped to its position in `kept`.
type PendingHrefs = HashMap<(String, String, String), usize>;

/// The state of `geometrysearch`'s loop.
struct Walk<'a> {
    assets: &'a [String],
    cover: Option<Coverage>,
    skip_covered: bool,
    items_limit: i64,
    scan_limit: i64,
    time_limit: Duration,
    started: Instant,
    kept: Vec<MosaicItem>,
    pending: PendingHrefs,
    /// pgSTAC's counters, which start at one.
    counter: i64,
    scanned: i64,
    queries: u32,
    in_queries: Duration,
}

impl Walk<'_> {
    /// The body of `geometrysearch`'s loop, for each of `rows` in turn.
    fn take(&mut self, rows: &[tokio_postgres::Row]) -> Result<Step, PgStacError> {
        let shape = |e: tokio_postgres::Error| PgStacError::Shape(e.to_string());
        for row in rows {
            if let Some(cover) = &mut self.cover {
                let footprint: &[u8] = row.try_get(2).map_err(shape)?;
                let Some(polygons) = polygons_from_wkb(footprint) else {
                    return Ok(Step::Aside(Aside::Footprint));
                };
                if cover.add(&polygons) == 0 && self.skip_covered {
                    self.scanned += 1;
                    continue;
                }
            }
            let mut item = MosaicItem {
                id: row.try_get(0).map_err(shape)?,
                collection: Some(row.try_get(1).map_err(shape)?),
                bbox: None,
                assets: Default::default(),
                self_href: None,
            };
            match row
                .try_get::<_, Option<Vec<Option<String>>>>(3)
                .map_err(shape)?
            {
                Some(hrefs) => {
                    let self_href: Option<String> = row.try_get(5).map_err(shape)?;
                    if !set_hrefs(&mut item, self.assets, hrefs, self_href) {
                        return Ok(Step::Aside(Aside::Asset));
                    }
                }
                None if self.assets.is_empty() => {}
                None => {
                    let key = (
                        row.try_get(4).map_err(shape)?,
                        row.try_get(1).map_err(shape)?,
                        item.id.clone(),
                    );
                    if self.pending.insert(key, self.kept.len()).is_some() {
                        return Ok(Step::Aside(Aside::Asset));
                    }
                }
            }
            self.kept.push(item);
            if self.counter >= self.items_limit
                || self.scanned > self.scan_limit
                || self.started.elapsed() > self.time_limit
                || self.cover.as_ref().is_some_and(Coverage::is_full)
            {
                return Ok(Step::Done);
            }
            self.counter += 1;
            self.scanned += 1;
        }
        Ok(Step::On)
    }
}

/// Give `item` the hrefs of `assets` and preserve its `self` link when present so root-relative
/// and relative hrefs resolve against the item's origin and respect remote-asset SSRF policy.
/// Returns `false` when an asset is missing, a relative href has no valid `self_href` base,
/// or a non-absolute href is paired with a malformed remote `self_href`.
fn set_hrefs(
    item: &mut MosaicItem,
    assets: &[String],
    hrefs: Vec<Option<String>>,
    self_href: Option<String>,
) -> bool {
    if hrefs.len() != assets.len() {
        return false;
    }
    item.self_href = crate::parse_self_href(self_href.as_deref());
    let self_state = crate::classify_self_href(item.self_href.as_deref());
    for (key, href) in assets.iter().zip(hrefs) {
        let Some(href) = href else {
            return false;
        };
        if !crate::href_is_absolute(&href) {
            match self_state {
                crate::SelfHrefState::Valid(_) => {}
                crate::SelfHrefState::Absent => {
                    if !href.starts_with('/') || href.starts_with("//") {
                        return false;
                    }
                }
                crate::SelfHrefState::InvalidRemote(_) | crate::SelfHrefState::InvalidLocal => {
                    return false;
                }
            }
        }
        item.assets
            .insert(key.clone(), serde_json::json!({ "href": href }));
    }
    true
}

/// Read the hrefs of the items in `pending`, each from the table its row came from: one
/// statement, a primary-key lookup per table. `false` when an item is gone or lacks an asset.
async fn owed_hrefs(
    tx: &tokio_postgres::Transaction<'_>,
    kept: &mut [MosaicItem],
    pending: &mut PendingHrefs,
    assets: &[String],
) -> Result<bool, PgStacError> {
    let asset_keys: Vec<&str> = assets.iter().map(String::as_str).collect();
    // Table name to the ids wanted from it. The names are Postgres's own rendering of a
    // table (`tableoid::regclass`), quoted where they need to be.
    let mut tables: HashMap<&str, Vec<&str>> = HashMap::new();
    for (table, _, id) in pending.keys() {
        tables.entry(table).or_default().push(id);
    }
    let mut sql = String::new();
    let mut params: Vec<(&(dyn ToSql + Sync), Type)> = vec![(&asset_keys, Type::TEXT_ARRAY)];
    for (n, (table, ids)) in tables.iter().enumerate() {
        if n > 0 {
            sql.push_str(" UNION ALL ");
        }
        // `$3` in HREFS / SELF_HREF_WHEN_RELATIVE is the asset list; here it is the first parameter.
        let hrefs = HREFS.replace("$3", "$1");
        let self_href = SELF_HREF_WHEN_RELATIVE.replace("$3", "$1");
        sql.push_str(&format!(
            "SELECT tableoid::regclass::text, collection, id, {hrefs}, {self_href} FROM {table} WHERE id = ANY(${})",
            n + 2
        ));
        params.push((ids, Type::TEXT_ARRAY));
    }
    let rows = tx.query_typed(&sql, &params).await?;
    let shape = |e: tokio_postgres::Error| PgStacError::Shape(e.to_string());
    for row in &rows {
        let key = (
            row.try_get(0).map_err(shape)?,
            row.try_get(1).map_err(shape)?,
            row.try_get(2).map_err(shape)?,
        );
        let Some(at) = pending.remove(&key) else {
            continue;
        };
        let hrefs = row.try_get(3).map_err(shape)?;
        let self_href = row.try_get(4).map_err(shape)?;
        if !set_hrefs(&mut kept[at], assets, hrefs, self_href) {
            return Ok(false);
        }
    }
    Ok(pending.is_empty())
}

#[cfg(test)]
mod tests;
