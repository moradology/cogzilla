//! Measure tile reads after opening metadata. The control issues independent concurrent
//! ranges from the same shard. Both paths share fixture bytes, reader, and cache policy.
use super::*;
use cogzilla_io::{
    ByteStore, IoError, MemoryByteStore, RangeResponse, RemoteValidator, TileByteReq,
};
use cogzilla_tiler::CogBlockStore;
use cogzilla_zarr::fixture::ZarrFixtureBuilder;
use futures_util::{StreamExt, TryStreamExt, stream};
use serde_json::json;

#[derive(Clone)]
struct Origin {
    objects: MemoryByteStore,
    size_probes: Arc<AtomicU64>,
    independent: bool,
}
impl CogBlockStore for Origin {}
impl ByteStore for Origin {
    async fn get_size(&self, uri: &str) -> Result<Option<u64>, IoError> {
        self.size_probes.fetch_add(1, Ordering::Relaxed);
        self.objects.get_size(uri).await
    }
    async fn get_range(&self, uri: &str, offset: u64, len: u64) -> Result<RangeResponse, IoError> {
        self.objects.get_range(uri, offset, len).await
    }
    async fn get_suffix(&self, uri: &str, len: u64) -> Result<Option<RangeResponse>, IoError> {
        self.objects.get_suffix(uri, len).await
    }
    async fn get_bytes_capped(&self, uri: &str, max: usize) -> Result<Bytes, IoError> {
        self.objects.get_bytes_capped(uri, max).await
    }
    fn store_id(&self) -> u64 {
        self.objects.store_id()
    }
    async fn get_ranges_validated(
        &self,
        uri: &str,
        reqs: &[TileByteReq],
        limit: usize,
        validator: Option<&RemoteValidator>,
    ) -> Result<Vec<Bytes>, IoError> {
        if !self.independent {
            return self
                .objects
                .get_ranges_validated(uri, reqs, limit, validator)
                .await;
        }
        stream::iter(reqs.iter().copied().map(|r: TileByteReq| async move {
            Ok(self
                .get_range_validated(uri, r.offset, u64::from(r.len), validator)
                .await?
                .bytes)
        }))
        .buffered(limit.max(1))
        .try_collect()
        .await
    }
}

pub(super) fn fixture_files(sharded: bool) -> Vec<(String, Vec<u8>)> {
    const N: usize = 512;
    const C: usize = 64;
    let coords = |span: f64| {
        (0..N)
            .map(|i| (i as f64 + 0.5) * span / N as f64)
            .collect::<Vec<_>>()
    };
    let mut lat = coords(fixtures::BOUNDS[3]);
    lat.reverse();
    let mut b = ZarrFixtureBuilder::v3()
        .consolidated(true)
        .lat_lon_f64(&lat, &coords(90.));
    let bytes = json!({"name":"bytes","configuration":{"endian":"little"}});
    let codec = if sharded {
        json!({"name":"sharding_indexed","configuration":{"chunk_shape":[C,C],"codecs":[bytes],"index_codecs":[bytes],"index_location":"end"}})
    } else {
        bytes
    };
    let grid = if sharded { N } else { C };
    b=b.meta_file("elev/zarr.json",json!({"zarr_format":3,"node_type":"array","shape":[N,N],"dimension_names":["y","x"],"data_type":"float32","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[grid,grid]}},"chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},"fill_value":"NaN","codecs":[codec],"attributes":{}}));
    let mut shard = Vec::new();
    let mut index = Vec::new();
    for y in 0..N / C {
        for x in 0..N / C {
            let chunk: Vec<u8> = (0..C * C)
                .flat_map(|i| (((y * C + i / C + x * C + i % C) % 251) as f32).to_le_bytes())
                .collect();
            if sharded {
                index.extend_from_slice(&(shard.len() as u64).to_le_bytes());
                index.extend_from_slice(&(chunk.len() as u64).to_le_bytes());
                shard.extend(chunk);
            } else {
                b = b.chunk("elev", &[y, x], chunk);
            }
        }
    }
    if sharded {
        shard.extend(index);
        b = b.chunk("elev", &[0, 0], shard);
    }
    b.build_files()
}

fn origin(sharded: bool, independent: bool) -> Origin {
    let objects = MemoryByteStore::new();
    for (key, data) in fixture_files(sharded) {
        objects.insert(format!("mem://bench.zarr/{key}"), data);
    }
    Origin {
        objects,
        size_probes: Default::default(),
        independent,
    }
}

pub async fn run(args: &Args, metrics: &mut metrics::Metrics) {
    let req = fixtures::tile(fixtures::TILE, 256, ResampleMode::Nearest);
    let geobox = req.geobox();
    let stores = [
        origin(false, false),
        origin(true, true),
        origin(true, false),
    ];
    let labels = ["chunks", "shard-concurrent-control", "shard-coalesced"];
    let mut samples = vec![Vec::new(); 6];
    let mut open_render_times = [const { Vec::new() }; 3];
    let mut counters = [None; 6];
    let mut reference = None;
    let passes = if args.deterministic_only { 2 } else { 10 };
    for i in metrics::balanced(6).cycle().take(6 * passes) {
        let store = &stores[i / 2];
        let ctx = TilerContext::new(store.clone(), 8 << 20);
        let open_start = Instant::now();
        let reader = ctx
            .open_zarr(
                "mem://bench.zarr",
                Some("elev"),
                None,
                &ZarrOpenOpts::default_pinned(),
            )
            .await
            .unwrap();
        let open_us = fixtures::elapsed_us(open_start);
        if i % 2 == 1 {
            reader.render(&geobox, &req.plan).await.unwrap();
        }
        store.objects.reset_counters();
        store.size_probes.store(0, Ordering::Relaxed);
        let start = Instant::now();
        let out = reader.render(&geobox, &req.plan).await.unwrap();
        let render_us = fixtures::elapsed_us(start);
        samples[i].push(render_us);
        if i % 2 == 0 {
            open_render_times[i / 2].push(open_us + render_us);
        }
        assert_eq!(
            reference.get_or_insert_with(|| out.bytes.clone()),
            &out.bytes
        );
        let values = (
            store.objects.requests() - store.size_probes.load(Ordering::Relaxed),
            store.objects.bytes_read(),
        );
        if i % 2 == 0 {
            assert!(values.0 > 0 && values.1 >= 512 * 512 * 4);
        }
        assert_eq!(
            *counters[i].get_or_insert(values),
            values,
            "nonrepeatable origin counters"
        );
    }
    assert!(
        counters[2].unwrap().0 > 1,
        "shard control must exercise separate payload reads"
    );
    if !args.deterministic_only {
        for (label, times) in labels.iter().zip(open_render_times) {
            metrics.time(&format!("BM-15-{label}-cold-open-render"), times);
        }
    }
    for (i, sample) in samples.into_iter().enumerate() {
        let state = if i % 2 == 0 { "cold" } else { "warm" };
        let id = format!("BM-15-{}-{state}", labels[i / 2]);
        let (gets, bytes) = counters[i].unwrap();
        metrics.add(&id, "origin_gets", gets as f64, "requests", true);
        metrics.add(&id, "origin_bytes", bytes as f64, "bytes", true);
        if !args.deterministic_only {
            metrics.time(&id, sample);
        }
    }
}
