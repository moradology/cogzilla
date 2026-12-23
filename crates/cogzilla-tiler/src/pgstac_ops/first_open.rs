//! Shared check that a numeric `First` mosaic opens only the scenes its coverage needs.

use std::future::Future;

use cogzilla_io::MemoryByteStore;
use cogzilla_raster::SampleType;

use crate::error::TilerError;
use crate::mosaic::loader::gated_store::{GateMode, GatedStore};
use crate::test_support::{make_typed_cog_fn, parse_npy};

const FULL: &str = "mem://first/full.tif";
const HOLE: &str = "mem://first/hole.tif";
const WIDE: &str = "mem://first/wide.tif";
const REAR: &str = "mem://first/rear.tif";

/// `dim x dim` scenes over `bbox`: covered `u8`, `u8` with a nodata right half, `i32` past
/// `2^24`, and `f64`.
pub(super) fn first_open_store(bbox: [f64; 4], epsg: u16, dim: u32) -> MemoryByteStore {
    let mem = MemoryByteStore::new();
    let add = |uri, kind, nodata, left: f64, right: f64| {
        let value = |_, x, _| if x < dim / 2 { left } else { right };
        let cog = make_typed_cog_fn(1, dim, dim, bbox, epsg, kind, nodata, value);
        mem.insert(uri, cog);
    };
    add(FULL, SampleType::Uint8, None, 7.0, 7.0);
    add(HOLE, SampleType::Uint8, Some(0.0), 7.0, 0.0);
    add(WIDE, SampleType::Int32, None, 16_777_217.0, 16_777_217.0);
    add(REAR, SampleType::Float64, None, 1.25, 1.25);
    mem
}

/// One front scene, with the output dtype, right-half value and opens it leads to.
pub(super) struct FirstOpenCase {
    front: &'static str,
    descr: &'static str,
    filled_right: i32,
    expected_opens: &'static [&'static str],
}

pub(super) const FIRST_OPEN_CASES: [FirstOpenCase; 2] = [
    FirstOpenCase {
        front: FULL,
        descr: "|u1",
        filled_right: 7,
        expected_opens: &[FULL],
    },
    FirstOpenCase {
        front: HOLE,
        descr: "<i4",
        filled_right: 16_777_217,
        expected_opens: &[HOLE, WIDE],
    },
];

impl FirstOpenCase {
    pub(super) fn scenes(&self) -> Vec<Vec<String>> {
        [self.front, WIDE, REAR]
            .map(|href| vec![href.to_owned()])
            .into()
    }

    /// `mem` with reads of the front scene held until released.
    pub(super) fn gated(&self, mem: &MemoryByteStore) -> GatedStore {
        GatedStore::new(mem.clone(), GateMode::Exact(self.front.into()), None)
    }

    /// Drive an `.npy` `render` over `store`, checking the opens before and after the front scene
    /// is released and the samples at pixels 0 and `right`.
    pub(super) async fn check<T>(
        &self,
        render: impl Future<Output = Result<(bytes::Bytes, T), TilerError>>,
        store: &GatedStore,
        right: usize,
    ) {
        tokio::pin!(render);
        tokio::select! {
            biased;
            _ = &mut render => panic!("front scene must wait for release"),
            _ = std::future::ready(()) => {}
        }
        tokio::task::yield_now().await;
        assert_eq!(*store.opened.lock().unwrap(), [self.front]);
        store.release();

        let (npy, _) = render.await.unwrap();
        let (header, data) = parse_npy(&npy);
        assert!(header.contains(self.descr), "{header}");
        let sample = |i: usize| {
            if self.descr == "|u1" {
                i32::from(data[i])
            } else {
                i32::from_le_bytes(data[i * 4..][..4].try_into().unwrap())
            }
        };
        assert_eq!((sample(0), sample(right)), (7, self.filled_right));
        let mut opened = store.opened.lock().unwrap().clone();
        opened.dedup();
        assert_eq!(opened, self.expected_opens);
    }
}
