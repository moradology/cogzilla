use super::*;
use cogzilla_zarr::BoxFuture;

struct NonCopyStore;
impl ZarrStore for NonCopyStore {
    fn get<'a>(&'a self, _key: &'a str) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        Box::pin(async { Ok(None) })
    }
}

#[test]
fn ctx_types_are_copy_without_store_copy() {
    const fn assert_copy<T: Copy>() {}
    assert_copy::<ZarrVarCtx<'_, NonCopyStore>>();
    assert_copy::<ZarrExecCtx<'_, NonCopyStore>>();
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[tokio::test]
async fn cancellation_after_first_chunk_fetch_releases_window_lease() {
    use cogzilla_raster::work::CancelTrigger;
    use std::sync::{Arc, Mutex};

    struct CancelOnFetch(Mutex<Option<CancelTrigger>>);
    impl ZarrStore for CancelOnFetch {
        fn get<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
            Box::pin(async move {
                assert_eq!(key, "v/0.0", "only the first chunk batch should be fetched");
                drop(self.0.lock().unwrap().take().unwrap());
                Ok(Some(Vec::new())) // Decoding this truncated chunk would fail.
            })
        }
    }

    let trigger = CancelTrigger::default();
    let probe = trigger.probe();
    let store = CancelOnFetch(Mutex::new(Some(trigger)));
    let meta = cogzilla_zarr::ArrayMeta::from_v2(
        br#"{"zarr_format":2,"shape":[1,2],"chunks":[1,1],"dtype":"|u1","compressor":null,"filters":null,"fill_value":null,"order":"C"}"#,
        None,
    ).unwrap();
    let var = SelectedVariable {
        name: "v".into(),
        store_prefix: "v".into(),
        dims: cogzilla_zarr::arrange_dims(&meta).unwrap(),
        meta: &meta,
        valid_min: None,
        valid_max: None,
    };
    let budget = Arc::new(cogzilla_raster::WorkingMemoryBudget::new(8));
    let caches = ZarrCaches::new().with_working_mem(budget.clone());
    let ctx = ZarrVarCtx::new(&store, &caches, &var);
    let result = crate::work::cancellation::worker(
        probe,
        ctx.read_window(
            &ZarrBandSelection::Single(vec![]),
            (0, 0, 2, 1),
            1,
            &ZarrCaps::default(),
            None,
            false,
            None,
        ),
    )
    .await;
    assert!(matches!(
        result,
        Err(ZarrError::Work(cogzilla_raster::WorkError::Cancelled))
    ));
    assert_eq!(budget.peak_bytes(), 8);
    assert_eq!(budget.live_bytes(), 0);
}
