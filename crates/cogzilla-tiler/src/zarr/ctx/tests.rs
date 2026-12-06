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
