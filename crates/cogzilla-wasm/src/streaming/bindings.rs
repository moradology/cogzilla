use super::{
    Sources, mesh, ranges,
    session::{Session, Tile},
};
use crate::WasmError;
use crate::browser_bindings::{
    ACTIVE_RENDERS, engine, serialize_to_js, to_abort_error, to_js_error,
};
use cogzilla_tiler::{CrsModel, OpenedCog};
use js_sys::{Object, Promise, Reflect, Uint8Array};
use std::sync::Arc;
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::future_to_promise;

fn invalid(e: impl ToString) -> JsValue {
    to_js_error(WasmError::bad_request(e.to_string()))
}
async fn open(url: &str) -> Result<Arc<OpenedCog>, JsValue> {
    Ok(engine().open_reader(url).await.map_err(to_js_error)?.cog)
}

/// Probe render-options JSON (default "{}"). Use auto_stretch:true to request
/// a global stretch. Supply rescale/rescale_rgb to avoid the histogram pass.
/// Pyramid metadata describes the primary URL. Probe extra URLs individually
/// for their own directories. TIFF compression, predictor and layout are tag numbers.
#[wasm_bindgen]
pub async fn probe_streaming_plan(
    url: String,
    options_json: Option<String>,
) -> Result<JsValue, JsValue> {
    let src = Sources::open(&engine(), &url, options_json.as_deref().unwrap_or("{}"))
        .await
        .map_err(to_js_error)?;
    let plan = serialize_to_js(&src.plan())?;
    // JSON serialization maps non-finite floats to null. Preserve the
    // distinction between an explicit NaN sentinel and an absent TIFF tag.
    if let Some(nd) = src.nodata(&src.cogs[0]).filter(|v| !v.is_finite()) {
        let ifds = js_sys::Array::from(&Reflect::get(&plan, &"ifds".into())?);
        for ifd in ifds.iter() {
            Reflect::set(&ifd, &"nodata".into(), &nd.into())?;
        }
    }
    Ok(plan)
}

/// Returns {data:[range,...],mask:range|null}. Each populated range has a
/// decimal-string offset (BigTIFF safe) and numeric byte_count. Null denotes
/// a sparse block or absent mask. Data is in TIFF plane order.
#[wasm_bindgen]
pub async fn streaming_tile_ranges(
    url: String,
    ifd_index: usize,
    tx: u32,
    ty: u32,
) -> Result<JsValue, JsValue> {
    let cog = open(&url).await?;
    let i = cog
        .index
        .ifds
        .get(ifd_index)
        .ok_or_else(|| invalid("invalid IFD index"))?;
    serialize_to_js(&ranges(i, tx, ty).map_err(invalid)?)
}

/// Row-major Float32Array of [mercator_x, mercator_y, u, v] vertices.
/// UVs span the actual unpadded tile. X may extend beyond [0,1] at the
/// antimeridian. grid_n defaults to 8 and is clamped to 1..=64.
#[wasm_bindgen]
pub async fn project_tile_mesh(
    url: String,
    ifd_index: usize,
    tx: u32,
    ty: u32,
    grid_n: Option<u32>,
) -> Result<Vec<f32>, JsValue> {
    let cog = open(&url).await?;
    if !cog.index.has_geo_transform() {
        return Err(invalid("missing affine or GCP transform"));
    }
    let crs = CrsModel::from_geo_keys(&cog.index.geo_keys).map_err(invalid)?;
    mesh(
        &crs,
        cog.index
            .ifds
            .get(ifd_index)
            .ok_or_else(|| invalid("invalid IFD index"))?,
        tx,
        ty,
        grid_n,
    )
    .map_err(invalid)
}

/// Register render_id synchronously, then open the tile session. Feed streams
/// in any arrival order. Number them by URL (primary then extra_urls), with
/// each URL's data ranges first and its internal mask last. Unselected separate
/// planes may be skipped and retain their indices. Interleave large streams to
/// stay within the session's row skew budget. Sparse selected tiles
/// require fallback. Free the session when abandoning an unfinished tile.
#[wasm_bindgen(unchecked_return_type = "Promise<StreamingTileSession>")]
pub fn create_streaming_tile_session(
    url: String,
    ifd_index: usize,
    tx: u32,
    ty: u32,
    options_json: Option<String>,
    render_id: Option<u32>,
) -> Promise {
    let guard = render_id
        .map(|id| ACTIVE_RENDERS.with(|r| r.register(id)))
        .transpose();
    future_to_promise(async move {
        let guard = guard.map_err(|()| invalid("render ID already active"))?;
        let setup = async {
            let src = Sources::open(&engine(), &url, options_json.as_deref().unwrap_or("{}"))
                .await
                .map_err(to_js_error)?;
            Tile::new(&src, ifd_index, tx, ty).map_err(invalid)
        };
        let tile = match &guard {
            Some(g) => g.run(setup, to_abort_error).await?,
            None => setup.await?,
        };
        Ok(StreamingTileSession(Session::new(tile, guard)).into())
    })
}

#[wasm_bindgen(typescript_custom_section)]
const ROW_BATCH: &str = "export interface StreamingRowBatch { start_row: number; row_count: number; width: number; rgba: Uint8Array; }";

/// Stateful tile decoder. Each call returns {start_row,row_count,width,rgba}.
/// rgba owns a transferable JS ArrayBuffer independent of Wasm memory.
#[wasm_bindgen]
pub struct StreamingTileSession(Session);

impl StreamingTileSession {
    fn advance(&mut self, input: Option<(usize, &[u8], bool)>) -> Result<JsValue, JsValue> {
        let cancelled = self.0.cancelled();
        let b = self.0.advance(input).map_err(|e| {
            if cancelled {
                to_abort_error()
            } else {
                invalid(e)
            }
        })?;
        let obj = Object::new();
        Reflect::set(&obj, &"start_row".into(), &(b.start_row as u32).into())?;
        Reflect::set(&obj, &"row_count".into(), &(b.rows as u32).into())?;
        Reflect::set(&obj, &"width".into(), &(self.0.width as u32).into())?;
        Reflect::set(&obj, &"rgba".into(), &Uint8Array::from(b.rgba.as_slice()))?;
        Ok(obj.into())
    }
}

#[wasm_bindgen]
impl StreamingTileSession {
    #[wasm_bindgen(unchecked_return_type = "StreamingRowBatch")]
    pub fn push_compressed(&mut self, stream_idx: usize, chunk: &[u8]) -> Result<JsValue, JsValue> {
        self.advance(Some((stream_idx, chunk, false)))
    }
    /// Input is decompressed but still predictor-encoded. Use one input
    /// method throughout the lifetime of each stream.
    #[wasm_bindgen(unchecked_return_type = "StreamingRowBatch")]
    pub fn push_raw_decompressed(
        &mut self,
        stream_idx: usize,
        chunk: &[u8],
    ) -> Result<JsValue, JsValue> {
        self.advance(Some((stream_idx, chunk, true)))
    }
    #[wasm_bindgen(unchecked_return_type = "StreamingRowBatch")]
    pub fn finish(&mut self) -> Result<JsValue, JsValue> {
        self.advance(None)
    }
}
