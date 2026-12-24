//! `/zarr` vector-field algorithms over two variables (`variables=u,v` or
//! `variables=u&variables=v`): both are read on the same padded output grid with the request's
//! `sel=` and handed to the shared vector-field pipeline.

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_tiler::{CrsModel, GeoBox, TilerError, VectorAlgorithm, ZarrError};
use futures_util::future::try_join;

use super::query::{
    ZarrQuery, open_zarr_reader_for_tile, parse_output_format, zarr_render_spec_from_query,
};
use crate::engine::TileEngine;
use crate::http::vector_field::{check_output, finish_vector_field, vector_options};

pub(super) fn invalid(detail: impl Into<String>) -> ZarrError {
    ZarrError::InvalidSelection {
        detail: detail.into(),
    }
}

/// The vector-field algorithm and its `(U, V)` variable names, if the request asks for one.
pub(super) fn vector_request(
    q: &ZarrQuery,
) -> Result<Option<(VectorAlgorithm, [String; 2])>, ZarrError> {
    let alg = q
        .common
        .algorithm
        .as_deref()
        .and_then(cogzilla_tiler::vector_field_algorithm);
    if alg.is_some() || !q.zp.variables.is_empty() {
        // The components are read as plain planes: an expression would apply to one at a time
        // (or, pointwise, not at all), and a second `bidx` would silently read the first.
        if q.common.expr_raw.is_some() {
            return Err(invalid(
                "expression is not supported with vector-field algorithms: they read the (U, V) variables themselves",
            ));
        }
        if q.zp.bidx.len() > 1 {
            return Err(invalid(
                "vector-field algorithms read one bidx slice for both (U, V) variables; pass at most one bidx",
            ));
        }
    }
    match (alg, q.zp.variables.as_slice()) {
        (None, []) => Ok(None),
        (Some(_), [_, _]) if q.zp.variable.is_some() => {
            Err(invalid("pass either variable= or variables=, not both"))
        }
        (Some(alg), [u, v]) => Ok(Some((alg, [u.clone(), v.clone()]))),
        (Some(alg), vars) => Err(invalid(format!(
            "algorithm '{alg}' reads two (U, V) variables: pass variables=u,v (got {})",
            vars.len()
        ))),
        (None, _) => Err(invalid(
            "variables= names the two (U, V) variables of a vector-field algorithm (divergence, vorticity, shear_strain, wind_png, wind_barbs, or quiver)",
        )),
    }
}

/// Render `alg` over `bounds` in `dst_crs` at `out_w × out_h`, returning the body, its content
/// type, and a revision token of both variables for ETags.
#[allow(clippy::too_many_arguments)]
pub(super) async fn render_vector_rect(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
    alg: VectorAlgorithm,
    vars: &[String; 2],
    dst_crs: &CrsModel,
    dst_is_crs84: bool,
    bounds: [f64; 4],
    (out_w, out_h): (u32, u32),
    ext: Option<&str>,
) -> Result<(Bytes, &'static str, String), TilerError> {
    let (fmt, ct) = parse_output_format(ext, q)?;
    check_output(alg, fmt, ct)?;
    let opts = vector_options(alg, &q.common)?;
    let halo = opts.halo();
    let (rx, ry) = (
        (bounds[2] - bounds[0]) / f64::from(out_w),
        (bounds[3] - bounds[1]) / f64::from(out_h),
    );
    let (hx, hy) = (halo as f64 * rx, halo as f64 * ry);
    let padded = [
        bounds[0] - hx,
        bounds[1] - hy,
        bounds[2] + hx,
        bounds[3] + hy,
    ];
    let (w, h) = (out_w + 2 * halo as u32, out_h + 2 * halo as u32);

    // Each variable renders as a plain scalar plane; the algorithm runs on the pair afterwards.
    let mut plain = q.clone();
    plain.common.algorithm = None;
    plain.zp.variables.clear();
    let spec = zarr_render_spec_from_query(&plain)?;
    let mut render_opts = plain.to_render_opts();
    let [qu, qv] = vars.clone().map(|name| {
        let mut q = plain.clone();
        q.zp.variable = Some(name);
        q
    });
    // Open and render both components concurrently: their metadata and chunk fetches overlap.
    let (ru, rv) = try_join(
        open_zarr_reader_for_tile(engine, &qu, dst_crs, padded, w.max(h)),
        open_zarr_reader_for_tile(engine, &qv, dst_crs, padded, w.max(h)),
    )
    .await?;
    // Compare what each reader actually selected (a multiscale level's arrays, not the names
    // looked up again in the query group) and the resolved projections, parameters included.
    cogzilla_tiler::check_vector_pair(
        &ru.asset.selected_variable(),
        &rv.asset.selected_variable(),
    )?;
    let (gu, gv) = (&ru.asset.geo, &rv.asset.geo);
    if (
        gu.width,
        gu.height,
        gu.bounds,
        gu.lon_wrap_shift,
        &gu.crs.model,
    ) != (
        gv.width,
        gv.height,
        gv.bounds,
        gv.lon_wrap_shift,
        &gv.crs.model,
    ) {
        return Err(invalid(format!(
            "variables '{}' and '{}' are not on the same grid or CRS",
            vars[0], vars[1]
        ))
        .into());
    }
    render_opts.resample = q.resample_for(&gu.crs.model, dst_crs, dst_is_crs84).0;
    let ((mut u, _, _), (mut v, _, _)) = try_join(
        ru.render_scalar_plane(dst_crs, padded, w, h, &render_opts, spec.clone(), None),
        rv.render_scalar_plane(dst_crs, padded, w, h, &render_opts, spec, None),
    )
    .await?;
    let grid =
        GeoBox::from_bbox(padded, dst_crs.clone(), w, h).map_err(|e| invalid(e.to_string()))?;
    let (body, ct) = finish_vector_field(
        &mut u,
        &mut v,
        &grid,
        halo,
        &gu.crs.model,
        &q.common,
        &opts,
        fmt,
    )?;
    let token = format!(
        "{}|{}",
        ru.asset.revision.stable_etag_token(),
        rv.asset.revision.stable_etag_token()
    );
    Ok((body, ct, token))
}
