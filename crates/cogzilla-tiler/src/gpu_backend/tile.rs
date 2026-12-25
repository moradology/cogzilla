//! Fixed-size XYZ tile GPU rendering entrypoints.

use crate::ExprProgram;
use bytes::Bytes;
use cogzilla_kernel::{
    BandSource, LuptonParams, OutputFormat, ResampleMode, RgbStyle, SingleBandStyle, SpectralExpr,
};
use cogzilla_proj::CoordPlan;

use super::*;

impl GpuBackend {
    /// Attempt GPU-accelerated SAR speckle tile rendering (non-blocking async coalesced).
    pub async fn try_render_speckle<const N: usize>(
        &self,
        source_id: CogMultiBandSourceId<'_>,
        plan: &CoordPlan<N>,
        srcs: &[BandSource<'_>],
        spec: &SpeckleTileSpec<'_>,
    ) -> Option<Bytes> {
        self.resolve_eligible(GpuEligibility::bands(srcs.len()))?;
        if srcs.iter().all(|s| s.all_nodata()) {
            return None;
        }
        let cache_key = if source_id.cog_id != 0 {
            Self::multiband_key(
                source_id.cog_id,
                source_id.ifd_idx,
                DecodeMask::Apply,
                source_id.bands_1based,
                srcs,
            )
        } else {
            None
        };
        let coords = BboxCoordSource::from_coord_plan(plan, spec.single_style.resample);
        let speckle = SpeckleFilterSpec {
            algorithm: spec.algorithm,
            post: spec.post,
        };
        let out_ch = Self::speckle_out_channels(srcs.len(), speckle.post);
        let ticket = self.admit()?;
        let active = ticket.active();

        if spec.single_style.format == OutputFormat::RawF32 {
            let (job, _, _) = self.prepare_bbox_speckle_f32(
                cache_key,
                coords,
                srcs,
                speckle,
                spec.single_style.resample,
                active,
            )?;
            return self.submit_coalesced_async(job).await.map(Bytes::from);
        }
        if out_ch == 1 {
            let out = StyledOutput::for_tile(spec.single_style);
            let (job, out_kind, dst_w, dst_h) =
                self.prepare_bbox_speckle_lut(cache_key, coords, srcs, speckle, out, active)?;
            return self
                .submit_styled_async(job, out_kind, (dst_w, dst_h), out)
                .await;
        }
        if out_ch == 3 {
            let fallback = RgbStyle {
                rescale_min: [spec.single_style.rescale_min; 3],
                rescale_max: [spec.single_style.rescale_max; 3],
                resample: spec.single_style.resample,
                format: spec.single_style.format,
            };
            let style = spec.rgb_style.unwrap_or(&fallback);
            let (job, dst_w, dst_h) = self.prepare_bbox_speckle_rgb(
                cache_key,
                coords,
                srcs,
                speckle,
                RgbRenderOpts {
                    style,
                    lupton: None,
                    color_formula: None,
                },
                active,
            )?;
            return self
                .submit_rgba_async(job, dst_w, dst_h, style.format, true)
                .await;
        }
        None
    }

    /// Attempt GPU-accelerated single-band tile rendering with an explicit [`SlabKey`].
    pub(crate) async fn try_render_single_band_with_key<const N: usize>(
        &self,
        cache_key: Option<SlabCacheKey>,
        plan: &CoordPlan<N>,
        src: &BandSource<'_>,
        style: &SingleBandStyle,
    ) -> Option<Bytes> {
        let coords = BboxCoordSource::from_coord_plan(plan, style.resample);
        let ticket = self.admit()?;
        let active = ticket.active();
        let out = StyledOutput::for_tile(style);
        let (job, out_kind, dst_w, dst_h) =
            self.prepare_bbox_single_band(cache_key, coords, src, out, active)?;
        self.submit_styled_async(job, out_kind, (dst_w, dst_h), out)
            .await
    }

    /// Attempt GPU-accelerated raw float32 tile rendering with an explicit [`SlabKey`]
    /// (non-blocking async coalesced, #3356).
    pub(crate) async fn try_render_single_band_f32_with_key<const N: usize>(
        &self,
        cache_key: Option<SlabCacheKey>,
        plan: &CoordPlan<N>,
        src: &BandSource<'_>,
        resample: ResampleMode,
    ) -> Option<Bytes> {
        let coords = BboxCoordSource::from_coord_plan(plan, resample);
        let ticket = self.admit()?;
        let active = ticket.active();
        let job = self.prepare_bbox_single_band_f32(cache_key, coords, src, resample, active)?;
        self.submit_coalesced_async(job).await.map(Bytes::from)
    }

    /// Attempt GPU-accelerated single-band tile rendering (non-blocking async coalesced).
    pub async fn try_render_single_band<const N: usize>(
        &self,
        source_id: CogBandSourceId,
        plan: &CoordPlan<N>,
        src: &BandSource<'_>,
        style: &SingleBandStyle,
    ) -> Option<Bytes> {
        let cache_key = Self::cog_slab_key(
            source_id.cog_id,
            source_id.ifd_idx,
            DecodeMask::Apply,
            source_id.band0,
            src,
        );
        self.try_render_single_band_with_key(cache_key, plan, src, style)
            .await
    }

    async fn try_render_dem_input<const N: usize>(
        &self,
        input: super::dem_terrain::DemInput<'_>,
        plan: &CoordPlan<N>,
        dem: DemTileParams,
        style: &SingleBandStyle,
    ) -> Option<Bytes> {
        let coords = BboxCoordSource::from_coord_plan(plan, style.resample);
        let ticket = self.admit()?;
        let active = ticket.active();
        let styled = StyledOutput::for_tile(style);
        let (job, out_kind, dst_w, dst_h) = self.prepare_bbox_dem_input(
            input,
            coords,
            dem,
            StyledDemOutput {
                styled,
                color_formula: None,
            },
            active,
        )?;
        self.submit_styled_async(job, out_kind, (dst_w, dst_h), styled)
            .await
    }

    /// Attempt GPU-accelerated DEM Horn 3×3 tile rendering (non-blocking async coalesced).
    /// Pass `source_id = None` for derived planes (e.g. band-math outputs) that have no
    /// `(cog_id, ifd_idx, band0)` slab-cache identity.
    pub async fn try_render_dem<const N: usize>(
        &self,
        source_id: Option<CogBandSourceId>,
        plan: &CoordPlan<N>,
        src: &BandSource<'_>,
        dem: DemTileParams,
        style: &SingleBandStyle,
    ) -> Option<Bytes> {
        let cache_key = source_id.and_then(|id| {
            Self::cog_slab_key(id.cog_id, id.ifd_idx, DecodeMask::Apply, id.band0, src)
        });
        self.try_render_dem_input(
            super::dem_terrain::DemInput::Single { cache_key, src },
            plan,
            dem,
            style,
        )
        .await
    }

    /// Attempt GPU-accelerated VRAM-only `ExprVM -> DEM` tile rendering (non-blocking async coalesced).
    pub(crate) async fn try_render_dem_from_expr<const N: usize>(
        &self,
        cache_key: Option<MultiBandCacheKey>,
        plan: &CoordPlan<N>,
        srcs: &[BandSource<'_>],
        prog: &ExprProgram,
        dem: DemTileParams,
        style: &SingleBandStyle,
    ) -> Option<Bytes> {
        self.try_render_dem_input(
            super::dem_terrain::DemInput::Expr(ExprBands {
                cache_key,
                srcs,
                prog,
            }),
            plan,
            dem,
            style,
        )
        .await
    }

    async fn try_render_terrain_input<const N: usize>(
        &self,
        input: super::dem_terrain::DemInput<'_>,
        plan: &CoordPlan<N>,
        terrain: TerrainOutputParams,
    ) -> Option<Bytes> {
        let coords = BboxCoordSource::from_coord_plan(plan, terrain.resample);
        let ticket = self.admit()?;
        let active = ticket.active();
        let (job, dst_w, dst_h) =
            self.prepare_bbox_terrain_input(input, coords, terrain, active)?;
        self.submit_rgba_async(job, dst_w, dst_h, terrain.format, true)
            .await
    }

    /// Attempt GPU-accelerated `Terrarium` / `TerrainRgb` / `Contours` tile rendering (non-blocking async coalesced).
    /// Pass `source_id = None` for derived planes (e.g. band-math outputs) that have no
    /// `(cog_id, ifd_idx, band0)` slab-cache identity.
    pub async fn try_render_terrain<const N: usize>(
        &self,
        source_id: Option<CogBandSourceId>,
        plan: &CoordPlan<N>,
        src: &BandSource<'_>,
        terrain: TerrainOutputParams,
    ) -> Option<Bytes> {
        let cache_key = source_id.and_then(|id| {
            Self::cog_slab_key(id.cog_id, id.ifd_idx, DecodeMask::Apply, id.band0, src)
        });
        self.try_render_terrain_input(
            super::dem_terrain::DemInput::Single { cache_key, src },
            plan,
            terrain,
        )
        .await
    }

    /// Attempt GPU-accelerated VRAM-only `ExprVM -> Terrain` tile rendering (non-blocking async coalesced).
    pub(crate) async fn try_render_terrain_from_expr<const N: usize>(
        &self,
        cache_key: Option<MultiBandCacheKey>,
        plan: &CoordPlan<N>,
        srcs: &[BandSource<'_>],
        prog: &ExprProgram,
        terrain: TerrainOutputParams,
    ) -> Option<Bytes> {
        self.try_render_terrain_input(
            super::dem_terrain::DemInput::Expr(ExprBands {
                cache_key,
                srcs,
                prog,
            }),
            plan,
            terrain,
        )
        .await
    }

    pub async fn try_render_spectral<const N: usize>(
        &self,
        source_id: CogMultiBandSourceId<'_>,
        plan: &CoordPlan<N>,
        srcs: &[BandSource<'_>],
        expr: SpectralExpr,
        style: &SingleBandStyle,
    ) -> Option<Bytes> {
        let instrs = Self::compile_spectral_to_gpu(expr)?;
        let coords = BboxCoordSource::from_coord_plan(plan, style.resample);
        let cache_key = Self::multiband_key(
            source_id.cog_id,
            source_id.ifd_idx,
            DecodeMask::Apply,
            source_id.bands_1based,
            srcs,
        );
        let ticket = self.admit()?;
        let active = ticket.active();
        let out = StyledOutput::for_tile(style);
        let (job, out_kind, dst_w, dst_h) =
            self.prepare_bbox_instrs(cache_key, coords, srcs, &instrs, out, active)?;
        self.submit_styled_async(job, out_kind, (dst_w, dst_h), out)
            .await
    }

    /// Attempt GPU-accelerated multi-band `ExprProgram` tile rendering (non-blocking async coalesced).
    pub async fn try_render_expr<const N: usize>(
        &self,
        cog_id: u64,
        ifd_idx: usize,
        plan: &CoordPlan<N>,
        srcs: &[BandSource<'_>],
        prog: &ExprProgram,
        style: &SingleBandStyle,
    ) -> Option<Bytes> {
        let instrs = self.resolve_eligible(GpuEligibility::expr(prog))?;
        let coords = BboxCoordSource::from_coord_plan(plan, style.resample);
        let cache_key =
            Self::multiband_key(cog_id, ifd_idx, DecodeMask::Apply, &prog.used_bands, srcs);
        let ticket = self.admit()?;
        let active = ticket.active();
        let out = StyledOutput::for_tile(style);
        let (job, out_kind, dst_w, dst_h) =
            self.prepare_bbox_instrs(cache_key, coords, srcs, &instrs, out, active)?;
        self.submit_styled_async(job, out_kind, (dst_w, dst_h), out)
            .await
    }

    /// Attempt GPU-accelerated 3-band RGB tile rendering (non-blocking async coalesced).
    pub async fn try_render_rgb<const N: usize>(
        &self,
        cog_id: u64,
        ifd_idx: usize,
        bands_1based: [u16; 3],
        plan: &CoordPlan<N>,
        srcs: &[BandSource<'_>; 3],
        style: &RgbStyle,
    ) -> Option<Bytes> {
        let coords = BboxCoordSource::from_coord_plan(plan, style.resample);
        let cache_key =
            Self::multiband_key(cog_id, ifd_idx, DecodeMask::Apply, &bands_1based, srcs);
        let ticket = self.admit()?;
        let active = ticket.active();
        let (job, dst_w, dst_h) = self.prepare_bbox_rgb(
            cache_key,
            coords,
            srcs,
            RgbRenderOpts {
                style,
                lupton: None,
                color_formula: None,
            },
            active,
        )?;
        self.submit_rgba_async(job, dst_w, dst_h, style.format, true)
            .await
    }

    /// Attempt GPU-accelerated 3-band Lupton `asinh` RGB tile rendering.
    pub async fn try_render_lupton_rgb<const N: usize>(
        &self,
        source_id: CogMultiBandSourceId<'_>,
        plan: &CoordPlan<N>,
        srcs: &[BandSource<'_>; 3],
        params: &LuptonParams,
        resample: ResampleMode,
        format: OutputFormat,
    ) -> Option<Bytes> {
        let coords = BboxCoordSource::from_coord_plan(plan, resample);
        let cache_key = Self::multiband_key(
            source_id.cog_id,
            source_id.ifd_idx,
            DecodeMask::Apply,
            source_id.bands_1based,
            srcs,
        );
        let style = lupton_rgb_style(params, resample, format);
        let ticket = self.admit()?;
        let active = ticket.active();
        let (job, dst_w, dst_h) = self.prepare_bbox_rgb(
            cache_key,
            coords,
            srcs,
            RgbRenderOpts {
                style: &style,
                lupton: Some(params),
                color_formula: None,
            },
            active,
        )?;
        self.submit_rgba_async(job, dst_w, dst_h, format, true)
            .await
    }

    /// Attempt GPU-accelerated 2-band Dual-Pol SAR False-Color RGB (`[VV_dB, VH_dB, VV_dB - VH_dB]`)
    /// tile rendering (non-blocking async coalesced).
    pub async fn try_render_sar_rgb<const N: usize>(
        &self,
        cog_id: u64,
        ifd_idx: usize,
        bands_1based: [u16; 2],
        plan: &CoordPlan<N>,
        srcs: &[BandSource<'_>; 2],
        style: &RgbStyle,
    ) -> Option<Bytes> {
        let coords = BboxCoordSource::from_coord_plan(plan, style.resample);
        let cache_key =
            Self::multiband_key(cog_id, ifd_idx, DecodeMask::Apply, &bands_1based, srcs);
        let ticket = self.admit()?;
        let active = ticket.active();
        let (job, dst_w, dst_h) = self.prepare_bbox_sar_rgb(
            cache_key,
            coords,
            srcs,
            RgbRenderOpts {
                style,
                lupton: None,
                color_formula: None,
            },
            active,
        )?;
        self.submit_rgba_async(job, dst_w, dst_h, style.format, true)
            .await
    }
}
