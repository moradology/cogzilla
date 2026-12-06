use std::sync::Arc;

use bytemuck::{Pod, Zeroable};

use crate::colormap::GpuPixelOutput;
use crate::context::{GpuContext, GpuError, GpuHealth};
use crate::wgpu_util::{
    BufSpec, IdleShrinkTracker, OutputPair, ShrinkableBuffer, UnmapGuard, create_buf,
    create_buffer_checked, create_compute_pipeline, create_uniform_buf, encode_compute_pass,
};

const MAX_RETAINED_SCENE_BYTES: usize = 512 * 512 * 4 * 4;
const MAX_RETAINED_OUT_WORDS: usize = 512 * 512;
const SCENE_BUF_SPEC: BufSpec = BufSpec {
    label: "cogzilla-mosaic-scenes",
    elem_bytes: 1,
    min_bytes: 256,
    usage: wgpu::BufferUsages::STORAGE.union(wgpu::BufferUsages::COPY_DST),
    max_retained: MAX_RETAINED_SCENE_BYTES,
};

pub use cogzilla_raster::GpuPixelSelection;

struct SceneStackLayout {
    plane_stride: usize,
    plane_bytes: usize,
    raw_band_bytes: u64,
    band_stride: u64,
    total_bytes: usize,
    num_scenes: usize,
}

/// GPU-resident stack of `1..=32` aligned scene planes (`width * height` `f32` each).
/// For 3-band RGB stacks created by [`GpuMosaicCompositor::upload_rgb_scenes`], the buffer holds
/// `3 * num_scenes` planes laid out band-major (`R`, then `G`, then `B`).
pub struct GpuSceneStack {
    pub(crate) buffer: wgpu::Buffer,
    pub width: u32,
    pub height: u32,
    pub plane_stride: u32,
    pub num_scenes: u32,
    pub num_bands: u32,
}

impl std::fmt::Debug for GpuSceneStack {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuSceneStack")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("plane_stride", &self.plane_stride)
            .field("num_scenes", &self.num_scenes)
            .field("num_bands", &self.num_bands)
            .finish_non_exhaustive()
    }
}

/// Scene upload mode for [`GpuMosaicCompositor::composite`].
#[derive(Debug)]
pub enum MosaicUpload<'a> {
    /// Already-resident single-band scene stack.
    Staged(&'a GpuSceneStack),
    /// Single-band scene planes uploaded directly into the persistent `scene_buf`.
    Direct {
        planes: &'a [&'a [f32]],
        width: u32,
        height: u32,
    },
    /// Already-resident per-band scene stacks (for [`MosaicOutput::F32Bands`]).
    StagedBands(&'a [&'a GpuSceneStack]),
    /// Multi-band scene planes uploaded directly into the persistent `scene_buf`
    /// (for [`MosaicOutput::F32Bands`]).
    DirectBands {
        bands: &'a [Vec<&'a [f32]>],
        width: u32,
        height: u32,
    },
    /// Already-resident 3-band RGB scene stack from [`GpuMosaicCompositor::upload_rgb_scenes`].
    StagedRgb(&'a GpuSceneStack),
    /// 3-band RGB scene planes uploaded directly into the persistent `scene_buf`.
    DirectRgb {
        planes: &'a [&'a [&'a [f32]]; 3],
        width: u32,
        height: u32,
    },
}

/// Desired output shape for [`GpuMosaicCompositor::composite`].
#[derive(Debug)]
pub enum MosaicOutput<'a> {
    /// Single-band raw `f32` composite (`width * height`).
    F32,
    /// Multi-band raw `f32` composites in a single batched submission.
    F32Bands,
    /// Single-band composite fused with rescale + colormap into `Rgba8` or `IndexedU8`.
    Styled {
        lut: &'a [u32; 256],
        out: GpuPixelOutput,
        rescale: (f32, f32),
    },
    /// Single-band composite fused with rescale + colormap -> 1-pass GPU 4:2:0 JPEG.
    StyledJpeg {
        lut: &'a [u32; 256],
        jpeg: &'a mut crate::GpuJpegEncoder,
        quality: u8,
        rescale: (f32, f32),
    },
    /// 3-band RGB composite fused with per-channel rescale -> RGBA8.
    RgbStyled {
        rescale_min: [f32; 3],
        rescale_max: [f32; 3],
    },
    /// 3-band RGB composite fused with per-channel rescale -> 1-pass GPU 4:2:0 JPEG.
    RgbStyledJpeg {
        jpeg: &'a mut crate::GpuJpegEncoder,
        quality: u8,
        rescale_min: [f32; 3],
        rescale_max: [f32; 3],
    },
}

/// Output produced by [`GpuMosaicCompositor::composite`].
#[derive(Debug)]
pub enum MosaicCompositeResult {
    F32(Vec<f32>),
    F32Bands(Vec<Vec<f32>>),
    Bytes(Vec<u8>),
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct MosaicParams {
    width: u32,
    height: u32,
    plane_stride: u32,
    num_scenes: u32,
    method: u32,
    band_stride: u32,
    quantile: f32,
    num_bands: u32,
    rescale_min: f32,
    inv_range_255: f32,
    nodata_merged: u32,
    _pad3: f32,
    rescale_min_g: f32,
    inv_range_255_g: f32,
    rescale_min_b: f32,
    inv_range_255_b: f32,
}

impl MosaicParams {
    fn raw(
        width: u32,
        height: u32,
        plane_stride: u32,
        num_scenes: u32,
        method: GpuPixelSelection,
    ) -> Self {
        Self {
            width,
            height,
            plane_stride,
            num_scenes,
            method: method.as_u32(),
            band_stride: 0,
            quantile: method.quantile(),
            num_bands: 1,
            rescale_min: 0.0,
            inv_range_255: 1.0,
            nodata_merged: 1,
            _pad3: 0.0,
            rescale_min_g: 0.0,
            inv_range_255_g: 1.0,
            rescale_min_b: 0.0,
            inv_range_255_b: 1.0,
        }
    }

    fn styled(
        width: u32,
        height: u32,
        plane_stride: u32,
        num_scenes: u32,
        method: GpuPixelSelection,
        rescale: (f32, f32),
        nodata_merged: u32,
    ) -> Self {
        let inv_range_255 = 255.0 / crate::wgpu_util::safe_range(rescale.0, rescale.1);
        Self {
            rescale_min: rescale.0,
            inv_range_255,
            nodata_merged,
            ..Self::raw(width, height, plane_stride, num_scenes, method)
        }
    }

    fn rgb(
        width: u32,
        height: u32,
        plane_stride: u32,
        num_scenes: u32,
        method: GpuPixelSelection,
        rescale_min: [f32; 3],
        rescale_max: [f32; 3],
    ) -> Self {
        let safe_inv = |lo: f32, hi: f32| 255.0 / crate::wgpu_util::safe_range(lo, hi);
        Self {
            band_stride: plane_stride * num_scenes,
            num_bands: 3,
            rescale_min: rescale_min[0],
            inv_range_255: safe_inv(rescale_min[0], rescale_max[0]),
            rescale_min_g: rescale_min[1],
            inv_range_255_g: safe_inv(rescale_min[1], rescale_max[1]),
            rescale_min_b: rescale_min[2],
            inv_range_255_b: safe_inv(rescale_min[2], rescale_max[2]),
            ..Self::raw(width, height, plane_stride, num_scenes, method)
        }
    }
}

/// GPU multi-scene mosaic compositor and pixel-selection reducer
/// (`First`, `Highest`, `Lowest`, `Mean`, `Median`, `Stdev`, `Count`, `Percentile`, `Iqr`, `Medoid`)
/// with fused colormap/RGB output.
pub struct GpuMosaicCompositor {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    health: Arc<GpuHealth>,
    poller: Arc<crate::wgpu_util::GpuCompletionPoller>,
    bind_group_layout: wgpu::BindGroupLayout,
    f32_pipeline: wgpu::ComputePipeline,
    rgba8_pipeline: wgpu::ComputePipeline,
    indexed_pipeline: wgpu::ComputePipeline,
    rgb_rgba8_pipeline: wgpu::ComputePipeline,
    medoid_bands_pipeline: wgpu::ComputePipeline,
    params_buf: wgpu::Buffer,
    lut_buf: wgpu::Buffer,
    scene_buf: ShrinkableBuffer<wgpu::Buffer>,
    max_scene_bytes: u64,
    min_storage_align: u64,
    out: std::sync::Mutex<ShrinkableBuffer<OutputPair>>,
    shrink_tracker: IdleShrinkTracker,
    used_oversized_this_job: bool,
}

impl std::fmt::Debug for GpuMosaicCompositor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let out_words_cap = self.out.lock().map(|g| g.capacity()).unwrap_or(0);
        f.debug_struct("GpuMosaicCompositor")
            .field("scene_bytes_cap", &self.scene_buf.capacity())
            .field("out_words_cap", &out_words_cap)
            .finish_non_exhaustive()
    }
}

impl GpuMosaicCompositor {
    pub fn new(ctx: &GpuContext) -> Self {
        let device = Arc::clone(&ctx.device);
        let queue = Arc::clone(&ctx.queue);
        let health = ctx.health_handle();
        let poller = ctx.poller();

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cogzilla-mosaic-wgsl"),
            source: wgpu::ShaderSource::Wgsl(crate::shaders::MOSAIC_WGSL.into()),
        });

        use crate::wgpu_util::{bgl_storage_ro, bgl_storage_rw, bgl_uniform};
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cogzilla-mosaic-bgl"),
            entries: &[
                bgl_uniform(0),
                bgl_storage_ro(1),
                bgl_storage_ro(2),
                bgl_storage_rw(3),
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cogzilla-mosaic-pl"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let mk_pipe = |label, entry| {
            create_compute_pipeline(&device, label, &pipeline_layout, &shader, entry)
        };
        let f32_pipeline = mk_pipe("cogzilla-mosaic-f32", "mosaic_select_f32");
        let rgba8_pipeline = mk_pipe("cogzilla-mosaic-rgba8", "mosaic_select_rgba8");
        let indexed_pipeline = mk_pipe("cogzilla-mosaic-indexed", "mosaic_select_indexed_u8");
        let rgb_rgba8_pipeline = mk_pipe("cogzilla-mosaic-rgb-rgba8", "mosaic_select_rgb_rgba8");
        let medoid_bands_pipeline =
            mk_pipe("cogzilla-mosaic-medoid-bands", "mosaic_select_medoid_bands");

        let params_buf = create_uniform_buf::<MosaicParams>(&device, "cogzilla-mosaic-params");
        let lut_buf = create_buf(
            &device,
            "cogzilla-mosaic-lut",
            (256 * std::mem::size_of::<u32>()) as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );

        let out = ShrinkableBuffer::new(
            OutputPair::new_unchecked(&device, MAX_RETAINED_OUT_WORDS, Self::OUT_LABELS),
            MAX_RETAINED_OUT_WORDS,
        );
        let scene_buf = SCENE_BUF_SPEC.new_shrinkable(&device);
        let limits = device.limits();
        let min_storage_align = limits.min_storage_buffer_offset_alignment.max(256) as u64;
        let max_scene_bytes = (limits.max_storage_buffer_binding_size as u64)
            .min(limits.max_buffer_size);

        Self {
            device,
            queue,
            health,
            poller,
            bind_group_layout,
            f32_pipeline,
            rgba8_pipeline,
            indexed_pipeline,
            rgb_rgba8_pipeline,
            medoid_bands_pipeline,
            params_buf,
            lut_buf,
            scene_buf,
            max_scene_bytes,
            min_storage_align,
            out: std::sync::Mutex::new(out),
            shrink_tracker: IdleShrinkTracker::new(),
            used_oversized_this_job: false,
        }
    }

    const OUT_LABELS: (&'static str, &'static str) =
        ("cogzilla-mosaic-out", "cogzilla-mosaic-staging");

    fn ensure_scene_cap(&mut self, bytes: usize) -> Result<(), GpuError> {
        if bytes > MAX_RETAINED_SCENE_BYTES {
            self.used_oversized_this_job = true;
        }
        SCENE_BUF_SPEC.grow_exact(&self.device, &mut self.scene_buf, bytes)
    }

    fn ensure_out_cap(&mut self, words: usize) -> Result<(), GpuError> {
        if words > MAX_RETAINED_OUT_WORDS {
            self.used_oversized_this_job = true;
        }
        let device = &self.device;
        self.out
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .grow_to(words, |cap| OutputPair::new_checked(device, cap, Self::OUT_LABELS))
    }

    fn validate_band_planes<'a, B: AsRef<[&'a [f32]]>>(
        &self,
        bands: &[B],
        width: u32,
        height: u32,
        align: u64,
        label: &str,
    ) -> Result<SceneStackLayout, GpuError> {
        let num_scenes = bands[0].as_ref().len();
        if num_scenes == 0 || num_scenes > 32 || width == 0 || height == 0 {
            return Err(GpuError::InvalidDimensions(format!(
                "invalid {label}: scenes={num_scenes}, {width}x{height}"
            )));
        }
        let plane_stride = (width as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| GpuError::InvalidDimensions("plane_stride overflow".into()))?;
        for (b, planes) in bands.iter().enumerate() {
            let planes = planes.as_ref();
            if planes.len() != num_scenes {
                return Err(GpuError::InvalidDimensions(format!(
                    "{label} band {b} scene count {} != {num_scenes}",
                    planes.len()
                )));
            }
            for (s, p) in planes.iter().enumerate() {
                if p.len() < plane_stride {
                    return Err(GpuError::InvalidDimensions(format!(
                        "{label} band {b} scene {s} len {} < {plane_stride}",
                        p.len()
                    )));
                }
            }
        }
        let plane_bytes = plane_stride
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| GpuError::InvalidDimensions("plane_bytes overflow".into()))?;
        let raw_band_bytes = plane_bytes
            .checked_mul(num_scenes)
            .ok_or_else(|| GpuError::InvalidDimensions("band_bytes overflow".into()))?
            as u64;
        let band_stride = raw_band_bytes.div_ceil(align) * align;
        let total_bytes = usize::try_from(band_stride)
            .ok()
            .and_then(|s| s.checked_mul(bands.len()))
            .ok_or_else(|| GpuError::InvalidDimensions("total_bytes overflow".into()))?;
        if (total_bytes as u64) > self.max_scene_bytes {
            return Err(GpuError::InvalidDimensions(format!(
                "{label} {total_bytes} B exceeds adapter limit {} B",
                self.max_scene_bytes
            )));
        }
        Ok(SceneStackLayout {
            plane_stride,
            plane_bytes,
            raw_band_bytes,
            band_stride,
            total_bytes,
            num_scenes,
        })
    }

    fn write_band_planes<'a, B: AsRef<[&'a [f32]]>>(
        &mut self,
        bands: &[B],
        width: u32,
        height: u32,
        align: u64,
        label: &str,
    ) -> Result<SceneStackLayout, GpuError> {
        let layout = self.validate_band_planes(bands, width, height, align, label)?;
        self.ensure_scene_cap(layout.total_bytes)?;
        for (b, planes) in bands.iter().enumerate() {
            let band_base = (b as u64) * layout.band_stride;
            for (s, p) in planes.as_ref().iter().enumerate() {
                self.queue.write_buffer(
                    self.scene_buf.get(),
                    band_base + (s * layout.plane_bytes) as u64,
                    bytemuck::cast_slice(&p[..layout.plane_stride]),
                );
            }
        }
        Ok(layout)
    }

    /// Upload `1..=32` scene planes (`width * height` `f32` each) into a contiguous GPU stack
    /// using zero-copy `mapped_at_creation` (parallelized across scenes for large stacks).
    pub fn upload_scenes(
        &self,
        planes: &[&[f32]],
        width: u32,
        height: u32,
    ) -> Result<GpuSceneStack, GpuError> {
        self.health.check()?;
        let SceneStackLayout {
            plane_stride,
            plane_bytes,
            total_bytes,
            ..
        } = self.validate_band_planes(&[planes], width, height, 1, "scene stack")?;
        let buffer = create_buffer_checked(
            &self.device,
            &wgpu::BufferDescriptor {
                label: Some("cogzilla-scene-stack"),
                size: total_bytes as u64,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: true,
            },
        )?;
        {
            let _unmap = UnmapGuard(&buffer);
            let mut mapped = buffer.slice(..).get_mapped_range_mut();
            if planes.len() >= 2 && total_bytes >= 2 * 1024 * 1024 {
                let n_threads = std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(1)
                    .min(planes.len());
                let scenes_per_chunk = planes.len().div_ceil(n_threads);
                let chunk_bytes = scenes_per_chunk * plane_bytes;
                std::thread::scope(|scope| {
                    for (chunk_idx, dst_chunk) in mapped.chunks_mut(chunk_bytes).enumerate() {
                        let start_scene = chunk_idx * scenes_per_chunk;
                        let end_scene = (start_scene + scenes_per_chunk).min(planes.len());
                        let src_planes = &planes[start_scene..end_scene];
                        scope.spawn(move || {
                            for (local_i, p) in src_planes.iter().enumerate() {
                                let dst =
                                    &mut dst_chunk[local_i * plane_bytes..(local_i + 1) * plane_bytes];
                                dst.copy_from_slice(bytemuck::cast_slice(&p[..plane_stride]));
                            }
                        });
                    }
                });
            } else {
                for (i, p) in planes.iter().enumerate() {
                    let dst = &mut mapped[i * plane_bytes..(i + 1) * plane_bytes];
                    dst.copy_from_slice(bytemuck::cast_slice(&p[..plane_stride]));
                }
            }
        }
        Ok(GpuSceneStack {
            buffer,
            width,
            height,
            plane_stride: plane_stride as u32,
            num_scenes: planes.len() as u32,
            num_bands: 1,
        })
    }

    /// Upload 3 bands × `1..=32` scene planes (`width * height` `f32` each) into a contiguous
    /// GPU stack laid out band-major (`R`, `G`, `B`) for [`MosaicUpload::StagedRgb`].
    pub fn upload_rgb_scenes(
        &self,
        rgb_planes: &[&[&[f32]]; 3],
        width: u32,
        height: u32,
    ) -> Result<GpuSceneStack, GpuError> {
        self.health.check()?;
        let SceneStackLayout {
            plane_stride,
            plane_bytes,
            band_stride,
            total_bytes,
            num_scenes,
            ..
        } = self.validate_band_planes(rgb_planes.as_slice(), width, height, 1, "RGB scene stack")?;
        let band_bytes = band_stride as usize;
        let buffer = create_buffer_checked(
            &self.device,
            &wgpu::BufferDescriptor {
                label: Some("cogzilla-rgb-scene-stack"),
                size: total_bytes as u64,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: true,
            },
        )?;
        {
            let _unmap = UnmapGuard(&buffer);
            let mut mapped = buffer.slice(..).get_mapped_range_mut();
            for (c, planes) in rgb_planes.iter().enumerate() {
                let band_base = c * band_bytes;
                for (s, p) in planes.iter().enumerate() {
                    let off = band_base + s * plane_bytes;
                    mapped[off..off + plane_bytes]
                        .copy_from_slice(bytemuck::cast_slice(&p[..plane_stride]));
                }
            }
        }
        Ok(GpuSceneStack {
            buffer,
            width,
            height,
            plane_stride: plane_stride as u32,
            num_scenes: num_scenes as u32,
            num_bands: 3,
        })
    }

    /// Unified mosaic composite entry point over all upload modes (`Staged` / `Direct`) and
    /// output shapes (`F32`, `F32Bands`, `Styled`, `StyledJpeg`, `RgbStyled`, `RgbStyledJpeg`).
    pub fn composite(
        &mut self,
        upload: MosaicUpload<'_>,
        selection: GpuPixelSelection,
        output: MosaicOutput<'_>,
    ) -> Result<MosaicCompositeResult, GpuError> {
        self.health.check()?;
        let res = self.composite_inner(upload, selection, output);
        let used_oversized = std::mem::take(&mut self.used_oversized_this_job);
        if res.is_ok() {
            self.maybe_shrink_oversized(used_oversized);
        }
        res
    }

    fn maybe_shrink_oversized(&mut self, used_oversized: bool) {
        let out = self.out.get_mut().unwrap_or_else(|e| e.into_inner());
        let is_oversized = self.scene_buf.capacity() > MAX_RETAINED_SCENE_BYTES
            || out.capacity() > MAX_RETAINED_OUT_WORDS;
        if !self
            .shrink_tracker
            .record_completion(is_oversized, used_oversized)
        {
            return;
        }
        SCENE_BUF_SPEC.shrink(&self.device, &mut self.scene_buf);
        let device = &self.device;
        out.shrink_to(MAX_RETAINED_OUT_WORDS, |cap| {
            OutputPair::new_checked(device, cap, Self::OUT_LABELS)
        });
    }

    fn composite_inner(
        &mut self,
        upload: MosaicUpload<'_>,
        selection: GpuPixelSelection,
        output: MosaicOutput<'_>,
    ) -> Result<MosaicCompositeResult, GpuError> {
        match output {
            MosaicOutput::F32 => {
                let (width, height, plane_stride, num_scenes, direct_bytes) =
                    self.resolve_upload(&upload, false)?;
                let pixels = plane_stride as usize;
                self.ensure_out_cap(pixels)?;
                let params = MosaicParams::raw(width, height, plane_stride, num_scenes, selection);
                self.queue
                    .write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));
                let binding = self.upload_binding(&upload, direct_bytes);
                let raw = self.run_pipeline_binding(
                    binding,
                    &self.f32_pipeline,
                    width.div_ceil(16),
                    height.div_ceil(16),
                    pixels * 4,
                )?;
                Ok(MosaicCompositeResult::F32(bytemuck::cast_slice(&raw).to_vec()))
            }
            MosaicOutput::F32Bands => self.composite_bands_impl(upload, selection),
            MosaicOutput::Styled { lut, out, rescale } => {
                let (width, height, direct_bytes) =
                    self.prepare_styled(&upload, selection, lut, out, rescale)?;
                let binding = self.upload_binding(&upload, direct_bytes);
                Ok(MosaicCompositeResult::Bytes(
                    self.run_styled_binding(binding, width, height, out)?,
                ))
            }
            MosaicOutput::StyledJpeg {
                lut,
                jpeg,
                quality,
                rescale,
            } => {
                let (width, height, direct_bytes) = self.prepare_styled(
                    &upload,
                    selection,
                    lut,
                    GpuPixelOutput::Rgba8,
                    rescale,
                )?;
                let binding = self.upload_binding(&upload, direct_bytes);
                Ok(MosaicCompositeResult::Bytes(self.run_jpeg_binding(
                    binding,
                    &self.rgba8_pipeline,
                    width,
                    height,
                    jpeg,
                    quality,
                )?))
            }
            MosaicOutput::RgbStyled {
                rescale_min,
                rescale_max,
            } => {
                let (width, height, pixels, direct_bytes) =
                    self.prepare_rgb(&upload, selection, rescale_min, rescale_max)?;
                let binding = self.upload_binding(&upload, direct_bytes);
                Ok(MosaicCompositeResult::Bytes(self.run_pipeline_binding(
                    binding,
                    &self.rgb_rgba8_pipeline,
                    width.div_ceil(16),
                    height.div_ceil(16),
                    pixels * 4,
                )?))
            }
            MosaicOutput::RgbStyledJpeg {
                jpeg,
                quality,
                rescale_min,
                rescale_max,
            } => {
                let (width, height, _, direct_bytes) =
                    self.prepare_rgb(&upload, selection, rescale_min, rescale_max)?;
                let binding = self.upload_binding(&upload, direct_bytes);
                Ok(MosaicCompositeResult::Bytes(self.run_jpeg_binding(
                    binding,
                    &self.rgb_rgba8_pipeline,
                    width,
                    height,
                    jpeg,
                    quality,
                )?))
            }
        }
    }

    fn resolve_upload(
        &mut self,
        upload: &MosaicUpload<'_>,
        rgb: bool,
    ) -> Result<(u32, u32, u32, u32, Option<u64>), GpuError> {
        match (upload, rgb) {
            (MosaicUpload::Staged(stack), false) => Ok((
                stack.width,
                stack.height,
                stack.plane_stride,
                stack.num_scenes,
                None,
            )),
            (MosaicUpload::Direct { planes, width, height }, false) => {
                let layout =
                    self.write_band_planes(&[*planes], *width, *height, 1, "scene stack")?;
                Ok((
                    *width,
                    *height,
                    layout.plane_stride as u32,
                    layout.num_scenes as u32,
                    Some(layout.total_bytes as u64),
                ))
            }
            (MosaicUpload::StagedRgb(stack), true) => {
                if stack.num_bands != 3 {
                    return Err(GpuError::InvalidDimensions(
                        "staged RGB mosaic upload requires a 3-band GPU scene stack".into(),
                    ));
                }
                Ok((
                    stack.width,
                    stack.height,
                    stack.plane_stride,
                    stack.num_scenes,
                    None,
                ))
            }
            (MosaicUpload::DirectRgb { planes, width, height }, true) => {
                let layout = self.write_band_planes(
                    planes.as_slice(),
                    *width,
                    *height,
                    1,
                    "RGB scene stack",
                )?;
                Ok((
                    *width,
                    *height,
                    layout.plane_stride as u32,
                    layout.num_scenes as u32,
                    Some(layout.total_bytes as u64),
                ))
            }
            (_, false) => Err(GpuError::Unsupported(
                "single-band mosaic output requires a single-band scene upload".into(),
            )),
            (_, true) => Err(GpuError::Unsupported(
                "RGB mosaic output requires a 3-band RGB scene upload".into(),
            )),
        }
    }

    fn upload_binding<'a>(
        &'a self,
        upload: &'a MosaicUpload<'a>,
        direct_bytes: Option<u64>,
    ) -> wgpu::BufferBinding<'a> {
        match upload {
            MosaicUpload::Staged(stack) | MosaicUpload::StagedRgb(stack) => {
                stack.buffer.as_entire_buffer_binding()
            }
            MosaicUpload::Direct { .. } | MosaicUpload::DirectRgb { .. } => wgpu::BufferBinding {
                buffer: self.scene_buf.get(),
                offset: 0,
                size: direct_bytes.and_then(std::num::NonZeroU64::new),
            },
            _ => unreachable!("resolve_upload rejected non-matching upload"),
        }
    }

    fn prepare_styled(
        &mut self,
        upload: &MosaicUpload<'_>,
        selection: GpuPixelSelection,
        lut: &[u32; 256],
        output: GpuPixelOutput,
        rescale: (f32, f32),
    ) -> Result<(u32, u32, Option<u64>), GpuError> {
        let (width, height, plane_stride, num_scenes, direct_bytes) =
            self.resolve_upload(upload, false)?;
        let words_per_row = match output {
            GpuPixelOutput::Rgba8 => width as usize,
            GpuPixelOutput::IndexedU8 => (width as usize).div_ceil(4),
        };
        self.ensure_out_cap(words_per_row * height as usize)?;
        let nodata_merged = if output == GpuPixelOutput::IndexedU8 {
            crate::colormap::nodata_merged(lut)
        } else {
            1
        };
        let params = MosaicParams::styled(
            width,
            height,
            plane_stride,
            num_scenes,
            selection,
            rescale,
            nodata_merged,
        );
        self.queue
            .write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));
        if output == GpuPixelOutput::Rgba8 {
            self.queue
                .write_buffer(&self.lut_buf, 0, bytemuck::cast_slice(lut));
        }
        Ok((width, height, direct_bytes))
    }

    fn prepare_rgb(
        &mut self,
        upload: &MosaicUpload<'_>,
        selection: GpuPixelSelection,
        rescale_min: [f32; 3],
        rescale_max: [f32; 3],
    ) -> Result<(u32, u32, usize, Option<u64>), GpuError> {
        let (width, height, plane_stride, num_scenes, direct_bytes) =
            self.resolve_upload(upload, true)?;
        let pixels = plane_stride as usize;
        self.ensure_out_cap(pixels)?;
        let params = MosaicParams::rgb(
            width,
            height,
            plane_stride,
            num_scenes,
            selection,
            rescale_min,
            rescale_max,
        );
        self.queue
            .write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));
        Ok((width, height, pixels, direct_bytes))
    }

    fn composite_bands_impl(
        &mut self,
        upload: MosaicUpload<'_>,
        selection: GpuPixelSelection,
    ) -> Result<MosaicCompositeResult, GpuError> {
        match upload {
            MosaicUpload::StagedBands(stacks) => {
                if stacks.is_empty() {
                    return Ok(MosaicCompositeResult::F32Bands(Vec::new()));
                }
                if stacks.len() == 1 {
                    let MosaicCompositeResult::F32(single) = self.composite_inner(
                        MosaicUpload::Staged(stacks[0]),
                        selection,
                        MosaicOutput::F32,
                    )?
                    else {
                        unreachable!();
                    };
                    return Ok(MosaicCompositeResult::F32Bands(vec![single]));
                }
                if selection == GpuPixelSelection::Medoid {
                    return Err(GpuError::InvalidDimensions(
                        "multi-band medoid requires a direct multi-band scene upload".into(),
                    ));
                }
                let first = stacks[0];
                for (idx, s) in stacks.iter().enumerate().skip(1) {
                    if s.width != first.width
                        || s.height != first.height
                        || s.plane_stride != first.plane_stride
                        || s.num_scenes != first.num_scenes
                    {
                        return Err(GpuError::InvalidDimensions(format!(
                            "band {idx} stack mismatch: {}x{}x{} vs {}x{}x{}",
                            s.width,
                            s.height,
                            s.num_scenes,
                            first.width,
                            first.height,
                            first.num_scenes
                        )));
                    }
                }
                let pixels = (first.width as usize) * (first.height as usize);
                let total_words = pixels.checked_mul(stacks.len()).ok_or_else(|| {
                    GpuError::InvalidDimensions("batched mosaic words overflow".into())
                })?;
                self.ensure_out_cap(total_words)?;
                let params = MosaicParams::raw(
                    first.width,
                    first.height,
                    first.plane_stride,
                    first.num_scenes,
                    selection,
                );
                self.queue
                    .write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));
                let bindings: Vec<wgpu::BufferBinding<'_>> = stacks
                    .iter()
                    .map(|s| s.buffer.as_entire_buffer_binding())
                    .collect();
                let bands =
                    self.run_f32_bands_bindings(&bindings, first.width, first.height, pixels)?;
                Ok(MosaicCompositeResult::F32Bands(bands))
            }
            MosaicUpload::DirectBands {
                bands: band_planes,
                width,
                height,
            } => {
                if band_planes.is_empty() {
                    return Ok(MosaicCompositeResult::F32Bands(Vec::new()));
                }
                if band_planes.len() == 1 {
                    let MosaicCompositeResult::F32(single) = self.composite_inner(
                        MosaicUpload::Direct {
                            planes: &band_planes[0],
                            width,
                            height,
                        },
                        selection,
                        MosaicOutput::F32,
                    )?
                    else {
                        unreachable!();
                    };
                    return Ok(MosaicCompositeResult::F32Bands(vec![single]));
                }
                let layout = self.write_band_planes(
                    band_planes,
                    width,
                    height,
                    self.min_storage_align,
                    "batched scene stack",
                )?;
                let SceneStackLayout {
                    plane_stride,
                    raw_band_bytes,
                    band_stride: aligned_band_stride,
                    total_bytes: total_scene_bytes,
                    num_scenes,
                    ..
                } = layout;

                let total_out_words = plane_stride
                    .checked_mul(band_planes.len())
                    .ok_or_else(|| {
                        GpuError::InvalidDimensions("batched out words overflow".into())
                    })?;
                self.ensure_out_cap(total_out_words)?;

                if selection == GpuPixelSelection::Medoid {
                    let mut params = MosaicParams::raw(
                        width,
                        height,
                        plane_stride as u32,
                        num_scenes as u32,
                        selection,
                    );
                    params.band_stride = (aligned_band_stride / 4) as u32;
                    params.num_bands = band_planes.len() as u32;
                    self.queue
                        .write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));
                    let full_binding = wgpu::BufferBinding {
                        buffer: self.scene_buf.get(),
                        offset: 0,
                        size: std::num::NonZeroU64::new(total_scene_bytes as u64),
                    };
                    let raw = self.run_pipeline_binding(
                        full_binding,
                        &self.medoid_bands_pipeline,
                        width.div_ceil(16),
                        height.div_ceil(16),
                        total_out_words * std::mem::size_of::<f32>(),
                    )?;
                    let bands: Vec<Vec<f32>> = bytemuck::cast_slice::<u8, f32>(&raw)
                        .chunks_exact(plane_stride)
                        .map(|c| c.to_vec())
                        .collect();
                    return Ok(MosaicCompositeResult::F32Bands(bands));
                }

                let params = MosaicParams::raw(
                    width,
                    height,
                    plane_stride as u32,
                    num_scenes as u32,
                    selection,
                );
                self.queue
                    .write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));

                let bindings: Vec<wgpu::BufferBinding<'_>> = (0..band_planes.len())
                    .map(|b| wgpu::BufferBinding {
                        buffer: self.scene_buf.get(),
                        offset: (b as u64) * aligned_band_stride,
                        size: std::num::NonZeroU64::new(raw_band_bytes),
                    })
                    .collect();
                let bands =
                    self.run_f32_bands_bindings(&bindings, width, height, plane_stride)?;
                Ok(MosaicCompositeResult::F32Bands(bands))
            }
            _ => Err(GpuError::Unsupported(
                "multi-band mosaic output requires a multi-band scene upload".into(),
            )),
        }
    }

    fn run_styled_binding(
        &self,
        scene_binding: wgpu::BufferBinding<'_>,
        width: u32,
        height: u32,
        output: GpuPixelOutput,
    ) -> Result<Vec<u8>, GpuError> {
        let w = width as usize;
        let h = height as usize;
        let words_per_row = match output {
            GpuPixelOutput::Rgba8 => w,
            GpuPixelOutput::IndexedU8 => w.div_ceil(4),
        };
        let (pipeline, wg_x, wg_y) = match output {
            GpuPixelOutput::Rgba8 => (&self.rgba8_pipeline, width.div_ceil(16), height.div_ceil(16)),
            GpuPixelOutput::IndexedU8 => (
                &self.indexed_pipeline,
                (words_per_row as u32).div_ceil(16),
                height.div_ceil(16),
            ),
        };
        let raw = self.run_pipeline_binding(
            scene_binding,
            pipeline,
            wg_x,
            wg_y,
            words_per_row * h * 4,
        )?;
        match output {
            GpuPixelOutput::Rgba8 => Ok(raw),
            GpuPixelOutput::IndexedU8 if w.is_multiple_of(4) => Ok(raw),
            GpuPixelOutput::IndexedU8 => Ok(crate::wgpu_util::unpack_indexed_u8(
                &raw,
                w,
                h,
                words_per_row,
            )),
        }
    }

    fn make_bind_group(
        &self,
        scene_binding: wgpu::BufferBinding<'_>,
        out_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cogzilla-mosaic-bg"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(scene_binding),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.lut_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        })
    }

    fn run_f32_bands_bindings(
        &self,
        bindings: &[wgpu::BufferBinding<'_>],
        width: u32,
        height: u32,
        pixels: usize,
    ) -> Result<Vec<Vec<f32>>, GpuError> {
        let wg_x = width.div_ceil(16);
        let wg_y = height.div_ceil(16);
        let band_bytes = (pixels * 4) as u64;
        let total_bytes = band_bytes * (bindings.len() as u64);

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("cogzilla-mosaic-bands-enc"),
            });
        let mut out = self.out.lock().unwrap_or_else(|e| e.into_inner());
        let pair = out.get_mut();
        for (b, binding) in bindings.iter().enumerate() {
            let bind_group = self.make_bind_group(binding.clone(), &pair.output);
            encode_compute_pass(
                &mut encoder,
                "cogzilla-mosaic-band-pass",
                &self.f32_pipeline,
                &bind_group,
                (wg_x, wg_y, 1),
            );
            encoder.copy_buffer_to_buffer(
                &pair.output,
                0,
                &pair.staging,
                (b as u64) * band_bytes,
                band_bytes,
            );
        }
        self.queue.submit(Some(encoder.finish()));

        self.poller.readback_staging(&mut pair.staging, total_bytes, |mapped| {
            let all_f32: &[f32] = bytemuck::cast_slice(mapped);
            all_f32.chunks_exact(pixels).map(|c| c.to_vec()).collect()
        })
    }

    fn run_jpeg_binding(
        &self,
        scene_binding: wgpu::BufferBinding<'_>,
        pipeline: &wgpu::ComputePipeline,
        width: u32,
        height: u32,
        jpeg: &mut crate::GpuJpegEncoder,
        quality: u8,
    ) -> Result<Vec<u8>, GpuError> {
        let out = self.out.lock().unwrap_or_else(|e| e.into_inner());
        let out_buf = &out.get().output;
        let bind_group = self.make_bind_group(scene_binding, out_buf);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("cogzilla-mosaic-jpeg-enc"),
            });
        encode_compute_pass(
            &mut encoder,
            "cogzilla-mosaic-jpeg-pass",
            pipeline,
            &bind_group,
            (width.div_ceil(16), height.div_ceil(16), 1),
        );
        let jpeg_ticket = jpeg.record_encode_rgba8_from_buffer(
            &mut encoder,
            out_buf,
            width,
            height,
            quality,
        )?;
        self.queue.submit(Some(encoder.finish()));
        drop(out);
        jpeg.readback_jpeg(jpeg_ticket)
    }

    fn run_pipeline_binding(
        &self,
        scene_binding: wgpu::BufferBinding<'_>,
        pipeline: &wgpu::ComputePipeline,
        wg_x: u32,
        wg_y: u32,
        out_bytes: usize,
    ) -> Result<Vec<u8>, GpuError> {
        let mut out = self.out.lock().unwrap_or_else(|e| e.into_inner());
        let pair = out.get_mut();
        let bind_group = self.make_bind_group(scene_binding, &pair.output);

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("cogzilla-mosaic-enc"),
            });
        encode_compute_pass(
            &mut encoder,
            "cogzilla-mosaic-pass",
            pipeline,
            &bind_group,
            (wg_x, wg_y, 1),
        );
        encoder.copy_buffer_to_buffer(&pair.output, 0, &pair.staging, 0, out_bytes as u64);
        self.queue.submit(Some(encoder.finish()));

        self.poller
            .readback_staging(&mut pair.staging, out_bytes as u64, |mapped| mapped.to_vec())
    }
}

#[cfg(test)]
include!("mosaic/layout_tests.rs");

#[cfg(test)]
mod tests;
