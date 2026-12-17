use super::*;
use crate::colormap::pack_rgb_lut;
use cogzilla_codec::{AlignedF32Slab, BandData, BlockStats, DecodedBand};
use cogzilla_kernel::{BandSource, ColormapName, sample_cubic};

#[test]
fn batched_16_tiles_match_cpu_exact() {
    let Some(ctx) = crate::context::test_gpu_context("batched_16_tiles_match_cpu_exact") else {
        return;
    };
    let mut batcher = GpuTileBatcher::new(&ctx);

    let src_w = 1024u32;
    let src_h = 1024u32;
    let mut src = vec![0.0f32; (src_w * src_h) as usize];
    for y in 0..src_h {
        for x in 0..src_w {
            let idx = (y * src_w + x) as usize;
            if (300..340).contains(&x) && (250..290).contains(&y) {
                src[idx] = f32::NAN;
            } else {
                src[idx] = 1000.0 + 500.0 * (x as f32 * 0.015).sin() * (y as f32 * 0.019).cos();
            }
        }
    }

    let mut slab_cpu = AlignedF32Slab::new_uninit((src_w * src_h) as usize);
    slab_cpu.as_mut_slice().copy_from_slice(&src);
    let band = DecodedBand {
        data: BandData::F32(slab_cpu),
        width: src_w,
        height: src_h,
        stats: BlockStats {
            all_nodata: false,
            no_nodata: false,
            min: 400.0,
            max: 1600.0,
        },
    };
    let blocks = [Some(&band)];
    let bs = BandSource::new(src_w, src_h, src_w, src_h, 0, 0, 1, 1, &blocks);
    let gpu_slab = GpuSlab::upload(&ctx.device, &src, src_w, src_h, src_w).unwrap();

    let tile_n = 256usize;
    let mut u_vecs = Vec::with_capacity(16);
    let mut v_vecs = Vec::with_capacity(16);
    for ty in 0..4 {
        for tx in 0..4 {
            let u0 = tx as f32 * 240.0 + 16.0;
            let v0 = ty as f32 * 240.0 + 16.0;
            u_vecs.push(
                (0..tile_n)
                    .map(|i| u0 + i as f32 * 0.93)
                    .collect::<Vec<f32>>(),
            );
            v_vecs.push(
                (0..tile_n)
                    .map(|i| v0 + i as f32 * 0.93)
                    .collect::<Vec<f32>>(),
            );
        }
    }
    let slices: Vec<TileCoordSlice<'_>> = u_vecs
        .iter()
        .zip(v_vecs.iter())
        .map(|(u, v)| TileCoordSlice {
            u_coords: u,
            v_coords: v,
        })
        .collect();

    let lut = ColormapName::Viridis.lut();
    let lut_u32 = pack_rgb_lut(lut.rgb_table());
    let rmin = 500.0f32;
    let rmax = 1500.0f32;
    let inv255 = 255.0 / (rmax - rmin);
    let nodata_palette = lut.nodata_palette();

    let batch_out = batcher
        .render_batch(
            &gpu_slab,
            &slices,
            BatchRenderOptions {
                mode: GpuColormapMode::Cubic,
                rescale_min: rmin,
                rescale_max: rmax,
                lut_rgba_u32: &lut_u32,
                output: GpuPixelOutput::IndexedU8,
            },
        )
        .unwrap();
    assert_eq!(batch_out.len(), 16 * tile_n * tile_n);

    let mut mask_err = 0usize;
    let mut max_diff = 0i32;
    for t in 0..16 {
        let tile_bytes = &batch_out[t * tile_n * tile_n..(t + 1) * tile_n * tile_n];
        for (py, &v) in v_vecs[t].iter().enumerate() {
            for (px, &u) in u_vecs[t].iter().enumerate() {
                let val = sample_cubic(&bs, u, v);
                let g = tile_bytes[py * tile_n + px];
                if !val.is_finite() {
                    if g != 0 {
                        mask_err += 1;
                    }
                } else if g == 0 {
                    mask_err += 1;
                } else {
                    let v = ((val - rmin) * inv255).clamp(0.0, 255.0) as u8;
                    let c = i32::from(nodata_palette.index(v));
                    max_diff = max_diff.max((c - g as i32).abs());
                }
            }
        }
    }
    assert_eq!(mask_err, 0, "batched nodata mask must match 100%");
    assert!(max_diff <= 1, "batched max diff {max_diff} > 1 LSB");
}

#[test]
fn batch_params_pod_layout_is_48_bytes_uniform_aligned() {
    assert_eq!(std::mem::size_of::<BatchParams>(), 48);
    assert_eq!(std::mem::size_of::<BatchParams>() % 16, 0);
    assert_eq!(std::mem::align_of::<BatchParams>(), 4);
}

#[test]
fn batch_params_zeroed_is_all_zero_bytes() {
    let zero = BatchParams::zeroed();
    assert_eq!(bytemuck::bytes_of(&zero), &[0u8; 48]);
}

#[test]
fn batch_params_bytes_of_packs_fields_in_little_endian_wire_order() {
    let params = BatchParams {
        src_w: 1024,
        src_h: 512,
        src_stride: 1088,
        tile_w: 256,
        tile_h: 128,
        batch_size: 16,
        mode: GpuColormapMode::Lanczos3.as_u32(),
        nodata_merged: 142,
        rescale_min: -40.25,
        inv_range_255: 255.0 / 100.0,
        rescale_max: 59.75,
        _pad1: 0,
    };
    let bytes = bytemuck::bytes_of(&params);
    assert_eq!(&bytes[0..4], &1024u32.to_le_bytes());
    assert_eq!(&bytes[4..8], &512u32.to_le_bytes());
    assert_eq!(&bytes[8..12], &1088u32.to_le_bytes());
    assert_eq!(&bytes[12..16], &256u32.to_le_bytes());
    assert_eq!(&bytes[16..20], &128u32.to_le_bytes());
    assert_eq!(&bytes[20..24], &16u32.to_le_bytes());
    assert_eq!(&bytes[24..28], &2u32.to_le_bytes());
    assert_eq!(&bytes[28..32], &142u32.to_le_bytes());
    assert_eq!(&bytes[32..36], &(-40.25f32).to_bits().to_le_bytes());
    assert_eq!(&bytes[36..40], &(255.0f32 / 100.0).to_bits().to_le_bytes());
    assert_eq!(&bytes[40..44], &59.75f32.to_le_bytes());
    assert_eq!(&bytes[44..48], &0u32.to_le_bytes());
}

#[test]
fn batch_tile_wgsl_parses_with_expected_compute_entry_points() {
    let module = wgpu::naga::front::wgsl::parse_str(crate::shaders::BATCH_TILE_WGSL)
        .expect("BATCH_TILE_WGSL must parse");
    let entries: Vec<(&str, [u32; 3])> = module
        .entry_points
        .iter()
        .map(|ep| (ep.name.as_str(), ep.workgroup_size))
        .collect();
    assert!(entries.contains(&("batch_colormap_rgba8", [16, 16, 1])));
    assert!(entries.contains(&("batch_colormap_indexed_u8", [16, 16, 1])));
}

#[test]
fn batch_bind_group_layout_entries_match_wgsl_bindings() {
    use crate::wgpu_util::{bgl_storage_ro, bgl_storage_rw, bgl_uniform};
    let entries = [
        bgl_uniform(0),
        bgl_storage_ro(1),
        bgl_storage_ro(2),
        bgl_storage_ro(3),
        bgl_storage_ro(4),
        bgl_storage_rw(5),
    ];
    for (idx, entry) in entries.iter().enumerate() {
        assert_eq!(entry.binding, idx as u32);
        assert_eq!(entry.visibility, wgpu::ShaderStages::COMPUTE);
    }
    assert!(matches!(
        entries[0].ty,
        wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            ..
        }
    ));
    for entry in &entries[1..=4] {
        assert!(matches!(
            entry.ty,
            wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                ..
            }
        ));
    }
    assert!(matches!(
        entries[5].ty,
        wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            ..
        }
    ));
}

#[test]
fn batch_colormap_mode_wire_encoding_matches_wgsl() {
    assert_eq!(GpuColormapMode::Bilinear.as_u32(), 0);
    assert_eq!(GpuColormapMode::Cubic.as_u32(), 1);
    assert_eq!(GpuColormapMode::Lanczos3.as_u32(), 2);
    assert_eq!(GpuColormapMode::Nearest.as_u32(), 3);
}

#[test]
fn batch_safe_inv_ranges_computes_reciprocal_scales() {
    let (inv_255, inv_254) = crate::wgpu_util::safe_inv_ranges(500.0, 1500.0);
    assert!((inv_255 - 0.255).abs() < 1e-6);
    assert!((inv_254 - 0.254).abs() < 1e-6);
}

#[test]
fn batch_safe_inv_ranges_guards_degenerate_zero_span() {
    let (inv_255, inv_254) = crate::wgpu_util::safe_inv_ranges(100.0, 100.0);
    assert!(inv_255.is_finite() && inv_255 > 0.0);
    assert!(inv_254.is_finite() && inv_254 > 0.0);
}

#[test]
fn batch_widened_scale_snaps_upsampling_to_unit_scale() {
    let u: Vec<f32> = (0..16).map(|i| i as f32 * 0.5).collect();
    let v: Vec<f32> = (0..16).map(|i| i as f32 * 0.5).collect();
    let (dx, dy) = crate::coalesce::separable_coord_scale(&u, &v);
    assert_eq!(crate::coalesce::gdal_kernel_scale(dx), 1.0);
    assert_eq!(crate::coalesce::gdal_kernel_scale(dy), 1.0);
}

#[test]
fn batch_widened_scale_preserves_downsampling_factor() {
    let u: Vec<f32> = (0..16).map(|i| i as f32 * 2.5).collect();
    let v: Vec<f32> = (0..16).map(|i| i as f32 * 3.0).collect();
    let (dx, dy) = crate::coalesce::separable_coord_scale(&u, &v);
    assert!(crate::coalesce::gdal_kernel_scale(dx) > 1.0);
    assert!(crate::coalesce::gdal_kernel_scale(dy) > 1.0);
}

#[test]
fn tile_coord_slice_preserves_borrowed_coords_on_copy() {
    let u = [0.5f32, 1.5, 2.5];
    let v = [10.0f32, 20.0];
    let slice = TileCoordSlice {
        u_coords: &u,
        v_coords: &v,
    };
    let copied = slice;
    assert_eq!(copied.u_coords, &[0.5, 1.5, 2.5]);
    assert_eq!(copied.v_coords, &[10.0, 20.0]);
    assert!(format!("{copied:?}").contains("TileCoordSlice"));
}

#[test]
fn batch_render_options_preserves_fields_on_copy() {
    let lut = pack_rgb_lut(ColormapName::Viridis.lut().rgb_table());
    let opts = BatchRenderOptions {
        mode: GpuColormapMode::Nearest,
        rescale_min: -10.0,
        rescale_max: 90.0,
        lut_rgba_u32: &lut,
        output: GpuPixelOutput::Rgba8,
    };
    let copied = opts;
    assert_eq!(copied.mode, GpuColormapMode::Nearest);
    assert_eq!(copied.rescale_min, -10.0);
    assert_eq!(copied.rescale_max, 90.0);
    assert_eq!(copied.output, GpuPixelOutput::Rgba8);
    assert_eq!(copied.lut_rgba_u32[0] >> 24, 0xff);
    assert!(format!("{copied:?}").contains("BatchRenderOptions"));
}

#[test]
fn render_batch_empty_tiles_returns_empty_vec() {
    let Some(ctx) = crate::context::test_gpu_context("render_batch_empty_tiles_returns_empty_vec")
    else {
        return;
    };
    let mut batcher = GpuTileBatcher::new(&ctx);
    let slab = GpuSlab::upload(&ctx.device, &[1.0f32; 16], 4, 4, 4).unwrap();
    let lut = [0xff00_00ffu32; 256];
    let out = batcher
        .render_batch(
            &slab,
            &[],
            BatchRenderOptions {
                mode: GpuColormapMode::Nearest,
                rescale_min: 0.0,
                rescale_max: 1.0,
                lut_rgba_u32: &lut,
                output: GpuPixelOutput::Rgba8,
            },
        )
        .unwrap();
    assert!(out.is_empty());
}

#[test]
fn render_batch_rejects_zero_tile_width() {
    let Some(ctx) = crate::context::test_gpu_context("render_batch_rejects_zero_tile_width") else {
        return;
    };
    let mut batcher = GpuTileBatcher::new(&ctx);
    let slab = GpuSlab::upload(&ctx.device, &[1.0f32; 16], 4, 4, 4).unwrap();
    let lut = [0u32; 256];
    let tiles = [TileCoordSlice {
        u_coords: &[],
        v_coords: &[0.5],
    }];
    let err = batcher
        .render_batch(
            &slab,
            &tiles,
            BatchRenderOptions {
                mode: GpuColormapMode::Nearest,
                rescale_min: 0.0,
                rescale_max: 1.0,
                lut_rgba_u32: &lut,
                output: GpuPixelOutput::IndexedU8,
            },
        )
        .unwrap_err();
    assert!(matches!(err, GpuError::InvalidDimensions(_)));
}

#[test]
fn render_batch_rejects_zero_tile_height() {
    let Some(ctx) = crate::context::test_gpu_context("render_batch_rejects_zero_tile_height")
    else {
        return;
    };
    let mut batcher = GpuTileBatcher::new(&ctx);
    let slab = GpuSlab::upload(&ctx.device, &[1.0f32; 16], 4, 4, 4).unwrap();
    let lut = [0u32; 256];
    let tiles = [TileCoordSlice {
        u_coords: &[0.5],
        v_coords: &[],
    }];
    let err = batcher
        .render_batch(
            &slab,
            &tiles,
            BatchRenderOptions {
                mode: GpuColormapMode::Nearest,
                rescale_min: 0.0,
                rescale_max: 1.0,
                lut_rgba_u32: &lut,
                output: GpuPixelOutput::IndexedU8,
            },
        )
        .unwrap_err();
    assert!(matches!(err, GpuError::InvalidDimensions(_)));
}

#[test]
fn render_batch_rejects_mismatched_tile_dimensions() {
    let Some(ctx) =
        crate::context::test_gpu_context("render_batch_rejects_mismatched_tile_dimensions")
    else {
        return;
    };
    let mut batcher = GpuTileBatcher::new(&ctx);
    let slab = GpuSlab::upload(&ctx.device, &[1.0f32; 16], 4, 4, 4).unwrap();
    let lut = [0u32; 256];
    let tiles = [
        TileCoordSlice {
            u_coords: &[0.5, 1.5],
            v_coords: &[0.5, 1.5],
        },
        TileCoordSlice {
            u_coords: &[0.5, 1.5, 2.5],
            v_coords: &[0.5, 1.5],
        },
    ];
    let err = batcher
        .render_batch(
            &slab,
            &tiles,
            BatchRenderOptions {
                mode: GpuColormapMode::Nearest,
                rescale_min: 0.0,
                rescale_max: 1.0,
                lut_rgba_u32: &lut,
                output: GpuPixelOutput::Rgba8,
            },
        )
        .unwrap_err();
    assert!(matches!(err, GpuError::InvalidDimensions(ref m) if m.contains("mismatched dims")));
}

#[test]
fn render_batch_indexed_u8_unpacks_non_multiple_of_4_width() {
    let Some(ctx) =
        crate::context::test_gpu_context("render_batch_indexed_u8_unpacks_non_multiple_of_4_width")
    else {
        return;
    };
    let mut batcher = GpuTileBatcher::new(&ctx);
    let mut src = vec![0.0f32; 8 * 8];
    for (i, v) in src.iter_mut().enumerate() {
        *v = (i as f32) * 4.0;
    }
    src[0] = f32::NAN;
    let slab = GpuSlab::upload(&ctx.device, &src, 8, 8, 8).unwrap();
    let lut = [0u32; 256];
    let u = [0.0f32, 1.0, 2.0, 3.0, 4.0];
    let v = [0.0f32, 1.0, 2.0];
    let tiles = [
        TileCoordSlice {
            u_coords: &u,
            v_coords: &v,
        },
        TileCoordSlice {
            u_coords: &u,
            v_coords: &v,
        },
    ];
    let out = batcher
        .render_batch(
            &slab,
            &tiles,
            BatchRenderOptions {
                mode: GpuColormapMode::Nearest,
                rescale_min: 0.0,
                rescale_max: 255.0,
                lut_rgba_u32: &lut,
                output: GpuPixelOutput::IndexedU8,
            },
        )
        .unwrap();
    // 2 tiles * 5 width * 3 height = 30 tightly unpacked bytes (no trailing row padding)
    assert_eq!(out.len(), 2 * 5 * 3);
    assert_eq!(out[0], 0, "NaN pixel must map to palette index 0");
    assert_eq!(out[1], 4, "src[1] = 4.0 must map to index 4");
    assert_eq!(out[15], 0, "second tile pixel (0,0) must also be nodata");
    assert_eq!(out[16], 4, "second tile pixel (1,0) must match first tile");
}

#[test]
fn render_batch_rgba8_maps_lut_colors_with_nan_transparent() {
    let Some(ctx) =
        crate::context::test_gpu_context("render_batch_rgba8_maps_lut_colors_with_nan_transparent")
    else {
        return;
    };
    let mut batcher = GpuTileBatcher::new(&ctx);
    let src = [f32::NAN, 0.0, 128.0, 255.0];
    let slab = GpuSlab::upload(&ctx.device, &src, 2, 2, 2).unwrap();
    let mut rgb = [[0u8; 3]; 256];
    for (i, entry) in rgb.iter_mut().enumerate() {
        *entry = [i as u8, 255 - i as u8, 42];
    }
    let lut = pack_rgb_lut(&rgb);
    let tiles = [TileCoordSlice {
        u_coords: &[0.0, 1.0],
        v_coords: &[0.0, 1.0],
    }];
    let out = batcher
        .render_batch(
            &slab,
            &tiles,
            BatchRenderOptions {
                mode: GpuColormapMode::Nearest,
                rescale_min: 0.0,
                rescale_max: 255.0,
                lut_rgba_u32: &lut,
                output: GpuPixelOutput::Rgba8,
            },
        )
        .unwrap();
    assert_eq!(out.len(), 2 * 2 * 4);
    assert_eq!(&out[0..4], &[0, 0, 0, 0], "NaN pixel must be transparent");
    assert_eq!(&out[4..8], &[0, 255, 42, 255]);
    assert_eq!(&out[8..12], &[128, 127, 42, 255]);
    assert_eq!(&out[12..16], &[255, 0, 42, 255]);
}

#[test]
fn render_batch_preserves_ramp_endpoints() {
    let Some(ctx) = crate::context::test_gpu_context("render_batch_preserves_ramp_endpoints")
    else {
        return;
    };
    let mut batcher = GpuTileBatcher::new(&ctx);
    let src = [0.0, 3.5, 6.999, 7.0];
    let slab = GpuSlab::upload(&ctx.device, &src, 2, 2, 2).unwrap();
    let tiles = [TileCoordSlice {
        u_coords: &[0.0, 1.0],
        v_coords: &[0.0, 1.0],
    }];
    let lut = std::array::from_fn(|i| i as u32 | 0xff00_0000);
    for (min, max) in [(0.0, 7.0), (7.0, 0.0), (3.5, 3.5)] {
        let ramp = cogzilla_raster::RescaleSpec::new(min, max);
        let out = batcher
            .render_batch(
                &slab,
                &tiles,
                BatchRenderOptions {
                    mode: GpuColormapMode::Nearest,
                    rescale_min: min,
                    rescale_max: max,
                    lut_rgba_u32: &lut,
                    output: GpuPixelOutput::Rgba8,
                },
            )
            .unwrap();
        assert_eq!(out.len(), src.len() * 4);
        for (pixel, value) in out.chunks_exact(4).zip(src) {
            assert_eq!(pixel[0], ramp.apply_u8(value), "{min}..{max} at {value}");
        }
    }
}

#[test]
fn render_batch_declines_widened_scale_above_max_limit() {
    let Some(ctx) =
        crate::context::test_gpu_context("render_batch_declines_widened_scale_above_max_limit")
    else {
        return;
    };
    let mut batcher = GpuTileBatcher::new(&ctx);
    let slab = GpuSlab::upload(&ctx.device, &[1.0f32; 64 * 64], 64, 64, 64).unwrap();
    let lut = [0xff00_00ffu32; 256];
    let u_ok = [0.0f32, 2.0, 4.0, 6.0];
    let v_ok = [0.0f32, 2.0, 4.0, 6.0];
    let u_over = [0.0f32, 8.0, 16.0, 24.0];
    let v_over = [0.0f32, 8.0, 16.0, 24.0];
    // Second tile exceeds 4.0x: batch must decline instead of silently clamping on GPU.
    let tiles = [
        TileCoordSlice {
            u_coords: &u_ok,
            v_coords: &v_ok,
        },
        TileCoordSlice {
            u_coords: &u_over,
            v_coords: &v_over,
        },
    ];
    for mode in [
        GpuColormapMode::Bilinear,
        GpuColormapMode::Cubic,
        GpuColormapMode::Lanczos3,
    ] {
        let err = batcher
            .render_batch(
                &slab,
                &tiles,
                BatchRenderOptions {
                    mode,
                    rescale_min: 0.0,
                    rescale_max: 2.0,
                    lut_rgba_u32: &lut,
                    output: GpuPixelOutput::Rgba8,
                },
            )
            .expect_err("batch with >4x widened scale must decline GPU dispatch");
        assert!(
            matches!(err, GpuError::Unsupported(_)),
            "expected GpuError::Unsupported for {mode:?}, got {err:?}"
        );
    }

    // Nearest at 8x must still succeed.
    let ok = batcher.render_batch(
        &slab,
        &tiles,
        BatchRenderOptions {
            mode: GpuColormapMode::Nearest,
            rescale_min: 0.0,
            rescale_max: 2.0,
            lut_rgba_u32: &lut,
            output: GpuPixelOutput::Rgba8,
        },
    );
    assert!(ok.is_ok(), "Nearest batch at 8x must succeed: {ok:?}");
}

// --- #2840: checked arithmetic + workgroup-limit validation in render_batch ---

#[test]
fn batch_layout_computes_sizes_and_workgroups() {
    let l = batch_layout(33, 17, 3, GpuPixelOutput::Rgba8, 65_535).unwrap();
    assert_eq!((l.tile_w, l.tile_h, l.words_per_row), (33, 17, 33));
    assert_eq!(l.total_words, 33 * 17 * 3);
    assert_eq!(l.out_bytes, (33 * 17 * 3 * 4) as u64);
    assert_eq!((l.u_total, l.v_total), (34 * 3, 18 * 3));
    assert_eq!(l.workgroups, (3, 2, 3));

    let l = batch_layout(33, 17, 3, GpuPixelOutput::IndexedU8, 65_535).unwrap();
    assert_eq!(l.words_per_row, 9);
    assert_eq!(l.total_words, 9 * 17 * 3);
    assert_eq!(l.workgroups, (1, 2, 3));
}

#[test]
fn batch_layout_rejects_batch_size_over_workgroup_limit() {
    assert!(batch_layout(1, 1, 65_535, GpuPixelOutput::Rgba8, 65_535).is_ok());
    let err = batch_layout(1, 1, 65_536, GpuPixelOutput::Rgba8, 65_535).unwrap_err();
    assert!(
        matches!(err, GpuError::InvalidDimensions(ref m) if m.contains("max_compute_workgroups_per_dimension"))
    );
}

#[test]
fn batch_layout_rejects_tile_dims_over_workgroup_limit() {
    let max_ok = 65_535 * 16;
    assert!(batch_layout(max_ok, 1, 1, GpuPixelOutput::Rgba8, 65_535).is_ok());
    for (w, h) in [(max_ok + 1, 1), (1, max_ok + 1)] {
        let err = batch_layout(w, h, 1, GpuPixelOutput::Rgba8, 65_535).unwrap_err();
        assert!(matches!(err, GpuError::InvalidDimensions(ref m) if m.contains("exceeds")));
    }
    // IndexedU8 packs 4 px/word, so a 4x wider tile still fits the x limit.
    assert!(batch_layout(max_ok * 4, 1, 1, GpuPixelOutput::IndexedU8, 65_535).is_ok());
    // A lower device limit is honored rather than the 65_535 default.
    assert!(batch_layout(1, 1, 9, GpuPixelOutput::Rgba8, 8).is_err());
}

#[test]
fn batch_layout_rejects_size_overflow_with_checked_arithmetic() {
    let cases = [
        (usize::MAX, 2, 1),
        (2, usize::MAX, 1),
        (1 << 20, 1 << 20, usize::MAX / (1 << 30)),
        (usize::MAX, 1, 1), // (tile_w + 1) overflow
    ];
    for (w, h, b) in cases {
        let err = batch_layout(w, h, b, GpuPixelOutput::Rgba8, u32::MAX).unwrap_err();
        assert!(
            matches!(err, GpuError::InvalidDimensions(ref m) if m.contains("overflow")),
            "{w}x{h}x{b}: {err}"
        );
    }
    // Fits usize but not u32 dispatch dims.
    let err =
        batch_layout(1, 1, u32::MAX as usize + 1, GpuPixelOutput::Rgba8, u32::MAX).unwrap_err();
    assert!(matches!(err, GpuError::InvalidDimensions(ref m) if m.contains("batch size")));
}

#[test]
fn render_batch_rejects_over_limit_batch_without_poisoning_health() {
    let Some(ctx) = crate::context::test_gpu_context(
        "render_batch_rejects_over_limit_batch_without_poisoning_health",
    ) else {
        return;
    };
    let mut batcher = GpuTileBatcher::new(&ctx);
    let slab = GpuSlab::upload(&ctx.device, &[1.0f32; 16], 4, 4, 4).unwrap();
    let lut = [0xff00_00ffu32; 256];
    let max_z = ctx.device.limits().max_compute_workgroups_per_dimension as usize;
    let coord = [0.5f32];
    let tiles = vec![
        TileCoordSlice {
            u_coords: &coord,
            v_coords: &coord,
        };
        max_z + 1
    ];
    let opts = BatchRenderOptions {
        mode: GpuColormapMode::Nearest,
        rescale_min: 0.0,
        rescale_max: 1.0,
        lut_rgba_u32: &lut,
        output: GpuPixelOutput::Rgba8,
    };
    let err = batcher.render_batch(&slab, &tiles, opts).unwrap_err();
    assert!(matches!(err, GpuError::InvalidDimensions(_)));
    assert!(
        ctx.is_healthy(),
        "rejected dispatch must not poison GpuHealth"
    );
    // The batcher remains usable afterwards.
    let out = batcher.render_batch(&slab, &tiles[..1], opts).unwrap();
    assert_eq!(out.len(), 4);
    assert!(ctx.is_healthy());
}
