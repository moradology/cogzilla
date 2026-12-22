#![no_main]
//! Parquet column-chunk decode for every physical type and compression codec.
//!
//! Input: a structured header (type, levels, codec, value count) followed by raw page bytes,
//! wrapped into a minimal single-column Parquet file and decoded through [`ParquetFile`].
use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use parqour::*;

#[derive(Arbitrary, Debug)]
struct In<'a> {
    phys: u8,
    type_length: Option<u8>,
    max_def: u8,
    max_rep: u8,
    codec: u8,
    num_values: u16,
    has_dict: bool,
    bytes: &'a [u8],
}

fn write_uvarint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut b = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        out.push(b);
        if v == 0 {
            break;
        }
    }
}

fn write_zigzag(out: &mut Vec<u8>, v: i64) {
    let zz = ((v << 1) ^ (v >> 63)) as u64;
    write_uvarint(out, zz);
}

fn write_field_hdr(out: &mut Vec<u8>, last: &mut i16, id: i16, ty: u8) {
    let delta = id - *last;
    if (1..=15).contains(&delta) {
        out.push(((delta as u8) << 4) | ty);
    } else {
        out.push(ty);
        write_zigzag(out, i64::from(id));
    }
    *last = id;
}

fn write_i32_field(out: &mut Vec<u8>, last: &mut i16, id: i16, v: i32) {
    write_field_hdr(out, last, id, 5);
    write_zigzag(out, i64::from(v));
}

fn write_i64_field(out: &mut Vec<u8>, last: &mut i16, id: i16, v: i64) {
    write_field_hdr(out, last, id, 6);
    write_zigzag(out, v);
}

fn write_str_field(out: &mut Vec<u8>, last: &mut i16, id: i16, s: &str) {
    write_field_hdr(out, last, id, 8);
    write_uvarint(out, s.len() as u64);
    out.extend_from_slice(s.as_bytes());
}

fn write_list_hdr(out: &mut Vec<u8>, elem_ty: u8, len: usize) {
    if len < 15 {
        out.push(((len as u8) << 4) | elem_ty);
    } else {
        out.push(0xf0 | elem_ty);
        write_uvarint(out, len as u64);
    }
}

/// Wrap raw column-chunk page bytes in a minimal Parquet container with a 1-column schema
/// matching `(phys_code, type_length, max_def, max_rep, codec_code, num_values, has_dict)`.
fn wrap_single_column_parquet(i: &In<'_>) -> Vec<u8> {
    let phys_code: i32 = match i.phys % 8 {
        0 => 0, // BOOLEAN
        1 => 1, // INT32
        2 => 2, // INT64
        3 => 3, // INT96
        4 => 4, // FLOAT
        5 => 5, // DOUBLE
        6 => 6, // BYTE_ARRAY
        _ => 7, // FIXED_LEN_BYTE_ARRAY
    };
    let codec_code: i32 = match i.codec % 5 {
        0 => 0, // UNCOMPRESSED
        1 => 1, // SNAPPY
        2 => 2, // GZIP
        3 => 4, // BROTLI
        _ => 6, // ZSTD
    };
    let max_rep = usize::from(i.max_rep % 3);
    let max_def = usize::from(i.max_def % 4).max(max_rep);
    let extra_opt = max_def - max_rep;
    let total_groups = max_rep + extra_opt;

    let mut file = Vec::with_capacity(128 + i.bytes.len());
    file.extend_from_slice(b"PAR1");
    let data_offset = file.len() as i64;
    file.extend_from_slice(i.bytes);

    let mut fmd = Vec::with_capacity(128);
    let mut fl = 0i16;
    write_i32_field(&mut fmd, &mut fl, 1, 2); // version

    // Field 2: schema (root + nested optional/repeated wrapper groups + leaf)
    let schema_len = 2 + total_groups;
    write_field_hdr(&mut fmd, &mut fl, 2, 9); // List
    write_list_hdr(&mut fmd, 12, schema_len); // Struct
    // Root group
    {
        let mut l = 0i16;
        write_str_field(&mut fmd, &mut l, 4, "schema");
        write_i32_field(&mut fmd, &mut l, 5, 1);
        fmd.push(0);
    }
    let mut path_segments: Vec<&str> = Vec::with_capacity(total_groups + 1);
    for g in 0..max_rep {
        let mut l = 0i16;
        write_i32_field(&mut fmd, &mut l, 3, 2); // REPEATED
        let name = if g == 0 { "r0" } else { "r1" };
        path_segments.push(name);
        write_str_field(&mut fmd, &mut l, 4, name);
        write_i32_field(&mut fmd, &mut l, 5, 1);
        fmd.push(0);
    }
    let leaf_rep = if extra_opt > 0 { 1 } else { 0 }; // OPTIONAL vs REQUIRED
    for g in 0..extra_opt.saturating_sub(1) {
        let mut l = 0i16;
        write_i32_field(&mut fmd, &mut l, 3, 1); // OPTIONAL
        let name = if g == 0 { "o0" } else { "o1" };
        path_segments.push(name);
        write_str_field(&mut fmd, &mut l, 4, name);
        write_i32_field(&mut fmd, &mut l, 5, 1);
        fmd.push(0);
    }
    // Leaf
    {
        let mut l = 0i16;
        write_i32_field(&mut fmd, &mut l, 1, phys_code);
        if let Some(tl) = i.type_length {
            write_i32_field(&mut fmd, &mut l, 2, i32::from(tl));
        }
        write_i32_field(&mut fmd, &mut l, 3, leaf_rep);
        path_segments.push("c");
        write_str_field(&mut fmd, &mut l, 4, "c");
        fmd.push(0);
    }

    let n_rows = i64::from(i.num_values.max(1));
    write_i64_field(&mut fmd, &mut fl, 3, n_rows); // num_rows

    // Field 4: row_groups (1 row group, 1 column chunk)
    write_field_hdr(&mut fmd, &mut fl, 4, 9);
    write_list_hdr(&mut fmd, 12, 1);
    {
        let mut rl = 0i16;
        write_field_hdr(&mut fmd, &mut rl, 1, 9); // columns
        write_list_hdr(&mut fmd, 12, 1);
        {
            let mut cc = 0i16;
            write_i64_field(&mut fmd, &mut cc, 2, data_offset);
            write_field_hdr(&mut fmd, &mut cc, 3, 12); // meta_data
            {
                let mut cm = 0i16;
                write_i32_field(&mut fmd, &mut cm, 1, phys_code);
                write_field_hdr(&mut fmd, &mut cm, 2, 9); // encodings
                write_list_hdr(&mut fmd, 5, 0);
                write_field_hdr(&mut fmd, &mut cm, 3, 9); // path_in_schema
                write_list_hdr(&mut fmd, 8, path_segments.len());
                for seg in &path_segments {
                    write_uvarint(&mut fmd, seg.len() as u64);
                    fmd.extend_from_slice(seg.as_bytes());
                }
                write_i32_field(&mut fmd, &mut cm, 4, codec_code);
                write_i64_field(&mut fmd, &mut cm, 5, i64::from(i.num_values));
                write_i64_field(&mut fmd, &mut cm, 6, i.bytes.len() as i64);
                write_i64_field(&mut fmd, &mut cm, 7, i.bytes.len() as i64);
                write_i64_field(&mut fmd, &mut cm, 9, data_offset);
                if i.has_dict {
                    write_i64_field(&mut fmd, &mut cm, 11, data_offset);
                }
                fmd.push(0);
            }
            fmd.push(0);
        }
        write_i64_field(&mut fmd, &mut rl, 2, i.bytes.len() as i64);
        write_i64_field(&mut fmd, &mut rl, 3, n_rows);
        fmd.push(0);
    }
    fmd.push(0);

    file.extend_from_slice(&fmd);
    file.extend_from_slice(&(fmd.len() as u32).to_le_bytes());
    file.extend_from_slice(b"PAR1");
    file
}

fuzz_target!(|i: In| {
    let buf = wrap_single_column_parquet(&i);
    let Ok(file) = ParquetFile::from_slice(&buf) else {
        return;
    };
    if let Ok(mut rg) = file.decode_slice(0, &[0], &buf, &DecodeOptions::default())
        && let Some(dc) = rg.take(0)
    {
        let _ = dc.clone().read::<Vec<Option<String>>>();
        let _ = dc.iter_flat_bytes().map(|it| it.count());
        let _ = dc.clone().read::<Vec<Option<i64>>>();
        let _ = dc.clone().read::<Vec<Option<f64>>>();
        let _ = dc.clone().read::<Vec<Option<bool>>>();
        let _ = dc.into_row_grouped_strings(4);
    }
});
