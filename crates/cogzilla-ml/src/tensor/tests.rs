use super::*;

#[test]
fn safetensors_64_byte_alignment_and_roundtrip() {
    let f32_vals = [1.5f32, -2.25, 3.0, 4.5, 5.0, 6.0];
    let mask_vals = [1u8, 1, 0, 1, 1, 1];
    let label_vals = [0i32, 1, 2, 1, 0, 2];

    for meta_len in 0..80 {
        let mut meta = BTreeMap::new();
        if meta_len > 0 {
            meta.insert("crs".into(), "EPSG:32610".into());
            meta.insert("pad_probe".into(), "x".repeat(meta_len));
        }
        let f32_bytes = f32_slice_to_le_bytes(&f32_vals);
        let label_bytes = i32_slice_to_le_bytes(&label_vals);
        let encoded = encode_safetensors(
            &[
                TensorEntry {
                    name: "data",
                    dtype: SafeTensorDtype::F32,
                    shape: &[1, 2, 3],
                    data: &f32_bytes,
                },
                TensorEntry {
                    name: "valid_mask",
                    dtype: SafeTensorDtype::U8,
                    shape: &[2, 3],
                    data: &mask_vals,
                },
                TensorEntry {
                    name: "label",
                    dtype: SafeTensorDtype::I32,
                    shape: &[2, 3],
                    data: &label_bytes,
                },
            ],
            &meta,
        )
        .unwrap();

        let hdr_len = u64::from_le_bytes(encoded[0..8].try_into().unwrap()) as usize;
        assert_eq!(
            (8 + hdr_len) % 64,
            0,
            "payload start must be 64-byte aligned"
        );
        assert_eq!(hdr_len % 8, 0, "header_len must be 8-byte aligned");

        let decoded = decode_safetensors(&encoded).unwrap();
        assert_eq!(decoded.header_len, hdr_len);
        assert_eq!(decoded.metadata, meta);
        let (dt, shp, bytes) = &decoded.tensors["data"];
        assert_eq!(*dt, SafeTensorDtype::F32);
        assert_eq!(*shp, vec![1, 2, 3]);
        assert_eq!(*bytes, f32_bytes.as_slice());
        assert_eq!(decoded.tensors["valid_mask"].2, &mask_vals);
        assert_eq!(decoded.tensors["label"].2, label_bytes.as_slice());
    }
}

#[test]
fn safetensors_supports_all_native_sample_types() {
    let cases = [
        (SampleType::Bool, SafeTensorDtype::Bool, 1usize),
        (SampleType::Uint8, SafeTensorDtype::U8, 1),
        (SampleType::Int8, SafeTensorDtype::I8, 1),
        (SampleType::Uint16, SafeTensorDtype::U16, 2),
        (SampleType::Int16, SafeTensorDtype::I16, 2),
        (SampleType::Uint32, SafeTensorDtype::U32, 4),
        (SampleType::Int32, SafeTensorDtype::I32, 4),
        (SampleType::Uint64, SafeTensorDtype::U64, 8),
        (SampleType::Int64, SafeTensorDtype::I64, 8),
        (SampleType::Float16, SafeTensorDtype::F16, 2),
        (SampleType::Float32, SafeTensorDtype::F32, 4),
        (SampleType::Float64, SafeTensorDtype::F64, 8),
    ];
    for (st, expected_dt, width) in cases {
        let dt = SafeTensorDtype::try_from(st).unwrap();
        assert_eq!(dt, expected_dt);
        assert_eq!(dt.byte_width(), width);
        let data = vec![0xABu8; width * 4];
        let encoded = encode_safetensors(
            &[TensorEntry {
                name: "x",
                dtype: dt,
                shape: &[2, 2],
                data: &data,
            }],
            &BTreeMap::new(),
        )
        .unwrap();
        let decoded = decode_safetensors(&encoded).unwrap();
        assert_eq!(decoded.tensors["x"].0, expected_dt);
        assert_eq!(decoded.tensors["x"].2, data.as_slice());
    }
}

#[test]
fn tar_ustar_and_pax_long_path_roundtrip() {
    let long_path = format!(
        "dataset/sentinel2_l2a/utm32610/{}/patch_000001.image.safetensors",
        "deep_nested_directory_segment_".repeat(4)
    );
    assert!(long_path.len() > USTAR_MAX_NAME_LEN);

    let mut buf = Vec::new();
    let mut tw = TarWriter::new(&mut buf);
    tw.write_entry("short.json", br#"{"ok":true}"#).unwrap();
    tw.write_entry(&long_path, b"payload-bytes-12345").unwrap();
    tw.finish().unwrap();

    // Mandatory 1024-byte zero EOF trailer
    assert!(buf.len() >= 1024);
    assert!(buf[buf.len() - 1024..].iter().all(|&b| b == 0));

    let entries = parse_tar_entries(&buf).unwrap();
    assert_eq!(entries.len(), 2);
    assert_eq!(entries[0].0, "short.json");
    assert_eq!(entries[0].1, br#"{"ok":true}"#);
    assert_eq!(entries[1].0, long_path);
    assert_eq!(entries[1].1, b"payload-bytes-12345");
}

#[test]
fn safetensors_spans_must_partition_the_payload_in_offset_order() {
    let decode = |spans: &[(usize, usize)]| {
        let header: BTreeMap<_, _> = spans
            .iter()
            .enumerate()
            .map(|(i, &(a, b))| {
                (
                    i.to_string(),
                    serde_json::json!({"dtype":"U8","shape":[b-a],"data_offsets":[a,b]}),
                )
            })
            .collect();
        let header = serde_json::to_vec(&header).unwrap();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header);
        bytes.extend([7, 9]);
        decode_safetensors(&bytes).is_ok()
    };
    assert!(!decode(&[(1, 2)])); // leading hole
    assert!(!decode(&[(0, 1)])); // trailing byte
    assert!(!decode(&[(0, 2), (1, 2)])); // overlap
    assert!(decode(&[(1, 2), (0, 1), (1, 1)]));
}

#[test]
fn decode_safetensors_and_parse_tar_reject_malformed_inputs() {
    // Truncated SafeTensors (< 8 bytes)
    assert!(decode_safetensors(&[0u8; 4]).is_err());

    // SafeTensors header length exceeds buffer
    let mut bad_len = vec![0u8; 16];
    bad_len[0..8].copy_from_slice(&1024u64.to_le_bytes());
    assert!(decode_safetensors(&bad_len).is_err());

    // Shape/byte-length mismatch in encode_safetensors
    let err = encode_safetensors(
        &[TensorEntry {
            name: "x",
            dtype: SafeTensorDtype::F32,
            shape: &[2, 2],
            data: &[0u8; 4], // expects 16 bytes
        }],
        &BTreeMap::new(),
    );
    assert!(err.is_err());

    // Corrupt tar header checksum
    let mut buf = Vec::new();
    {
        let mut tw = TarWriter::new(&mut buf);
        tw.write_entry("a.txt", b"hello").unwrap();
        tw.finish().unwrap();
    }
    buf[0] ^= 0xFF; // corrupt name byte without updating checksum
    assert!(parse_tar_entries(&buf).is_err());
}

#[test]
fn pax_record_length_overflow_is_rejected_without_panic() {
    let payload = b"18446744073709551609 x=y\n";
    let (mut path, mut size) = (None, None);
    let err = parse_pax_records(payload, &mut path, &mut size).unwrap_err();
    assert!(matches!(err, TensorError::InvalidTar(_)), "got: {err}");
}
