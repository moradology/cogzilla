use std::io::Write;
use std::panic::catch_unwind;

use lz4_flex::frame::{BlockMode, FrameEncoder, FrameInfo};

use crate::ZarrError;
use crate::codec_primitives::{MAX_DECODED_CHUNK_BYTES, decompress_lz4_block};
use crate::codecs::{decompress_lz4, decompress_lz4_frame_for_test};

const SIZES: [usize; 10] = [0, 1, 15, 16, 17, 255, 256, 4095, 65536, 1_048_576];
const BAD_INPUT_SIZES: [usize; 2] = [4095, 65536];
const SEED: u64 = 0x9E3779B97F4A7C15;

struct Xorshift64(u64);

impl Xorshift64 {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

#[derive(Clone, Copy, Debug)]
enum PayloadKind {
    Zero,
    Pattern,
    Ramp,
    Random,
}

fn corpus(sizes: &[usize]) -> impl Iterator<Item = (PayloadKind, Vec<u8>)> + '_ {
    sizes.iter().flat_map(|&size| {
        [
            PayloadKind::Zero,
            PayloadKind::Pattern,
            PayloadKind::Ramp,
            PayloadKind::Random,
        ]
        .into_iter()
        .map(move |kind| {
            let mut rng = Xorshift64(SEED);
            let payload = match kind {
                PayloadKind::Zero => vec![0; size],
                PayloadKind::Pattern => b"ZarrLZ4".iter().copied().cycle().take(size).collect(),
                PayloadKind::Ramp => (0..size.div_ceil(4))
                    .flat_map(|index| {
                        let noise = ((rng.next() % 33) as f32 - 16.0) / 128.0;
                        (index as f32 + noise).to_le_bytes()
                    })
                    .take(size)
                    .collect(),
                PayloadKind::Random => std::iter::repeat_with(|| rng.next() as u8)
                    .take(size)
                    .collect(),
            };
            (kind, payload)
        })
    })
}

#[derive(Clone, Copy, Debug)]
enum Stream {
    /// Raw block: no length and no end marker.
    Block,
    /// numcodecs layout: 4-byte little-endian decoded length, then a raw block.
    PrefixedBlock,
    /// Frame with no content size and no checksums beyond the header's.
    DefaultFrame,
    /// Frame whose header declares the content size.
    SizedFrame,
    /// Frame with a content checksum.
    ChecksummedFrame,
}

impl Stream {
    fn encode(self, payload: &[u8]) -> Vec<u8> {
        let mut encoder = match self {
            Self::Block => return lz4_flex::block::compress(payload),
            Self::PrefixedBlock => {
                let mut encoded = (payload.len() as u32).to_le_bytes().to_vec();
                encoded.extend(lz4_flex::block::compress(payload));
                return encoded;
            }
            Self::DefaultFrame => FrameEncoder::new(Vec::new()),
            Self::SizedFrame => FrameEncoder::with_frame_info(
                FrameInfo::new().content_size(Some(payload.len() as u64)),
                Vec::new(),
            ),
            Self::ChecksummedFrame => FrameEncoder::with_frame_info(
                FrameInfo::new()
                    .content_checksum(true)
                    .block_mode(BlockMode::Independent),
                Vec::new(),
            ),
        };
        encoder.write_all(payload).unwrap();
        encoder.finish().unwrap()
    }

    fn decode(self, src: &[u8], expected: usize) -> Result<Vec<u8>, ZarrError> {
        match self {
            Self::Block => {
                let mut output = Vec::new();
                decompress_lz4_block(src, &mut output, expected, "test block")?;
                Ok(output)
            }
            Self::PrefixedBlock => decompress_lz4(src, expected, "test prefixed block"),
            Self::DefaultFrame | Self::SizedFrame | Self::ChecksummedFrame => {
                decompress_lz4_frame_for_test(src, expected, "test frame")
            }
        }
    }
}

#[derive(Default)]
struct Cases {
    passed: usize,
    failed: usize,
}

impl Cases {
    fn record(&mut self, result: Result<(), ZarrError>, label: &str) {
        match result {
            Ok(()) => self.passed += 1,
            Err(error) => {
                self.failed += 1;
                eprintln!("{label}: {error}");
            }
        }
    }

    fn assert_all(&self, name: &str) {
        eprintln!(
            "{name}: {} cases, {} passed, {} failed",
            self.passed + self.failed,
            self.passed,
            self.failed
        );
        assert_eq!(self.failed, 0, "{name}");
    }
}

fn matches_payload(output: Result<Vec<u8>, ZarrError>, payload: &[u8]) -> Result<(), ZarrError> {
    let output = output?;
    if output != payload {
        return Err(ZarrError::Codec {
            codec: "lz4".into(),
            chunk_key: "parity".into(),
            detail: format!(
                "decoded {} bytes that differ from the {}-byte payload",
                output.len(),
                payload.len()
            ),
        });
    }
    Ok(())
}

#[test]
fn block_parity() {
    let mut cases = Cases::default();
    for (kind, payload) in corpus(&SIZES) {
        let encoded = Stream::Block.encode(&payload);
        cases.record(
            matches_payload(Stream::Block.decode(&encoded, payload.len()), &payload),
            &format!("{kind:?} {}", payload.len()),
        );
    }
    cases.assert_all("block_parity");
}

#[test]
fn numcodecs_prefix_parity() {
    let mut cases = Cases::default();
    for (kind, payload) in corpus(&SIZES) {
        let mut encoded = (payload.len() as u32).to_le_bytes().to_vec();
        encoded.extend(Stream::Block.encode(&payload));
        cases.record(
            matches_payload(
                decompress_lz4(&encoded, payload.len(), "numcodecs prefix"),
                &payload,
            ),
            &format!("{kind:?} {}", payload.len()),
        );
    }
    cases.assert_all("numcodecs_prefix_parity");
}

#[test]
fn frame_parity() {
    let mut cases = Cases::default();
    for stream in [
        Stream::DefaultFrame,
        Stream::SizedFrame,
        Stream::ChecksummedFrame,
    ] {
        for (kind, payload) in corpus(&SIZES) {
            let encoded = stream.encode(&payload);
            let label = format!("{stream:?} {kind:?} {}", payload.len());
            cases.record(
                matches_payload(stream.decode(&encoded, payload.len()), &payload),
                &label,
            );
        }
    }
    cases.assert_all("frame_parity");
}

const ALL_STREAMS: [Stream; 5] = [
    Stream::Block,
    Stream::PrefixedBlock,
    Stream::DefaultFrame,
    Stream::SizedFrame,
    Stream::ChecksummedFrame,
];

/// Decode a damaged stream and check the result against `allowed`, which says whether an `Ok`
/// output is acceptable. A panic or an output longer than `expected` never is.
fn check_bad_input(
    cases: &mut Cases,
    stream: Stream,
    input: &[u8],
    expected: usize,
    label: &str,
    allowed: impl Fn(&[u8]) -> bool,
) {
    let outcome = match catch_unwind(|| stream.decode(input, expected)) {
        Err(_) => Err("decoder panicked".to_string()),
        Ok(Err(_)) => Ok(()),
        Ok(Ok(output)) if output.len() > expected => {
            Err(format!("decoded {} bytes, limit {expected}", output.len()))
        }
        Ok(Ok(output)) if !allowed(&output) => {
            Err(format!("returned Ok with {} bytes", output.len()))
        }
        Ok(Ok(_)) => Ok(()),
    };
    cases.record(
        outcome.map_err(|detail| ZarrError::Codec {
            codec: "lz4".into(),
            chunk_key: "bad input".into(),
            detail,
        }),
        label,
    );
}

/// Every proper prefix of an encoded stream.
///
/// A frame ends with an EndMark (lz4_Frame_format.md, "EndMark") and the numcodecs layout states
/// the decoded length, so for those a prefix must be an error; `lz4.frame.decompress` and
/// `numcodecs.LZ4.decode` raise on the same inputs. A raw block has neither: a prefix that stops
/// at the end of a literal run is itself a complete block, so there `Ok` is allowed only when the
/// output is a strict prefix of the payload, and the caller's length check has to catch it.
#[test]
fn truncated_inputs() {
    let mut cases = Cases::default();
    for stream in ALL_STREAMS {
        for (kind, payload) in corpus(&BAD_INPUT_SIZES) {
            let encoded = stream.encode(&payload);
            // Every cut for short streams; otherwise both ends, where the header, the last block
            // and the EndMark are, and every 37th byte between.
            let cuts = (0..encoded.len()).filter(|&cut| {
                encoded.len() <= 5000 || cut < 64 || cut % 37 == 0 || cut + 64 >= encoded.len()
            });
            for cut in cuts {
                check_bad_input(
                    &mut cases,
                    stream,
                    &encoded[..cut],
                    payload.len(),
                    &format!("{stream:?} {kind:?} {} cut at {cut}", payload.len()),
                    |output| {
                        matches!(stream, Stream::Block)
                            && output.len() < payload.len()
                            && payload.starts_with(output)
                    },
                );
            }
        }
    }
    cases.assert_all("truncated_inputs");
}

/// Single-bit flips.
///
/// A frame with a content checksum must return an error or the original payload (a flip in a bit
/// the format ignores, such as the match-length nibble of a block's last token, changes nothing).
/// A stream that states the decoded length must not return any other length. A raw block or a
/// frame without content size or checksum carries nothing to detect a changed literal with, so
/// only the bounds are checked for those.
#[test]
fn corrupted_inputs() {
    let mut rng = Xorshift64(SEED);
    let mut cases = Cases::default();
    for stream in ALL_STREAMS {
        for (kind, payload) in corpus(&BAD_INPUT_SIZES) {
            let mut encoded = stream.encode(&payload);
            for _ in 0..2000 {
                let position = (rng.next() % encoded.len() as u64) as usize;
                let bit = rng.next() % 8;
                encoded[position] ^= 1 << bit;
                check_bad_input(
                    &mut cases,
                    stream,
                    &encoded,
                    payload.len(),
                    &format!(
                        "{stream:?} {kind:?} {} bit {bit} of byte {position}",
                        payload.len()
                    ),
                    |output| match stream {
                        Stream::ChecksummedFrame => output == payload,
                        Stream::PrefixedBlock | Stream::SizedFrame => output.len() == payload.len(),
                        Stream::Block | Stream::DefaultFrame => true,
                    },
                );
                encoded[position] ^= 1 << bit;
            }
        }
    }
    cases.assert_all("corrupted_inputs");
}

/// A frame holding `content` whose header declares `claimed` bytes, with a valid header checksum.
fn frame_claiming(claimed: u64, content: &[u8]) -> Vec<u8> {
    let mut encoder =
        FrameEncoder::with_frame_info(FrameInfo::new().content_size(Some(claimed)), Vec::new());
    encoder.write_all(content).unwrap();
    // The encoder writes the header and data block before rejecting the content size at finish.
    assert!(matches!(
        encoder.try_finish(),
        Err(lz4_flex::frame::Error::ContentLengthError { .. })
    ));
    let mut frame = encoder.into_inner();
    frame.extend_from_slice(&[0; 4]); // EndMark, with no content checksum.
    frame
}

#[test]
fn declared_size_lies() {
    const EXPECTED: usize = 1024;
    let content = [0; EXPECTED];

    let block = Stream::Block.encode(&vec![0; 65536]);
    assert!(
        Stream::Block.decode(&block, EXPECTED).is_err(),
        "accepted oversized raw block"
    );
    let large_frame = Stream::DefaultFrame.encode(&vec![0; 1_048_576]);
    assert!(
        Stream::DefaultFrame.decode(&large_frame, EXPECTED).is_err(),
        "accepted oversized frame"
    );

    // The header's content size is checked against the caller's limit and the decoded length.
    for (claimed, expected) in [
        (1 << 30, EXPECTED),
        (1 << 30, MAX_DECODED_CHUNK_BYTES),
        (EXPECTED as u64 + 1, MAX_DECODED_CHUNK_BYTES),
        (EXPECTED as u64 - 1, EXPECTED),
        (0, EXPECTED),
    ] {
        let result = Stream::SizedFrame.decode(&frame_claiming(claimed, &content), expected);
        assert!(
            result.is_err(),
            "accepted a {EXPECTED}-byte frame declaring {claimed} bytes with expected={expected}"
        );
    }

    // A numcodecs length prefix that the block behind it cannot reach.
    let mut prefixed = Stream::PrefixedBlock.encode(&content);
    for claimed in [MAX_DECODED_CHUNK_BYTES as u32, EXPECTED as u32 + 1, 0] {
        prefixed[..4].copy_from_slice(&claimed.to_le_bytes());
        assert!(
            decompress_lz4(&prefixed, MAX_DECODED_CHUNK_BYTES, "lying prefix").is_err(),
            "accepted a {EXPECTED}-byte block declaring {claimed} bytes"
        );
    }

    // A small LZ4 frame decoded under the 128 MiB pcodec cap must not pre-allocate 128 MiB,
    // and a truncated frame header must fail cleanly.
    let small_frame = Stream::DefaultFrame.encode(&[42u8; 256]);
    let small_out = Stream::DefaultFrame
        .decode(&small_frame, crate::MAX_DECODED_CHUNK_BYTES)
        .unwrap();
    assert_eq!(small_out.len(), 256);
    assert!(
        small_out.capacity() <= 65_536,
        "pre-allocated {} bytes for 256-byte frame",
        small_out.capacity()
    );
    let truncated = [0x04u8, 0x22, 0x4D, 0x18, 0x64, 0x40];
    assert!(
        Stream::DefaultFrame
            .decode(&truncated, crate::MAX_DECODED_CHUNK_BYTES)
            .is_err()
    );
}

/// With the decoded size unknown, callers pass `MAX_DECODED_CHUNK_BYTES` as the limit. The output
/// buffer must then follow the input (at most 255 times its length, LZ4's maximum expansion), not
/// the limit, and a limit no allocation could satisfy must not fail a small stream.
#[test]
fn output_buffer_follows_input_not_limit() {
    let payload: Vec<u8> = corpus(&[4095]).flat_map(|(_, payload)| payload).collect();
    for limit in [MAX_DECODED_CHUNK_BYTES, isize::MAX as usize] {
        for stream in [
            Stream::Block,
            Stream::DefaultFrame,
            Stream::SizedFrame,
            Stream::ChecksummedFrame,
        ] {
            let encoded = stream.encode(&payload);
            let output = stream
                .decode(&encoded, limit)
                .unwrap_or_else(|error| panic!("{stream:?} with limit {limit}: {error}"));
            assert_eq!(output, payload, "{stream:?} with limit {limit}");
            assert!(
                output.capacity() <= 255 * encoded.len(),
                "{stream:?} with limit {limit}: capacity {} for {} input bytes",
                output.capacity(),
                encoded.len()
            );
        }
    }
}

/// Bytes after the first frame, another frame included, are ignored, as `lz4.frame.decompress`
/// ignores them.
#[test]
fn bytes_after_the_frame_are_ignored() {
    let payload = vec![7; 70_000];
    let encoded = Stream::ChecksummedFrame.encode(&payload);
    for trailer in [&b"\0"[..], b"trailing bytes", &encoded] {
        let with_trailer = [&encoded, trailer].concat();
        let decoded = Stream::ChecksummedFrame.decode(&with_trailer, payload.len());
        assert_eq!(decoded.unwrap(), payload);
    }
}

/// Builds an LZ4 block one sequence at a time, together with the bytes it decodes to.
#[derive(Default)]
struct HandBlock {
    encoded: Vec<u8>,
    decoded: Vec<u8>,
}

impl HandBlock {
    /// Append a sequence: `literals`, then a match as `(offset, length)` unless it is the last.
    fn sequence(mut self, literals: &[u8], back_reference: Option<(u16, usize)>) -> Self {
        let nibble = |len: usize| len.min(15) as u8;
        let extension = |len: usize| {
            let rest = len.checked_sub(15)?;
            Some([vec![255; rest / 255], vec![(rest % 255) as u8]].concat())
        };
        let match_len = back_reference.map_or(0, |(_, len)| len - 4);
        self.encoded
            .push(nibble(literals.len()) << 4 | nibble(match_len));
        self.encoded
            .extend(extension(literals.len()).into_iter().flatten());
        self.encoded.extend_from_slice(literals);
        self.decoded.extend_from_slice(literals);
        if let Some((offset, len)) = back_reference {
            self.encoded.extend_from_slice(&offset.to_le_bytes());
            self.encoded
                .extend(extension(match_len).into_iter().flatten());
            for _ in 0..len {
                // Byte by byte, as the block format defines a match that overlaps its output.
                // An invalid offset has no defined result; the model writes zero for it.
                let index = self.decoded.len().wrapping_sub(offset as usize);
                self.decoded
                    .push(self.decoded.get(index).copied().unwrap_or(0));
            }
        }
        self
    }
}

/// Blocks that are mostly long literal runs take `decompress_lz4_block`'s own copy loop when the
/// limit is the decoded length, and `lz4_flex` when the limit is loose. Both must agree with the
/// bytes the block format defines, with and without earlier content in the output vector.
#[test]
fn literal_heavy_blocks() {
    let noise: Vec<u8> = corpus(&[65536])
        .find_map(|(kind, payload)| matches!(kind, PayloadKind::Random).then_some(payload))
        .unwrap();
    let block = HandBlock::default()
        .sequence(&noise[..3000], Some((1, 300))) // run of the last literal
        .sequence(&noise[3000..5000], Some((5300, 50))) // from the start of the block
        .sequence(&noise[5000..5005], Some((7, 20))) // short literals, overlapping match
        .sequence(&[], Some((4000, 4000))) // no literals, match ending at the current end
        .sequence(&noise[5005..40_000], Some((44_370, 19))) // start of block; extension byte 0
        .sequence(&noise[40_000..41_500], None);
    assert!(block.encoded.len() * 10 >= block.decoded.len() * 9);

    for prefix in [&b""[..], b"earlier content"] {
        for limit in [block.decoded.len(), 2 * block.decoded.len()] {
            let mut output = prefix.to_vec();
            decompress_lz4_block(&block.encoded, &mut output, limit, "hand block").unwrap();
            assert_eq!(output, [prefix, &block.decoded].concat(), "limit {limit}");
        }
        // One byte less than the block decodes to.
        let mut output = prefix.to_vec();
        let short = block.decoded.len() - 1;
        assert!(decompress_lz4_block(&block.encoded, &mut output, short, "hand block").is_err());
        assert_eq!(
            output, prefix,
            "a failed decode must leave the output as it was"
        );
    }
    let mut reference = vec![0; block.decoded.len()];
    let written = lz4_flex::block::decompress_into(&block.encoded, &mut reference).unwrap();
    assert_eq!(reference[..written], block.decoded);
}

/// Malformed literal-heavy blocks are errors, and leave earlier output alone. In particular a
/// match may not reach back past the start of its own block into earlier content.
#[test]
fn malformed_literal_heavy_blocks() {
    let literals = vec![0xA5; 2000];
    let head = || HandBlock::default().sequence(&literals, Some((2000, 8)));
    let tail = |block: HandBlock| block.sequence(&literals, None).encoded;
    let cases = [
        (
            "offset before the block",
            tail(head().sequence(&literals, Some((4009, 8)))),
        ),
        (
            "offset zero",
            tail(head().sequence(&literals, Some((0, 8)))),
        ),
        ("ends with a match", head().encoded),
    ];
    for (name, encoded) in cases {
        for limit in [4016, 6016, 100_000] {
            let mut output = b"earlier content".to_vec();
            let result = decompress_lz4_block(&encoded, &mut output, limit, name);
            assert!(result.is_err(), "{name} with limit {limit}");
            assert_eq!(output, b"earlier content", "{name} with limit {limit}");
        }
    }
}
