use std::io::Write;
use std::panic::catch_unwind;

use lz4_flex::frame::{BlockMode, FrameEncoder, FrameInfo};

use crate::ZarrError;
use crate::codec_primitives::decompress_lz4_block;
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
    Block,
    DefaultFrame,
    ChecksummedFrame,
}

impl Stream {
    fn encode(self, payload: &[u8]) -> Vec<u8> {
        let mut encoder = match self {
            Self::Block => return lz4_flex::block::compress(payload),
            Self::DefaultFrame => FrameEncoder::new(Vec::new()),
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
            Self::DefaultFrame | Self::ChecksummedFrame => {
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
    for stream in [Stream::DefaultFrame, Stream::ChecksummedFrame] {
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

#[derive(Default)]
struct BadInputCounts {
    panics: usize,
    oversized: usize,
}

impl BadInputCounts {
    fn record(&mut self, stream: Stream, input: &[u8], expected: usize) {
        match catch_unwind(|| stream.decode(input, expected)) {
            Err(_) => self.panics += 1,
            Ok(Err(_)) => {}
            Ok(Ok(output)) => self.oversized += usize::from(output.len() > expected),
        }
    }
}

fn bad_inputs(corrupt: bool) {
    let mut rng = Xorshift64(SEED);
    let mut counts = BadInputCounts::default();
    for stream in [
        Stream::Block,
        Stream::DefaultFrame,
        Stream::ChecksummedFrame,
    ] {
        for (_, payload) in corpus(&BAD_INPUT_SIZES) {
            let mut encoded = stream.encode(&payload);
            if corrupt {
                for _ in 0..2000 {
                    let position = (rng.next() % encoded.len() as u64) as usize;
                    let mask = 1 << (rng.next() % 8);
                    encoded[position] ^= mask;
                    counts.record(stream, &encoded, payload.len());
                    encoded[position] ^= mask;
                }
            } else {
                for cut in 0..encoded.len() {
                    if encoded.len() <= 2000 || cut % 37 == 0 || cut >= encoded.len() - 64 {
                        counts.record(stream, &encoded[..cut], payload.len());
                    }
                }
            }
        }
    }
    assert_eq!(counts.panics, 0, "decoder panicked");
    assert_eq!(counts.oversized, 0, "decoded output exceeded expected size");
}

#[test]
fn truncated_inputs() {
    bad_inputs(false);
}

#[test]
fn corrupted_inputs() {
    bad_inputs(true);
}

#[test]
fn declared_size_lies() {
    const EXPECTED: usize = 1024;
    const CLAIMED: u64 = 1 << 30;

    let block = Stream::Block.encode(&vec![0; 65536]);
    let block_result = Stream::Block.decode(&block, EXPECTED);
    eprintln!(
        "65536-byte block with expected={EXPECTED}: {:?}",
        block_result.as_ref().map(Vec::len)
    );

    let mut encoder =
        FrameEncoder::with_frame_info(FrameInfo::new().content_size(Some(CLAIMED)), Vec::new());
    encoder.write_all(&[0; EXPECTED]).unwrap();
    // The encoder writes the header and data block before rejecting the content size at finish.
    assert!(matches!(
        encoder.try_finish(),
        Err(lz4_flex::frame::Error::ContentLengthError {
            expected: CLAIMED,
            actual: 1024,
        })
    ));
    let mut lying_frame = encoder.into_inner();
    lying_frame.extend_from_slice(&[0; 4]); // EndMark, with no content checksum.
    let lying_result = Stream::DefaultFrame.decode(&lying_frame, EXPECTED);
    eprintln!(
        "1 GiB header, 1 KiB frame with expected={EXPECTED}: {:?}",
        lying_result
            .as_ref()
            .map(|output| (output.len(), output.capacity()))
    );

    let large_frame = Stream::DefaultFrame.encode(&vec![0; 1_048_576]);
    let large_result = Stream::DefaultFrame.decode(&large_frame, EXPECTED);
    eprintln!(
        "1 MiB frame with expected={EXPECTED}: {:?}",
        large_result.as_ref().map(Vec::len)
    );

    assert!(block_result.is_err(), "accepted oversized raw block");
    if let Ok(output) = lying_result {
        assert!(output.capacity() <= 2 * (EXPECTED + 1));
    }
    assert!(large_result.is_err(), "accepted oversized frame");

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
