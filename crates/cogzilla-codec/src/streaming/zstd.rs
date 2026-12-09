use std::io::Read;

use ruzstd::decoding::{BlockDecodingStrategy, FrameDecoder};

use crate::CodecError;

/// ruzstd's block reader consumes its header before reading the body. Stage exactly one
/// frame header or block (including an optional final checksum) so a split never requires
/// rewinding the decoder. ruzstd retains its match window until later blocks or frame end.
pub(super) struct ZstdStream {
    decoder: FrameDecoder,
    pending: Vec<u8>,
    expected: usize,
    checksum: bool,
    stage: Stage,
}

#[derive(Clone, Copy)]
enum Stage {
    Descriptor,
    Header(usize),
    BlockHeader,
    Block(usize),
    Done,
}

impl ZstdStream {
    pub(super) fn new(expected: usize) -> Self {
        let mut decoder = FrameDecoder::new();
        decoder.set_max_window_size(
            expected
                .next_power_of_two()
                .clamp(1024, crate::MAX_DECODED_TILE_BYTES) as u64,
        );
        Self {
            decoder,
            pending: Vec::new(),
            expected,
            checksum: false,
            stage: Stage::Descriptor,
        }
    }

    pub(super) fn ended(&self) -> bool {
        matches!(self.stage, Stage::Done)
    }

    pub(super) fn push(
        &mut self,
        mut chunk: &[u8],
        mut emit: impl FnMut(&[u8]) -> Result<(), CodecError>,
    ) -> Result<(), CodecError> {
        loop {
            let needed = match self.stage {
                Stage::Descriptor => 5,
                Stage::Header(n) | Stage::Block(n) => n,
                Stage::BlockHeader => 3,
                Stage::Done if chunk.is_empty() => return Ok(()),
                Stage::Done => return Err(CodecError::ZstdHeader("trailing bytes after frame")),
            };
            let take = (needed - self.pending.len()).min(chunk.len());
            self.pending.extend_from_slice(&chunk[..take]);
            chunk = &chunk[take..];
            if self.pending.len() < needed {
                return Ok(());
            }
            match self.stage {
                Stage::Descriptor => {
                    let desc = self.pending[4];
                    if self.pending[..4] != [0x28, 0xb5, 0x2f, 0xfd] || desc & 8 != 0 {
                        return Err(CodecError::ZstdHeader("invalid frame header"));
                    }
                    self.checksum = desc & 4 != 0;
                    self.stage = Stage::Header(crate::zstd_frame_header_len(desc));
                }
                Stage::Header(_) => {
                    if self.pending[4] & 0x20 == 0 {
                        // Some TIFF writers advertise their compressor window even for tiny tiles.
                        // No match can reach farther back than the entire decoded tile. Encode
                        // our power-of-two cap with a zero mantissa in the staged header.
                        let max_descriptor =
                            ((self.decoder.max_window_size().ilog2() - 10) << 3) as u8;
                        self.pending[5] = self.pending[5].min(max_descriptor);
                    }
                    self.decoder.init(self.pending.as_slice()).map_err(|_| {
                        CodecError::ZstdHeader("invalid or unsupported frame header")
                    })?;
                    let has_size = self.pending[4] & 0xe0 != 0;
                    if has_size && self.decoder.content_size() != self.expected as u64 {
                        return Err(CodecError::SizeMismatch {
                            expected: self.expected,
                            got: usize::try_from(self.decoder.content_size()).unwrap_or(usize::MAX),
                        });
                    }
                    self.pending.clear();
                    self.stage = Stage::BlockHeader;
                }
                Stage::BlockHeader => {
                    let hdr =
                        u32::from_le_bytes([self.pending[0], self.pending[1], self.pending[2], 0]);
                    let size = (hdr >> 3) as usize;
                    if size > 128 * 1024 || (hdr >> 1) & 3 == 3 {
                        return Err(CodecError::ZstdHeader("invalid block header"));
                    }
                    let rle = (hdr >> 1) & 3 == 1;
                    let trailer = if hdr & 1 != 0 && self.checksum { 4 } else { 0 };
                    self.stage = Stage::Block(3 + if rle { 1 } else { size } + trailer);
                }
                Stage::Block(_) => {
                    let finished = self
                        .decoder
                        .decode_blocks(
                            self.pending.as_slice(),
                            BlockDecodingStrategy::UptoBlocks(1),
                        )
                        .map_err(|_| CodecError::ZstdHeader("invalid frame block"))?;
                    self.pending.clear();
                    let mut buf = [0; 8192];
                    while self.decoder.can_collect() != 0 {
                        let n = self
                            .decoder
                            .read(&mut buf)
                            .map_err(|_| CodecError::ZstdHeader("failed to drain frame"))?;
                        emit(&buf[..n])?;
                    }
                    if finished
                        && self.checksum
                        && self.decoder.get_checksum_from_data()
                            != self.decoder.get_calculated_checksum()
                    {
                        return Err(CodecError::ZstdHeader("frame checksum mismatch"));
                    }
                    self.stage = if finished {
                        Stage::Done
                    } else {
                        Stage::BlockHeader
                    };
                }
                Stage::Done => unreachable!(),
            }
        }
    }
}
