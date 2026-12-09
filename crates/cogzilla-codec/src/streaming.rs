//! Incremental decompression and row-local predictor reconstruction for one TIFF tile or strip.

use crate::{
    BlockDecodeOptions, BlockLayout, ByteOrder, CodecError, Compression, DecodedBlock,
    MAX_DECODED_TILE_BYTES, PlanarConfig, Predictor, decode_block, lzw::StreamingLzw,
};
use cogzilla_raster::SampleType;

#[cfg(test)]
mod tests;
#[cfg(feature = "zstd")]
mod zstd;

/// Compression of one independently encoded TIFF block.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StreamingCompression {
    Raw,
    Deflate,
    Zstd,
    Lzw,
}

impl TryFrom<Compression> for StreamingCompression {
    type Error = CodecError;

    fn try_from(value: Compression) -> Result<Self, CodecError> {
        match value {
            Compression::None => Ok(Self::Raw),
            Compression::Deflate => Ok(Self::Deflate),
            Compression::Zstd => Ok(Self::Zstd),
            Compression::Lzw => Ok(Self::Lzw),
            other => Err(CodecError::Unsupported(format!("streaming {other:?}"))),
        }
    }
}

/// Geometry of the stored block. For separate planes use one sample per pixel.
/// For a final partial strip use the actual stored height.
#[derive(Clone, Copy, Debug)]
pub struct StreamingBlockSpec {
    pub width: u32,
    pub height: u32,
    pub samples_per_pixel: u16,
    pub sample_type: SampleType,
    pub byte_order: ByteOrder,
    pub predictor: Predictor,
    pub compression: StreamingCompression,
}

impl StreamingBlockSpec {
    /// Validate packed and unpacked block sizes without allocating a decoder.
    /// Returns the packed row stride and total bytes before predictor reconstruction.
    pub fn validated_sizes(&self) -> Result<(usize, usize), CodecError> {
        let bands = usize::from(self.samples_per_pixel);
        let limit = || CodecError::OutputLimitExceeded {
            limit: MAX_DECODED_TILE_BYTES,
        };
        let stride = self
            .sample_type
            .row_bytes(self.width as usize, bands)
            .ok_or_else(limit)?;
        let expected = stride
            .checked_mul(self.height as usize)
            .filter(|n| *n <= MAX_DECODED_TILE_BYTES)
            .ok_or_else(limit)?;
        // Mirror decode_block's unpacked limit for bit-packed TIFF samples, independently
        // of how many rows happen to arrive in one push.
        (self.width as usize)
            .checked_mul(self.height as usize)
            .and_then(|n| n.checked_mul(bands))
            .and_then(|n| n.checked_mul(self.sample_type.bytes_per_sample()))
            .filter(|n| *n <= MAX_DECODED_TILE_BYTES)
            .ok_or_else(limit)?;
        Ok((stride, expected))
    }
}

/// Complete reconstructed rows with native typed, band-local sample access.
#[derive(Debug)]
pub struct StreamingRowBatch {
    pub first_row: u32,
    pub row_count: u32,
    pub block: DecodedBlock,
}

enum Input {
    Unstarted,
    #[cfg(feature = "deflate")]
    DeflateHeader(Option<u8>),
    Bypass,
    Raw,
    Lzw(StreamingLzw),
    #[cfg(feature = "deflate")]
    Deflate(flate2::Decompress, bool),
    #[cfg(feature = "zstd")]
    Zstd(Box<zstd::ZstdStream>),
}

impl Input {
    fn compressed(codec: StreamingCompression, _expected: usize) -> Self {
        match codec {
            StreamingCompression::Raw => Self::Raw,
            StreamingCompression::Lzw => Self::Lzw(StreamingLzw::new()),
            #[cfg(feature = "deflate")]
            StreamingCompression::Deflate => Self::DeflateHeader(None),
            #[cfg(feature = "zstd")]
            StreamingCompression::Zstd => Self::Zstd(Box::new(zstd::ZstdStream::new(_expected))),
            #[cfg(not(all(feature = "deflate", feature = "zstd")))]
            _ => unreachable!("disabled codec rejected at construction"),
        }
    }
}

/// Decoder for a single block. Choose one input method for its lifetime. Each push returns
/// all complete rows made available by the codec. Zstd retains its match window, so a
/// single-segment frame can release its first rows at the final block. A push error
/// invalidates the decoder.
pub struct StreamingBlockDecoder {
    codec: StreamingCompression,
    layout: BlockLayout,
    stride: usize,
    expected: usize,
    row: u32,
    pending: Vec<u8>,
    input: Input,
    failed: bool,
}

impl std::fmt::Debug for StreamingBlockDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamingBlockDecoder")
            .field("compression", &self.codec)
            .field("next_row", &self.row)
            .field("failed", &self.failed)
            .finish_non_exhaustive()
    }
}

impl StreamingBlockDecoder {
    pub fn new(spec: StreamingBlockSpec) -> Result<Self, CodecError> {
        #[cfg(not(all(feature = "deflate", feature = "zstd")))]
        match spec.compression {
            #[cfg(not(feature = "deflate"))]
            StreamingCompression::Deflate => {
                return Err(CodecError::Unsupported(
                    "streaming Deflate feature disabled".into(),
                ));
            }
            #[cfg(not(feature = "zstd"))]
            StreamingCompression::Zstd => {
                return Err(CodecError::Unsupported(
                    "streaming Zstd feature disabled".into(),
                ));
            }
            _ => {}
        }
        let bands = usize::from(spec.samples_per_pixel);
        if spec.sample_type == SampleType::Bool || spec.width == 0 || spec.height == 0 || bands == 0
        {
            return Err(CodecError::Unsupported(
                "invalid TIFF streaming block layout".into(),
            ));
        }
        crate::validate_predictor_for_sample_type(spec.predictor, spec.sample_type)?;
        let (stride, expected) = spec.validated_sizes()?;
        Ok(Self {
            codec: spec.compression,
            layout: BlockLayout {
                tile_width: spec.width,
                tile_height: spec.height,
                sample_type: spec.sample_type,
                samples_per_pixel: spec.samples_per_pixel,
                planar_config: PlanarConfig::Chunky,
                compression: Compression::None,
                predictor: spec.predictor,
                byte_order: spec.byte_order,
                photometric: 1,
                extra_samples: Vec::new(),
                jpeg_tables: None,
                is_stripped: false,
                ycbcr: None,
            },
            stride,
            expected,
            row: 0,
            pending: Vec::new(),
            input: Input::Unstarted,
            failed: false,
        })
    }

    /// Feed a fragment of the compressed block (zlib-wrapped or raw for DEFLATE).
    pub fn push_compressed(
        &mut self,
        chunk: &[u8],
    ) -> Result<Option<StreamingRowBatch>, CodecError> {
        self.push(chunk, false)
    }

    /// Feed bytes already decompressed by the caller, still in predictor-encoded order.
    /// The caller is responsible for validating its external decompressor's end of stream.
    pub fn push_raw_decompressed(
        &mut self,
        chunk: &[u8],
    ) -> Result<Option<StreamingRowBatch>, CodecError> {
        self.push(chunk, true)
    }

    fn push(
        &mut self,
        chunk: &[u8],
        bypass: bool,
    ) -> Result<Option<StreamingRowBatch>, CodecError> {
        if self.failed {
            return Err(CodecError::Unsupported(
                "streaming decoder previously failed".into(),
            ));
        }
        if chunk.is_empty() {
            return Ok(None);
        }
        self.failed = true;
        if matches!(self.input, Input::Unstarted) {
            self.input = if bypass {
                Input::Bypass
            } else {
                Input::compressed(self.codec, self.expected)
            };
        }
        if bypass != matches!(self.input, Input::Bypass) {
            return Err(CodecError::Unsupported(
                "mixed compressed and decompressed input".into(),
            ));
        }
        let consumed = self.row as usize * self.stride;
        let remaining = self.expected - consumed - self.pending.len();
        let mut emit = |bytes: &[u8]| {
            let got = (consumed + self.pending.len()).saturating_add(bytes.len());
            if got > self.expected {
                return Err(CodecError::SizeMismatch {
                    expected: self.expected,
                    got,
                });
            }
            self.pending.extend_from_slice(bytes);
            Ok(())
        };
        match &mut self.input {
            Input::Bypass => emit(chunk)?,
            Input::Raw => emit(&chunk[..chunk.len().min(remaining)])?,
            #[cfg(feature = "deflate")]
            Input::DeflateHeader(first) => {
                let (cmf, rest) = match first.take() {
                    Some(cmf) => (cmf, chunk),
                    None => (chunk[0], &chunk[1..]),
                };
                if let Some((&flg, rest)) = rest.split_first() {
                    let header = [cmf, flg];
                    // RFC 1950 CM, CINFO and FCHECK. TIFF supplies no preset dictionary.
                    let wrapped = cmf & 15 == 8
                        && cmf >> 4 <= 7
                        && flg & 32 == 0
                        && u16::from_be_bytes(header).is_multiple_of(31);
                    let mut inflater = flate2::Decompress::new(wrapped);
                    let mut ended = false;
                    inflate(&mut inflater, &mut ended, &header, &mut emit)?;
                    inflate(&mut inflater, &mut ended, rest, emit)?;
                    self.input = Input::Deflate(inflater, ended);
                } else {
                    *first = Some(cmf);
                }
            }
            Input::Lzw(lzw) => lzw.push(chunk, emit)?,
            #[cfg(feature = "deflate")]
            Input::Deflate(inflater, ended) => inflate(inflater, ended, chunk, emit)?,
            #[cfg(feature = "zstd")]
            Input::Zstd(zstd) => zstd.push(chunk, emit)?,
            Input::Unstarted => unreachable!(),
        }
        let row_count = (self.pending.len() / self.stride) as u32;
        let batch = if row_count == 0 {
            None
        } else {
            let n = row_count as usize * self.stride;
            let block = decode_block(
                &self.pending[..n],
                &self.layout,
                &BlockDecodeOptions::new(row_count),
            )?;
            let first_row = self.row;
            self.row += row_count;
            self.pending.drain(..n);
            Some(StreamingRowBatch {
                first_row,
                row_count,
                block,
            })
        };
        self.failed = false;
        Ok(batch)
    }

    /// Verify the exact decoded length and any required codec end marker, consuming this decoder.
    pub fn finish(self) -> Result<(), CodecError> {
        if self.failed {
            return Err(CodecError::Unsupported(
                "streaming decoder previously failed".into(),
            ));
        }
        let got = self.row as usize * self.stride + self.pending.len();
        if got != self.expected {
            return Err(CodecError::SizeMismatch {
                expected: self.expected,
                got,
            });
        }
        match self.input {
            #[cfg(feature = "deflate")]
            Input::Deflate(_, false) => Err(CodecError::Deflate("truncated deflate stream".into())),
            #[cfg(feature = "zstd")]
            Input::Zstd(state) if !state.ended() => Err(CodecError::ZstdHeader("truncated frame")),
            _ => Ok(()),
        }
    }
}

#[cfg(feature = "deflate")]
fn inflate(
    inflater: &mut flate2::Decompress,
    ended: &mut bool,
    mut chunk: &[u8],
    mut emit: impl FnMut(&[u8]) -> Result<(), CodecError>,
) -> Result<(), CodecError> {
    let mut buf = [0; 8192];
    while !*ended {
        let (before_in, before_out) = (inflater.total_in(), inflater.total_out());
        let status = inflater
            .decompress(chunk, &mut buf, flate2::FlushDecompress::None)
            .map_err(|e| CodecError::Deflate(e.to_string()))?;
        let read = (inflater.total_in() - before_in) as usize;
        let written = (inflater.total_out() - before_out) as usize;
        chunk = &chunk[read..];
        emit(&buf[..written])?;
        *ended = status == flate2::Status::StreamEnd;
        if *ended || (chunk.is_empty() && written < buf.len()) {
            return Ok(());
        }
        if read == 0 && written == 0 {
            return Err(CodecError::Deflate("inflate made no progress".into()));
        }
    }
    Ok(())
}
