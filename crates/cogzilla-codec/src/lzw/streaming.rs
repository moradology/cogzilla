use super::{CLEAR_CODE, CodecError, DictionaryCursor, EOI_CODE, MAX_TABLE};

/// Unlike the flat decoder, streaming cannot reference phrases in previously returned output.
/// Store (prefix code, final byte) pairs, sharing TIFF early-change allocation with the flat table.
#[derive(Debug)]
pub(crate) struct StreamingLzw {
    table: Vec<(u16, u8)>,
    cursor: DictionaryCursor,
    previous: Option<u16>,
    bits: u32,
    count: u32,
    phrase: Vec<u8>,
    needs_clear: bool,
    ended: bool,
}

impl StreamingLzw {
    pub(crate) fn new() -> Self {
        Self {
            table: vec![(0, 0); MAX_TABLE],
            cursor: DictionaryCursor::reset(),
            previous: None,
            bits: 0,
            count: 0,
            phrase: Vec::new(),
            needs_clear: true,
            ended: false,
        }
    }

    pub(crate) fn push(
        &mut self,
        input: &[u8],
        mut emit: impl FnMut(&[u8]) -> Result<(), CodecError>,
    ) -> Result<(), CodecError> {
        for &byte in input {
            if self.ended {
                break;
            }
            self.bits = (self.bits << 8) | u32::from(byte);
            self.count += 8;
            if self.count < self.cursor.code_bits {
                continue;
            }
            self.count -= self.cursor.code_bits;
            let code = (self.bits >> self.count) as u16;
            self.bits &= (1 << self.count) - 1;
            if self.needs_clear && code != CLEAR_CODE {
                return Err(CodecError::Lzw("missing initial CLEAR"));
            }
            match code {
                CLEAR_CODE => {
                    self.needs_clear = false;
                    self.cursor = DictionaryCursor::reset();
                    self.previous = None;
                }
                EOI_CODE => self.ended = true,
                _ => {
                    // KwKwK denotes the previous phrase followed by its own first byte.
                    let mut prefix = if code == self.cursor.next_code {
                        self.previous
                            .ok_or(CodecError::Lzw("missing previous phrase"))?
                    } else if code < self.cursor.next_code {
                        code
                    } else {
                        return Err(CodecError::Lzw("out-of-range LZW code"));
                    };
                    self.phrase.clear();
                    while prefix >= 256 {
                        let (parent, suffix) = self.table[usize::from(prefix)];
                        self.phrase.push(suffix);
                        prefix = parent;
                    }
                    let first = prefix as u8;
                    self.phrase.push(first);
                    self.phrase.reverse();
                    if code == self.cursor.next_code {
                        self.phrase.push(first);
                    }
                    emit(&self.phrase)?;
                    if let Some(previous) = self.previous
                        && usize::from(self.cursor.next_code) < MAX_TABLE
                    {
                        self.table[self.cursor.allocate::<true>()] = (previous, first);
                    }
                    self.previous = Some(code);
                }
            }
        }
        Ok(())
    }
}
