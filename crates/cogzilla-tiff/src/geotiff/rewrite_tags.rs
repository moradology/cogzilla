//! Retain original IFD payloads that the public index interprets lossily.
use super::*;
use bytes::Buf;

#[derive(Debug, Default, Clone, Copy)]
pub(super) struct RewriteTags<'a> {
    pub xml: Option<&'a [u8]>,
    pub colors: Option<&'a [u8]>,
    big_endian: bool,
    pub palette: bool,
    pub point: bool,
}

impl<'a> RewriteTags<'a> {
    pub(super) fn read(tif: &'a [u8], index: &crate::CogIndex) -> Result<Self, TiffError> {
        let mut tags = Self {
            point: index.geo_keys.raster_type == Some(2),
            big_endian: index.byte_order == ByteOrder::Big,
            palette: index.full_res().photometric == 3,
            ..Self::default()
        };
        let little = !tags.big_endian;
        let number = |mut bytes: &[u8]| {
            let n = bytes.len();
            if little {
                bytes.get_uint_le(n)
            } else {
                bytes.get_uint(n)
            }
        };
        let bad = || TiffError::Corrupt("invalid rewrite tag or IFD extent");
        let tail = |offset| tif.get(usize::try_from(offset).ok()?..);
        let (prefix, word) = if index.is_bigtiff { (8, 8) } else { (2, 4) };
        let dir = tail(index.main_ifd_offset).ok_or_else(bad)?;
        let count = number(dir.get(..prefix).ok_or_else(bad)?);
        let mut entries = dir[prefix..].chunks_exact(4 + 2 * word);
        for _ in 0..count {
            let entry = entries.next().ok_or_else(bad)?;
            let tag = number(&entry[..2]) as u16;
            let (slot, ty, size) = match tag {
                TAG_GDAL_METADATA => (&mut tags.xml, TYPE_ASCII, 1),
                TAG_COLOR_MAP => (&mut tags.colors, TYPE_SHORT, 2),
                _ => continue,
            };
            if number(&entry[2..4]) != u64::from(ty) {
                if tag == TAG_GDAL_METADATA {
                    continue;
                }
                return Err(bad());
            }
            let n = usize::try_from(number(&entry[4..4 + word]))
                .ok()
                .and_then(|n| n.checked_mul(size))
                .ok_or_else(bad)?;
            let value = &entry[4 + word..];
            let data = if n <= word {
                value
            } else {
                tail(number(value)).ok_or_else(bad)?
            };
            *slot = Some(data.get(..n).ok_or_else(bad)?);
        }
        if tags.palette && tags.colors.is_none() {
            return Err(bad());
        }
        Ok(tags)
    }

    pub(super) fn payload_bytes(self, levels: usize) -> u128 {
        self.xml.map_or(0, |v| v.len() as u128)
            + self.colors.map_or(0, |v| v.len() as u128 * levels as u128)
    }

    pub(super) fn push_colors(self, b: &mut IfdBuilder) {
        if let Some(colors) = self.colors {
            let mut bytes = colors.to_vec();
            if self.big_endian {
                for value in bytes.chunks_exact_mut(2) {
                    value.swap(0, 1);
                }
            }
            b.push_raw(TAG_COLOR_MAP, TYPE_SHORT, (bytes.len() / 2) as u64, bytes);
        }
    }
}
