//! Decoded tile container shared across CPU and expression statistics paths.

use std::sync::Arc;

pub(super) enum StatsTiles {
    Chunky {
        tiles: Vec<Option<Arc<cogzilla_codec::DecodedTile>>>,
    },
    Planar {
        band_tiles: Vec<Vec<Option<Arc<cogzilla_codec::DecodedTile>>>>,
    },
}
