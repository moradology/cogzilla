//! Miniature PROJ GeoTIFF (GTG) grid writer for offline tests (#789).
//!
//! Writes little-endian classic TIFF with every IFD and tag array first and the tile data
//! after, the layout `cdn.proj.org` grids use, so range readers fetch the header once and
//! then only the blocks they touch. Bands are Float32, uncompressed, `PlanarConfiguration=2`.

/// One grid image; `children` become its `SubIFDs` (tag 330).
#[derive(Debug, Clone)]
pub struct GtgGridSpec {
    pub width: u32,
    pub height: u32,
    /// Tiepoint longitude/latitude of pixel `(0, 0)` (its centre when `pixel_is_point`).
    pub west: f64,
    pub north: f64,
    pub res_lon: f64,
    pub res_lat: f64,
    pub pixel_is_point: bool,
    /// Geographic CRS EPSG written to `GeographicTypeGeoKey`.
    pub epsg: u16,
    /// Square tile size (multiple of 16).
    pub tile: u32,
    /// `(DESCRIPTION, UNITTYPE, row-major values)` per band.
    pub bands: Vec<(String, String, Vec<f32>)>,
    /// Extra dataset-level `GDAL_METADATA` items.
    pub items: Vec<(String, String)>,
    pub children: Vec<GtgGridSpec>,
}

impl GtgGridSpec {
    /// A grid whose band `k` samples `f(k, lon, lat)` at each pixel's tiepoint-relative position
    /// (the centre for `PixelIsArea`, the node for `PixelIsPoint`).
    #[allow(clippy::too_many_arguments)]
    pub fn from_fn(
        width: u32,
        height: u32,
        west: f64,
        north: f64,
        res: f64,
        pixel_is_point: bool,
        bands: &[(&str, &str)],
        f: impl Fn(usize, f64, f64) -> f64,
    ) -> Self {
        let half = if pixel_is_point { 0.0 } else { 0.5 };
        let bands = bands
            .iter()
            .enumerate()
            .map(|(k, (desc, unit))| {
                let vals = (0..height)
                    .flat_map(|r| (0..width).map(move |c| (r, c)))
                    .map(|(r, c)| {
                        let lon = west + (f64::from(c) + half) * res;
                        let lat = north - (f64::from(r) + half) * res;
                        f(k, lon, lat) as f32
                    })
                    .collect();
                ((*desc).to_string(), (*unit).to_string(), vals)
            })
            .collect();
        Self {
            width,
            height,
            west,
            north,
            res_lon: res,
            res_lat: res,
            pixel_is_point,
            epsg: 4326,
            tile: 16,
            bands,
            items: Vec::new(),
            children: Vec::new(),
        }
    }

    #[must_use]
    pub fn item(mut self, name: &str, value: &str) -> Self {
        self.items.push((name.into(), value.into()));
        self
    }

    #[must_use]
    pub fn epsg(mut self, epsg: u16) -> Self {
        self.epsg = epsg;
        self
    }

    #[must_use]
    pub fn child(mut self, child: Self) -> Self {
        self.children.push(child);
        self
    }

    fn tiles(&self) -> (u32, u32) {
        (
            self.width.div_ceil(self.tile),
            self.height.div_ceil(self.tile),
        )
    }

    fn xml(&self) -> String {
        let mut s = String::from("<GDALMetadata>");
        for (k, v) in &self.items {
            s += &format!("<Item name=\"{k}\">{v}</Item>");
        }
        for (b, (desc, unit, _)) in self.bands.iter().enumerate() {
            s += &format!(
                "<Item name=\"DESCRIPTION\" sample=\"{b}\" role=\"description\">{desc}</Item>"
            );
            s += &format!("<Item name=\"UNITTYPE\" sample=\"{b}\" role=\"unittype\">{unit}</Item>");
        }
        s + "</GDALMetadata>\0"
    }

    /// Tile payloads in TIFF order (band-major for planar), each `tile*tile` f32 LE.
    fn tile_payloads(&self) -> Vec<Vec<u8>> {
        let (across, down) = self.tiles();
        let t = self.tile;
        let mut out = Vec::new();
        for (_, _, vals) in &self.bands {
            for ty in 0..down {
                for tx in 0..across {
                    let mut tile = Vec::with_capacity((t * t * 4) as usize);
                    for r in 0..t {
                        for c in 0..t {
                            let (x, y) = (tx * t + c, ty * t + r);
                            let v = if x < self.width && y < self.height {
                                vals[(y * self.width + x) as usize]
                            } else {
                                0.0
                            };
                            tile.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                    out.push(tile);
                }
            }
        }
        out
    }
}

/// A tag `(id, type, count, raw LE value bytes)`.
type Tag = (u16, u16, u32, Vec<u8>);

fn u16s(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn u32s(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn f64s(v: &[f64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Write `grids` as chained top-level IFDs, each followed by its `SubIFDs` subtree.
pub fn build_gtg(grids: &[GtgGridSpec]) -> Vec<u8> {
    // Pre-order flatten: (spec, parent index, is top-level).
    let mut flat: Vec<(&GtgGridSpec, Option<usize>)> = Vec::new();
    fn walk<'a>(
        g: &'a GtgGridSpec,
        parent: Option<usize>,
        flat: &mut Vec<(&'a GtgGridSpec, Option<usize>)>,
    ) {
        let me = flat.len();
        flat.push((g, parent));
        for c in &g.children {
            walk(c, Some(me), flat);
        }
    }
    for g in grids {
        walk(g, None, &mut flat);
    }
    let payloads: Vec<Vec<Vec<u8>>> = flat.iter().map(|(g, _)| g.tile_payloads()).collect();

    // Tags with placeholder offsets; sizes do not depend on offset values.
    let tags_for = |g: &GtgGridSpec, tile_offs: &[u32], sub_offs: &[u32]| -> Vec<Tag> {
        let n = g.bands.len() as u16;
        let (across, down) = g.tiles();
        let n_tiles = across * down * u32::from(n);
        let counts = vec![g.tile * g.tile * 4; n_tiles as usize];
        let mut tags: Vec<Tag> = vec![
            (254, 4, 1, u32s(&[0])),
            (256, 4, 1, u32s(&[g.width])),
            (257, 4, 1, u32s(&[g.height])),
            (258, 3, u32::from(n), u16s(&vec![32; n as usize])),
            (259, 3, 1, u16s(&[1])),
            (262, 3, 1, u16s(&[1])),
            (277, 3, 1, u16s(&[n])),
            (284, 3, 1, u16s(&[2])),
            (322, 4, 1, u32s(&[g.tile])),
            (323, 4, 1, u32s(&[g.tile])),
            (324, 4, n_tiles, u32s(tile_offs)),
            (325, 4, n_tiles, u32s(&counts)),
        ];
        if !g.children.is_empty() {
            tags.push((330, 13, g.children.len() as u32, u32s(sub_offs)));
        }
        tags.push((339, 3, u32::from(n), u16s(&vec![3; n as usize])));
        tags.push((33550, 12, 3, f64s(&[g.res_lon, g.res_lat, 0.0])));
        tags.push((33922, 12, 6, f64s(&[0.0, 0.0, 0.0, g.west, g.north, 0.0])));
        let raster = if g.pixel_is_point { 2 } else { 1 };
        tags.push((
            34735,
            3,
            16,
            u16s(&[
                1, 1, 0, 3, 1024, 0, 1, 2, 1025, 0, 1, raster, 2048, 0, 1, g.epsg,
            ]),
        ));
        let xml = g.xml();
        tags.push((42112, 2, xml.len() as u32, xml.into_bytes()));
        tags
    };
    let ifd_size = |tags: &[Tag]| -> usize {
        let out_of_line: usize = tags
            .iter()
            .filter(|t| t.3.len() > 4)
            .map(|t| t.3.len().next_multiple_of(2))
            .sum();
        2 + 12 * tags.len() + 4 + out_of_line
    };

    // Layout pass.
    let mut ifd_offsets = Vec::with_capacity(flat.len());
    let mut at = 8usize;
    for (g, _) in &flat {
        let (across, down) = g.tiles();
        let n_tiles = (across * down) as usize * g.bands.len();
        let tags = tags_for(g, &vec![0; n_tiles], &vec![0; g.children.len()]);
        ifd_offsets.push(at as u32);
        at += ifd_size(&tags);
    }
    let mut tile_offsets: Vec<Vec<u32>> = Vec::with_capacity(flat.len());
    for p in &payloads {
        tile_offsets.push(
            p.iter()
                .map(|t| {
                    let o = at as u32;
                    at += t.len();
                    o
                })
                .collect(),
        );
    }

    // Write pass.
    let mut buf = Vec::with_capacity(at);
    buf.extend_from_slice(b"II");
    buf.extend_from_slice(&42u16.to_le_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes());
    for (i, (g, parent)) in flat.iter().enumerate() {
        let subs: Vec<u32> = (0..flat.len())
            .filter(|&j| flat[j].1 == Some(i))
            .map(|j| ifd_offsets[j])
            .collect();
        let tags = tags_for(g, &tile_offsets[i], &subs);
        // Next top-level sibling (only top-level IFDs are chained).
        let next = if parent.is_none() {
            (i + 1..flat.len())
                .find(|&j| flat[j].1.is_none())
                .map_or(0, |j| ifd_offsets[j])
        } else {
            0
        };
        debug_assert_eq!(buf.len(), ifd_offsets[i] as usize);
        let mut data_at = buf.len() + 2 + 12 * tags.len() + 4;
        let mut data = Vec::new();
        buf.extend_from_slice(&(tags.len() as u16).to_le_bytes());
        for (id, ty, count, raw) in &tags {
            buf.extend_from_slice(&id.to_le_bytes());
            buf.extend_from_slice(&ty.to_le_bytes());
            buf.extend_from_slice(&count.to_le_bytes());
            if raw.len() <= 4 {
                let mut v = raw.clone();
                v.resize(4, 0);
                buf.extend_from_slice(&v);
            } else {
                buf.extend_from_slice(&(data_at as u32).to_le_bytes());
                data.extend_from_slice(raw);
                if raw.len() % 2 == 1 {
                    data.push(0);
                }
                data_at += raw.len().next_multiple_of(2);
            }
        }
        buf.extend_from_slice(&next.to_le_bytes());
        buf.extend_from_slice(&data);
    }
    for p in payloads {
        for t in p {
            buf.extend_from_slice(&t);
        }
    }
    buf
}
