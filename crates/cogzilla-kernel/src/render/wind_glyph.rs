//! WMO wind barbs and quiver arrows: anti-aliased signed-distance glyphs drawn onto transparent
//! RGBA8 at the nodes of a global pixel lattice, so a glyph near a tile edge draws identically in
//! every tile that touches it.

/// Knots per metre per second.
pub const KNOTS_PER_MPS: f64 = 1.943_844;
/// Default glyph lattice spacing, output pixels.
pub const DEFAULT_GLYPH_SPACING: u32 = 40;
/// Smallest and largest glyph lattice spacing, output pixels.
pub const GLYPH_SPACING_RANGE: (u32, u32) = (12, 128);
/// Default stroke width, output pixels.
pub const DEFAULT_GLYPH_LINE_WIDTH: f32 = 1.5;
/// Default quiver scale: the speed, in the request's units, drawn one lattice spacing long.
pub const DEFAULT_QUIVER_SCALE: f32 = 20.0;
/// Fastest wind a barb draws, knots: faster (or non-finite) speeds draw as this, so a finite
/// fill value such as `1e20` cannot ask for millions of pennants.
pub const MAX_BARB_KNOTS: f64 = 500.0;
/// Smallest halo a glyph render reads around its output, output pixels.
pub const MIN_GLYPH_HALO: usize = 24;

/// Which glyph marks each lattice node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GlyphKind {
    /// WMO wind barb: a staff into the wind with pennants (50 kt), feathers (10 kt) and half
    /// feathers (5 kt); a circle when calm.
    WindBarbs,
    /// An arrow downstream, its length proportional to speed.
    Quiver,
}

/// Units of the `(U, V)` components.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SpeedUnits {
    #[default]
    MetersPerSecond,
    Knots,
}

impl SpeedUnits {
    /// `speed` (in these units) in knots.
    pub fn to_knots(self, speed: f64) -> f64 {
        match self {
            Self::MetersPerSecond => speed * KNOTS_PER_MPS,
            Self::Knots => speed,
        }
    }
}

impl std::str::FromStr for SpeedUnits {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "m/s" => Ok(Self::MetersPerSecond),
            "kt" => Ok(Self::Knots),
            _ => Err(format!("invalid units '{s}' (expected m/s or kt)")),
        }
    }
}

/// How the glyphs of one render look.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlyphStyle {
    pub kind: GlyphKind,
    pub units: SpeedUnits,
    /// Lattice spacing, output pixels.
    pub spacing: u32,
    /// Stroke width, output pixels.
    pub line_width: f32,
    /// Glyph colour (opaque RGB; coverage becomes alpha).
    pub color: [u8; 3],
    /// Quiver only: speed, in `units`, drawn one `spacing` long.
    pub scale: f32,
}

impl GlyphStyle {
    pub const fn new(kind: GlyphKind) -> Self {
        Self {
            kind,
            units: SpeedUnits::MetersPerSecond,
            spacing: DEFAULT_GLYPH_SPACING,
            line_width: DEFAULT_GLYPH_LINE_WIDTH,
            color: [0, 0, 0],
            scale: DEFAULT_QUIVER_SCALE,
        }
    }

    fn staff_len(&self) -> f32 {
        self.spacing as f32 * 0.75
    }

    fn feather_len(&self) -> f32 {
        self.staff_len() * 0.4
    }

    fn max_arrow_len(&self) -> f32 {
        self.spacing as f32 * 0.95
    }

    /// Farthest any drawn pixel lies from its lattice node, output pixels.
    pub fn radius_px(&self) -> f32 {
        let pad = self.line_width + 2.0;
        match self.kind {
            GlyphKind::WindBarbs => self.staff_len() + self.feather_len() + pad,
            GlyphKind::Quiver => self.max_arrow_len() / 2.0 + pad,
        }
    }

    /// Halo to read around an output so glyphs of nodes outside it still draw into it.
    pub fn halo_px(&self) -> usize {
        (self.radius_px().ceil() as usize).max(MIN_GLYPH_HALO)
    }
}

/// The wind at one lattice node: earth-relative components, latitude, and the clockwise angle
/// from true north to the output grid's `+y` (its convergence; `0` on north-up grids).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlyphVector {
    pub east: f32,
    pub north: f32,
    pub lat_deg: f64,
    pub screen_convergence_rad: f64,
}

/// The parts of a WMO barb for one wind speed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BarbShape {
    /// Below 2.5 kt: a circle and no staff.
    pub calm: bool,
    /// Speed rounded to the nearest 5 kt.
    pub knots: u32,
    pub pennants: u32,
    pub full: u32,
    pub half: u32,
    /// Southern Hemisphere: features on the other side of the staff.
    pub southern: bool,
}

/// The barb parts for `speed_kt` (capped at [`MAX_BARB_KNOTS`]) at `lat_deg`.
pub fn barb_shape(speed_kt: f64, lat_deg: f64) -> BarbShape {
    let speed_kt = if speed_kt.is_nan() {
        0.0
    } else {
        speed_kt.min(MAX_BARB_KNOTS)
    };
    let calm = speed_kt < 2.5;
    let knots = if calm {
        0
    } else {
        ((speed_kt / 5.0).round() * 5.0) as u32
    };
    BarbShape {
        calm,
        knots,
        pennants: knots / 50,
        full: knots % 50 / 10,
        half: knots % 10 / 5,
        southern: lat_deg < 0.0,
    }
}

/// Compass bearing (degrees clockwise from north) a barb's staff points: where the wind comes from.
pub fn barb_staff_bearing_deg(east: f32, north: f32) -> f64 {
    f64::from(-east)
        .atan2(f64::from(-north))
        .to_degrees()
        .rem_euclid(360.0)
}

/// Compass bearing a quiver arrow points: where the wind goes.
pub fn quiver_bearing_deg(east: f32, north: f32) -> f64 {
    f64::from(east)
        .atan2(f64::from(north))
        .to_degrees()
        .rem_euclid(360.0)
}

type P = (f32, f32);

enum Shape {
    /// Capsule of half-width `w` around a segment.
    Segment(P, P, f32),
    /// Filled triangle.
    Triangle(P, P, P),
    /// Circle outline of radius `r` and half-width `w`.
    Ring(f32, f32),
}

fn sub(a: P, b: P) -> P {
    (a.0 - b.0, a.1 - b.1)
}

fn dot(a: P, b: P) -> f32 {
    a.0 * b.0 + a.1 * b.1
}

fn seg_dist(p: P, a: P, b: P) -> f32 {
    let (pa, ba) = (sub(p, a), sub(b, a));
    let len2 = dot(ba, ba);
    let t = if len2 > 0.0 {
        (dot(pa, ba) / len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let d = (pa.0 - ba.0 * t, pa.1 - ba.1 * t);
    dot(d, d).sqrt()
}

fn cross(a: P, b: P) -> f32 {
    a.0 * b.1 - a.1 * b.0
}

/// Signed distance to a triangle, negative inside.
fn tri_dist(p: P, a: P, b: P, c: P) -> f32 {
    let edge = seg_dist(p, a, b)
        .min(seg_dist(p, b, c))
        .min(seg_dist(p, c, a));
    let (s1, s2, s3) = (
        cross(sub(b, a), sub(p, a)),
        cross(sub(c, b), sub(p, b)),
        cross(sub(a, c), sub(p, c)),
    );
    let inside = (s1 >= 0.0 && s2 >= 0.0 && s3 >= 0.0) || (s1 <= 0.0 && s2 <= 0.0 && s3 <= 0.0);
    if inside { -edge } else { edge }
}

impl Shape {
    /// Pixel coverage in `[0, 1]` at offset `p` from the node (a one-pixel linear ramp).
    fn coverage(&self, p: P) -> f32 {
        let d = match *self {
            Self::Segment(a, b, w) => seg_dist(p, a, b) - w,
            Self::Triangle(a, b, c) => tri_dist(p, a, b, c),
            Self::Ring(r, w) => (dot(p, p).sqrt() - r).abs() - w,
        };
        (0.5 - d).clamp(0.0, 1.0)
    }

    /// `[min_x, min_y, max_x, max_y]` offsets outside which coverage is zero. Coverage needs a
    /// signed distance below `0.5`; the extra pixel keeps rounding in the distance far away.
    fn bounds(&self) -> [f32; 4] {
        let (lo, hi, pad) = match *self {
            Self::Segment(a, b, w) => (
                (a.0.min(b.0), a.1.min(b.1)),
                (a.0.max(b.0), a.1.max(b.1)),
                w,
            ),
            Self::Triangle(a, b, c) => (
                (a.0.min(b.0).min(c.0), a.1.min(b.1).min(c.1)),
                (a.0.max(b.0).max(c.0), a.1.max(b.1).max(c.1)),
                0.0,
            ),
            Self::Ring(r, w) => ((-r, -r), (r, r), w),
        };
        [
            lo.0 - pad - 1.5,
            lo.1 - pad - 1.5,
            hi.0 + pad + 1.5,
            hi.1 + pad + 1.5,
        ]
    }
}

/// Screen (`x` right, `y` down) unit vector the wind blows toward, and its speed.
fn screen_wind(g: &GlyphVector) -> Option<(P, f32)> {
    let speed = f64::from(g.east).hypot(f64::from(g.north));
    if !speed.is_finite() {
        return None;
    }
    // Earth → output grid is the inverse rotation of grid → earth.
    let (gx, gy) =
        super::vector_field::rotate_uv_grid_to_earth(g.east, g.north, -g.screen_convergence_rad);
    let n = f64::from(gx).hypot(f64::from(gy));
    let dir = if n > 0.0 {
        ((f64::from(gx) / n) as f32, (-f64::from(gy) / n) as f32)
    } else {
        (0.0, -1.0)
    };
    Some((dir, speed as f32))
}

fn barb_shapes(style: &GlyphStyle, g: &GlyphVector, out: &mut Vec<Shape>) {
    let Some((toward, speed)) = screen_wind(g) else {
        return;
    };
    let w = style.line_width / 2.0;
    let shape = barb_shape(style.units.to_knots(f64::from(speed)), g.lat_deg);
    let staff = style.staff_len();
    if shape.calm {
        out.push(Shape::Ring((staff * 0.15).max(3.0), w));
        return;
    }
    let d = (-toward.0, -toward.1);
    // Right of the staff (looking out from the station) in the north, left in the south.
    let side = if shape.southern {
        (d.1, -d.0)
    } else {
        (-d.1, d.0)
    };
    let at = |s: f32| (d.0 * s, d.1 * s);
    out.push(Shape::Segment((0.0, 0.0), at(staff), w));
    let fl = style.feather_len();
    let (mut pw, mut gap) = (staff * 0.18, staff * 0.13);
    let need = shape.pennants as f32 * pw + (shape.full + shape.half + 1) as f32 * gap;
    if need > staff * 0.85 {
        let k = staff * 0.85 / need;
        (pw, gap) = (pw * k, gap * k);
    }
    let feather = |s: f32, len: f32| {
        let a = at(s);
        (
            a,
            (
                a.0 + (side.0 * 0.94 + d.0 * 0.34) * len,
                a.1 + (side.1 * 0.94 + d.1 * 0.34) * len,
            ),
        )
    };
    let mut pos = staff;
    for _ in 0..shape.pennants {
        let (a, b) = (at(pos), at(pos - pw));
        out.push(Shape::Triangle(
            a,
            b,
            (a.0 + side.0 * fl, a.1 + side.1 * fl),
        ));
        pos -= pw;
    }
    if shape.pennants > 0 {
        pos -= gap * 0.5;
    }
    for _ in 0..shape.full {
        let (a, b) = feather(pos, fl);
        out.push(Shape::Segment(a, b, w));
        pos -= gap;
    }
    if shape.half > 0 {
        if shape.pennants + shape.full == 0 {
            pos -= gap;
        }
        let (a, b) = feather(pos, fl * 0.5);
        out.push(Shape::Segment(a, b, w));
    }
}

fn quiver_shapes(style: &GlyphStyle, g: &GlyphVector, out: &mut Vec<Shape>) {
    let Some((d, speed)) = screen_wind(g) else {
        return;
    };
    let len = (speed / style.scale * style.spacing as f32).min(style.max_arrow_len());
    if len.is_nan() || len < 1.0 {
        return;
    }
    let w = style.line_width / 2.0;
    let tip = (d.0 * len / 2.0, d.1 * len / 2.0);
    let head = (len * 0.4).min(4.0 + 2.0 * style.line_width);
    let half = head * 0.55;
    let base = (tip.0 - d.0 * head, tip.1 - d.1 * head);
    let perp = (-d.1, d.0);
    out.push(Shape::Segment(
        (-tip.0, -tip.1),
        (tip.0 - d.0 * head * 0.8, tip.1 - d.1 * head * 0.8),
        w,
    ));
    out.push(Shape::Triangle(
        tip,
        (base.0 + perp.0 * half, base.1 + perp.1 * half),
        (base.0 - perp.0 * half, base.1 - perp.1 * half),
    ));
}

/// Draw `style` glyphs onto transparent RGBA8 for a padded `width × height` grid, returning only
/// its interior (`halo` pixels cropped from each side).
///
/// Nodes sit on pixels whose global indices (`origin` + local column / row) are multiples of
/// `style.spacing`; `sample(col, row)` gives the wind at a node's pixel (`None` draws nothing).
/// Glyph geometry is computed relative to its node and coverage composited with `max`, so a
/// glyph draws the same pixels in every grid that holds its node and reaches them.
pub fn render_wind_glyphs(
    width: usize,
    height: usize,
    halo: usize,
    origin: (i64, i64),
    style: &GlyphStyle,
    mut sample: impl FnMut(usize, usize) -> Option<GlyphVector>,
) -> Vec<u8> {
    let (ow, oh) = (
        width.saturating_sub(2 * halo),
        height.saturating_sub(2 * halo),
    );
    let mut alpha = vec![0f32; ow * oh];
    let spacing = i64::from(style.spacing.max(1));
    // Offset of the first node: `-o mod spacing`, without negating `o` (which overflows at i64::MIN).
    let first = |o: i64| ((spacing - o.rem_euclid(spacing)) % spacing) as usize;
    let reach = style.radius_px().ceil() as i64;
    let mut shapes = Vec::new();
    for r in (first(origin.1)..height).step_by(spacing as usize) {
        for c in (first(origin.0)..width).step_by(spacing as usize) {
            let Some(g) = sample(c, r) else { continue };
            shapes.clear();
            match style.kind {
                GlyphKind::WindBarbs => barb_shapes(style, &g, &mut shapes),
                GlyphKind::Quiver => quiver_shapes(style, &g, &mut shapes),
            }
            if shapes.is_empty() {
                continue;
            }
            // Node and interior pixel offsets, both in padded-grid pixels.
            let (nc, nr, h) = (c as i64, r as i64, halo as i64);
            // Composite shape by shape over its own bounds (within the glyph's reach): coverage is
            // zero outside them and `max` is order-independent, so this equals the per-pixel max
            // over every shape across the whole reach square.
            for shape in &shapes {
                let [x0, y0, x1, y1] = shape.bounds();
                let span = |lo: f32, hi: f32, node: i64, len: usize| {
                    (node - h + (lo.floor() as i64).max(-reach)).max(0)
                        ..(node - h + (hi.ceil() as i64).min(reach) + 1).min(len as i64)
                };
                let cols = span(x0, x1, nc, ow);
                for y in span(y0, y1, nr, oh) {
                    let py = (y + h - nr) as f32;
                    let row = &mut alpha[y as usize * ow..][..ow];
                    for x in cols.clone() {
                        let a = &mut row[x as usize];
                        *a = a.max(shape.coverage(((x + h - nc) as f32, py)));
                    }
                }
            }
        }
    }
    let [cr, cg, cb] = style.color;
    alpha
        .into_iter()
        .flat_map(|a| {
            let a = (a * 255.0).round() as u8;
            if a == 0 { [0; 4] } else { [cr, cg, cb, a] }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn draw(style: &GlyphStyle, east: f32, north: f32, lat: f64) -> (usize, Vec<u8>) {
        let n = 2 * style.halo_px() + 1;
        let g = GlyphVector {
            east,
            north,
            lat_deg: lat,
            screen_convergence_rad: 0.0,
        };
        // One node, at the centre pixel.
        let c = n as i64 / 2;
        let spacing = i64::from(style.spacing);
        let rgba = render_wind_glyphs(n, n, 0, (spacing - c, spacing - c), style, |x, y| {
            (x as i64 == c && y as i64 == c).then_some(g)
        });
        (n, rgba)
    }

    fn alpha_at(rgba: &[u8], n: usize, dx: i64, dy: i64) -> u8 {
        let c = n as i64 / 2;
        rgba[(((c + dy) * n as i64 + c + dx) * 4 + 3) as usize]
    }

    /// Coverage-weighted mean offset of the drawn pixels from the node.
    fn centroid(rgba: &[u8], n: usize) -> (f64, f64) {
        let c = (n / 2) as f64;
        let (mut sx, mut sy, mut sw) = (0.0, 0.0, 0.0);
        for (i, px) in rgba.chunks_exact(4).enumerate() {
            let a = f64::from(px[3]);
            sx += a * ((i % n) as f64 - c);
            sy += a * ((i / n) as f64 - c);
            sw += a;
        }
        (sx / sw, sy / sw)
    }

    #[test]
    fn barb_rounding_follows_wmo_five_knot_steps() {
        assert!(barb_shape(2.4, 10.0).calm);
        assert_eq!(
            barb_shape(2.6, 10.0),
            BarbShape {
                calm: false,
                knots: 5,
                pennants: 0,
                full: 0,
                half: 1,
                southern: false
            }
        );
        assert_eq!(
            barb_shape(7.5, 10.0),
            BarbShape {
                calm: false,
                knots: 10,
                pennants: 0,
                full: 1,
                half: 0,
                southern: false
            }
        );
        let fifty = barb_shape(SpeedUnits::MetersPerSecond.to_knots(25.72), 10.0);
        assert_eq!(
            (fifty.knots, fifty.pennants, fifty.full, fifty.half),
            (50, 1, 0, 0)
        );
        assert_eq!(
            barb_shape(65.0, -5.0),
            BarbShape {
                calm: false,
                knots: 65,
                pennants: 1,
                full: 1,
                half: 1,
                southern: true
            }
        );
    }

    #[test]
    fn eastward_fifty_knot_barb_points_west_and_quiver_points_east() {
        assert_eq!(barb_staff_bearing_deg(25.72, 0.0), 270.0);
        assert_eq!(quiver_bearing_deg(25.72, 0.0), 90.0);
        let style = GlyphStyle::new(GlyphKind::WindBarbs);
        let (n, rgba) = draw(&style, 25.72, 0.0, 30.0);
        let staff = style.staff_len() as i64;
        assert_eq!(alpha_at(&rgba, n, -staff / 2, 0), 255, "staff runs west");
        assert_eq!(alpha_at(&rgba, n, staff / 2, 0), 0, "nothing east");
        // A filled pennant at the tip, on the north side in the north.
        assert_eq!(alpha_at(&rgba, n, -staff + 2, -3), 255);
        assert_eq!(alpha_at(&rgba, n, -staff + 2, 3), 0);

        let quiver = GlyphStyle::new(GlyphKind::Quiver);
        let (n, rgba) = draw(&quiver, 25.72, 0.0, 30.0);
        let (cx, cy) = centroid(&rgba, n);
        assert!(cy.abs() < 0.5, "{cy}");
        // The arrowhead's mass sits downstream (east).
        assert!(cx > 1.0, "{cx}");
        assert_eq!(alpha_at(&rgba, n, 10, 0), 255);
    }

    #[test]
    fn calm_draws_a_ring_without_a_staff() {
        let style = GlyphStyle::new(GlyphKind::WindBarbs);
        let (n, rgba) = draw(&style, 0.5, 0.5, 30.0);
        let r = (style.staff_len() * 0.15).max(3.0).round() as i64;
        assert!(alpha_at(&rgba, n, r, 0) > 128 && alpha_at(&rgba, n, 0, -r) > 128);
        assert_eq!(alpha_at(&rgba, n, 0, 0), 0);
        assert_eq!(alpha_at(&rgba, n, -2 * r - 4, 0), 0);
    }

    #[test]
    fn feathers_count_and_flip_sides_across_the_equator() {
        let style = GlyphStyle::new(GlyphKind::WindBarbs);
        // 7.5 kt (one full feather) and 2.6 kt (one half feather) westerlies, in knots.
        let kt = GlyphStyle {
            units: SpeedUnits::Knots,
            ..style
        };
        for speed in [7.5f32, 2.6] {
            let (n, north) = draw(&kt, speed, 0.0, 30.0);
            let (_, south) = draw(&kt, speed, 0.0, -30.0);
            // The staff runs west along row 0; features rise above it in the north, below in the south.
            let (_, ny) = centroid(&north, n);
            let (_, sy) = centroid(&south, n);
            assert!(ny < -0.5 && sy > 0.5, "{speed} kt: {ny} vs {sy}");
            // Mirror images about the staff.
            for y in 0..n {
                for x in 0..n {
                    assert_eq!(
                        north[(y * n + x) * 4 + 3],
                        south[((n - 1 - y) * n + x) * 4 + 3]
                    );
                }
            }
        }
        // A full feather reaches farther from the staff than a half feather.
        let reach = |speed: f32| {
            let (n, rgba) = draw(&kt, speed, 0.0, 30.0);
            (0..n)
                .filter(|y| (0..n).any(|x| rgba[(y * n + x) * 4 + 3] > 0))
                .count()
        };
        assert!(reach(7.5) > reach(2.6));
    }

    #[test]
    fn absurd_speeds_draw_a_bounded_barb_and_extreme_origins_do_not_overflow() {
        let shape = barb_shape(SpeedUnits::MetersPerSecond.to_knots(1e20), 10.0);
        assert_eq!((shape.knots, shape.pennants), (500, 10));
        assert_eq!(barb_shape(f64::INFINITY, 0.0).pennants, 10);
        let style = GlyphStyle::new(GlyphKind::WindBarbs);
        let start = std::time::Instant::now();
        let (_, rgba) = draw(&style, 1e20, 0.0, 30.0);
        assert!(rgba.chunks_exact(4).any(|p| p[3] == 255) && start.elapsed().as_secs() < 5);
        for origin in [i64::MIN, i64::MAX, i64::MIN + 1] {
            let mut nodes = Vec::new();
            render_wind_glyphs(8, 8, 0, (origin, origin), &style, |c, r| {
                nodes.push((c, r));
                None
            });
            let want = ((40 - origin.rem_euclid(40)) % 40) as usize;
            assert!(
                nodes.iter().all(|&(c, r)| c == want && r == want),
                "{origin}: {nodes:?}"
            );
        }
    }

    #[test]
    fn per_shape_bounds_match_evaluating_every_shape_over_the_whole_reach() {
        for kind in [GlyphKind::WindBarbs, GlyphKind::Quiver] {
            let style = GlyphStyle {
                spacing: 24,
                line_width: 2.5,
                ..GlyphStyle::new(kind)
            };
            let (n, halo) = (160usize, style.halo_px());
            let wind = |c: usize, r: usize| {
                let k = (c * 7 + r * 13) as f32;
                // Calm through 500 kt, all directions, both hemispheres.
                let speed = [0.4, 3.0, 9.0, 27.0, 70.0, 300.0][(c + r) % 6];
                Some(GlyphVector {
                    east: speed * k.sin(),
                    north: speed * k.cos(),
                    lat_deg: if r.is_multiple_of(2) { 20.0 } else { -20.0 },
                    screen_convergence_rad: 0.1,
                })
            };
            let fast = render_wind_glyphs(n, n, halo, (5, -7), &style, wind);
            // The pre-bounds loop: every pixel within reach, max over all of the node's shapes.
            let (ow, reach) = (n - 2 * halo, style.radius_px().ceil() as i64);
            let mut alpha = vec![0f32; ow * ow];
            let mut shapes = Vec::new();
            for r in (((24 - (-7i64).rem_euclid(24)) % 24) as usize..n).step_by(24) {
                for c in (19usize..n).step_by(24) {
                    shapes.clear();
                    match kind {
                        GlyphKind::WindBarbs => {
                            barb_shapes(&style, &wind(c, r).unwrap(), &mut shapes)
                        }
                        GlyphKind::Quiver => {
                            quiver_shapes(&style, &wind(c, r).unwrap(), &mut shapes)
                        }
                    }
                    for y in (r as i64 - reach - halo as i64).max(0)
                        ..(r as i64 + reach + 1 - halo as i64).min(ow as i64)
                    {
                        for x in (c as i64 - reach - halo as i64).max(0)
                            ..(c as i64 + reach + 1 - halo as i64).min(ow as i64)
                        {
                            let p = (
                                (x + halo as i64 - c as i64) as f32,
                                (y + halo as i64 - r as i64) as f32,
                            );
                            let a = &mut alpha[y as usize * ow + x as usize];
                            *a = shapes.iter().map(|s| s.coverage(p)).fold(*a, f32::max);
                        }
                    }
                }
            }
            let slow: Vec<u8> = alpha.iter().map(|a| (a * 255.0).round() as u8).collect();
            assert!(
                slow.iter().filter(|&&a| a > 0).count() > 300,
                "{kind:?} draws"
            );
            assert_eq!(
                fast.iter().skip(3).step_by(4).copied().collect::<Vec<_>>(),
                slow,
                "{kind:?}"
            );
        }
    }

    #[test]
    fn glyphs_draw_the_same_pixels_from_any_grid_holding_their_node() {
        let style = GlyphStyle::new(GlyphKind::WindBarbs);
        let h = style.halo_px();
        let wind = |gx: i64, gy: i64| GlyphVector {
            east: 12.0 + (gx % 7) as f32,
            north: -5.0 + (gy % 5) as f32,
            lat_deg: 20.0,
            screen_convergence_rad: 0.0,
        };
        let render = |x0: i64, w: usize| {
            let origin = (x0 - h as i64, -(h as i64));
            render_wind_glyphs(w + 2 * h, 64 + 2 * h, h, origin, &style, |c, r| {
                Some(wind(origin.0 + c as i64, origin.1 + r as i64))
            })
        };
        let whole = render(0, 128);
        let (left, right) = (render(0, 64), render(64, 64));
        for y in 0..64 {
            assert_eq!(
                &whole[y * 512..y * 512 + 256],
                &left[y * 256..(y + 1) * 256]
            );
            assert_eq!(
                &whole[y * 512 + 256..(y + 1) * 512],
                &right[y * 256..(y + 1) * 256]
            );
        }
    }
}
