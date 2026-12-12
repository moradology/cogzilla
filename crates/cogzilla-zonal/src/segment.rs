//! All-touched segment cell traversal for cogzilla-owned pixel-grid burners.
//!
//! Copy of exactcover's crate-private `visit_segment_cells` (identical to the pre-0.1 public
//! version), kept here so the rio-tiler-compatible sub-cell burner in `cogzilla-tiler` stays
//! byte-identical. Zonal statistics never use this; they go through the exactcover engine.

use std::ops::Range;

/// Which cells own contacts at grid boundaries during a segment traversal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SegmentBoundary {
    /// Emit only positive-length spans. Grid-aligned spans belong to their floor cell.
    PositiveLength,
    /// Also emit the floor cells of both clipped endpoints. The zonal burner assigns
    /// contacts along the outer right and bottom boundaries to the last column and row.
    FloorEndpoints,
    /// Tiler all-touched burn. Within one row or column both endpoint floors count.
    /// Otherwise the smaller-x endpoint and interior grid corners own their floor cell,
    /// and a cell touched only at the larger-x endpoint is excluded.
    AllTouched,
}

// Pin each cut to its window edge before walking the cells.
fn clip_axis(
    bounds: &Range<usize>,
    (a, p): (&mut f64, &mut f64),
    (b, q): (&mut f64, &mut f64),
    intersect: impl Fn(f64) -> f64,
) -> bool {
    let (lo, hi) = (bounds.start as f64, bounds.end as f64);
    if a.max(*b) < lo || a.min(*b) > hi {
        return false;
    }
    let (min, max) = (p.min(*q), p.max(*q));
    for (v, other) in [(a, p), (b, q)] {
        if *v < lo || *v > hi {
            *v = v.clamp(lo, hi);
            *other = intersect(*v).clamp(min, max);
        }
    }
    true
}

/// Walk a segment through the given column and row ranges in input order.
/// The callback receives absolute pixel indices and entry and exit points in the
/// input pixel coordinate system. A point-only contact has equal entry and exit.
/// Empty windows, non-finite coordinates and segments outside the window emit nothing.
pub fn visit_segment_cells(
    (cols, rows): (Range<usize>, Range<usize>),
    mut from: (f64, f64),
    mut to: (f64, f64),
    boundary: SegmentBoundary,
    mut emit: impl FnMut(usize, usize, (f64, f64), (f64, f64)),
) {
    if cols.is_empty()
        || rows.is_empty()
        || ![from.0, from.1, to.0, to.1].into_iter().all(f64::is_finite)
    {
        return;
    }
    let single_strip = from.0.floor() == to.0.floor() || from.1.floor() == to.1.floor();
    let increasing_x = from.0 <= to.0;
    let descending = increasing_x != (from.1 <= to.1);

    // Keep the same line equation for clipping and for grid crossings. Deriving a
    // new slope from rounded clip points can move an exact corner into a side cell.
    // Scale the axes independently by powers of two to keep the determinant finite.
    let axis_scale = |a: f64, b: f64| {
        let magnitude = a.abs().max(b.abs()).max(1.0);
        f64::from_bits(magnitude.to_bits() & f64::INFINITY.to_bits())
    };
    let sx = axis_scale(from.0, to.0);
    let sy = axis_scale(from.1, to.1);
    let dx = to.0 / sx - from.0 / sx;
    let dy = to.1 / sy - from.1 / sy;
    let near = if from.0.abs().max(from.1.abs()) <= to.0.abs().max(to.1.abs()) {
        from
    } else {
        to
    };
    // Anchor at a nearby endpoint coordinate where possible, so subpixel offsets
    // survive translation on large grids. Otherwise evaluate from the grid origin.
    let origin = |p: f64, bounds: &Range<usize>| {
        if (bounds.start as f64..=bounds.end as f64).contains(&p) {
            p
        } else {
            0.0
        }
    };
    let x0 = origin(near.0, &cols) / sx;
    let y0 = origin(near.1, &rows) / sy;
    // Compensate the rounded product when testing which side of an exact corner we cross.
    let cross = |x: f64, y: f64| {
        let product = dy * x;
        dx.mul_add(y, -product) - dy.mul_add(x, -product)
    };
    let offset = cross(near.0 / sx - x0, near.1 / sy - y0);
    let y_at = |x| (y0 + dy.mul_add(x / sx - x0, offset) / dx) * sy;
    let x_at = |y| (x0 + dx.mul_add(y / sy - y0, -offset) / dy) * sx;

    if !clip_axis(
        &cols,
        (&mut from.0, &mut from.1),
        (&mut to.0, &mut to.1),
        y_at,
    ) || !clip_axis(
        &rows,
        (&mut from.1, &mut from.0),
        (&mut to.1, &mut to.0),
        x_at,
    ) {
        return;
    }

    let cell = |(x, y): (f64, f64)| {
        let (col, row) = (x as usize, y as usize);
        if boundary == SegmentBoundary::FloorEndpoints {
            (col.min(cols.end - 1), row.min(rows.end - 1))
        } else {
            (col, row)
        }
    };
    let (mut col, mut row) = cell(from);
    let (end_col, end_row) = cell(to);
    let left = if increasing_x { from } else { to };
    let mut entry = from;
    loop {
        // Compare the next vertical and horizontal grid crossings on the line.
        // Each step advances at least one index toward the clipped endpoint.
        let x = (col + usize::from(col < end_col)) as f64;
        let y = (row + usize::from(row < end_row)) as f64;
        let done = col == end_col && row == end_row;
        let (step_x, step_y) = if col == end_col {
            (false, !done)
        } else if row == end_row {
            (true, false)
        } else {
            let side = cross(x / sx - x0, y / sy - y0) - offset;
            let side = if descending { -side } else { side };
            (side >= 0.0, side <= 0.0)
        };
        let exit = if done || (step_x && x == to.0) || (step_y && y == to.1) {
            to
        } else if (step_x && x == from.0) || (step_y && y == from.1) {
            from
        } else if step_x && step_y {
            (x, y)
        } else if step_x {
            (x, y_at(x))
        } else {
            (x_at(y), y)
        };
        let owns_contact = match boundary {
            SegmentBoundary::PositiveLength => false,
            SegmentBoundary::FloorEndpoints => true,
            SegmentBoundary::AllTouched => single_strip || (from != to && entry == left),
        };
        if (entry != exit || owns_contact) && cols.contains(&col) && rows.contains(&row) {
            emit(col, row, entry, exit);
        }
        if done {
            break;
        }
        if boundary == SegmentBoundary::AllTouched && step_x && step_y && descending {
            // At a descending corner the floor cell is neither adjacent positive span.
            let (cx, cy) = cell(exit);
            if cols.contains(&cx) && rows.contains(&cy) {
                emit(cx, cy, exit, exit);
            }
        }
        if step_x {
            col = if col < end_col { col + 1 } else { col - 1 };
        }
        if step_y {
            row = if row < end_row { row + 1 } else { row - 1 };
        }
        entry = exit;
    }
}

