use super::*;

#[test]
fn rotated_warp_measures_source_columns_and_rows() {
    let u: Vec<_> = (0..GRID_DIM * GRID_DIM)
        .map(|i| (4 * (i / GRID_DIM)) as f32)
        .collect();
    let v: Vec<_> = (0..GRID_DIM * GRID_DIM)
        .map(|i| (i % GRID_DIM) as f32)
        .collect();
    assert_eq!(grid_coord_scale(&u, &v, 16, 16), (4.0, 1.0));
    assert_eq!(exact_coord_scale(&u, &v, GRID_DIM, GRID_DIM), (4.0, 1.0));
}

#[test]
fn identity_grid_uses_fractional_cell_width() {
    let u: Vec<_> = (0..GRID_DIM * GRID_DIM)
        .map(|i| (i % GRID_DIM) as f32 * 31.0 / 16.0)
        .collect();
    let v: Vec<_> = (0..GRID_DIM * GRID_DIM)
        .map(|i| (i / GRID_DIM) as f32)
        .collect();
    assert_eq!(grid_coord_scale(&u, &v, 31, 16), (1.0, 1.0));
}

#[test]
fn single_row_and_column_keep_measurable_steps() {
    let steps = [0.0, 4.0, 8.0, 12.0];
    assert_eq!(exact_coord_scale(&steps, &[0.0; 4], 4, 1), (4.0, 1.0));
    assert_eq!(exact_coord_scale(&[0.0; 4], &steps, 1, 4), (1.0, 4.0));
}
