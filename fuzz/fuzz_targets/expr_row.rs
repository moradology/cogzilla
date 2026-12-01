//! The tile VM's two interpreters against each other: the vectorised scanline evaluator
//! (`ExprProgram::eval_row`, what a tile render runs) and the one-pixel evaluator
//! (`ExprProgram::eval`, what a point query and the row fallback run). The same program
//! over the same band values has to give the same pixel from both.
#![no_main]

use arbitrary::Unstructured;
use cogzilla_fuzz::exprgen::{Dialect, Gen};
use cogzilla_kernel::ExprProgram;
use libfuzzer_sys::fuzz_target;

const N: usize = 16;

const VALUES: &[f32] = &[
    0.0,
    -0.0,
    1.0,
    -1.0,
    0.5,
    -0.5,
    1.5,
    2.5,
    -2.5,
    2.0,
    3.0,
    7.0,
    255.0,
    256.0,
    65535.0,
    -32768.0,
    1e-13,
    1e-6,
    1e6,
    1e30,
    -1e30,
    16_777_216.0,
    2_147_483_648.0,
    f32::MIN_POSITIVE,
    f32::MAX,
    f32::INFINITY,
    f32::NEG_INFINITY,
    f32::NAN,
];

fn value(u: &mut Unstructured<'_>) -> arbitrary::Result<f32> {
    Ok(match u.int_in_range(0..=3u8)? {
        0 => f32::from_bits(u.arbitrary()?),
        1 => f32::from(u.arbitrary::<i16>()?),
        _ => *u.choose(VALUES)?,
    })
}

fn same(a: f32, b: f32) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

fn run(data: &[u8]) -> arbitrary::Result<()> {
    let mut u = Unstructured::new(data);
    let text = if u.ratio(1, 8)? {
        // Free text, so forms the generator does not write still get compiled.
        let len = u.int_in_range(0..=96usize)?;
        String::from_utf8_lossy(u.bytes(len.min(u.len()))?).into_owned()
    } else {
        let depth = u.int_in_range(1..=5u8)?;
        let mut g = Gen::new(&mut u, 4, Dialect::Wide);
        g.expr(depth)?;
        g.out
    };
    let Ok(program) = ExprProgram::compile(&text) else {
        return Ok(());
    };
    // Focal and gradient stages read neighbours and have no one-pixel form.
    if program.first_spatial_op_name().is_some() {
        return Ok(());
    }
    let slots = program.used_bands.len();
    let mut rows = vec![[0.0f32; N]; slots];
    for row in &mut rows {
        for v in row.iter_mut() {
            *v = value(&mut u)?;
        }
    }
    let mut out = [0.0f32; N];
    program.eval_row::<N>(&rows, &mut out);
    let mut pixel = vec![0.0f32; slots];
    for px in 0..N {
        for (slot, row) in rows.iter().enumerate() {
            pixel[slot] = row[px];
        }
        let one = program.eval(&pixel);
        assert!(
            same(out[px], one),
            "`{text}` at {pixel:?}: eval_row gives {} ({:#010x}), eval gives {one} ({:#010x})",
            out[px],
            out[px].to_bits(),
            one.to_bits(),
        );
    }
    Ok(())
}

fuzz_target!(|data: &[u8]| {
    let _ = run(data);
});
