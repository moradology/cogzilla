//! The two `expression=` evaluators against each other: `point_expr::Program` (double
//! precision, behind `/point` and the pgSTAC and bitemporal point routes) and the tile VM
//! `ExprProgram` (single precision, behind every tile, preview and statistics render).
//!
//! The generator keeps to whole numbers below 2^24 and to operations that are exact on
//! them, so both evaluators must give the same value for the same pixel, and both must
//! accept the text. Divisions by zero are left out: the two differ there on purpose
//! (documented on `point_expr::Program::eval`).
#![no_main]

use arbitrary::Unstructured;
use cogzilla_fuzz::exprgen::{Dialect, EXACT_BAND_MAX, Gen};
use cogzilla_kernel::expr_vm::Program as TileProgram;
use cogzilla_kernel::point_expr::NumexprProgram;
use libfuzzer_sys::fuzz_target;

const BANDS: usize = 4;

fn size_limit(e: &str) -> bool {
    e.contains("ops (max") || e.contains("exceeds limit") || e.contains("is longer than")
}

fn verdict(e: Option<String>) -> String {
    e.map_or_else(|| "accepts".to_string(), |e| format!("rejects ({e})"))
}

fn run(data: &[u8]) -> arbitrary::Result<()> {
    let mut u = Unstructured::new(data);
    let depth = u.int_in_range(1..=5u8)?;
    let mut g = Gen::new(&mut u, BANDS as u8, Dialect::Exact);
    g.expr(depth)?;
    let text = g.out;

    let mut bands = [0.0f64; BANDS];
    for b in &mut bands {
        *b = match u.int_in_range(0..=2u8)? {
            0 => f64::from(u.int_in_range(0..=16u16)?),
            1 => f64::from(u.int_in_range(0..=255u16)?),
            _ => f64::from(u.int_in_range(0..=EXACT_BAND_MAX as u16)?),
        };
    }
    let bands32 = bands.map(|b| b as f32);

    let vm = TileProgram::compile(&text).map_err(|e| e.to_string());
    let point = NumexprProgram::compile(&text, BANDS).map_err(|e| e.to_string());
    let (vm, point) = match (vm, point) {
        (Ok(vm), Ok(point)) => (vm, point),
        (Err(_), Err(_)) => return Ok(()),
        // The two hold an expression to different sizes (ops against bytes); only a
        // disagreement about what the text means is a finding.
        (Err(e), _) | (_, Err(e)) if size_limit(&e) => return Ok(()),
        (vm, point) => panic!(
            "`{text}`: tile VM {}, point evaluator {}",
            verdict(vm.err()),
            verdict(point.err()),
        ),
    };
    let tile = f64::from(
        vm.as_pointwise()
            .expect("exact dialect has no spatial ops")
            .eval_by_band_number(&bands32),
    );
    let pt = point
        .output(0)
        .expect("parsed numexpr has output 0")
        .eval(&bands);
    assert!(
        tile == pt,
        "`{text}` at {bands:?}: tile VM gives {tile}, point evaluator gives {pt}"
    );
    Ok(())
}

fuzz_target!(|data: &[u8]| {
    let _ = run(data);
});
