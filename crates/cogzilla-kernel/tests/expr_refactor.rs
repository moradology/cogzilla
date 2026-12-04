use cogzilla_kernel::point_expr::Program;

#[test]
fn point_expr_reads_track_unselected_branches_per_part_without_leaking() {
    let prog = Program::parse("where(1,1/0,b2);1/0;where(1,7,b2)", 2).unwrap();
    let bands = [1.0, f64::NAN];
    assert!(prog.eval(0, &bands).is_nan());
    assert_eq!(prog.eval(1, &bands), f64::MAX);
    assert_eq!(prog.eval(2, &bands), 7.0);
}
