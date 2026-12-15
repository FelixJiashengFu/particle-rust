pub(crate) fn central_fd(f: impl Fn(f32) -> f32, r: f32, h: f32) -> f32 {
    -(f(r + h) - f(r - h)) / (2.0 * h)
}

pub(crate) fn assert_force_matches_fd(
    name: &str,
    eval: impl Fn(f32) -> (f32, f32),
    rs: &[f32],
    tol: f32,
) {
    let h = 5e-4f32;
    for &r in rs {
        let (_, f_ana) = eval(r);
        let f_num = central_fd(|x| eval(x).0, r, h);
        let scale = f_ana.abs().max(f_num.abs()).max(1.0);
        let rel_err = (f_ana - f_num).abs() / scale;
        assert!(
            rel_err < tol,
            "{name} at r={r}: analytical={f_ana}, fd={f_num}, rel_err={rel_err}"
        );
    }
}
