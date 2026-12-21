use super::dynamics::{accepts, Frame};
use super::network::Model;
use clap::Parser;

#[test]
fn parsing_keeps_single_point_and_dynamics_separate() {
    let parse = |s: &str| crate::cli::Cli::try_parse_from(s.split_ascii_whitespace()).is_ok();
    assert!(parse("app gui --fresh --deepmd --lang zh"));
    assert!(parse("app deepmd --steps 12 --temperature 300"));
    assert!(parse("app deepmd --xyz sample.xyz"));
    assert!(!parse("app gui --deepmd --zao"));
    assert!(!parse("app gui --deepmd --energy"));
    assert!(!parse("app deepmd --xyz sample.xyz --steps 12"));
}
#[test]
fn torch_geometry_and_symmetries() {
    let m = Model::load();
    let a = m.initial;
    assert!(accepts(&a));
    let (e, f) = m.evaluate(&a);
    // Independent DeepPot evaluation at the startup geometry. The model uses
    // coordinates rounded to 8 decimals in the validation JSON.
    assert!((e + 6403.993039016743).abs() < 1e-6);
    assert!((f[0][0] + 0.73669339).abs() < 1e-6);
    let b = a.map(|[x, y, z]| [2. - y, 4. + x, z - 8.]);
    assert!(accepts(&b));
    let (e2, f2) = m.evaluate(&b);
    assert!((e2 - e).abs() < 1e-8);
    for (v, w) in f.iter().zip(f2) {
        assert!((v[0] - w[1]).abs() + (v[1] + w[0]).abs() + (v[2] - w[2]).abs() < 1e-8);
    }
    let mut q = a;
    q.swap(6, 7);
    let (e3, f3) = m.evaluate(&q);
    assert!((e3 - e).abs() < 1e-8);
    assert!((f3[7][2] - f[6][2]).abs() < 1e-8);
    for k in 0..3 {
        assert!(f.iter().map(|v| v[k]).sum::<f64>().abs() < 1e-9);
    }
}
#[test]
fn force_is_negative_energy_gradient() {
    let m = Model::load();
    let (_, f) = m.evaluate(&m.initial);
    for (i, k) in [(0, 0), (1, 2), (7, 1), (16, 2)] {
        let h = 1e-5;
        let mut x = m.initial;
        x[i][k] += h;
        let e1 = m.evaluate(&x).0;
        x[i][k] -= 2. * h;
        let e0 = m.evaluate(&x).0;
        assert!(((e0 - e1) / (2. * h) - f[i][k]).abs() < 1e-5);
    }
}
#[test]
fn integrator_and_limits() {
    let m = Model::load();
    let mut a = Frame::start(&m, 300.).unwrap();
    assert!(Frame::start(&m, 900.).is_none());
    assert!((a.temperature() - 300.).abs() < 1e-8);
    let e0 = a.total();
    for _ in 0..24 {
        a = a.next(&m).unwrap();
        assert!((a.total() - e0).abs() < 0.02);
    }
    assert_eq!(a.time(), 12.);
    a.x[7] = a.x[0];
    assert!(!accepts(&a.x));
    a.x[1][0] = f64::NAN;
    assert!(!accepts(&a.x));
}
#[test]
fn export_refuses_existing_paths() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("run");
    let frames = [Frame::start(&Model::load(), 200.).unwrap()];
    super::command::export(&dir, &frames).unwrap();
    assert!(dir.join("metadata.json").exists());
    assert_eq!(
        std::fs::read_to_string(dir.join("cyclohexane.xyz"))
            .unwrap()
            .lines()
            .count(),
        20
    );
    assert!(super::command::export(&dir, &frames).is_err());
}
