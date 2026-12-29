//! A file with a single model level: slp and pvo, which take a difference
//! between two levels, say so. Up to 0.2.51 they ended with a panic.

mod common;

use wrf_core::{getvar, ComputeOpts, WrfFile};

fn file(nz: usize) -> WrfFile {
    let mut file = common::WrfLike::new(5, 4, nz, 3000.0, 3000.0);
    file.mass3("T", |k, _, _| 5.0 + 3.0 * k as f64)
        .mass3("P", |_, _, _| 0.0)
        .mass3("PB", |k, _, _| 95_000.0 - 9_000.0 * k as f64)
        .mass3("QVAPOR", |_, _, _| 0.005)
        .zstag3("PH", |_, _, _| 0.0)
        .zstag3("PHB", |k, _, _| 9.81 * (100.0 + 800.0 * k as f64))
        .plane("XLAT", |j, _| 40.0 + 0.03 * j as f64)
        .plane("XLONG", |_, i| -100.0 + 0.03 * i as f64)
        .plane("HGT", |_, _| 100.0)
        .u(|_, j, _| 10.0 + j as f64)
        .v(|_, _, i| 5.0 + i as f64);
    let path = file.write(&format!("levels-{nz}"));
    let opened = WrfFile::open(&path);
    std::fs::remove_file(&path).ok();
    opened.expect("open test file")
}

#[test]
fn slp_and_pvo_need_two_levels() {
    for name in ["slp", "pvo"] {
        let opts = ComputeOpts::default();
        let two = getvar(&file(2), name, Some(0), &opts).unwrap();
        assert!(two.data.iter().all(|v| v.is_finite()), "{name}");
        let one = getvar(&file(1), name, Some(0), &opts).err().expect(name);
        assert!(
            one.to_string().contains("two model levels"),
            "{name}: {one}"
        );
    }
}
