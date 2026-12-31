//! A file whose grid reaches beyond its data: outside, every field is missing.
//!
//! Breakage this prevents: in a column without heights `mean_wind` ended in a
//! Rust panic, which from Python is no ordinary exception and can end a whole
//! plotting process. Files brought from another mesh onto a latitude-longitude
//! grid have such columns along their edges.

mod common;

use wrf_core::{getvar, ComputeOpts, WrfFile};

const NX: usize = 4;
const NZ: usize = 12;

/// Column 0 is missing throughout; the others hold wind that grows with height.
fn file(tag: &str) -> WrfFile {
    let or_missing = |i: usize, value: f64| if i == 0 { f64::NAN } else { value };
    let face = |k: usize| 80.0 * (k as f64).powi(2);
    let level = |k: usize| 0.5 * (face(k) + face(k + 1));
    let mut file = common::WrfLike::new(NX, 3, NZ, 3_000.0, 3_000.0);
    file.mass3("T", |k, _, i| or_missing(i, 4.0 + 4.0 * k as f64))
        .mass3("P", |_, _, i| or_missing(i, 0.0))
        .mass3("PB", |k, _, i| {
            or_missing(i, 97_000.0 * (-level(k) / 8_000.0).exp())
        })
        .mass3("QVAPOR", |k, _, i| {
            or_missing(i, 0.012 * (-level(k) / 2_500.0).exp())
        })
        .zstag3("PH", |_, _, i| or_missing(i, 0.0))
        .zstag3("PHB", |k, _, i| or_missing(i, 9.80665 * face(k)))
        // The faces of a missing column are missing on both sides.
        .u(|k, _, i| if i <= 1 { f64::NAN } else { level(k) / 1_000.0 })
        .v(|k, _, i| or_missing(i, 2.0 * level(k) / 1_000.0))
        .plane("HGT", |_, i| or_missing(i, 0.0))
        .plane("PSFC", |_, i| or_missing(i, 97_500.0))
        .plane("T2", |_, i| or_missing(i, 302.0))
        .plane("Q2", |_, i| or_missing(i, 0.013))
        .plane("U10", |_, i| or_missing(i, 0.0))
        .plane("V10", |_, i| or_missing(i, 0.0))
        .plane("SINALPHA", |_, _| 0.0)
        .plane("COSALPHA", |_, _| 1.0);
    let path = file.write(tag);
    let opened = WrfFile::open(&path);
    std::fs::remove_file(&path).ok();
    opened.expect("open test file")
}

#[test]
fn the_mean_wind_of_a_missing_column_is_missing() {
    let file = file("missing-mean-wind");
    for (bottom_m, top_m) in [(None, None), (Some(500.0), Some(3_000.0))] {
        let opts = ComputeOpts {
            bottom_m,
            top_m,
            ..ComputeOpts::default()
        };
        let wind = getvar(&file, "mean_wind", Some(0), &opts).unwrap();
        // Wind in proportion to height: the mean is the wind at half depth.
        let half = 0.5 * (bottom_m.unwrap_or(0.0) + top_m.unwrap_or(6_000.0)) / 1_000.0;
        for (at, value) in wind.data.iter().enumerate() {
            let (i, want) = (
                at % NX,
                if at < wind.data.len() / 2 {
                    half
                } else {
                    2.0 * half
                },
            );
            match i {
                0 => assert!(value.is_nan(), "column 0: {value}"),
                1 => {} // u is missing on one side
                _ => assert!(
                    (value - want).abs() < 1e-5,
                    "column {i}: {value}, not {want}"
                ),
            }
        }
    }
}

#[test]
fn no_wind_or_parcel_product_panics_on_a_missing_column() {
    let file = file("missing-all");
    for name in [
        "mean_wind",
        "bulk_shear",
        "shear_0_1km",
        "shear_0_6km",
        "srh1",
        "srh3",
        "effective_srh",
        "bunkers_rm",
        "bunkers_lm",
        "mean_wind_0_6km",
        "ebwd",
        "critical_angle",
        "bri",
        "sbcape",
        "mlcape",
        "mucape",
        "lcl",
        "lfc",
        "el",
        "cape2d",
        "cape3d",
        "effective_cape",
        "effective_inflow",
        "ecape",
        "ncape",
        "stp",
        "stp_effective",
        "scp",
        "ehi",
        "ecape_scp",
        "ecape_ehi",
        "tehi",
        "tts",
        "vtp_mod",
        "ship",
        "slp",
        "lapse_rate",
        "lapse_rate_700_500",
        "lapse_rate_0_3km",
        "freezing_level",
        "wet_bulb_0",
        "haines",
        "pw",
        "theta_e",
        "twb",
    ] {
        if let Err(error) = getvar(&file, name, Some(0), &ComputeOpts::default()) {
            panic!("{name}: {error}");
        }
    }
}
