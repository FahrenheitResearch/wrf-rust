//! Where the parcels start: PSFC on grids of 2 km and coarser, the pressure of
//! the lowest level brought down to the ground on finer ones.
//!
//! Breakage this prevents: some models write the weight of the air column as
//! PSFC. Under an updraft that is above the pressure at the ground, under a
//! downdraft below it, by up to 11.5 hPa in files of 111 m and 333 m grids, and
//! a parcel started from it is not the surface parcel of the column's sounding.

mod common;

use wrf_core::{getvar, ComputeOpts, StormMotionMethod, WrfFile};

const NX: usize = 3;
const NY: usize = 2;
const NZ: usize = 40;
const GROUND_PA: f64 = 97_000.0;
/// PSFC less the pressure at the ground, by column: the air at rest, an
/// updraft's low under its own weight, a downdraft's high.
const WEIGHT_PA: [f64; NX] = [0.0, 800.0, -800.0];

fn face_m(k: usize) -> f64 {
    16_000.0 * (k as f64 / NZ as f64).powf(1.8)
}

fn level_m(k: usize) -> f64 {
    0.5 * (face_m(k) + face_m(k + 1))
}

fn temp_k(z: f64) -> f64 {
    301.0 - 0.0072 * z.min(11_500.0)
}

fn vapour(z: f64) -> f64 {
    0.015 * (-z / 2_500.0).exp()
}

/// Pressure (Pa) at `z` m in air at rest over a ground at `GROUND_PA`.
fn pressure_pa(z: f64) -> f64 {
    let steps = 2_000;
    let dz = z / steps as f64;
    let sum: f64 = (0..steps)
        .map(|n| {
            let mid = (n as f64 + 0.5) * dz;
            dz / (temp_k(mid) * (1.0 + 0.608 * vapour(mid)))
        })
        .sum();
    GROUND_PA * (-9.80665 / 287.04 * sum).exp()
}

/// The same air in all columns; only PSFC differs ([`WEIGHT_PA`]).
fn columns(dx: f64, dy: f64) -> common::WrfLike {
    let p: Vec<f64> = (0..NZ).map(|k| pressure_pa(level_m(k))).collect();
    let theta: Vec<f64> = (0..NZ)
        .map(|k| temp_k(level_m(k)) * (100_000.0 / p[k]).powf(0.2857142857) - 300.0)
        .collect();
    let mut file = common::WrfLike::new(NX, NY, NZ, dx, dy);
    file.mass3("P", |k, _, _| p[k] - (p[k] / 100.0).round() * 100.0)
        .mass3("PB", |k, _, _| (p[k] / 100.0).round() * 100.0)
        .mass3("T", |k, _, _| theta[k])
        .mass3("QVAPOR", |k, _, _| vapour(level_m(k)))
        .zstag3("PH", |_, _, _| 0.0)
        .zstag3("PHB", |k, _, _| 9.80665 * (300.0 + face_m(k)))
        .u(|k, _, _| 3.0 + 25.0 * (level_m(k) / 6_000.0).min(1.5))
        .v(|k, _, _| 12.0 * (level_m(k) / 800.0).min(1.0))
        .plane("PSFC", |_, i| GROUND_PA + WEIGHT_PA[i])
        .plane("HGT", |_, _| 300.0)
        .plane("T2", |_, _| 301.5)
        .plane("Q2", |_, _| 0.0155)
        .plane("U10", |_, _| 2.0)
        .plane("V10", |_, _| 1.0)
        .plane("SINALPHA", |_, _| 0.0)
        .plane("COSALPHA", |_, _| 1.0);
    file
}

fn open(tag: &str, file: &common::WrfLike) -> WrfFile {
    let path = file.write(tag);
    let opened = WrfFile::open(&path);
    std::fs::remove_file(&path).ok();
    opened.expect("open test file")
}

fn get(file: &WrfFile, name: &str, opts: &ComputeOpts) -> Vec<f64> {
    getvar(file, name, Some(0), opts)
        .unwrap_or_else(|e| panic!("{name}: {e}"))
        .data
}

fn same_bits(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// Each output that starts a parcel at the ground or weights a column from it,
/// at least one for every place that asks for the pressure there.
fn outputs() -> Vec<(&'static str, ComputeOpts)> {
    let plain = ComputeOpts::default;
    let mut all: Vec<(&'static str, ComputeOpts)> = [
        "sbcape",
        "sbcin",
        "mlcape",
        "mucape",
        "lcl",
        "lfc",
        "el",
        "cape2d",
        "ecape",
        "ncape",
        "effective_cape",
        "effective_srh",
        "srh1",
        "srh3",
        "bunkers_rm",
        "critical_angle",
        "bri",
        "stp",
        "scp",
        "ehi",
        "ecape_scp",
        "ship",
    ]
    .map(|name| (name, plain()))
    .into();
    all.push((
        "cape",
        ComputeOpts {
            top_m: Some(3_000.0),
            ..plain()
        },
    ));
    all
}

#[test]
fn a_fine_grid_starts_from_the_pressure_under_its_levels() {
    let file = open("fine", &columns(111.0, 111.0));
    let ground = file.ground_pressure(0).unwrap();
    assert_eq!(ground.len(), NX * NY);
    for (ij, p) in ground.iter().enumerate() {
        assert!((p - GROUND_PA).abs() < 0.1, "column {ij}: {p} Pa");
    }
    // PSFC itself, by any of its names, stays what the file holds.
    for name in ["PSFC", "psfc"] {
        let psfc = get(&file, name, &ComputeOpts::default());
        for (ij, p) in psfc.iter().enumerate() {
            assert_eq!(*p, GROUND_PA + WEIGHT_PA[ij % NX], "{name}, column {ij}");
        }
    }
}

#[test]
fn from_2000_m_on_the_weight_counts_and_below_it_does_not() {
    let fine = open("1999", &columns(1_999.0, 1_999.0));
    let coarse = open("2000", &columns(2_000.0, 2_000.0));
    assert!(same_bits(
        &coarse.ground_pressure(0).unwrap(),
        &coarse.psfc(0).unwrap()
    ));
    for (name, opts) in outputs() {
        let (a, b) = (get(&fine, name, &opts), get(&coarse, name, &opts));
        let mut moved = false;
        for (fa, fb) in a.chunks(NX).zip(b.chunks(NX)) {
            assert!(fa.iter().all(|v| v.is_finite()), "{name}: {fa:?}");
            for i in 1..NX {
                // The same air gives the same answer whatever PSFC says ...
                assert_eq!(
                    fa[i].to_bits(),
                    fa[0].to_bits(),
                    "{name}, 1999 m, column {i}: {fa:?}"
                );
                // ... and at 2 km the answer goes with PSFC, as before.
                moved |= fb[i].to_bits() != fb[0].to_bits();
            }
        }
        // stp's terms sit at their limits in this sounding: nothing to see there.
        assert!(
            moved || name == "stp",
            "{name} does not see the pressure at the ground: {b:?}"
        );
    }
}

#[test]
fn a_fine_grid_in_balance_keeps_its_numbers() {
    let fine = open("balance-fine", &columns(111.0, 111.0));
    let coarse = open("balance-coarse", &columns(3_000.0, 3_000.0));
    for (name, limit) in [
        ("sbcape", 0.5),
        ("mlcape", 0.5),
        ("mucape", 0.5),
        ("lcl", 0.1),
        ("srh1", 0.01),
    ] {
        let opts = ComputeOpts::default();
        let (a, b) = (get(&fine, name, &opts)[0], get(&coarse, name, &opts)[0]);
        assert!((a - b).abs() < limit, "{name}: {a} and {b}");
    }
}

#[test]
fn sbcape_is_the_cape_of_the_soundings_own_surface_parcel() {
    let file = open("own-parcel", &columns(111.0, 111.0));
    let e: f64 = 0.0155 * GROUND_PA / 100.0 / (0.622 + 0.0155);
    let ln_e = (e / 6.112).ln();
    let own = ComputeOpts {
        parcel_pressure: Some(GROUND_PA / 100.0),
        parcel_temperature: Some(301.5 - 273.15),
        parcel_dewpoint: Some(243.5 * ln_e / (17.67 - ln_e)),
        ..ComputeOpts::default()
    };
    let (map, own) = (
        get(&file, "sbcape", &ComputeOpts::default()),
        get(&file, "cape", &own),
    );
    assert!(own[0] > 500.0, "{own:?}");
    for (ij, (a, b)) in map.iter().zip(&own).enumerate() {
        assert!((a - b).abs() < 0.5, "column {ij}: {a} and {b}");
    }
}

#[test]
fn psfc_stays_where_there_is_nothing_better() {
    let plain =
        |file: &WrfFile| same_bits(&file.ground_pressure(0).unwrap(), &file.psfc(0).unwrap());
    assert!(
        plain(&open("wide-y", &columns(111.0, 2_000.0))),
        "the wider spacing counts"
    );
    assert!(
        plain(&open("no-dx", columns(111.0, 111.0).without_att("DX"))),
        "unknown spacing"
    );
    assert!(
        plain(&open("degrees", &columns(0.01, 0.01))),
        "spacing in degrees"
    );
    assert!(
        !plain(&open("no-dy", columns(111.0, 111.0).without_att("DY"))),
        "DX alone will do"
    );
    for name in ["P", "PB", "T", "QVAPOR", "PH", "PHB"] {
        let file = open(
            &format!("no-{name}"),
            columns(111.0, 111.0).without_var(name),
        );
        assert!(plain(&file), "without {name}");
    }
    // Wind diagnostics never needed T or QVAPOR, and still do not.
    let file = open(
        "wind-only",
        columns(111.0, 111.0).without_var("T").without_var("QVAPOR"),
    );
    assert!(get(&file, "srh1", &ComputeOpts::default())
        .iter()
        .all(|v| v.is_finite()));
}

#[test]
fn a_lowest_level_that_cannot_stand_for_the_ground_leaves_psfc() {
    let mut file = columns(111.0, 111.0);
    file.without_var("P")
        .without_var("PHB")
        // Column 0 has no pressure; column 1 begins 700 m up; column 2 is whole.
        .mass3("P", |_, _, i| if i == 0 { f64::NAN } else { 0.0 })
        .zstag3("PHB", |k, _, i| {
            9.80665
                * if i == 1 {
                    1_400.0 * k as f64
                } else {
                    face_m(k)
                }
        });
    let file = open("cannot-stand", &file);
    let (ground, psfc) = (file.ground_pressure(0).unwrap(), file.psfc(0).unwrap());
    assert_eq!((ground[0], ground[1]), (psfc[0], psfc[1]));
    assert!(ground[2] > psfc[2] + 700.0, "{} {}", ground[2], psfc[2]);
}

#[test]
fn the_order_of_the_diagnostics_does_not_matter() {
    // A wind diagnostic takes the lowest level alone, a parcel's has the whole
    // volumes at hand: one value.
    let alone = open("alone", &columns(111.0, 111.0));
    let after = open("after", &columns(111.0, 111.0));
    after.height_agl(0).unwrap();
    after.temperature_c(0).unwrap();
    after.qvapor(0).unwrap();
    assert!(same_bits(
        &alone.ground_pressure(0).unwrap(),
        &after.ground_pressure(0).unwrap()
    ));
}

#[test]
fn a_storm_motion_without_pressure_weights_does_not_see_it() {
    let (fine, coarse) = (
        open("npw-fine", &columns(111.0, 111.0)),
        open("npw-coarse", &columns(3_000.0, 3_000.0)),
    );
    let opts = ComputeOpts {
        storm_motion_method: Some(StormMotionMethod::NonPressureWeighted),
        ..ComputeOpts::default()
    };
    for name in ["srh1", "bunkers_rm", "critical_angle"] {
        assert!(
            same_bits(&get(&fine, name, &opts), &get(&coarse, name, &opts)),
            "{name}"
        );
    }
}
