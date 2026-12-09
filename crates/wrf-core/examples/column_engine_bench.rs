//! Small timing bench for the column engine (effective inflow layer, CAPE).
//!
//! cargo run --release --example column_engine_bench -- WRFOUT [REPEATS]
//!
//! Each diagnostic is timed in a fresh handle after the base fields it reads
//! (pressure, temperature, QVAPOR, height AGL, surface fields) are loaded, so the
//! time is the computation. Threads: RAYON_NUM_THREADS.
use std::time::Instant;

use wrf_core::{getvar, ComputeOpts, WrfFile};

fn opts(f: impl FnOnce(&mut ComputeOpts)) -> ComputeOpts {
    let mut o = ComputeOpts::default();
    f(&mut o);
    o
}

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("usage: column_engine_bench WRFOUT [REPEATS]");
    let repeats: usize = args.next().map(|s| s.parse().unwrap()).unwrap_or(1);
    let cases: Vec<(&str, ComputeOpts)> = vec![
        ("effective_inflow", ComputeOpts::default()),
        ("cape", opts(|o| {
            o.parcel_type = Some("sb".into());
            o.lake_interp = Some(1000.0);
        })),
        ("cape", opts(|o| {
            o.parcel_type = Some("ml".into());
            o.lake_interp = Some(1000.0);
        })),
        ("cape", opts(|o| {
            o.parcel_type = Some("mu".into());
            o.lake_interp = Some(1000.0);
        })),
        ("cape", opts(|o| {
            o.parcel_type = Some("ml".into());
            o.lake_interp = Some(1000.0);
            o.top_m = Some(3000.0);
        })),
        ("uhel", opts(|o| {
            o.bottom_m = Some(2000.0);
            o.top_m = Some(5000.0);
        })),
        ("maxdbz", ComputeOpts::default()),
    ];
    for (name, o) in &cases {
        let mut best = f64::INFINITY;
        for _ in 0..repeats {
            let f = WrfFile::open(&path).expect("open");
            for base in ["pressure", "tc", "height_agl", "QVAPOR", "PSFC", "T2", "Q2"] {
                let _ = getvar(&f, base, None, &ComputeOpts::default());
            }
            let t0 = Instant::now();
            getvar(&f, name, None, o).expect("getvar");
            best = best.min(t0.elapsed().as_secs_f64());
        }
        println!(
            "{name:18} parcel={:?} top_m={:?}  best of {repeats}: {best:.3} s",
            o.parcel_type, o.top_m
        );
    }
}
