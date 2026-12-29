//! The effective-inflow search of one column, bit-identical to lifting a
//! parcel from every level with [`super::thermo::cape_cin_core_reference`].
//!
//! The search asks two yes/no questions of every parcel (CAPE >= 100 J/kg?
//! CIN >= -250 J/kg?) and one number of one parcel (the largest CAPE of the
//! layer). Most of the work of a full ascent is the Newton iteration of
//! [`super::thermo::satlift`] at every level and sub-step, and nearly all of it
//! goes into parcels whose two answers are clear long before the last digit.
//! So each parcel passes three stages and stops at the first that settles it:
//!
//! 1. **Not buoyant anywhere** ([`thetam_floor`]). For every level the moist
//!    adiabat below which no parcel is buoyant there. A parcel below the
//!    smallest of these from its own level up has CAPE 0.
//! 2. **Bounds** ([`MoistTable::bounds`]). The same sums as the exact ascent
//!    over the same sub-steps, with the parcel temperature from a table whose
//!    error is bounded, so CAPE and CIN are known to within a few J/kg.
//! 3. **Exact ascent**, only for parcels whose bounds straddle a threshold and
//!    for those that can hold the largest CAPE of the layer.
//!
//! Every value that leaves this module comes from stage 3.

use std::sync::OnceLock;

use super::thermo::{
    dry_cin, first_level_at_or_above, lcltemp, mixratio, moist_steps, parcel_base, satlift,
    satlift_many, virtual_temp, wobf, ParcelBase, ParcelView, SegmentCache, SubStep, RD, ROCP,
    ZEROCNK,
};

/// Range of `thetam` (C) in which `satlift` is known to have converged: its
/// result `t` satisfies `|moist_theta(t) - thetam| < SATLIFT_RESIDUAL` for
/// every pressure in [`SATLIFT_P_MIN`, 1000) hPa. `satlift` stops after 7
/// secant steps whether converged or not, so this is a property of the range,
/// checked on a dense grid by `satlift_residual_is_below_the_margin`.
const SATLIFT_THETAM: std::ops::RangeInclusive<f64> = -100.0..=60.0;
const SATLIFT_P_MIN: f64 = 5.0;
/// Largest residual seen on the grid: 8.1e-4 C.
const SATLIFT_RESIDUAL: f64 = 5.0e-3;

/// The function `satlift` inverts: the `thetam` of the moist adiabat through
/// temperature `t` (C) at the pressure with `(p / 1000)^ROCP = pwrp`. Strictly
/// increasing in `t`: `wobf` increases with a slope below 1.
#[inline]
fn moist_theta(t: f64, pwrp: f64) -> f64 {
    let theta = (t + ZEROCNK) / pwrp - ZEROCNK;
    theta - wobf(theta) + wobf(t)
}

/// A `thetam` at or below which no parcel is buoyant at this level: for every
/// `thetam` in [`SATLIFT_THETAM`] with `thetam <= thetam_floor(p, pwrp,
/// tv_env)`, `virtual_temp(t, p, t) - tv_env > 0.0` is false for `t =
/// satlift(p, thetam)`. `-inf` where that cannot be promised.
///
/// Why it holds in floating point: `t_low` is found by iteration, but it is
/// only used if `virtual_temp(t_low, p, t_low) <= tv_env - 1e-6` has been
/// evaluated and is true. Up to `tv_env` the saturated virtual temperature
/// increases with temperature (checked: the saturation mixing ratio there is
/// positive and below 100 g/kg, so the vapour pressure is far below `p`), so
/// every `t <= t_low` is not buoyant, with 1e-6 C to spare for rounding (about
/// 1e-13 C). A parcel with `thetam <= moist_theta(t_low) - SATLIFT_RESIDUAL`
/// has `moist_theta(t) < thetam + SATLIFT_RESIDUAL <= moist_theta(t_low)`,
/// hence `t < t_low`.
#[inline]
fn thetam_floor(p: f64, pwrp: f64, tv_env: f64) -> f64 {
    let mut t = tv_env;
    let mut in_range = p >= SATLIFT_P_MIN;
    for i in 0..3 {
        let w = mixratio(p, t) / 1000.0;
        if i == 0 {
            in_range &= w > 0.0 && w < 0.1;
        }
        let tk = t + ZEROCNK;
        let excess = tk * (1.0 + 0.61 * w) - ZEROCNK - tv_env;
        t -= excess / (1.0 + 0.61 * w * (1.0 + 5420.0 / tk));
    }
    let t_low = t - 2.0e-3;
    if !(in_range && virtual_temp(t_low, p, t_low) <= tv_env - 1.0e-6) {
        return f64::NEG_INFINITY;
    }
    if p >= 1000.0 {
        // satlift returns thetam itself
        return t_low;
    }
    moist_theta(t_low, pwrp) - SATLIFT_RESIDUAL
}

/// Virtual temperature (C) of the saturated parcel, `virtual_temp(t, p, t)`
/// with `t = satlift(p, thetam)`, tabulated over `(p / 1000)^ROCP` and
/// `thetam` and interpolated bilinearly.
struct MoistTable {
    /// `[thetam][pwrp]`: one ascent reads two rows.
    tv: Vec<f32>,
}

const TAB_PW0: f64 = 0.25;
const TAB_PW_PER_UNIT: f64 = 256.0;
const TAB_NPW: usize = 193; // 0.25 ..= 1.0
const TAB_TH0: f64 = -60.0;
const TAB_TH_PER_K: f64 = 4.0;
const TAB_NTH: usize = 421; // -60 ..= 45 C
/// Bound on the table's error (C) anywhere in its range, `f32` rounding
/// included. `moist_table_error_is_below_the_margin` samples every cell and
/// requires half of this.
const TAB_ERR: f64 = 0.01;

/// Bounds of one ascent.
#[derive(Clone, Copy)]
struct Bounds {
    cape_lo: f64,
    cape_hi: f64,
    cin_lo: f64,
    cin_hi: f64,
}

impl MoistTable {
    fn get() -> &'static MoistTable {
        static TABLE: OnceLock<MoistTable> = OnceLock::new();
        TABLE.get_or_init(|| {
            let mut tv = Vec::with_capacity(TAB_NTH * TAB_NPW);
            for j in 0..TAB_NTH {
                let thetam = TAB_TH0 + j as f64 / TAB_TH_PER_K;
                for i in 0..TAB_NPW {
                    let pwrp = TAB_PW0 + i as f64 / TAB_PW_PER_UNIT;
                    let p = 1000.0 * pwrp.powf(1.0 / ROCP);
                    let t = satlift(p, thetam);
                    tv.push(virtual_temp(t, p, t) as f32);
                }
            }
            MoistTable { tv }
        })
    }

    /// The two rows around `thetam` and the weight of the second.
    #[inline]
    fn rows(&self, thetam: f64) -> Option<(&[f32; TAB_NPW], &[f32; TAB_NPW], f64)> {
        let y = (thetam - TAB_TH0) * TAB_TH_PER_K;
        if !(y >= 0.0 && y < (TAB_NTH - 1) as f64) {
            return None;
        }
        let j = y as usize;
        let a = self.tv[j * TAB_NPW..][..TAB_NPW].try_into().unwrap();
        let b = self.tv[(j + 1) * TAB_NPW..][..TAB_NPW].try_into().unwrap();
        Some((a, b, y - j as f64))
    }

    /// `None` outside the table.
    #[inline]
    fn tv_at(rows: &(&[f32; TAB_NPW], &[f32; TAB_NPW], f64), pwrp: f64) -> Option<f64> {
        let x = (pwrp - TAB_PW0) * TAB_PW_PER_UNIT;
        if !(x >= 0.0 && x < (TAB_NPW - 1) as f64) {
            return None;
        }
        let i = x as usize;
        let fx = x - i as f64;
        let (a, b, fy) = rows;
        let lo = a[i] as f64 + fy * (b[i] as f64 - a[i] as f64);
        let hi = a[i + 1] as f64 + fy * (b[i + 1] as f64 - a[i + 1] as f64);
        Some(lo + fx * (hi - lo))
    }

    /// Bounds on what [`exact_sums`] returns for these sub-steps.
    ///
    /// Both sum `RD * (tv_parc - tv_env) * ln12` over the same sub-steps,
    /// split by sign. `tv_parc` is off by at most `TAB_ERR`, and neither the
    /// positive nor the negative part of a number moves by more than the
    /// number does, so each sum is off by at most `RD * TAB_ERR * sum(ln12)`
    /// (`ln12 > 0`). The added 1e-3 J/kg is for the rounding of the sums
    /// (about 1e-10 J/kg).
    #[inline]
    fn bounds(&self, steps: &[SubStep], thetam: f64, dry_cin: f64) -> Option<Bounds> {
        let rows = self.rows(thetam)?;
        let mut cape = 0.0_f64;
        let mut cin = dry_cin;
        let mut depth = 0.0_f64;
        for st in steps {
            let tv_parc = if st.p_mid >= 1000.0 {
                // satlift returns thetam itself
                virtual_temp(thetam, st.p_mid, thetam)
            } else {
                Self::tv_at(&rows, st.pwrp)?
            };
            let val = RD * (tv_parc - st.tv_env) * st.ln12;
            cape += val.max(0.0);
            cin += val.min(0.0);
            depth += st.ln12;
        }
        let err = RD * TAB_ERR * depth + 1.0e-3;
        Some(Bounds {
            cape_lo: cape - err,
            cape_hi: cape + err,
            cin_lo: cin - err,
            cin_hi: cin + err,
        })
    }
}

/// CAPE and CIN of one ascent from its sub-steps: the sums of
/// `cape_cin_core_reference`, same operations in the same order. Stops once
/// CIN is below `cin_min`: it never increases, and a parcel below it is not
/// used.
fn exact_sums(
    steps: &[SubStep],
    tp: &mut Vec<f64>,
    base: &ParcelBase,
    dry_cin: f64,
    cin_min: f64,
) -> (f64, f64) {
    satlift_many(steps.len(), |j| (steps[j].p_mid, steps[j].pwrp), base.thetam, base.wtm, tp);
    let mut cape = 0.0_f64;
    let mut cin = dry_cin;
    for (st, &t_parc) in steps.iter().zip(tp.iter()) {
        let tv_parc = virtual_temp(t_parc, st.p_mid, t_parc);
        let val = RD * (tv_parc - st.tv_env) * st.ln12;
        if val > 0.0 {
            cape += val;
        } else {
            cin += val;
            if cin < cin_min {
                break;
            }
        }
    }
    (cape, cin)
}

/// The highest buoyant level at or above `start_idx` and the parcel's
/// equilibrium-level pressure, or `None` when no level is buoyant.
///
/// The first pass of the reference walks up from the LCL and overwrites its EL
/// at the end of every buoyant run, so the last run alone sets it: the top
/// level if that run reaches it, else the crossing between its highest level
/// and the next. Walking down from the top, the first buoyant level is that
/// one. `floors[s - 1]` is the [`thetam_floor`] of index `s`: levels it rules
/// out need no ascent. Index 0 repeats index 1 (see [`EffectiveColumnScratch`]).
fn last_buoyant_level(
    v: &ParcelView,
    floors: &[f64],
    start_idx: usize,
    base: &ParcelBase,
    tp: &mut Vec<f64>,
) -> Option<(usize, f64)> {
    let n = v.p.len();
    let use_floors = SATLIFT_THETAM.contains(&base.thetam);
    let lowest = start_idx.max(1);
    let mut i = n;
    while i > lowest {
        if use_floors && base.thetam <= floors[i - 2] {
            i -= 1;
            continue;
        }
        // Level i - 1 may be buoyant: it, the level above it (for the
        // crossing) and the two below, in one group.
        let hi = i.min(n - 1);
        let lo = hi.saturating_sub(3).max(lowest);
        satlift_many(hi + 1 - lo, |j| (v.p[lo + j], v.pwrp[lo + j]), base.thetam, base.wtm, tp);
        let buoyancy = |s: usize| {
            let t_parc = tp[s - lo];
            virtual_temp(t_parc, v.p[s], t_parc) - v.tv_env[s]
        };
        while i > lo {
            let s = i - 1;
            let buoy_prev = buoyancy(s);
            if buoy_prev > 0.0 {
                if s == n - 1 {
                    return Some((s, v.p[s]));
                }
                let buoy = buoyancy(s + 1);
                let (p_prev, p_curr) = (v.p[s], v.p[s + 1]);
                let el_p = if buoy != buoy_prev {
                    let frac = (0.0 - buoy_prev) / (buoy - buoy_prev);
                    p_prev + frac * (p_curr - p_prev)
                } else {
                    p_curr
                };
                return Some((s, el_p));
            }
            i -= 1;
        }
    }
    None
}

/// Work buffers of [`scan`], reused from column to column.
///
/// A parcel lifted from level `k` sees the profile `[level k, level k, level
/// k + 1, ...]` (the reference puts the parcel's own level in front). `col`
/// holds the column shifted by one, so that profile is `col[k..]` once slot
/// `k` has been overwritten with level `k`; [`Self::view_from`] does that.
#[derive(Default)]
pub(crate) struct EffectiveColumnScratch {
    /// Column with the dewpoint clamp and per-level tables, and the same
    /// shifted by one slot.
    lev: Levels,
    col: Levels,
    /// Slots `..=touched` of `col` have been overwritten.
    touched: usize,
    /// `thetam_floor` of every level, and its minimum from each level up.
    floor: Vec<f64>,
    floor_min: Vec<f64>,
    seg: SegmentCache,
    steps: Vec<SubStep>,
    tp: Vec<f64>,
    layer: Vec<LayerParcel>,
}

#[derive(Default)]
struct Levels {
    p: Vec<f64>,
    t: Vec<f64>,
    td: Vec<f64>,
    lnp: Vec<f64>,
    pwrp: Vec<f64>,
    tv_env: Vec<f64>,
}

impl Levels {
    fn arrays(&mut self) -> [&mut Vec<f64>; 6] {
        [
            &mut self.p,
            &mut self.t,
            &mut self.td,
            &mut self.lnp,
            &mut self.pwrp,
            &mut self.tv_env,
        ]
    }
}

/// A parcel of the effective layer: its level and bounds on its CAPE.
#[derive(Clone, Copy)]
struct LayerParcel {
    k: usize,
    cape_lo: f64,
    cape_hi: f64,
}

/// Effective layer of a column, as level indices.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct LayerScan {
    pub base: usize,
    pub top: usize,
    /// First level holding the largest CAPE of the layer.
    pub mu: usize,
    pub mu_cape: f64,
    /// Pressure (hPa) `super::thermo::el` finds for the profile from `mu` up,
    /// or `None` where that function has to be asked.
    pub mu_el: Option<Option<f64>>,
}

/// One parcel after everything below its moist ascent.
struct Lifted {
    base: ParcelBase,
    dry_cin: f64,
    el_p: f64,
    /// Highest buoyant index of the parcel's profile.
    last_buoyant: usize,
}

impl EffectiveColumnScratch {
    /// Load a column; false if it is not one [`scan`] handles.
    fn load(&mut self, p: &[f64], t: &[f64], td: &[f64]) -> bool {
        let m = p.len();
        if m < 2 {
            return false;
        }
        // Units as the scan expects them (`cape_cin_core_reference` converts
        // Pa and K when it sees them), no NaN, pressure strictly decreasing.
        let usable = (0..m).all(|i| {
            p[i] > 0.0
                && p[i] <= 2000.0
                && t[i] <= 150.0
                && t[i].is_finite()
                && td[i].is_finite()
                && (i + 1 == m || p[i] > p[i + 1])
        });
        if !usable {
            return false;
        }

        for a in self.lev.arrays().into_iter().chain(self.col.arrays()) {
            a.clear();
        }
        self.floor.clear();
        for i in 0..m {
            let tdl = if td[i] <= t[i] { td[i] } else { t[i] };
            let pwrp = (p[i] / 1000.0_f64).powf(ROCP);
            let tv_env = virtual_temp(t[i], p[i], tdl);
            self.lev.p.push(p[i]);
            self.lev.t.push(t[i]);
            self.lev.td.push(tdl);
            self.lev.lnp.push(p[i].ln());
            self.lev.pwrp.push(pwrp);
            self.lev.tv_env.push(tv_env);
            self.floor.push(thetam_floor(p[i], pwrp, tv_env));
        }
        for (c, l) in self.col.arrays().into_iter().zip(self.lev.arrays()) {
            c.push(l[0]);
            c.extend_from_slice(l);
        }
        self.touched = 0;
        self.floor_min.clear();
        self.floor_min.resize(m, f64::INFINITY);
        let mut low = f64::INFINITY;
        for i in (0..m).rev() {
            low = low.min(self.floor[i]);
            self.floor_min[i] = low;
        }
        self.seg.reset(m);
        true
    }

    /// Make `col[k..]` the profile of the parcel from level `k`.
    fn view_from(&mut self, k: usize) {
        let touched = self.touched;
        for (c, l) in self.col.arrays().into_iter().zip(self.lev.arrays()) {
            c[k] = l[k];
            for j in k + 1..=touched {
                c[j] = l[j - 1];
            }
        }
        self.touched = k;
    }

    /// Lift the parcel of level `k` as far as needed to know the sub-steps of
    /// its moist ascent, left in `steps`. `None` when no level is buoyant or
    /// CIN is below `cin_min` before the LCL: not a parcel of the layer.
    fn lift(&mut self, k: usize, cin_min: f64) -> Option<Lifted> {
        self.view_from(k);
        let c = &self.col;
        let v = ParcelView {
            p: &c.p[k..],
            t: &c.t[k..],
            td: &c.td[k..],
            lnp: &c.lnp[k..],
            pwrp: &c.pwrp[k..],
            tv_env: &c.tv_env[k..],
            mono: true,
        };
        let (p0, t0, td0) = (v.p[0], v.t[0], v.td[0]);
        let base = parcel_base(p0, t0, td0);
        let start_idx = first_level_at_or_above(v.p, base.p_lcl);
        let (last_buoyant, el_p) =
            last_buoyant_level(&v, &self.floor[k..], start_idx, &base, &mut self.tp)?;
        let (dry, mut cur) = dry_cin(&v, p0, t0, td0, base.p_lcl, start_idx);
        if dry < cin_min {
            return None;
        }
        moist_steps(
            &v,
            base.p_lcl,
            el_p,
            &mut cur,
            Some((&mut self.seg, k)),
            &mut self.steps,
        );
        Some(Lifted {
            base,
            dry_cin: dry,
            el_p,
            last_buoyant,
        })
    }
}

/// The effective inflow layer of a surface-first column (hPa, C): the first
/// contiguous run of levels whose parcels have CAPE >= `cape_min` and CIN >=
/// `cin_min`, exactly as lifting every one with `cape_cin_core_reference`
/// finds it. The outer `None` means the column is not one this function
/// handles (missing values, pressure not strictly decreasing, other units):
/// the caller then uses the reference.
pub(crate) fn scan(
    ec: &mut EffectiveColumnScratch,
    p: &[f64],
    t: &[f64],
    td: &[f64],
    cape_min: f64,
    cin_min: f64,
) -> Option<Option<LayerScan>> {
    if !ec.load(p, t, td) {
        return None;
    }
    let table = MoistTable::get();
    let m = p.len();
    ec.layer.clear();

    for k in 0..m - 1 {
        // Stage 1. The parcel's thetam without its LCL pressure (theta is the
        // same at the parcel's level and at its LCL; the difference to the
        // value of `parcel_base` is rounding, far inside the 1e-6 taken off
        // here), against every level from its own up.
        let (tk, tdk) = (ec.lev.t[k], ec.lev.td[k]);
        let theta = (tk + ZEROCNK) / ec.lev.pwrp[k] - ZEROCNK;
        let thetam = theta - wobf(theta) + wobf(lcltemp(tk, tdk));
        let hopeless = SATLIFT_THETAM.contains(&thetam) && thetam <= ec.floor_min[k] - 1.0e-6;

        let parcel = if hopeless {
            None
        } else {
            ec.lift(k, cin_min).and_then(|lifted| {
                // Stage 2.
                let b = table.bounds(&ec.steps, lifted.base.thetam, lifted.dry_cin);
                if let Some(b) = b {
                    if b.cape_hi < cape_min || b.cin_hi < cin_min {
                        return None;
                    }
                    if b.cape_lo >= cape_min && b.cin_lo >= cin_min {
                        return Some(LayerParcel {
                            k,
                            cape_lo: b.cape_lo,
                            cape_hi: b.cape_hi,
                        });
                    }
                }
                // Stage 3.
                let (cape, cin) =
                    exact_sums(&ec.steps, &mut ec.tp, &lifted.base, lifted.dry_cin, cin_min);
                (cape >= cape_min && cin >= cin_min).then_some(LayerParcel {
                    k,
                    cape_lo: cape,
                    cape_hi: cape,
                })
            })
        };
        match parcel {
            Some(q) => ec.layer.push(q),
            None if !ec.layer.is_empty() => break,
            None => {}
        }
    }

    let (Some(first), Some(last)) = (ec.layer.first().copied(), ec.layer.last().copied()) else {
        return Some(None);
    };

    // The largest CAPE: exact ascents of the parcels whose upper bound reaches
    // the best lower bound (no other can hold the maximum), the first level
    // winning a tie as in the reference.
    let best_lo = ec.layer.iter().fold(f64::NEG_INFINITY, |a, q| a.max(q.cape_lo));
    let mut mu_cape = 0.0_f64;
    let mut mu = first.k;
    let mut mu_el = None;
    for i in 0..ec.layer.len() {
        let q = ec.layer[i];
        if q.cape_hi < best_lo {
            continue;
        }
        let lifted = ec.lift(q.k, cin_min).expect("a parcel of the layer is buoyant");
        let (cape, _) = exact_sums(&ec.steps, &mut ec.tp, &lifted.base, lifted.dry_cin, cin_min);
        if cape > mu_cape {
            mu_cape = cape;
            mu = q.k;
            mu_el = el_of(ec, &lifted, q.k, td);
        }
    }

    Some(Some(LayerScan {
        base: first.k,
        top: last.k,
        mu,
        mu_cape,
        mu_el,
    }))
}

/// What `super::thermo::el` returns for the profile from level `k` up, read
/// off the ascent. That function keeps the highest pair of levels with
/// buoyancy > 0 below and <= 0 above, both at or above the LCL and the lower
/// one above level `k` itself, and interpolates as `last_buoyant_level` does
/// from the same buoyancies (it does not clamp the dewpoint, so a column in
/// which the clamp acts is left to it, as is a parcel buoyant at the top).
fn el_of(ec: &EffectiveColumnScratch, lifted: &Lifted, k: usize, td: &[f64]) -> Option<Option<f64>> {
    let profile_len = ec.col.p.len() - k;
    if lifted.last_buoyant == profile_len - 1 || td.iter().zip(&ec.lev.t).any(|(td, t)| td > t) {
        return None;
    }
    let s = lifted.last_buoyant;
    // Index 1 of the parcel's profile is level k.
    let above_parcel = s >= 2 && ec.lev.p[k + s - 1] <= lifted.base.p_lcl;
    Some(above_parcel.then_some(lifted.el_p))
}
