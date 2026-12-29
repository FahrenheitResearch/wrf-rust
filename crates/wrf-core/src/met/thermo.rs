/// Meteorological thermodynamic functions ported from wrfsolar's metfuncs.py.
/// Pure math - no external dependencies. All functions are direct ports of the
/// SHARPpy-derived implementations used in the Python codebase.
///
/// Vendored from wx-math crate for self-contained builds.

// --- Physical Constants ---
pub const RD: f64 = 287.058; // Dry air gas constant (J/(kg*K))
pub const RV: f64 = 461.5; // Water vapor gas constant (J/(kg*K))
pub const CP: f64 = 1005.7; // Specific heat at constant pressure (J/(kg*K))
pub const G: f64 = 9.80665; // Gravitational acceleration (m/s^2)
pub const ROCP: f64 = 0.28571426; // Rd/Cp
pub const ZEROCNK: f64 = 273.15; // 0 Celsius in Kelvin
pub const MISSING: f64 = -9999.0;
pub const EPS: f64 = 0.62197; // Rd/Rv = Mw/Md (ratio of molecular weights)
pub const LV: f64 = 2.501e6; // Latent heat of vaporization (J/kg)
pub const LAPSE_STD: f64 = 0.0065; // Standard atmosphere lapse rate (K/m)
pub const P0_STD: f64 = 1013.25; // Standard sea level pressure (hPa)
pub const T0_STD: f64 = 288.15; // Standard sea level temperature (K)

// --- SHARPpy Thermodynamic Approximations ---

/// Wobus function for computing moist adiabats.
/// Input: temperature in Celsius.
pub fn wobf(t: f64) -> f64 {
    let t = t - 20.0;
    if t <= 0.0 {
        let npol = 1.0
            + t * (-8.841660499999999e-3
                + t * (1.4714143e-4
                    + t * (-9.671989000000001e-7 + t * (-3.2607217e-8 + t * (-3.8598073e-10)))));
        15.13 / (npol * npol * npol * npol)
    } else {
        let ppol = t
            * (4.9618922e-07
                + t * (-6.1059365e-09
                    + t * (3.9401551e-11 + t * (-1.2588129e-13 + t * (1.6688280e-16)))));
        let ppol = 1.0 + t * (3.6182989e-03 + t * (-1.3603273e-05 + ppol));
        (29.93 / (ppol * ppol * ppol * ppol)) + (0.96 * t) - 14.8
    }
}

/// Lifts a saturated parcel.
/// p: Pressure (hPa), thetam: Saturation Potential Temperature (Celsius).
/// Uses 7 Newton-Raphson iterations.
pub fn satlift(p: f64, thetam: f64) -> f64 {
    if p >= 1000.0 {
        return thetam;
    }

    let pwrp = (p / 1000.0_f64).powf(ROCP);
    let mut t1 = (thetam + ZEROCNK) * pwrp - ZEROCNK;
    let mut e1 = wobf(t1) - wobf(thetam);
    let mut rate = 1.0;

    for _ in 0..7 {
        if e1.abs() < 0.001 {
            break;
        }
        let t2 = t1 - (e1 * rate);
        let mut e2 = (t2 + ZEROCNK) / pwrp - ZEROCNK;
        e2 += wobf(t2) - wobf(e2) - thetam;
        rate = (t2 - t1) / (e2 - e1);
        t1 = t2;
        e1 = e2;
    }

    t1 - e1 * rate
}

/// LCL temperature from temperature and dewpoint (both Celsius).
pub fn lcltemp(t: f64, td: f64) -> f64 {
    let s = t - td;
    let dlt = s * (1.2185 + 0.001278 * t + s * (-0.00219 + 1.173e-5 * s - 0.0000052 * t));
    t - dlt
}

/// Dry lift to LCL. Returns (p_lcl, t_lcl) in (hPa, Celsius).
pub fn drylift(p: f64, t: f64, td: f64) -> (f64, f64) {
    let t_lcl = lcltemp(t, td);
    let p_lcl =
        1000.0 * ((t_lcl + ZEROCNK) / ((t + ZEROCNK) * ((1000.0 / p).powf(ROCP)))).powf(1.0 / ROCP);
    (p_lcl, t_lcl)
}

/// Saturation vapor pressure (hPa) at given temperature (Celsius).
/// Uses the SHARPpy 8th-order polynomial approximation (Eschner).
pub fn vappres(t: f64) -> f64 {
    let pol = t * (1.1112018e-17 + (t * -3.0994571e-20));
    let pol = t * (2.1874425e-13 + (t * (-1.789232e-15 + pol)));
    let pol = t * (4.3884180e-09 + (t * (-2.988388e-11 + pol)));
    let pol = t * (7.8736169e-05 + (t * (-6.111796e-07 + pol)));
    let pol = 0.99999683 + (t * (-9.082695e-03 + pol));
    6.1078 / pol.powi(8)
}

/// Mixing ratio (g/kg) of a parcel at pressure p (hPa) and temperature t (Celsius).
/// Includes Wexler enhancement factor for non-ideal gas behavior.
pub fn mixratio(p: f64, t: f64) -> f64 {
    // Enhancement Factor (Wexler)
    let x = 0.02 * (t - 12.5 + (7500.0 / p));
    let wfw = 1.0 + (0.0000045 * p) + (0.0014 * x * x);

    // Saturation Vapor Pressure (with enhancement)
    let fwesw = wfw * vappres(t);

    // Mixing Ratio (g/kg)
    621.97 * (fwesw / (p - fwesw))
}

/// Virtual temperature. Inputs and output all in Celsius.
/// t: temperature (C), p: pressure (hPa), td: dewpoint (C).
pub fn virtual_temp(t: f64, p: f64, td: f64) -> f64 {
    let w = mixratio(p, td) / 1000.0;
    let tk = t + ZEROCNK;
    let vt = tk * (1.0 + 0.61 * w);
    vt - ZEROCNK
}

/// Equivalent potential temperature. Returns value in Celsius.
/// p (hPa), t (C), td (C).
pub fn thetae(p: f64, t: f64, td: f64) -> f64 {
    let (p_lcl, t_lcl) = drylift(p, t, td);
    let theta = (t_lcl + ZEROCNK) * ((1000.0 / p_lcl).powf(ROCP));
    let r = mixratio(p, td) / 1000.0;
    let lc = 2500.0 - 2.37 * t_lcl;
    let te_k = theta * ((lc * 1000.0 * r) / (CP * (t_lcl + ZEROCNK))).exp();
    te_k - ZEROCNK
}

/// Temperature (Celsius) of air at given mixing ratio (g/kg) and pressure (hPa).
/// Ported from SHARPpy params.py.
pub fn temp_at_mixrat(w: f64, p: f64) -> f64 {
    let c1: f64 = 0.0498646455;
    let c2: f64 = 2.4082965;
    let c3: f64 = 7.07475;
    let c4: f64 = 38.9114;
    let c5: f64 = 0.0915;
    let c6: f64 = 1.2035;

    let x = (w * p / (622.0 + w)).log10();
    (10.0_f64.powf(c1 * x + c2) - c3 + c4 * (10.0_f64.powf(c5 * x) - c6).powi(2)) - ZEROCNK
}

// --- Helper Functions ---

/// Linear interpolation: given x between x1 and x2, interpolate between y1 and y2.
pub fn interp_linear(x: f64, x1: f64, x2: f64, y1: f64, y2: f64) -> f64 {
    if x2 == x1 {
        return y1;
    }
    y1 + (x - x1) * (y2 - y1) / (x2 - x1)
}

/// Interpolate height at a target pressure from pressure and height profiles
/// (both in decreasing pressure order, i.e. surface first).
pub fn get_height_at_pres(target_p: f64, p_prof: &[f64], h_prof: &[f64]) -> f64 {
    for i in 0..p_prof.len() - 1 {
        if p_prof[i] >= target_p && target_p >= p_prof[i + 1] {
            return interp_linear(target_p, p_prof[i], p_prof[i + 1], h_prof[i], h_prof[i + 1]);
        }
    }
    // Bounds check
    if target_p > p_prof[0] {
        return h_prof[0];
    }
    if target_p < p_prof[p_prof.len() - 1] {
        return h_prof[h_prof.len() - 1];
    }
    f64::NAN
}

/// Interpolate environmental temperature and dewpoint at a target pressure.
/// Uses log-pressure interpolation. Returns (t_interp, td_interp) in Celsius.
pub fn get_env_at_pres(
    target_p: f64,
    p_prof: &[f64],
    t_prof: &[f64],
    td_prof: &[f64],
) -> (f64, f64) {
    for i in 0..p_prof.len() - 1 {
        if p_prof[i] >= target_p && target_p >= p_prof[i + 1] {
            let log_p = target_p.ln();
            let log_p1 = p_prof[i].ln();
            let log_p2 = p_prof[i + 1].ln();
            let t_interp = interp_linear(log_p, log_p1, log_p2, t_prof[i], t_prof[i + 1]);
            let td_interp = interp_linear(log_p, log_p1, log_p2, td_prof[i], td_prof[i + 1]);
            return (t_interp, td_interp);
        }
    }
    (t_prof[t_prof.len() - 1], td_prof[td_prof.len() - 1])
}

// --- Parcel Selectors ---

/// Returns Mixed Layer Parcel matching SHARPpy's calculation method.
/// Uses 1-2-1 weighting scheme (surface and top weight 1, inner levels weight 2).
/// Returns (p_start, t_start, td_start) all in (hPa, Celsius, Celsius).
pub fn get_mixed_layer_parcel(
    p_prof: &[f64],
    t_prof: &[f64],
    td_prof: &[f64],
    depth: f64,
) -> (f64, f64, f64) {
    let sfc_p = p_prof[0];
    let top_p = sfc_p - depth;

    // Surface (Bottom Bound) - Weight 1
    let theta_sfc = (t_prof[0] + ZEROCNK) * ((1000.0 / sfc_p).powf(ROCP));
    let td_sfc = td_prof[0];

    // Top Bound (Interpolated) - Weight 1
    let (t_top, td_top) = get_env_at_pres(top_p, p_prof, t_prof, td_prof);
    let theta_top = (t_top + ZEROCNK) * ((1000.0 / top_p).powf(ROCP));

    // Accumulators
    let mut sum_theta = theta_sfc + theta_top;
    let mut sum_p = sfc_p + top_p;
    let mut sum_td = td_sfc + td_top;
    let mut count = 2.0;

    // Inner Layers - Weight 2
    for i in 1..p_prof.len() {
        let p = p_prof[i];
        if p <= top_p {
            break;
        }
        let t = t_prof[i];
        let td = td_prof[i];
        let th = (t + ZEROCNK) * ((1000.0 / p).powf(ROCP));

        sum_theta += 2.0 * th;
        sum_p += 2.0 * p;
        sum_td += 2.0 * td;
        count += 2.0;
    }

    // Averages
    let avg_theta = sum_theta / count;
    let avg_p = sum_p / count;
    let avg_td = sum_td / count;

    // Parcel T: Bring Mean Theta back to Surface Pressure
    let avg_t_k = avg_theta * ((sfc_p / 1000.0).powf(ROCP));
    let avg_t = avg_t_k - ZEROCNK;

    // Parcel Td: Calculate mixing ratio from (Mean P, Mean Td), get dewpoint at surface
    let avg_w = mixratio(avg_p, avg_td);
    let parcel_td = temp_at_mixrat(avg_w, sfc_p);

    (sfc_p, avg_t, parcel_td)
}

/// Returns Most Unstable Parcel (highest theta-e in the lowest `depth` hPa).
/// Returns (p, t, td) all in (hPa, Celsius, Celsius).
pub fn get_most_unstable_parcel(
    p_prof: &[f64],
    t_prof: &[f64],
    td_prof: &[f64],
    depth: f64,
) -> (f64, f64, f64) {
    let sfc_p = p_prof[0];
    let limit_p = sfc_p - depth;
    let mut max_thetae = -999.0_f64;
    let mut best_idx = 0_usize;

    for i in 0..p_prof.len() {
        if p_prof[i] < limit_p {
            break;
        }
        let te = thetae(p_prof[i], t_prof[i], td_prof[i]);
        if te > max_thetae {
            max_thetae = te;
            best_idx = i;
        }
    }

    (p_prof[best_idx], t_prof[best_idx], td_prof[best_idx])
}

// --- Core CAPE/CIN Computation ---

/// Compute CAPE, CIN, LCL height, and LFC height for a grid column.
///
/// Inputs:
/// - p_prof, t_prof, td_prof: Model level profiles (surface first, decreasing pressure).
///   May be in Pa or hPa; may be in K or C (auto-detected and converted).
/// - height_agl: Height AGL profile (meters) matching model levels.
/// - psfc: Surface pressure (Pa or hPa).
/// - t2m: 2-meter temperature (K or C).
/// - td2m: 2-meter dewpoint (K or C).
/// - parcel_type: "sb", "ml", or "mu".
/// - ml_depth: Mixed layer depth in hPa (default 100).
/// - mu_depth: Most unstable search depth in hPa (default 300).
/// - top_m: Optional cap on integration height (meters AGL).
///
/// Returns (cape, cin, h_lcl, h_lfc) in (J/kg, J/kg, m AGL, m AGL).
///
/// Bit-identical to [`cape_cin_core_reference`] (the v0.2.50 code, kept for the
/// tests): same operations in the same order on the same values; the work per
/// call is cut by reusing per-thread buffers, per-level tables (ln p,
/// (p/1000)^ROCP, environmental Tv) and a cursor for the bracket search.
#[allow(clippy::too_many_arguments)]
pub fn cape_cin_core(
    p_prof: &[f64],
    t_prof: &[f64],
    td_prof: &[f64],
    height_agl: &[f64],
    psfc: f64,
    t2m: f64,
    td2m: f64,
    parcel_type: &str,
    ml_depth: f64,
    mu_depth: f64,
    top_m: Option<f64>,
) -> (f64, f64, f64, f64) {
    PARCEL_SCRATCH.with(|cell| match cell.try_borrow_mut() {
        Ok(mut g) => {
            let (sc, bufs) = &mut *g;
            cape_cin_core_scratch(
                sc, bufs, p_prof, t_prof, td_prof, height_agl, psfc, t2m, td2m, parcel_type,
                ml_depth, mu_depth, top_m,
            )
        }
        Err(_) => cape_cin_core_scratch(
            &mut ParcelScratch::default(),
            &mut AscentBufs::default(),
            p_prof,
            t_prof,
            td_prof,
            height_agl,
            psfc,
            t2m,
            td2m,
            parcel_type,
            ml_depth,
            mu_depth,
            top_m,
        ),
    })
}

thread_local! {
    static PARCEL_SCRATCH: std::cell::RefCell<(ParcelScratch, AscentBufs)> =
        std::cell::RefCell::new((ParcelScratch::default(), AscentBufs::default()));
}

/// Buffers for one parcel ascent: the profile exactly as `cape_cin_core` sees it
/// after unit standardisation and surface prepending, plus per-level tables.
#[derive(Default)]
struct ParcelScratch {
    p: Vec<f64>,
    t: Vec<f64>,
    td: Vec<f64>,
    h: Vec<f64>,
    /// `p[i].ln()`
    lnp: Vec<f64>,
    /// `(p[i] / 1000.0).powf(ROCP)`
    pwrp: Vec<f64>,
    /// `virtual_temp(t[i], p[i], td[i])`
    tv_env: Vec<f64>,
    /// No pressure is NaN (cursor bracket search is exact).
    no_nan: bool,
}

impl ParcelScratch {
    fn view(&self) -> ParcelView<'_> {
        ParcelView {
            p: &self.p,
            t: &self.t,
            td: &self.td,
            lnp: &self.lnp,
            pwrp: &self.pwrp,
            tv_env: &self.tv_env,
            no_nan: self.no_nan,
        }
    }

    fn clear(&mut self) {
        self.p.clear();
        self.t.clear();
        self.td.clear();
        self.h.clear();
        self.lnp.clear();
        self.pwrp.clear();
        self.tv_env.clear();
    }

    fn finish_tables(&mut self) {
        let n = self.p.len();
        self.lnp.clear();
        self.pwrp.clear();
        self.tv_env.clear();
        for i in 0..n {
            let p = self.p[i];
            self.lnp.push(p.ln());
            self.pwrp.push((p / 1000.0_f64).powf(ROCP));
            self.tv_env.push(virtual_temp(self.t[i], p, self.td[i]));
        }
        self.no_nan = self.p.iter().all(|p| !p.is_nan());
    }
}

#[allow(clippy::too_many_arguments)]
fn cape_cin_core_scratch(
    sc: &mut ParcelScratch,
    bufs: &mut AscentBufs,
    p_prof: &[f64],
    t_prof: &[f64],
    td_prof: &[f64],
    height_agl: &[f64],
    psfc: f64,
    t2m: f64,
    td2m: f64,
    parcel_type: &str,
    ml_depth: f64,
    mu_depth: f64,
    top_m: Option<f64>,
) -> (f64, f64, f64, f64) {
    // --- 0. Unit Standardization (as cape_cin_core_reference) ---
    let pressure_in_pa = psfc > 2000.0;
    let temperature_in_k = t2m > 150.0;
    let psfc_val = if pressure_in_pa { psfc / 100.0 } else { psfc };
    let t2m_val = if temperature_in_k { t2m - ZEROCNK } else { t2m };
    let mut td2m_val = if temperature_in_k {
        td2m - ZEROCNK
    } else {
        td2m
    };
    if td2m_val > t2m_val {
        td2m_val = t2m_val;
    }

    sc.clear();
    let n = p_prof.len();
    sc.p.push(psfc_val);
    sc.t.push(t2m_val);
    sc.td.push(td2m_val);
    sc.h.push(0.0);
    for i in 0..n {
        let pressure = if pressure_in_pa {
            p_prof[i] / 100.0
        } else {
            p_prof[i]
        };
        let temperature = if temperature_in_k {
            t_prof[i] - ZEROCNK
        } else {
            t_prof[i]
        };
        let dewpoint = if temperature_in_k {
            td_prof[i] - ZEROCNK
        } else {
            td_prof[i]
        };
        sc.p.push(pressure);
        sc.t.push(temperature);
        sc.td.push(if dewpoint <= temperature {
            dewpoint
        } else {
            temperature
        });
        sc.h.push(height_agl[i]);
    }
    sc.finish_tables();

    // --- 1. Select Parcel ---
    let (p_start, t_start, td_start) = match parcel_type {
        "ml" => get_mixed_layer_parcel(&sc.p, &sc.t, &sc.td, ml_depth),
        "mu" => get_most_unstable_parcel(&sc.p, &sc.t, &sc.td, mu_depth),
        _ => (psfc_val, t2m_val, td2m_val), // "sb" default
    };

    parcel_ascent(sc, bufs, p_start, t_start, td_start, top_m).unwrap_or_else(|| {
        cape_cin_core_reference(
            p_prof, t_prof, td_prof, height_agl, psfc, t2m, td2m, parcel_type, ml_depth, mu_depth,
            top_m,
        )
    })
}

/// `satlift` with `(p / 1000)^ROCP` and `wobf(thetam)` supplied by the caller.
/// Same operations in the same order as [`satlift`].
#[inline]
fn satlift_pw(p: f64, pwrp: f64, thetam: f64, wobf_thetam: f64) -> f64 {
    if p >= 1000.0 {
        return thetam;
    }
    let mut t1 = (thetam + ZEROCNK) * pwrp - ZEROCNK;
    let mut e1 = wobf(t1) - wobf_thetam;
    let mut rate = 1.0;

    for _ in 0..7 {
        if e1.abs() < 0.001 {
            break;
        }
        let t2 = t1 - (e1 * rate);
        let mut e2 = (t2 + ZEROCNK) / pwrp - ZEROCNK;
        e2 += wobf(t2) - wobf(e2) - thetam;
        rate = (t2 - t1) / (e2 - e1);
        t1 = t2;
        e1 = e2;
    }

    t1 - e1 * rate
}

/// The profile one parcel ascent works on, surface first, with its tables.
#[derive(Clone, Copy)]
pub(super) struct ParcelView<'a> {
    pub p: &'a [f64],
    pub t: &'a [f64],
    pub td: &'a [f64],
    /// `p[i].ln()`
    pub lnp: &'a [f64],
    /// `(p[i] / 1000.0).powf(ROCP)`
    pub pwrp: &'a [f64],
    /// `virtual_temp(t[i], p[i], td[i])`
    pub tv_env: &'a [f64],
    /// No pressure is NaN (cursor bracket search is exact).
    pub no_nan: bool,
}

/// [`get_env_at_pres`] on the parcel's profile, for one ascent's pressures `x`
/// in turn, none above the one before it. The logs of the model levels come
/// from the table (same values).
///
/// The search starts at `cur`, the bracket of an earlier `x`. No bracket below
/// that one can hold a lower `x`, whether or not pressure falls from every
/// level to the next: the first bracket of an `x` not above `p[0]` ends at the
/// first level with a pressure of `x` or less, so all levels up to `cur` have
/// a pressure of at least the earlier `x`.
#[inline]
fn env_at(v: &ParcelView, x: f64, cur: &mut usize) -> (f64, f64) {
    if !(v.no_nan && x <= v.p[0]) {
        return get_env_at_pres(x, v.p, v.t, v.td);
    }
    let p = v.p;
    let n = p.len();
    let mut i = *cur;
    if !(i < n && x < p[i]) {
        i = 0;
    }
    while i + 1 < n {
        if p[i] >= x && x >= p[i + 1] {
            *cur = i;
            let log_p = x.ln();
            let t_interp = interp_linear(log_p, v.lnp[i], v.lnp[i + 1], v.t[i], v.t[i + 1]);
            let td_interp = interp_linear(log_p, v.lnp[i], v.lnp[i + 1], v.td[i], v.td[i + 1]);
            return (t_interp, td_interp);
        }
        i += 1;
    }
    (v.t[n - 1], v.td[n - 1])
}

/// One sub-step of a moist ascent: everything but the parcel temperature.
#[derive(Clone, Copy)]
pub(super) struct SubStep {
    pub p_mid: f64,
    /// `(p_mid / 1000)^ROCP`
    pub pwrp: f64,
    pub tv_env: f64,
    /// `ln(p1 / p2)`
    pub ln12: f64,
}

/// Interior moist sub-steps shared by every parcel of one column. A segment of
/// the ascent goes from a model level to the next one with a pressure more than
/// 0.01 hPa lower. Not clamped to the parcel's EL, it has the same sub-step
/// pressures, environment and log ratios whatever the parcel: all levels the
/// parcel has passed have a higher pressure than the one the segment starts
/// from, so the environment comes from the levels after that.
#[derive(Default)]
pub(super) struct SegmentCache {
    /// `(start, end)` in `steps` by level, `(0, 0)` until asked for.
    span: Vec<(u32, u32)>,
    steps: Vec<SubStep>,
}

impl SegmentCache {
    pub(super) fn reset(&mut self, levels: usize) {
        self.span.clear();
        self.span.resize(levels, (0, 0));
        self.steps.clear();
    }

    /// Sub-steps of the segment above level `a`, which is index `s` of `v` and
    /// ends at index `next`.
    #[inline]
    pub(super) fn segment(
        &mut self,
        v: &ParcelView,
        s: usize,
        next: usize,
        a: usize,
    ) -> &[SubStep] {
        let (mut start, mut end) = self.span[a];
        if end == 0 {
            start = self.steps.len() as u32;
            let mut cur = s;
            segment_steps(v, v.p[s], v.p[next], &mut cur, &mut self.steps);
            end = self.steps.len() as u32;
            self.span[a] = (start, end);
        }
        &self.steps[start as usize..end as usize]
    }
}

/// What a parcel's start fixes: its LCL and its moist adiabat.
#[derive(Clone, Copy)]
pub(super) struct ParcelBase {
    pub p_lcl: f64,
    /// Constant of the moist ascent, the second argument of [`satlift`].
    pub thetam: f64,
    /// `wobf(thetam)`
    pub wtm: f64,
}

#[inline]
pub(super) fn parcel_base(p_start: f64, t_start: f64, td_start: f64) -> ParcelBase {
    let (p_lcl, t_lcl) = drylift(p_start, t_start, td_start);
    let theta_start_k = (t_lcl + ZEROCNK) * ((1000.0 / p_lcl).powf(ROCP));
    let theta_start_c = theta_start_k - ZEROCNK;
    let thetam = theta_start_c - wobf(theta_start_c) + wobf(t_lcl);
    ParcelBase {
        p_lcl,
        thetam,
        wtm: wobf(thetam),
    }
}

/// First level at or above the LCL, 0 if there is none.
#[inline]
pub(super) fn first_level_at_or_above(p_prof: &[f64], p_lcl: f64) -> usize {
    p_prof.iter().position(|&p| p <= p_lcl).unwrap_or(0)
}

/// CIN of the dry ascent from the parcel's start to its LCL, and the cursor of
/// [`env_at`] after it.
pub(super) fn dry_cin(
    v: &ParcelView,
    p_start: f64,
    t_start: f64,
    td_start: f64,
    p_lcl: f64,
    start_idx: usize,
) -> (f64, usize) {
    let p_prof = v.p;
    let n = p_prof.len();
    let mut cin = 0.0_f64;
    let mut cur = 0usize;
    let mut curr_dry_p = p_start;
    let mut dry_idx = start_idx;
    let dry_theta_start_k = (t_start + ZEROCNK) * ((1000.0 / p_start).powf(ROCP));
    let dry_parcel_mixratio = mixratio(p_start, td_start);

    while curr_dry_p > p_lcl {
        let mut next_p = -1.0_f64;
        let mut temp_idx = dry_idx;
        while temp_idx < n {
            if p_prof[temp_idx] < curr_dry_p - 0.01 {
                next_p = p_prof[temp_idx];
                dry_idx = temp_idx;
                break;
            }
            temp_idx += 1;
        }

        let target_dry_p = if next_p == -1.0 || next_p < p_lcl {
            p_lcl
        } else {
            next_p
        };

        let p1 = curr_dry_p;
        let p2 = target_dry_p;
        let p_mid = (p1 + p2) / 2.0;

        let (t_env, td_env) = env_at(v, p_mid, &mut cur);
        let tv_env = virtual_temp(t_env, p_mid, td_env);

        let t_parc_k = dry_theta_start_k * ((p_mid / 1000.0).powf(ROCP));
        let t_parc = t_parc_k - ZEROCNK;
        let tv_parc = (t_parc + ZEROCNK) * (1.0 + 0.61 * (dry_parcel_mixratio / 1000.0)) - ZEROCNK;

        let val = RD * (tv_parc - tv_env) * (p1 / p2).ln();

        if val < 0.0 {
            cin += val;
        }

        curr_dry_p = target_dry_p;
    }
    (cin, cur)
}

/// The sub-steps of the moist ascent from the LCL to `p_top_limit`, in the
/// order of the reference: pressures, environment and log ratios. `cache =
/// Some((cache, k))`: the profile is `[level k] ++ levels k..` of a column, so
/// index `s >= 1` is absolute level `k + s - 1`, and interior segments come
/// from the column's cache.
pub(super) fn moist_steps(
    v: &ParcelView,
    p_lcl: f64,
    p_top_limit: f64,
    cur: &mut usize,
    mut cache: Option<(&mut SegmentCache, usize)>,
    steps: &mut Vec<SubStep>,
) {
    let p_prof = v.p;
    let n = p_prof.len();
    let mut curr_p = p_lcl;
    let mut idx = 0;
    while idx < n && p_prof[idx] > p_lcl {
        idx += 1;
    }
    // Index whose pressure curr_p is (after an unclamped segment).
    let mut curr_level: Option<usize> = None;
    steps.clear();

    while curr_p > p_top_limit {
        let mut next_model_p = -1.0_f64;
        let mut temp_idx = idx;
        while temp_idx < n {
            if p_prof[temp_idx] < curr_p - 0.01 {
                next_model_p = p_prof[temp_idx];
                idx = temp_idx;
                break;
            }
            temp_idx += 1;
        }

        let clamped = next_model_p == -1.0 || next_model_p < p_top_limit;
        let target_p = if clamped { p_top_limit } else { next_model_p };

        if let (false, Some(s), Some((seg, k))) = (clamped, curr_level, cache.as_mut()) {
            if s >= 1 {
                steps.extend_from_slice(seg.segment(v, s, idx, *k + s - 1));
                curr_p = target_p;
                curr_level = Some(idx);
                continue;
            }
        }

        segment_steps(v, curr_p, target_p, cur, steps);
        curr_p = target_p;
        curr_level = if clamped { None } else { Some(idx) };
    }
}

/// Sub-steps of at most about 10 hPa from `curr_p` to `target_p`.
fn segment_steps(
    v: &ParcelView,
    curr_p: f64,
    target_p: f64,
    cur: &mut usize,
    steps: &mut Vec<SubStep>,
) {
    let dp_total = curr_p - target_p;
    let n_steps = if dp_total > 10.0 {
        (dp_total / 10.0) as usize + 1
    } else {
        1
    };
    let step_size = dp_total / n_steps as f64;
    for kk in 0..n_steps {
        let p1 = curr_p - kk as f64 * step_size;
        let p2 = curr_p - (kk + 1) as f64 * step_size;
        let p_mid = (p1 + p2) / 2.0;
        let (t_env, td_env) = env_at(v, p_mid, cur);
        steps.push(SubStep {
            p_mid,
            pwrp: (p_mid / 1000.0_f64).powf(ROCP),
            tv_env: virtual_temp(t_env, p_mid, td_env),
            ln12: (p1 / p2).ln(),
        });
    }
}

/// The deepest moist ascent (hPa) whose sub-steps are stored. One of a pressure
/// no atmosphere has (a damaged file) would take all memory.
const MAX_STORED_DEPTH: f64 = 1.0e6;

/// Passes 1 and 2 of `cape_cin_core_reference` after parcel selection, on the
/// scratch profile. `None` for an ascent deeper than [`MAX_STORED_DEPTH`],
/// which is left to that function.
fn parcel_ascent(
    sc: &ParcelScratch,
    bufs: &mut AscentBufs,
    p_start: f64,
    t_start: f64,
    td_start: f64,
    top_m: Option<f64>,
) -> Option<(f64, f64, f64, f64)> {
    let v = sc.view();
    let p_prof = v.p;
    let height_agl = &sc.h;
    let n = p_prof.len();

    // --- 2. Find LCL (Analytic) ---
    let ParcelBase { p_lcl, thetam, wtm } = parcel_base(p_start, t_start, td_start);
    let h_lcl = get_height_at_pres(p_lcl, p_prof, height_agl);
    let start_idx = first_level_at_or_above(p_prof, p_lcl);

    // --- PASS 1: buoyancy at every level from start_idx up (the reference
    // computes every one of them too), several levels at a time ---
    let mut el_p = p_lcl;
    let mut lfc_p = p_lcl;
    let mut found_positive_layer = false;
    let mut in_pos_layer = false;
    let buoy_at = |j: usize| -> f64 {
        let pj = p_prof[j];
        let t_parc = satlift_pw(pj, sc.pwrp[j], thetam, wtm);
        let tv_parc = virtual_temp(t_parc, pj, t_parc);
        tv_parc - sc.tv_env[j]
    };
    let count = n.saturating_sub(start_idx);
    moist_tv_many(
        count,
        |j| (p_prof[start_idx + j], sc.pwrp[start_idx + j]),
        thetam,
        wtm,
        &mut bufs.tv,
    );
    bufs.b.clear();
    for j in 0..count {
        let i = start_idx + j;
        bufs.b.push(bufs.tv[j] - sc.tv_env[i]);
    }

    for i in start_idx..n {
        let p_curr = p_prof[i];
        let buoyancy = bufs.b[i - start_idx];

        if buoyancy > 0.0 {
            if !in_pos_layer {
                in_pos_layer = true;
                let curr_pos_bottom = if i > 0 {
                    let p_prev = p_prof[i - 1];
                    let buoy_prev = if i > start_idx {
                        bufs.b[i - 1 - start_idx]
                    } else {
                        buoy_at(i - 1)
                    };
                    if buoyancy != buoy_prev {
                        let frac = (0.0 - buoy_prev) / (buoyancy - buoy_prev);
                        p_prev + frac * (p_curr - p_prev)
                    } else {
                        p_curr
                    }
                } else {
                    p_curr
                };
                lfc_p = curr_pos_bottom;
                el_p = p_prof[n - 1];
                found_positive_layer = true;
            }
        } else if in_pos_layer {
            in_pos_layer = false;
            let p_prev = p_prof[i - 1];
            // in_pos_layer implies level i - 1 >= start_idx was computed above
            let buoy_prev = bufs.b[i - 1 - start_idx];
            let curr_pos_top = if buoyancy != buoy_prev {
                let frac = (0.0 - buoy_prev) / (buoyancy - buoy_prev);
                p_prev + frac * (p_curr - p_prev)
            } else {
                p_curr
            };
            el_p = curr_pos_top;
        }
    }

    if in_pos_layer {
        el_p = p_prof[n - 1];
    }

    if !found_positive_layer {
        return Some((0.0, 0.0, h_lcl, f64::NAN));
    }

    if lfc_p.is_nan() || lfc_p > p_lcl {
        lfc_p = p_lcl;
    }
    let h_lfc = get_height_at_pres(lfc_p, p_prof, height_agl);

    // --- PASS 2 ---
    let mut p_top_limit = el_p;
    if let Some(top_m_val) = top_m {
        let mut p_at_top = p_prof[n - 1];
        for i in 0..height_agl.len() - 1 {
            if height_agl[i] <= top_m_val && top_m_val <= height_agl[i + 1] {
                let frac = (top_m_val - height_agl[i]) / (height_agl[i + 1] - height_agl[i]);
                p_at_top = p_prof[i] + frac * (p_prof[i + 1] - p_prof[i]);
                break;
            }
        }
        if p_at_top > p_top_limit || p_top_limit <= 0.0 {
            p_top_limit = p_at_top;
        }
    }

    if p_lcl - p_top_limit > MAX_STORED_DEPTH {
        return None;
    }

    // Dry CIN from the surface to the LCL, then the moist ascent from the LCL
    // to the top limit: first its sub-steps, then the parcel temperatures
    // several at a time, then the sums in order.
    let (mut total_cin, mut cur) = dry_cin(&v, p_start, t_start, td_start, p_lcl, start_idx);
    let mut total_cape = 0.0_f64;
    moist_steps(&v, p_lcl, p_top_limit, &mut cur, None, &mut bufs.steps);

    let steps = &bufs.steps;
    moist_tv_many(steps.len(), |j| (steps[j].p_mid, steps[j].pwrp), thetam, wtm, &mut bufs.tv);
    for (st, &tv_parc) in steps.iter().zip(bufs.tv.iter()) {
        let val = RD * (tv_parc - st.tv_env) * st.ln12;
        if val > 0.0 {
            total_cape += val;
        } else {
            total_cin += val;
        }
    }

    Some((total_cape, total_cin, h_lcl, h_lfc))
}

/// `virtual_temp(t, p, t)` of the saturated parcel, `t = satlift_pw(p, pwrp,
/// thetam, wtm)`, for `L` independent pressures at once, so the CPU can overlap
/// their Newton iterations. Every lane does exactly the arithmetic of
/// `satlift_pw`: it stops updating at the first iteration whose start finds
/// |e1| < 0.001 (as the `break` there), never runs more than 7 updates, and a
/// lane with p >= 1000 takes `thetam`. Work done for a lane after it stopped
/// is discarded.
#[inline(always)]
fn moist_tv_lanes<const L: usize>(p: &[f64; L], pwrp: &[f64; L], thetam: f64, wtm: f64) -> [f64; L] {
    let mut t1 = [0.0_f64; L];
    let mut e1 = [0.0_f64; L];
    let mut rate = [1.0_f64; L];
    let mut done = [0_u64; L];
    for l in 0..L {
        t1[l] = (thetam + ZEROCNK) * pwrp[l] - ZEROCNK;
        e1[l] = wobf_both(t1[l]) - wtm;
    }
    for _ in 0..7 {
        let mut running = 0_u64;
        for l in 0..L {
            done[l] |= (e1[l].abs() < 0.001) as u64;
            running += 1 - done[l];
        }
        if running == 0 {
            break;
        }
        for l in 0..L {
            let t2 = t1[l] - (e1[l] * rate[l]);
            let mut e2 = (t2 + ZEROCNK) / pwrp[l] - ZEROCNK;
            e2 += wobf_both(t2) - wobf_both(e2) - thetam;
            let r = (t2 - t1[l]) / (e2 - e1[l]);
            let keep = done[l] != 0;
            t1[l] = if keep { t1[l] } else { t2 };
            e1[l] = if keep { e1[l] } else { e2 };
            rate[l] = if keep { rate[l] } else { r };
        }
    }
    let mut out = [0.0_f64; L];
    for l in 0..L {
        let t = t1[l] - e1[l] * rate[l];
        let t = if p[l] >= 1000.0 { thetam } else { t };
        out[l] = virtual_temp(t, p[l], t);
    }
    out
}

/// [`wobf`] with both of its polynomials evaluated and the right one selected,
/// which a vector unit can do for several values at once. Same value.
#[inline(always)]
fn wobf_both(t: f64) -> f64 {
    let t = t - 20.0;
    let npol = 1.0
        + t * (-8.841660499999999e-3
            + t * (1.4714143e-4
                + t * (-9.671989000000001e-7 + t * (-3.2607217e-8 + t * (-3.8598073e-10)))));
    let cold = 15.13 / (npol * npol * npol * npol);
    let ppol = t
        * (4.9618922e-07
            + t * (-6.1059365e-09
                + t * (3.9401551e-11 + t * (-1.2588129e-13 + t * (1.6688280e-16)))));
    let ppol = 1.0 + t * (3.6182989e-03 + t * (-1.3603273e-05 + ppol));
    let warm = (29.93 / (ppol * ppol * ppol * ppol)) + (0.96 * t) - 14.8;
    if t <= 0.0 {
        cold
    } else {
        warm
    }
}

/// `out[j]` = the saturated parcel's virtual temperature at `(p_j, pwrp_j) =
/// get(j)`, `j < count`: `virtual_temp(t, p_j, t)` with `t = satlift(p_j,
/// thetam)`, bit for bit. AVX2 is used where the CPU has it; it changes the
/// number of values per instruction, not any operation (no fused
/// multiply-add).
#[inline]
pub(super) fn moist_tv_many<F: Fn(usize) -> (f64, f64)>(
    count: usize,
    get: F,
    thetam: f64,
    wtm: f64,
    out: &mut Vec<f64>,
) {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2")]
        unsafe fn avx2<F: Fn(usize) -> (f64, f64)>(
            count: usize,
            get: F,
            thetam: f64,
            wtm: f64,
            out: &mut Vec<f64>,
        ) {
            moist_tv_groups::<8, F>(count, get, thetam, wtm, out)
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: the CPU has AVX2.
            unsafe { avx2(count, get, thetam, wtm, out) };
            return;
        }
    }
    moist_tv_groups::<4, F>(count, get, thetam, wtm, out)
}

#[inline(always)]
fn moist_tv_groups<const L: usize, F: Fn(usize) -> (f64, f64)>(
    count: usize,
    get: F,
    thetam: f64,
    wtm: f64,
    out: &mut Vec<f64>,
) {
    out.clear();
    let mut i = 0;
    while i < count {
        let mut p = [0.0_f64; L];
        let mut pw = [0.0_f64; L];
        for l in 0..L {
            (p[l], pw[l]) = get((i + l).min(count - 1));
        }
        let r = moist_tv_lanes(&p, &pw, thetam, wtm);
        out.extend_from_slice(&r[..L.min(count - i)]);
        i += L;
    }
}

/// Work buffers of one parcel ascent.
#[derive(Default)]
struct AscentBufs {
    b: Vec<f64>,
    /// Parcel virtual temperatures.
    tv: Vec<f64>,
    steps: Vec<SubStep>,
}

/// The v0.2.50 `cape_cin_core`, unchanged; kept as the reference the tests
/// compare the fast path against bit for bit.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn cape_cin_core_reference(
    p_prof: &[f64],
    t_prof: &[f64],
    td_prof: &[f64],
    height_agl: &[f64],
    psfc: f64,
    t2m: f64,
    td2m: f64,
    parcel_type: &str,
    ml_depth: f64,
    mu_depth: f64,
    top_m: Option<f64>,
) -> (f64, f64, f64, f64) {
    // --- 0. Unit Standardization ---
    let pressure_in_pa = psfc > 2000.0;
    let temperature_in_k = t2m > 150.0;
    let psfc_val = if pressure_in_pa { psfc / 100.0 } else { psfc };
    let t2m_val = if temperature_in_k { t2m - ZEROCNK } else { t2m };
    let mut td2m_val = if temperature_in_k {
        td2m - ZEROCNK
    } else {
        td2m
    };

    // Ensure Td2m <= T2m
    if td2m_val > t2m_val {
        td2m_val = t2m_val;
    }

    // Prepend surface data to profiles
    let n = p_prof.len();
    let mut new_p = Vec::with_capacity(n + 1);
    let mut new_t = Vec::with_capacity(n + 1);
    let mut new_td = Vec::with_capacity(n + 1);
    let mut new_h = Vec::with_capacity(n + 1);

    new_p.push(psfc_val);
    new_t.push(t2m_val);
    new_td.push(td2m_val);
    new_h.push(0.0);

    for i in 0..n {
        let pressure = if pressure_in_pa {
            p_prof[i] / 100.0
        } else {
            p_prof[i]
        };
        let temperature = if temperature_in_k {
            t_prof[i] - ZEROCNK
        } else {
            t_prof[i]
        };
        let dewpoint = if temperature_in_k {
            td_prof[i] - ZEROCNK
        } else {
            td_prof[i]
        };
        new_p.push(pressure);
        new_t.push(temperature);
        new_td.push(if dewpoint <= temperature {
            dewpoint
        } else {
            temperature
        });
        new_h.push(height_agl[i]);
    }

    let p_prof = new_p;
    let t_prof = new_t;
    let td_prof = new_td;
    let height_agl = new_h;

    // --- 1. Select Parcel ---
    let (p_start, t_start, td_start) = match parcel_type {
        "ml" => get_mixed_layer_parcel(&p_prof, &t_prof, &td_prof, ml_depth),
        "mu" => get_most_unstable_parcel(&p_prof, &t_prof, &td_prof, mu_depth),
        _ => (psfc_val, t2m_val, td2m_val), // "sb" default
    };

    // --- 2. Find LCL (Analytic) ---
    let (p_lcl, t_lcl) = drylift(p_start, t_start, td_start);
    let h_lcl = get_height_at_pres(p_lcl, &p_prof, &height_agl);

    // Calculate Theta-M (constant for moist ascent)
    let theta_start_k = (t_lcl + ZEROCNK) * ((1000.0 / p_lcl).powf(ROCP));
    let theta_start_c = theta_start_k - ZEROCNK;
    let thetam = theta_start_c - wobf(theta_start_c) + wobf(t_lcl);

    // --- PASS 1: Geometric Scan for LFC and EL ---
    let mut el_p = p_lcl;
    let mut lfc_p = p_lcl;

    let mut found_positive_layer = false;
    let mut in_pos_layer = false;

    // Find start index (first level at or above LCL)
    let mut start_idx = 0;
    for i in 0..p_prof.len() {
        if p_prof[i] <= p_lcl {
            start_idx = i;
            break;
        }
    }

    for i in start_idx..p_prof.len() {
        let p_curr = p_prof[i];

        // Environmental Tv
        let tv_env = virtual_temp(t_prof[i], p_curr, td_prof[i]);
        // Parcel Tv
        let t_parc = satlift(p_curr, thetam);
        let tv_parc = virtual_temp(t_parc, p_curr, t_parc);

        let buoyancy = tv_parc - tv_env;

        if buoyancy > 0.0 {
            if !in_pos_layer {
                in_pos_layer = true;

                // Find crossing (LFC of this layer)
                let curr_pos_bottom = if i > 0 {
                    let p_prev = p_prof[i - 1];
                    let tv_env_prev = virtual_temp(t_prof[i - 1], p_prev, td_prof[i - 1]);
                    let t_parc_prev = satlift(p_prev, thetam);
                    let tv_parc_prev = virtual_temp(t_parc_prev, p_prev, t_parc_prev);
                    let buoy_prev = tv_parc_prev - tv_env_prev;

                    if buoyancy != buoy_prev {
                        let frac = (0.0 - buoy_prev) / (buoyancy - buoy_prev);
                        p_prev + frac * (p_curr - p_prev)
                    } else {
                        p_curr
                    }
                } else {
                    p_curr
                };

                lfc_p = curr_pos_bottom;
                el_p = p_prof[p_prof.len() - 1];
                found_positive_layer = true;
            }
        } else {
            // buoyancy <= 0
            if in_pos_layer {
                in_pos_layer = false;

                // Find crossing (EL)
                let p_prev = p_prof[i - 1];
                let tv_env_prev = virtual_temp(t_prof[i - 1], p_prev, td_prof[i - 1]);
                let t_parc_prev = satlift(p_prev, thetam);
                let tv_parc_prev = virtual_temp(t_parc_prev, p_prev, t_parc_prev);
                let buoy_prev = tv_parc_prev - tv_env_prev;

                let curr_pos_top = if buoyancy != buoy_prev {
                    let frac = (0.0 - buoy_prev) / (buoyancy - buoy_prev);
                    p_prev + frac * (p_curr - p_prev)
                } else {
                    p_curr
                };

                el_p = curr_pos_top;
            }
        }
    }

    if in_pos_layer {
        el_p = p_prof[p_prof.len() - 1];
    }

    // Return zeros if no instability found
    if !found_positive_layer {
        return (0.0, 0.0, h_lcl, f64::NAN);
    }

    // If LFC is below LCL, set to LCL
    if lfc_p.is_nan() || lfc_p > p_lcl {
        lfc_p = p_lcl;
    }
    let h_lfc = get_height_at_pres(lfc_p, &p_prof, &height_agl);

    // --- PASS 2: Integration ---
    let mut p_top_limit = el_p;
    if let Some(top_m_val) = top_m {
        // Find the pressure at the target height AGL
        // Interpolate: given height_agl profile and p_prof, find p at top_m_val
        let mut p_at_top = p_prof[p_prof.len() - 1]; // default: model top
        for i in 0..height_agl.len() - 1 {
            if height_agl[i] <= top_m_val && top_m_val <= height_agl[i + 1] {
                let frac = (top_m_val - height_agl[i]) / (height_agl[i + 1] - height_agl[i]);
                p_at_top = p_prof[i] + frac * (p_prof[i + 1] - p_prof[i]);
                break;
            }
        }
        // For 3CAPE: stop at 3km, which is a HIGHER pressure (closer to surface)
        // than the EL. Use the larger pressure value (lower altitude) as the cap.
        if p_at_top > p_top_limit || p_top_limit <= 0.0 {
            p_top_limit = p_at_top;
        }
    }

    let mut total_cape = 0.0_f64;
    let mut total_cin = 0.0_f64;

    // --- Integrate CIN from Surface (p_start) to LCL (dry adiabat) ---
    let mut curr_dry_p = p_start;
    let mut dry_idx = start_idx;
    let dry_theta_start_k = (t_start + ZEROCNK) * ((1000.0 / p_start).powf(ROCP));
    let dry_parcel_mixratio = mixratio(p_start, td_start);

    while curr_dry_p > p_lcl {
        // Find next model level
        let mut next_p = -1.0_f64;
        let mut temp_idx = dry_idx;
        while temp_idx < p_prof.len() {
            if p_prof[temp_idx] < curr_dry_p - 0.01 {
                next_p = p_prof[temp_idx];
                dry_idx = temp_idx;
                break;
            }
            temp_idx += 1;
        }

        let target_dry_p = if next_p == -1.0 || next_p < p_lcl {
            p_lcl
        } else {
            next_p
        };

        // Standard sub-stepping for the dry layer
        let p1 = curr_dry_p;
        let p2 = target_dry_p;
        let p_mid = (p1 + p2) / 2.0;

        // Environment at p_mid
        let (t_env, td_env) = get_env_at_pres(p_mid, &p_prof, &t_prof, &td_prof);
        let tv_env = virtual_temp(t_env, p_mid, td_env);

        // Parcel temperature via dry adiabat
        let t_parc_k = dry_theta_start_k * ((p_mid / 1000.0).powf(ROCP));
        let t_parc = t_parc_k - ZEROCNK;

        // Parcel mixing ratio is constant (from starting dewpoint)
        // Virtual Temp of Parcel with known W
        let tv_parc = (t_parc + ZEROCNK) * (1.0 + 0.61 * (dry_parcel_mixratio / 1000.0)) - ZEROCNK;

        let val = RD * (tv_parc - tv_env) * (p1 / p2).ln();

        // In the dry layer, only accumulate CIN
        if val < 0.0 {
            total_cin += val;
        }

        curr_dry_p = target_dry_p;
    }

    // --- Integrate from LCL to EL (moist adiabat) ---
    let mut curr_p = p_lcl;
    let mut idx = 0;
    while idx < p_prof.len() && p_prof[idx] > p_lcl {
        idx += 1;
    }

    while curr_p > p_top_limit {
        // Find next model level
        let mut next_model_p = -1.0_f64;
        let mut temp_idx = idx;
        while temp_idx < p_prof.len() {
            if p_prof[temp_idx] < curr_p - 0.01 {
                next_model_p = p_prof[temp_idx];
                idx = temp_idx;
                break;
            }
            temp_idx += 1;
        }

        let target_p = if next_model_p == -1.0 || next_model_p < p_top_limit {
            p_top_limit
        } else {
            next_model_p
        };

        let dp_total = curr_p - target_p;
        let n_steps = if dp_total > 10.0 {
            (dp_total / 10.0) as usize + 1
        } else {
            1
        };
        let step_size = dp_total / n_steps as f64;

        for k in 0..n_steps {
            let p1 = curr_p - k as f64 * step_size;
            let p2 = curr_p - (k + 1) as f64 * step_size;
            let p_mid = (p1 + p2) / 2.0;

            let (t_env, td_env) = get_env_at_pres(p_mid, &p_prof, &t_prof, &td_prof);
            let tv_env = virtual_temp(t_env, p_mid, td_env);

            let t_parc = satlift(p_mid, thetam);
            let tv_parc = virtual_temp(t_parc, p_mid, t_parc);

            let val = RD * (tv_parc - tv_env) * (p1 / p2).ln();

            if val > 0.0 {
                total_cape += val;
            } else {
                total_cin += val;
            }
        }

        curr_p = target_p;
    }

    (total_cape, total_cin, h_lcl, h_lfc)
}

// =============================================================================
// Saturation / Moisture Functions
// =============================================================================

/// Saturation vapor pressure (hPa) using Bolton (1980) formula.
/// Input: temperature in Celsius.
pub fn saturation_vapor_pressure(t_c: f64) -> f64 {
    6.112 * ((17.67 * t_c) / (t_c + 243.5)).exp()
}

/// Dewpoint (Celsius) from temperature (Celsius) and relative humidity (%).
/// Uses the Magnus formula inverted.
pub fn dewpoint_from_rh(t_c: f64, rh: f64) -> f64 {
    let rh_frac = rh / 100.0;
    let es = saturation_vapor_pressure(t_c);
    let e = rh_frac * es;
    // Invert Bolton: Td = 243.5 * ln(e/6.112) / (17.67 - ln(e/6.112))
    let ln_ratio = (e / 6.112).ln();
    243.5 * ln_ratio / (17.67 - ln_ratio)
}

// =============================================================================
// Potential Temperature Functions
// =============================================================================

/// Equivalent potential temperature (K) using Bolton (1980) formula.
/// p_hpa: pressure (hPa), t_c: temperature (C), td_c: dewpoint (C).
pub fn equivalent_potential_temperature(p_hpa: f64, t_c: f64, td_c: f64) -> f64 {
    let t_k = t_c + ZEROCNK;
    let td_k = td_c + ZEROCNK;
    // Bolton LCL temperature (Bolton 1980 eq 15)
    let t_lcl = 56.0 + 1.0 / (1.0 / (td_k - 56.0) + (t_k / td_k).ln() / 800.0);
    // Vapor pressure and mixing ratio at dewpoint (kg/kg)
    let e = saturation_vapor_pressure(td_c);
    let r = EPS * e / (p_hpa - e);
    // Bolton (1980) eq 39 (matches MetPy's implementation)
    // theta_DL = T * (1000/(p-e))^kappa * (T/T_L)^(0.28*r)
    let theta_dl = t_k * (1000.0 / (p_hpa - e)).powf(ROCP) * (t_k / t_lcl).powf(0.28 * r);
    // theta_E = theta_DL * exp((3036/T_L - 1.78) * r * (1 + 0.448*r))
    theta_dl * ((3036.0 / t_lcl - 1.78) * r * (1.0 + 0.448 * r)).exp()
}

/// Wet bulb temperature (Celsius) using iterative Normand's rule.
/// p_hpa: pressure (hPa), t_c: temperature (C), td_c: dewpoint (C).
pub fn wet_bulb_temperature(p_hpa: f64, t_c: f64, td_c: f64) -> f64 {
    // Lift parcel to LCL, then descend moist adiabatically
    let (p_lcl, t_lcl) = drylift(p_hpa, t_c, td_c);
    // theta_m for the moist descent
    let theta_c = t_lcl + ZEROCNK;
    let theta_sfc = theta_c * ((1000.0 / p_lcl).powf(ROCP));
    let theta_start_c = theta_sfc - ZEROCNK;
    let thetam = theta_start_c - wobf(theta_start_c) + wobf(t_lcl);
    // Descend moist adiabatically from LCL to original pressure
    satlift(p_hpa, thetam)
}

/// Wet bulb potential temperature (K) from pressure (hPa), temp (C), dewpoint (C).
/// Computed by finding the wet bulb temperature, then computing its potential temperature
/// along the moist adiabat to 1000 hPa.
pub fn wet_bulb_potential_temperature(p_hpa: f64, t_c: f64, td_c: f64) -> f64 {
    // Lift to LCL, then descend moist adiabatically to 1000 hPa
    let (p_lcl, t_lcl) = drylift(p_hpa, t_c, td_c);
    let theta_c = t_lcl + ZEROCNK;
    let theta_sfc = theta_c * ((1000.0 / p_lcl).powf(ROCP));
    let theta_start_c = theta_sfc - ZEROCNK;
    let thetam = theta_start_c - wobf(theta_start_c) + wobf(t_lcl);
    let tw_1000 = satlift(1000.0, thetam);
    tw_1000 + ZEROCNK
}

// =============================================================================
// Lifted / Parcel Functions
// =============================================================================

/// Lift a parcel and compute parcel temperature at each level.
/// Returns parcel virtual temperature profile above LCL via moist adiabat.
fn lift_parcel_profile(p_prof: &[f64], t_prof: &[f64], td_prof: &[f64]) -> (f64, f64, Vec<f64>) {
    // Use surface-based parcel
    let p_sfc = p_prof[0];
    let t_sfc = t_prof[0];
    let td_sfc = td_prof[0];

    let (p_lcl, t_lcl) = drylift(p_sfc, t_sfc, td_sfc);

    // Compute thetam for moist ascent
    let theta_k = (t_lcl + ZEROCNK) * ((1000.0 / p_lcl).powf(ROCP));
    let theta_c = theta_k - ZEROCNK;
    let thetam = theta_c - wobf(theta_c) + wobf(t_lcl);

    // Compute parcel Tv at each level
    let mut parcel_tv = Vec::with_capacity(p_prof.len());
    let theta_dry_k = (t_sfc + ZEROCNK) * ((1000.0 / p_sfc).powf(ROCP));
    let r_parcel = mixratio(p_sfc, td_sfc);

    for i in 0..p_prof.len() {
        let p = p_prof[i];
        if p > p_lcl {
            // Below LCL: dry adiabat
            let t_parc_k = theta_dry_k * ((p / 1000.0).powf(ROCP));
            let t_parc = t_parc_k - ZEROCNK;
            let tv = (t_parc + ZEROCNK) * (1.0 + 0.61 * (r_parcel / 1000.0)) - ZEROCNK;
            parcel_tv.push(tv);
        } else {
            // Above LCL: moist adiabat
            let t_parc = satlift(p, thetam);
            let tv = virtual_temp(t_parc, p, t_parc);
            parcel_tv.push(tv);
        }
    }

    (p_lcl, t_lcl, parcel_tv)
}

/// Equilibrium Level (EL).
/// Returns Option<(pressure_hPa, temperature_C)> of the EL.
/// Profiles should be surface-first, decreasing pressure.
pub fn el(p_profile: &[f64], t_profile: &[f64], td_profile: &[f64]) -> Option<(f64, f64)> {
    let (p_lcl, _t_lcl, parcel_tv) = lift_parcel_profile(p_profile, t_profile, td_profile);

    let mut found_positive = false;
    let mut last_el: Option<(f64, f64)> = None;

    for i in 1..p_profile.len() {
        if p_profile[i] > p_lcl {
            continue;
        }
        let tv_env_prev = virtual_temp(t_profile[i - 1], p_profile[i - 1], td_profile[i - 1]);
        let tv_env = virtual_temp(t_profile[i], p_profile[i], td_profile[i]);
        let buoy_prev = parcel_tv[i - 1] - tv_env_prev;
        let buoy = parcel_tv[i] - tv_env;

        if buoy > 0.0 {
            found_positive = true;
        }

        if found_positive && buoy_prev > 0.0 && buoy <= 0.0 {
            let frac = (0.0 - buoy_prev) / (buoy - buoy_prev);
            let p_el = p_profile[i - 1] + frac * (p_profile[i] - p_profile[i - 1]);
            let t_el = t_profile[i - 1] + frac * (t_profile[i] - t_profile[i - 1]);
            last_el = Some((p_el, t_el));
        }
    }

    last_el
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A pressure no atmosphere has, at one of the lowest levels: the same
    /// values, and no buffer that grows with it. A surface pressure above 2000 is
    /// taken for Pa: the ascents start at 2e4 to 1e7 hPa.
    #[test]
    fn a_huge_pressure_does_not_fill_the_memory() {
        let p: Vec<f64> = (0..40).map(|k| 1000.0 * (-0.07 * k as f64).exp()).collect();
        let t: Vec<f64> = (0..40).map(|k| 28.0 - 2.4 * k as f64).collect();
        let td: Vec<f64> = t.iter().map(|t| t - 4.0).collect();
        let h: Vec<f64> = (1..41).map(|k| 550.0 * k as f64).collect();
        type Ascent = fn(
            &[f64], &[f64], &[f64], &[f64], f64, f64, f64, &str, f64, f64, Option<f64>,
        ) -> (f64, f64, f64, f64);
        let mut deep = 0;
        for level in 0..4 {
            for huge in [2.0e6, 9.0e7, 3.0e8, 1.0e9] {
                let mut q = p.clone();
                q[level] = huge;
                let (from, parcels) = (level.min(1), ["sb", "ml", "mu"]);
                for parcel in parcels {
                    let run = |f: Ascent| {
                        let v = f(
                            &q[from..], &t[from..], &td[from..], &h[from..], q[level], t[level],
                            td[level], parcel, 100.0, 300.0, None,
                        );
                        [v.0, v.1, v.2, v.3].map(f64::to_bits)
                    };
                    let fast = run(cape_cin_core);
                    assert_eq!(fast, run(cape_cin_core_reference), "{level} {huge} {parcel}");
                    deep += (f64::from_bits(fast[0]) > 0.0) as usize;
                }
            }
        }
        assert!(deep > 0);
        // Sub-steps are 10 hPa: about 9e4 of the deepest ascent that is stored,
        // 1e6 of the deepest of all.
        let stored = PARCEL_SCRATCH.with(|c| c.borrow().1.steps.capacity());
        let most = (MAX_STORED_DEPTH / 10.0) as usize;
        assert!((most / 2..=2 * most).contains(&stored), "{stored}");
    }

    /// The grouped ascent, with and without AVX2, against `satlift` one level
    /// at a time.
    #[test]
    fn moist_tv_many_matches_satlift_bit_for_bit() {
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for i in 0..=400 {
            let thetam = if i == 400 { f64::NAN } else { -95.0 + 0.4 * i as f64 };
            // 1 to 17 levels: full and partial groups, some at 1000 hPa and more
            for count in 1..=17 {
                let p: Vec<f64> = (0..count)
                    .map(|j| 1060.0 * (-0.31 * j as f64 - 0.001 * i as f64).exp())
                    .collect();
                let pwrp: Vec<f64> = p.iter().map(|p| (p / 1000.0).powf(ROCP)).collect();
                let single: Vec<f64> = p
                    .iter()
                    .map(|&p| {
                        let t = satlift(p, thetam);
                        virtual_temp(t, p, t)
                    })
                    .collect();
                let (get, wtm) = (|j: usize| (p[j], pwrp[j]), wobf(thetam));
                let mut out = Vec::new();
                moist_tv_many(count, get, thetam, wtm, &mut out);
                assert_eq!(bits(&out), bits(&single), "thetam {thetam}, {count} levels");
                moist_tv_groups::<4, _>(count, get, thetam, wtm, &mut out);
                assert_eq!(bits(&out), bits(&single), "thetam {thetam}, {count} levels");
            }
        }
    }
}
