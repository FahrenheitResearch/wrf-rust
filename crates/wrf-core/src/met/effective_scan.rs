//! The effective-inflow search of one column, bit-identical to lifting a
//! parcel from every level with [`super::thermo::cape_cin_core_reference`].
//!
//! The search asks two yes/no questions of every parcel (CAPE >= 100 J/kg?
//! CIN >= -250 J/kg?) and one number of one parcel (the largest CAPE of the
//! layer). Lifting a parcel exactly means a Newton iteration of
//! [`super::thermo::satlift`] at every level and sub-step, nearly all of it
//! for parcels whose two answers are clear long before the last digit. Here a
//! parcel is first bounded, and lifted exactly only if the bounds leave a
//! question open:
//!
//! 1. **Column bounds** ([`EffectiveColumnScratch::column_bounds`]). Parcel
//!    temperature above the LCL depends on the parcel only through its moist
//!    adiabat `thetam`, and increases with it. CAPE and CIN summed once per
//!    column along a few fixed adiabats ([`Node`]) therefore enclose those of
//!    every parcel in between.
//! 2. **Parcel bounds** ([`Adiabat::bounds`]). The parcel's own sums over
//!    its own sub-steps, with the parcel temperature from the table: within a
//!    few J/kg. For the parcels that may hold the largest CAPE, and for those
//!    column bounds do not settle.
//! 3. **Exact ascent**, for what is still open: normally the one parcel with
//!    the largest CAPE.
//!
//! Every value that leaves this module comes from an exact ascent.
//!
//! What the bounds rest on, each checked by a test of this module: the table is
//! within [`Margin::table`] of `satlift` and increases with `thetam` and with
//! pressure; between two nodes a parcel is within [`Margin::node`] of a
//! straight line in `thetam`; between two levels it is at most
//! [`Margin::concave`] below a straight line in pressure.
//!
//! Pressure need not fall from every level to the next: the lowest level can
//! have a higher pressure than the surface (under a strong storm), and in an
//! interpolated state pressure can rise with height at some levels. The ascent
//! then stops only at levels that are more than 0.01 hPa below the last one it
//! stopped at. That chain of levels, [`Levels::next`], takes the place of "the
//! next level" everywhere here; in a column in which pressure falls throughout
//! the two are the same.

use std::sync::OnceLock;

use super::thermo::{
    cape_cin_core, dry_cin, first_level_at_or_above, lcltemp, mixratio, moist_steps, moist_tv_many,
    parcel_base, satlift, virtual_temp, wobf, ParcelBase, ParcelView, SegmentCache, SubStep, RD,
    ROCP, ZEROCNK,
};

/// Virtual temperature (C) of the saturated parcel, `virtual_temp(t, p, t)`
/// with `t = satlift(p, thetam)`, tabulated over `(p / 1000)^ROCP` and
/// `thetam` and interpolated linearly in both.
struct MoistTable {
    /// `[thetam][pwrp]`: one parcel reads two rows.
    tv: Vec<f32>,
}

type Row = [f32; TAB_NPW];

const TAB_PW_PER_UNIT: f64 = 256.0;
/// 204 steps below 1: 3.8 hPa.
const TAB_PW0: f64 = 1.0 - 204.0 / TAB_PW_PER_UNIT;
const TAB_NPW: usize = 205;
const TAB_TH0: f64 = -60.0;
const TAB_TH_PER_K: f64 = 4.0;
const TAB_NTH: usize = 461; // -60 ..= 55 C

/// How far the statements the bounds rest on can be off (C). The tests of this
/// module sample each one densely and require half of these numbers.
#[derive(Clone, Copy)]
struct Margin {
    /// The table against `satlift`, `f32` rounding included.
    table: f64,
    /// A parcel against the straight line in `thetam` between the table rows of
    /// the two nodes around it.
    node: f64,
    /// How far a parcel can be below its straight line in pressure between two
    /// levels up to [`MAX_DEPTH`] apart.
    concave: f64,
}

/// Increases with `thetam`.
#[inline]
fn margin(thetam: f64) -> Margin {
    let (table, node, concave) = if thetam < 30.0 {
        (0.006, 0.06, 0.02)
    } else if thetam < 40.0 {
        (0.01, 0.1, 0.04)
    } else {
        (0.04, 0.3, 0.1)
    };
    Margin {
        table,
        node,
        concave,
    }
}

/// Where a pressure falls in the table's rows.
#[derive(Clone, Copy)]
struct Cell {
    i: u32,
    x: f32,
}

/// Pressure 1000 hPa and more, where `satlift` returns `thetam` itself, or so
/// little less that `(p / 1000)^ROCP` rounds to 1 (999.9999999999999 hPa),
/// where it returns `thetam` but for rounding.
const CELL_BELOW_1000: u32 = u32::MAX - 1;
/// Outside the table: [`Adiabat::tv`] is NaN there. `f64::max` and `min` drop
/// a NaN, so whatever makes a bound from one asks for it first and leaves the
/// parcel to the exact ascent.
const CELL_NONE: u32 = u32::MAX;

/// No statement about CAPE and CIN.
const UNBOUNDED: (f64, f64) = (f64::INFINITY, f64::NEG_INFINITY);

#[inline]
fn cell(p: f64, pwrp: f64) -> Cell {
    let x = (pwrp - TAB_PW0) * TAB_PW_PER_UNIT;
    if p >= 1000.0 || x >= (TAB_NPW - 1) as f64 {
        Cell {
            i: CELL_BELOW_1000,
            x: 0.0,
        }
    } else if x >= 0.0 {
        Cell {
            i: x as u32,
            x: (x - (x as u32) as f64) as f32,
        }
    } else {
        Cell {
            i: CELL_NONE,
            x: 0.0,
        }
    }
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

    #[inline]
    fn row(&self, j: usize) -> &Row {
        self.tv[j * TAB_NPW..][..TAB_NPW].try_into().unwrap()
    }

    /// The moist adiabat `thetam`, `None` outside the table.
    #[inline]
    fn adiabat(&self, thetam: f64) -> Option<Adiabat<'_>> {
        let y = (thetam - TAB_TH0) * TAB_TH_PER_K;
        if !(y >= 0.0 && y < (TAB_NTH - 1) as f64) {
            return None;
        }
        let j = y as usize;
        Some(Adiabat {
            lo: self.row(j),
            hi: self.row(j + 1),
            y: y - j as f64,
            thetam,
        })
    }
}

/// One moist adiabat of the table.
struct Adiabat<'a> {
    lo: &'a Row,
    hi: &'a Row,
    y: f64,
    thetam: f64,
}

impl Adiabat<'_> {
    /// Virtual temperature of the parcel at a pressure, NaN outside the table.
    #[inline]
    fn tv(&self, p: f64, c: Cell) -> f64 {
        let i = c.i as usize;
        if i < TAB_NPW - 1 {
            let x = c.x as f64;
            let at = |r: &Row| r[i] as f64 + x * (r[i + 1] as f64 - r[i] as f64);
            let (a, b) = (at(self.lo), at(self.hi));
            a + self.y * (b - a)
        } else if c.i == CELL_BELOW_1000 {
            virtual_temp(self.thetam, p, self.thetam)
        } else {
            f64::NAN
        }
    }

    /// Bounds on what [`exact_sums`] returns for these sub-steps, `None` if one
    /// is outside the table.
    ///
    /// Both sum `RD * (tv_parc - tv_env) * ln12` over the same sub-steps, split
    /// by sign. `tv_parc` is off by at most `Margin::table`, and neither the positive
    /// nor the negative part of a number moves by more than the number does, so
    /// each sum is off by at most `RD * Margin::table * sum(ln12)` (`ln12 > 0`). The
    /// added 1e-3 J/kg is for the rounding of the sums (about 1e-10 J/kg).
    fn bounds(&self, steps: &[SubStep], dry_cin: f64) -> Option<Bounds> {
        let mut cape = 0.0_f64;
        let mut cin = dry_cin;
        let mut depth = 0.0_f64;
        for st in steps {
            let tv_parc = self.tv(st.p_mid, cell(st.p_mid, st.pwrp));
            if tv_parc.is_nan() {
                return None;
            }
            let val = RD * (tv_parc - st.tv_env) * st.ln12;
            cape += val.max(0.0);
            cin += val.min(0.0);
            depth += st.ln12;
        }
        let err = RD * margin(self.thetam).table * depth + 1.0e-3;
        Some(Bounds {
            cape_lo: cape - err,
            cape_hi: cape + err,
            cin_lo: cin - err,
            cin_hi: cin + err,
        })
    }
}

#[derive(Debug, Clone, Copy)]
struct Bounds {
    cape_lo: f64,
    cape_hi: f64,
    cin_lo: f64,
    cin_hi: f64,
}

/// What bounds say about "CAPE >= `cape_min` and CIN >= `cin_min`".
enum Verdict {
    In,
    Out,
    Open,
}

impl Bounds {
    #[inline]
    fn verdict(&self, cape_min: f64, cin_min: f64) -> Verdict {
        if self.cape_hi < cape_min || self.cin_hi < cin_min {
            Verdict::Out
        } else if self.cape_lo >= cape_min && self.cin_lo >= cin_min {
            Verdict::In
        } else {
            Verdict::Open
        }
    }
}

/// Table rows from one [`Node`] to the next: 1 C.
const NODE_ROWS: usize = 4;
const NODES: usize = (TAB_NTH - 1) / NODE_ROWS + 1;

/// The buoyant energy of the column along one fixed moist adiabat, a row of the
/// table. "Segment `a`" is the layer between the levels `a` and `next[a]`.
#[derive(Default)]
struct Node {
    /// Highest level at which a parcel on this adiabat, or a cooler one, may
    /// be buoyant; -1 for none.
    top: isize,
    /// Whether the sums below are made, and `mixed` with the next node.
    summed: bool,
    mixed_with_next: bool,
    /// `RD * (tv_parc - tv_env) * ln12` (J/kg) of every sub-step of the strip.
    energy: Vec<f64>,
    /// Sums of its positive and negative parts from each level along the chain
    /// to the strip's end. The sum between two levels of one chain is their
    /// difference.
    cape: Vec<f64>,
    cin: Vec<f64>,
    /// The same sum of `min(|energy here|, |energy of the next node|)` over the
    /// sub-steps at which the two have opposite signs.
    mixed: Vec<f64>,
}

/// The sub-steps of the segments of the levels `first..end` of a column, in
/// order, with their positions in the table's rows. All chains go through `end`.
#[derive(Default)]
struct Strip {
    first: usize,
    end: usize,
    /// Where each segment's sub-steps start.
    start: Vec<u32>,
    cell: Vec<Cell>,
    p: Vec<f64>,
    tv_env: Vec<f64>,
    /// `RD * ln12`
    weight: Vec<f64>,
    /// Every sub-step is in the table.
    in_table: bool,
}

/// CAPE and CIN of one ascent from its sub-steps: the sums of
/// `cape_cin_core_reference`, same operations in the same order. Stops once
/// CIN is below `cin_min`: it never increases, and a parcel below it is not
/// used.
fn exact_sums(
    steps: &[SubStep],
    tv: &mut Vec<f64>,
    base: &ParcelBase,
    dry_cin: f64,
    cin_min: f64,
) -> (f64, f64) {
    moist_tv_many(
        steps.len(),
        |j| (steps[j].p_mid, steps[j].pwrp),
        base.thetam,
        base.wtm,
        tv,
    );
    let mut cape = 0.0_f64;
    let mut cin = dry_cin;
    for (st, &tv_parc) in steps.iter().zip(tv.iter()) {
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

/// The highest buoyant level from `start_idx` to `top` and the parcel's
/// equilibrium-level pressure, or `None` when no level is buoyant. The caller
/// knows that no level above `top` is buoyant.
///
/// The first pass of the reference walks up from the LCL and overwrites its EL
/// at the end of every buoyant run, so the last run alone sets it: the top
/// level if that run reaches it, else the crossing between its highest level
/// and the next. Walking down from the top, the first buoyant level is that
/// one. Index 0 repeats index 1 (see [`EffectiveColumnScratch`]).
fn last_buoyant_level(
    v: &ParcelView,
    start_idx: usize,
    top: usize,
    base: &ParcelBase,
    tv: &mut Vec<f64>,
) -> Option<(usize, f64)> {
    let n = v.p.len();
    let lowest = start_idx.max(1);
    let mut s = top;
    while s >= lowest {
        // Level s, the level above it (for the crossing) and some below.
        let hi = (s + 1).min(n - 1);
        let lo = hi.saturating_sub(7).max(lowest);
        moist_tv_many(
            hi + 1 - lo,
            |j| (v.p[lo + j], v.pwrp[lo + j]),
            base.thetam,
            base.wtm,
            tv,
        );
        let buoyancy = |s: usize| tv[s - lo] - v.tv_env[s];
        while s >= lo {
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
            s -= 1;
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
    chain: Chain,
    /// Table position of every level.
    cell: Vec<Cell>,
    seg: SegmentCache,
    strip: Strip,
    nodes: Vec<Node>,
    /// Position in `nodes` of the node at each adiabat, `u8::MAX` for none.
    node_at: Vec<u8>,
    nodes_used: usize,
    steps: Vec<SubStep>,
    tv: Vec<f64>,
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

/// Where an ascent goes from each level of a column.
#[derive(Default)]
struct Chain {
    /// The first level above with a pressure more than 0.01 hPa lower, the
    /// number of levels if there is none.
    next: Vec<usize>,
    /// Whether every ascent from below stops at the level: its pressure is more
    /// than 0.01 hPa lower than any below it.
    on_every: Vec<bool>,
    /// `next[a] == a + 1` for every level but the last.
    straight: bool,
}

impl Chain {
    fn load(&mut self, p: &[f64]) {
        let m = p.len();
        self.next.clear();
        self.next
            .extend((0..m).map(|a| (a + 1..m).find(|&b| p[b] < p[a] - 0.01).unwrap_or(m)));
        self.on_every.clear();
        let mut lowest = f64::INFINITY;
        for &pk in p {
            self.on_every.push(pk < lowest - 0.01);
            lowest = lowest.min(pk);
        }
        self.straight = self.next[..m - 1]
            .iter()
            .enumerate()
            .all(|(a, &b)| b == a + 1);
    }

    /// The last level on the way from level `a` whose pressure is not below
    /// `lowest`, `None` if `a` itself is.
    fn last_not_below(&self, p: &[f64], a: usize, lowest: f64) -> Option<usize> {
        if p[a] < lowest {
            return None;
        }
        let mut c = a;
        while self.next[c] < p.len() && p[self.next[c]] >= lowest {
            c = self.next[c];
        }
        Some(c)
    }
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

    fn view(&self, k: usize) -> ParcelView<'_> {
        ParcelView {
            p: &self.p[k..],
            t: &self.t[k..],
            td: &self.td[k..],
            lnp: &self.lnp[k..],
            pwrp: &self.pwrp[k..],
            tv_env: &self.tv_env[k..],
            no_nan: true,
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Stage {
    /// Column bounds.
    Column,
    /// The parcel's own bounds, or its exact CAPE.
    Parcel,
    /// Exact CAPE from the general ascent: the parcel is below a level with a
    /// missing value.
    General,
}

/// A parcel of the effective layer: its level, the highest level at which it
/// may be buoyant, and bounds on its CAPE.
#[derive(Clone, Copy)]
struct LayerParcel {
    k: usize,
    top: usize,
    cape_lo: f64,
    cape_hi: f64,
    /// How the bounds were found.
    from: Stage,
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

/// Stage 1 of one parcel.
enum ColumnStage {
    /// Not a parcel of the layer: nowhere buoyant, or CIN too low already
    /// before the LCL.
    Out,
    /// Highest level at which it may be buoyant, and its bounds.
    Bounded(usize, Bounds),
    /// The same level, but no bounds.
    Open(usize),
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
    /// Load a column of at least two levels that [`usable_from`] accepts.
    fn load(&mut self, p: &[f64], t: &[f64], td: &[f64]) {
        let m = p.len();
        for a in self.lev.arrays().into_iter().chain(self.col.arrays()) {
            a.clear();
        }
        self.cell.clear();
        for i in 0..m {
            let tdl = if td[i] <= t[i] { td[i] } else { t[i] };
            let pwrp = (p[i] / 1000.0_f64).powf(ROCP);
            self.lev.p.push(p[i]);
            self.lev.t.push(t[i]);
            self.lev.td.push(tdl);
            self.lev.lnp.push(p[i].ln());
            self.lev.pwrp.push(pwrp);
            self.lev.tv_env.push(virtual_temp(t[i], p[i], tdl));
            self.cell.push(cell(p[i], pwrp));
        }
        for (c, l) in self.col.arrays().into_iter().zip(self.lev.arrays()) {
            c.push(l[0]);
            c.extend_from_slice(l);
        }
        self.chain.load(p);
        self.touched = 0;
        self.seg.reset(m);
        self.node_at.clear();
        self.node_at.resize(NODES, u8::MAX);
        self.nodes_used = 0;
        self.strip.first = 0;
        self.strip.end = 0;
    }

    /// Make `col[k..]` the profile of the parcel from level `k`.
    fn view_from(&mut self, k: usize) {
        let touched = self.touched;
        for (c, l) in self.col.arrays().into_iter().zip(self.lev.arrays()) {
            c[k] = l[k];
            if touched > k {
                c[k + 1..=touched].copy_from_slice(&l[k..touched]);
            }
        }
        self.touched = k;
    }

    /// The node on table row `n * NODE_ROWS`, as a position in `nodes`.
    fn node(&mut self, n: usize) -> usize {
        if self.node_at[n] != u8::MAX {
            return self.node_at[n] as usize;
        }
        let at = self.nodes_used;
        self.nodes_used += 1;
        self.node_at[n] = at as u8;
        if self.nodes.len() == at {
            self.nodes.push(Node::default());
        }
        let thetam = node_thetam(n);
        let adiabat = MoistTable::get().adiabat(thetam);
        self.nodes[at].summed = false;
        self.nodes[at].mixed_with_next = false;
        self.nodes[at].top = self.highest_maybe_buoyant(adiabat.as_ref(), self.lev.p.len() - 1, 0);
        at
    }

    /// Highest level in `low..=from` at which a parcel on `adiabat` may be
    /// buoyant, -1 if there is none. Levels outside the table always may.
    #[inline]
    fn highest_maybe_buoyant(&self, adiabat: Option<&Adiabat>, from: usize, low: usize) -> isize {
        let Some(ad) = adiabat else {
            return from as isize;
        };
        let err = margin(ad.thetam).table;
        let mut i = from as isize;
        while i >= low as isize {
            let l = i as usize;
            let out = ad.tv(self.lev.p[l], self.cell[l]) + err <= self.lev.tv_env[l];
            if !out {
                return i;
            }
            i -= 1;
        }
        -1
    }

    /// Make the strip cover the segments of the levels `first..end`. All chains
    /// have to go through `end`.
    fn want_strip(&mut self, first: usize, end: usize) {
        let st = &mut self.strip;
        let have_some = st.first < st.end;
        if have_some && st.first <= first && end <= st.end {
            return;
        }
        if have_some {
            st.first = st.first.min(first);
            st.end = st.end.max(end);
        } else {
            // The LCL of the next parcels is often a level or two lower.
            st.first = first.saturating_sub(2);
            st.end = end;
        }
        st.start.clear();
        st.cell.clear();
        st.p.clear();
        st.tv_env.clear();
        st.weight.clear();
        for a in st.first..st.end {
            st.start.push(st.p.len() as u32);
            // Seen from level `a`, as by a parcel that has passed all below.
            let v = self.lev.view(a);
            for s in self.seg.segment(&v, 0, self.chain.next[a] - a, a) {
                st.cell.push(cell(s.p_mid, s.pwrp));
                st.p.push(s.p_mid);
                st.tv_env.push(s.tv_env);
                st.weight.push(RD * s.ln12);
            }
        }
        st.start.push(st.p.len() as u32);
        st.in_table = st.cell.iter().all(|c| c.i != CELL_NONE);
        for node in &mut self.nodes[..self.nodes_used] {
            node.summed = false;
            node.mixed_with_next = false;
        }
    }

    /// Sum the node at position `at` on row `n * NODE_ROWS` over the strip.
    fn sum_node(&mut self, at: usize, n: usize) {
        let node = &mut self.nodes[at];
        if node.summed {
            return;
        }
        node.summed = true;
        let st = &self.strip;
        let row = MoistTable::get().row(n * NODE_ROWS);
        let thetam = node_thetam(n);
        node.energy.clear();
        node.energy.extend((0..st.p.len()).map(|j| {
            let c = st.cell[j];
            let i = c.i as usize;
            let tv_parc = if i < TAB_NPW - 1 {
                row[i] as f64 + c.x as f64 * (row[i + 1] as f64 - row[i] as f64)
            } else {
                // 1000 hPa or more: no strip with a sub-step outside the table
                // is summed
                virtual_temp(thetam, st.p[j], thetam)
            };
            st.weight[j] * (tv_parc - st.tv_env[j])
        }));
        let segments = st.end - st.first;
        node.cape.clear();
        node.cape.resize(segments + 1, 0.0);
        node.cin.clear();
        node.cin.resize(segments + 1, 0.0);
        for (s, w) in st.start.windows(2).enumerate().rev() {
            let next = self.chain.next[st.first + s] - st.first;
            let (mut cape, mut cin) = (node.cape[next], node.cin[next]);
            for &e in &node.energy[w[0] as usize..w[1] as usize] {
                cape += e.max(0.0);
                cin += e.min(0.0);
            }
            node.cape[s] = cape;
            node.cin[s] = cin;
        }
    }

    /// Sum `Node::mixed` of the node at `lo` with the next one, at `hi`.
    fn sum_mixed(&mut self, lo: usize, hi: usize) {
        if self.nodes[lo].mixed_with_next {
            return;
        }
        let mut mixed = std::mem::take(&mut self.nodes[lo].mixed);
        let (cooler, warmer) = (&self.nodes[lo].energy, &self.nodes[hi].energy);
        let st = &self.strip;
        mixed.clear();
        mixed.resize(st.end - st.first + 1, 0.0);
        for (s, w) in st.start.windows(2).enumerate().rev() {
            let mut sum = mixed[self.chain.next[st.first + s] - st.first];
            for j in w[0] as usize..w[1] as usize {
                sum += (-cooler[j]).min(warmer[j]).max(0.0);
            }
            mixed[s] = sum;
        }
        self.nodes[lo].mixed = mixed;
        self.nodes[lo].mixed_with_next = true;
    }

    /// Bounds on CAPE and CIN of the parcel from level `k`, from the nodes on
    /// either side of its adiabat. `Err(true)`: no level at or above the LCL is
    /// buoyant. `Err(false)`: the nodes cannot say.
    ///
    /// Let `a1` be the first level the moist ascent stops at and `T` the
    /// highest buoyant level. The ascent consists of a part of the layer below
    /// `a1` (from the LCL), whole segments from `a1` on, and a part of one
    /// segment (to the EL). `T` lies between `sure`, the highest level whose
    /// buoyancy exceeds the table's error, and `top`, the highest whose
    /// buoyancy may be positive. The EL is at a pressure between those of the
    /// levels `T` and `T + 1`: where pressure falls throughout, the whole
    /// segments are `a1..T` and the last one is `T`. In general, segments
    /// ending at a pressure not below the higher of the two are whole, and
    /// those starting at one not above the lower are not part of the ascent.
    ///
    /// Whole segments. With `y` the parcel's place between the nodes, its
    /// energy in a sub-step is `e = (1 - y) e0 + y e1`, off by at most
    /// `weight * Margin::node`. If `e0` and `e1` have the same sign, the positive
    /// part of `e` is the same mean of their positive parts. If not (`e0 < 0 < e1`, as
    /// energy increases with `thetam`), that mean, `y e1`, exceeds it by
    /// `min(y e1, (1 - y) |e0|)`, which is not negative and at most `min(e1,
    /// |e0|)`: `Node::mixed`. The negative part is `e` less the positive one,
    /// so the mean of the negative parts is too low by the same amount.
    fn column_bounds(
        &mut self,
        k: usize,
        top: usize,
        base: &ParcelBase,
        dry_cin: f64,
        n: usize,
    ) -> Result<Bounds, bool> {
        let m = self.lev.p.len();
        let p = &self.lev.p;
        // First level at or above the LCL.
        let mut start = k;
        while start < m && p[start] > base.p_lcl {
            start += 1;
        }
        if start == m {
            return Err(false);
        }
        if top < start {
            return Err(true);
        }
        // The first level more than 0.01 hPa above it ends the first segment.
        // One closer than that is passed over, and the ascent then has up to
        // 0.01 hPa outside segment `a1 - 1`. `slip` is for the sub-step there:
        // parcel and environment are far less than 100 C apart at the LCL.
        let mut a1 = start;
        while a1 < m && p[a1] >= base.p_lcl - 0.01 {
            a1 += 1;
        }
        let highest = a1.max(top + 1);
        if a1 <= k || highest >= m {
            return Err(false);
        }
        let lowest = if self.chain.straight { highest } else { start };
        if self.cell[lowest..=highest].iter().any(|c| c.i == CELL_NONE) {
            return Err(false);
        }
        let slip = if a1 > start {
            RD * 100.0 * (0.03 / p[a1])
        } else {
            0.0
        };

        let Some(ad) = MoistTable::get().adiabat(base.thetam) else {
            return Err(false);
        };
        let err = margin(ad.thetam).table;
        let mut sure = top;
        while !(ad.tv(p[sure], self.cell[sure]) - err > self.lev.tv_env[sure]) {
            if sure == start {
                return Err(false);
            }
            sure -= 1;
        }

        let (first_cape, first_cin) = self.lcl_part(a1, &ad);
        let mut last_cape = 0.0_f64;
        let mut last_cin = 0.0_f64;
        // Whole segments go to `surely` for certain, to `most` at most.
        let (mut surely, mut most) = (usize::MAX, a1);
        for t in sure..=top {
            let (cape, cin);
            let whole_to = if self.chain.on_every[t] && self.chain.next[t] == t + 1 && t >= a1 {
                (cape, cin) = self.el_part(t, &ad);
                t
            } else {
                let whole_to = self
                    .chain
                    .last_not_below(p, a1, p[t].max(p[t + 1]))
                    .unwrap_or(a1);
                let Some(part) = self.folded_el_part(whole_to, p[t].min(p[t + 1]), &ad) else {
                    return Err(false);
                };
                (cape, cin) = part;
                whole_to
            };
            surely = surely.min(whole_to);
            most = most.max(whole_to);
            last_cape = last_cape.max(cape);
            last_cin = last_cin.min(cin);
        }

        let mut whole = Bounds {
            cape_lo: 0.0,
            cape_hi: 0.0,
            cin_lo: 0.0,
            cin_hi: 0.0,
        };
        if most > a1 {
            let hi = self.node(n + 1);
            let lo = self.node(n);
            // As far as the warmer node may be buoyant, so that the strip
            // serves the parcels to come, but not out of the table.
            let node_top = (self.nodes[hi].top as usize).max(top);
            let in_table = |&l: &usize| self.cell[l].i != CELL_NONE;
            let strip_end = |l: &usize| self.chain.on_every[*l];
            let Some(end) = (top..=node_top)
                .take_while(in_table)
                .filter(strip_end)
                .last()
                .or_else(|| (node_top + 1..m).take_while(in_table).find(strip_end))
            else {
                return Err(false);
            };
            self.want_strip(a1, end);
            if !self.strip.in_table {
                return Err(false);
            }
            self.sum_node(lo, n);
            self.sum_node(hi, n + 1);
            self.sum_mixed(lo, hi);
            let (lo, hi) = (&self.nodes[lo], &self.nodes[hi]);
            let off =
                RD * margin(node_thetam(n + 1)).node * (self.lev.lnp[a1] - self.lev.lnp[most]);
            let (from, to) = (a1 - self.strip.first, most - self.strip.first);
            let surely = surely - self.strip.first;
            let y = (base.thetam - node_thetam(n)) / (node_thetam(n + 1) - node_thetam(n));
            let mean = |c: &dyn Fn(&Node) -> &Vec<f64>, end: usize| {
                (1.0 - y) * (c(lo)[from] - c(lo)[end]) + y * (c(hi)[from] - c(hi)[end])
            };
            let mixed = |end: usize| lo.mixed[from] - lo.mixed[end];
            whole = Bounds {
                cape_lo: mean(&|q| &q.cape, surely) - mixed(surely) - off,
                cape_hi: mean(&|q| &q.cape, to) + off,
                cin_lo: mean(&|q| &q.cin, to) - off,
                cin_hi: mean(&|q| &q.cin, surely) + mixed(surely) + off,
            };
        }
        // Rounding of the sums is about 1e-10 J/kg.
        let slack = slip + 1.0e-3;
        Ok(Bounds {
            cape_lo: whole.cape_lo.max(0.0) - slack,
            cape_hi: whole.cape_hi + first_cape + last_cape + slack,
            cin_lo: dry_cin + whole.cin_lo + first_cin + last_cin - slack,
            cin_hi: dry_cin + whole.cin_hi.min(0.0) + slack,
        })
    }

    /// `RD * ln(p1 / p2)` from level `a` to level `b`, at least that of any
    /// part of it, and the least and greatest virtual temperature the
    /// environment can have between them: T and Td are interpolated between two
    /// neighbours of the levels `a..=b`, the virtual temperature is not below T,
    /// and it increases with T, Td and height. Level `b` has the lowest pressure.
    /// `None` where it does not: [`MAX_MIXRATIO`]. [`usable_from`] knows that of
    /// neighbours only.
    #[inline]
    fn env_between(&self, a: usize, b: usize) -> Option<(f64, f64, f64)> {
        let l = &self.lev;
        let weight = RD * (l.lnp[a] - l.lnp[b]) * (1.0 + 1.0e-9);
        let (mut cold, mut warm, mut moist) = (l.t[a], l.t[a], l.td[a]);
        for i in a + 1..=b {
            cold = cold.min(l.t[i]);
            warm = warm.max(l.t[i]);
            moist = moist.max(l.td[i]);
        }
        if b > a + 1 && !(0.0..=MAX_MIXRATIO).contains(&mixratio(l.p[b], moist)) {
            return None;
        }
        Some((weight, cold, virtual_temp(warm, l.p[b], moist)))
    }

    /// Most CAPE and most negative CIN of the ascent from the LCL to level
    /// `a1`, the first it stops at. The LCL is below `a1` and, but for up to
    /// 0.01 hPa, above `a1 - 1`.
    fn lcl_part(&self, a1: usize, ad: &Adiabat) -> (f64, f64) {
        self.any_part(a1 - 1, a1, ad)
    }

    /// Most CAPE and most negative CIN of any part of the way from level `a` to
    /// level `b`. The parcel lies between its values at the two levels: its
    /// virtual temperature decreases with height, except that it increases, by
    /// the mixing ratio alone, up to 1000 hPa.
    fn any_part(&self, a: usize, b: usize, ad: &Adiabat) -> (f64, f64) {
        let Some((weight, env_cold, env_warm)) = self.env_between(a, b) else {
            return UNBOUNDED;
        };
        let p = &self.lev.p;
        let err = margin(ad.thetam).table;
        let (below, above) = (ad.tv(p[a], self.cell[a]), ad.tv(p[b], self.cell[b]));
        if below.is_nan() || above.is_nan() {
            return UNBOUNDED;
        }
        let mut warmest = below.max(above);
        if p[a] >= 1000.0 {
            warmest = warmest.max(virtual_temp(ad.thetam, 1000.0, ad.thetam));
        }
        (
            weight * (warmest + err - env_cold).max(0.0),
            weight * (below.min(above) - err - env_warm).min(0.0),
        )
    }

    /// Most CAPE and most negative CIN of an ascent from level `a` to an EL at a
    /// pressure of at least `lowest`, `None` if the column or the table ends
    /// before that.
    fn folded_el_part(&self, a: usize, lowest: f64, ad: &Adiabat) -> Option<(f64, f64)> {
        let p = &self.lev.p;
        let (mut cape, mut cin) = (0.0_f64, 0.0_f64);
        let mut a = a;
        while p[a] > lowest {
            let b = self.chain.next[a];
            if b == p.len() || self.cell[b].i == CELL_NONE {
                return None;
            }
            let part = self.any_part(a, b, ad);
            cape += part.0;
            cin += part.1;
            a = b;
        }
        Some((cape, cin))
    }

    /// Most CAPE and most negative CIN of the part of segment `a` below the EL,
    /// if `a` is the highest buoyant level and the segment ends at the next one.
    ///
    /// CAPE: the parcel is nowhere warmer than at level `a`. CIN: the EL is
    /// where the straight line in pressure between the buoyancies of the two
    /// levels (positive at `a`, not at `a + 1`) crosses zero, so the line is
    /// positive below it. The parcel's virtual temperature is concave in
    /// pressure (`parcel_is_concave_in_pressure`), hence not below its own
    /// line. The environment's T is linear in ln p, which exceeds its line in p
    /// by at most `ln(p1/p2) / 8 * (1 + ln(p1/p2))` of the difference between
    /// the two levels, and its virtual temperature exceeds T by at most
    /// `env_warm - max(T)`. No statement for layers thicker than [`MAX_DEPTH`].
    fn el_part(&self, a: usize, ad: &Adiabat) -> (f64, f64) {
        let Some((weight, env_cold, env_warm)) = self.env_between(a, a + 1) else {
            return UNBOUNDED;
        };
        let l = &self.lev;
        let err = margin(ad.thetam).table;
        let warmest = if l.p[a] >= 1000.0 {
            virtual_temp(ad.thetam, 1000.0, ad.thetam)
        } else {
            ad.tv(l.p[a], self.cell[a])
        };
        let depth = l.lnp[a] - l.lnp[a + 1];
        if warmest.is_nan() || depth > MAX_DEPTH {
            return UNBOUNDED;
        }
        let bend = (l.t[a] - l.t[a + 1]).abs() * depth * (1.0 + depth) / 8.0;
        let moist = env_warm - l.t[a].max(l.t[a + 1]);
        (
            weight * (warmest + err - env_cold).max(0.0),
            -weight * (bend + moist + margin(ad.thetam).concave),
        )
    }

    /// Lift the parcel of level `k` as far as needed to know the sub-steps of
    /// its moist ascent, left in `steps`. No level above `top` is buoyant.
    /// `None` when none is at all, or CIN is below `cin_min` before the LCL:
    /// not a parcel of the layer.
    fn lift(&mut self, k: usize, top: usize, cin_min: f64) -> Option<Lifted> {
        self.view_from(k);
        let v = self.col.view(k);
        let (p0, t0, td0) = (v.p[0], v.t[0], v.td[0]);
        let base = parcel_base(p0, t0, td0);
        let start_idx = first_level_at_or_above(v.p, base.p_lcl);
        let (last_buoyant, el_p) =
            last_buoyant_level(&v, start_idx, top + 1 - k, &base, &mut self.tv)?;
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

    /// Stage 1 for the parcel of level `k`.
    fn column_stage(&mut self, k: usize, cin_min: f64) -> ColumnStage {
        let m = self.lev.p.len();
        // The parcel's thetam without its LCL pressure: theta is the same at
        // the parcel's level and at its LCL, so this differs from the value of
        // `parcel_base` by rounding, which 1e-6 C covers.
        let theta = (self.lev.t[k] + ZEROCNK) / self.lev.pwrp[k] - ZEROCNK;
        let thetam = theta - wobf(theta) + wobf(lcltemp(self.lev.t[k], self.lev.td[k])) + 1.0e-6;
        let row = (thetam - TAB_TH0) * TAB_TH_PER_K / NODE_ROWS as f64;
        if !(row >= 0.0 && row < (NODES - 1) as f64) {
            return ColumnStage::Open(m - 1);
        }
        let n = row as usize;

        // The highest level at which it may be buoyant.
        let warmer = self.node(n + 1);
        let node_top = self.nodes[warmer].top;
        if node_top < k as isize {
            return ColumnStage::Out;
        }
        let adiabat = MoistTable::get().adiabat(thetam);
        let top = self.highest_maybe_buoyant(adiabat.as_ref(), node_top as usize, k);
        if top < 0 {
            return ColumnStage::Out;
        }
        let top = top as usize;

        self.view_from(k);
        let v = self.col.view(k);
        let (p0, t0, td0) = (v.p[0], v.t[0], v.td[0]);
        let base = parcel_base(p0, t0, td0);
        // Between the two nodes also as `parcel_base` has it.
        if !(base.thetam >= node_thetam(n) && base.thetam <= node_thetam(n + 1)) {
            return ColumnStage::Open(top);
        }
        let start_idx = first_level_at_or_above(v.p, base.p_lcl);
        let (dry, _) = dry_cin(&v, p0, t0, td0, base.p_lcl, start_idx);
        if dry < cin_min {
            return ColumnStage::Out;
        }
        match self.column_bounds(k, top, &base, dry, n) {
            Ok(b) => ColumnStage::Bounded(top, b),
            Err(true) => ColumnStage::Out,
            Err(false) => ColumnStage::Open(top),
        }
    }

    /// The parcel of level `k` if it belongs to an effective layer.
    fn parcel(&mut self, k: usize, cape_min: f64, cin_min: f64) -> Option<LayerParcel> {
        let settled = |top: usize, b: &Bounds, from: Stage| LayerParcel {
            k,
            top,
            cape_lo: b.cape_lo,
            cape_hi: b.cape_hi,
            from,
        };

        let top = match self.column_stage(k, cin_min) {
            ColumnStage::Out => return None,
            ColumnStage::Open(top) => top,
            ColumnStage::Bounded(top, b) => match b.verdict(cape_min, cin_min) {
                Verdict::Out => return None,
                Verdict::In => return Some(settled(top, &b, Stage::Column)),
                Verdict::Open => top,
            },
        };

        let lifted = self.lift(k, top, cin_min)?;
        if let Some(b) = self.own_bounds(&lifted) {
            match b.verdict(cape_min, cin_min) {
                Verdict::Out => return None,
                Verdict::In => return Some(settled(top, &b, Stage::Parcel)),
                Verdict::Open => {}
            }
        }

        let (cape, cin) = exact_sums(
            &self.steps,
            &mut self.tv,
            &lifted.base,
            lifted.dry_cin,
            cin_min,
        );
        let b = Bounds {
            cape_lo: cape,
            cape_hi: cape,
            cin_lo: cin,
            cin_hi: cin,
        };
        matches!(b.verdict(cape_min, cin_min), Verdict::In).then(|| settled(top, &b, Stage::Parcel))
    }

    /// Stage 2 for the ascent whose sub-steps are in `steps`.
    fn own_bounds(&self, lifted: &Lifted) -> Option<Bounds> {
        MoistTable::get()
            .adiabat(lifted.base.thetam)
            .and_then(|ad| ad.bounds(&self.steps, lifted.dry_cin))
    }
}

/// Mixing ratio (g/kg) at a vapour pressure of a third of the pressure. That
/// the environment's virtual temperature increases with its dewpoint and with
/// height, as [`EffectiveColumnScratch::env_between`] has it, fails where the
/// vapour pressure comes near the pressure: the mixing ratio grows without
/// limit and changes sign.
const MAX_MIXRATIO: f64 = 621.97 / 2.0;

/// Whether the mixing ratio at a pressure and dewpoint is at most
/// [`MAX_MIXRATIO`]. The vapour pressure is 6 hPa at 0 C and 74 hPa at 40 C,
/// which settles nearly every level without computing it.
#[inline]
fn vapour_is_thin(p: f64, td: f64) -> bool {
    (p >= 60.0 && (-200.0..=0.0).contains(&td))
        || (p >= 300.0 && (0.0..=40.0).contains(&td))
        || (0.0..=MAX_MIXRATIO).contains(&mixratio(p, td))
}

/// Greatest `ln(p1 / p2)` of a layer for which `el_part` makes a statement.
const MAX_DEPTH: f64 = 0.69;

#[inline]
fn node_thetam(n: usize) -> f64 {
    TAB_TH0 + (n * NODE_ROWS) as f64 / TAB_TH_PER_K
}

/// The lowest level from which the column is usable up to its top: no missing
/// value, units as the bounds expect them (`cape_cin_core` converts Pa and K
/// when it sees them), and the vapour pressure at most a third of the pressure
/// up to the next level ([`MAX_MIXRATIO`]).
fn usable_from(p: &[f64], t: &[f64], td: &[f64]) -> usize {
    let usable = |i: usize| {
        let lowest = if i + 1 == p.len() {
            p[i]
        } else {
            p[i].min(p[i + 1])
        };
        p[i] > 0.0
            && p[i] <= 2000.0
            && t[i] <= 150.0
            && t[i].is_finite()
            && td[i].is_finite()
            && vapour_is_thin(lowest, td[i].min(t[i]))
    };
    (0..p.len())
        .rev()
        .find(|&i| !usable(i))
        .map_or(0, |i| i + 1)
}

/// The effective inflow layer of a surface-first column (hPa, C): the first
/// contiguous run of levels whose parcels have CAPE >= `cape_min` and CIN >=
/// `cin_min`, exactly as lifting every one with `cape_cin_core_reference`
/// finds it, `None` if there is none.
///
/// A parcel sees nothing below its own level, so the bounds serve every parcel
/// from the lowest level up from which the column is usable ([`usable_from`]);
/// the others are lifted with the general `cape_cin_core`.
pub(crate) fn scan(
    ec: &mut EffectiveColumnScratch,
    p: &[f64],
    t: &[f64],
    td: &[f64],
    h: &[f64],
    cape_min: f64,
    cin_min: f64,
) -> Option<LayerScan> {
    let m = p.len();
    let usable = usable_from(p, t, td);
    if usable + 2 <= m {
        ec.load(&p[usable..], &t[usable..], &td[usable..]);
    }
    // From here on level `k` of the column is level `k - usable` of `ec`.
    ec.layer.clear();
    for k in 0..m.saturating_sub(1) {
        let parcel = if k >= usable {
            ec.parcel(k - usable, cape_min, cin_min)
                .map(|q| LayerParcel { k, ..q })
        } else {
            let (cape, cin, _, _) = cape_cin_core(
                &p[k..],
                &t[k..],
                &td[k..],
                &h[k..],
                p[k],
                t[k],
                td[k],
                "sb",
                100.0,
                300.0,
                None,
            );
            (cape >= cape_min && cin >= cin_min).then_some(LayerParcel {
                k,
                top: 0,
                cape_lo: cape,
                cape_hi: cape,
                from: Stage::General,
            })
        };
        match parcel {
            Some(q) => ec.layer.push(q),
            None if !ec.layer.is_empty() => break,
            None => {}
        }
    }
    let (first, last) = (*ec.layer.first()?, *ec.layer.last()?);

    // The largest CAPE. No parcel whose upper bound is below another's lower
    // bound can hold it; tighten the bounds of those that can, highest first.
    let mut best_lo = ec
        .layer
        .iter()
        .fold(f64::NEG_INFINITY, |a, q| a.max(q.cape_lo));
    while let Some(i) = (0..ec.layer.len())
        .filter(|&i| ec.layer[i].from == Stage::Column && ec.layer[i].cape_hi >= best_lo)
        .max_by(|&i, &j| ec.layer[i].cape_hi.total_cmp(&ec.layer[j].cape_hi))
    {
        let q = ec.layer[i];
        if let Some(b) = ec
            .lift(q.k - usable, q.top, cin_min)
            .and_then(|l| ec.own_bounds(&l))
        {
            ec.layer[i].cape_lo = b.cape_lo;
            ec.layer[i].cape_hi = b.cape_hi;
            best_lo = best_lo.max(b.cape_lo);
        }
        ec.layer[i].from = Stage::Parcel;
    }

    // Lift what is left exactly; the first level wins a tie, as in the
    // reference.
    let mut mu_cape = 0.0_f64;
    let mut mu = first.k;
    let mut mu_el = None;
    for i in 0..ec.layer.len() {
        let q = ec.layer[i];
        if q.cape_hi < best_lo {
            continue;
        }
        let (cape, el) = if q.from == Stage::General {
            (q.cape_lo, None)
        } else {
            let k = q.k - usable;
            let lifted = ec
                .lift(k, q.top, cin_min)
                .expect("a parcel of the layer is buoyant");
            let (cape, _) =
                exact_sums(&ec.steps, &mut ec.tv, &lifted.base, lifted.dry_cin, cin_min);
            (cape, el_of(ec, &lifted, k, &td[q.k..]))
        };
        if cape > mu_cape {
            (mu_cape, mu, mu_el) = (cape, q.k, el);
        }
    }

    Some(LayerScan {
        base: first.k,
        top: last.k,
        mu,
        mu_cape,
        mu_el,
    })
}

/// What `super::thermo::el` returns for the profile from level `k` up, read
/// off the ascent. That function keeps the highest pair of levels with
/// buoyancy > 0 below and <= 0 above, both at or above the LCL and the lower
/// one above level `k` itself, and interpolates as `last_buoyant_level` does
/// from the same buoyancies (it does not clamp the dewpoint, so a column in
/// which the clamp acts is left to it, as is a parcel buoyant at the top). A
/// pair of which one level is below the LCL again is left to it as well.
fn el_of(
    ec: &EffectiveColumnScratch,
    lifted: &Lifted,
    k: usize,
    td: &[f64],
) -> Option<Option<f64>> {
    let profile_len = ec.col.p.len() - k;
    if lifted.last_buoyant == profile_len - 1 || td.iter().zip(&ec.lev.t[k..]).any(|(td, t)| td > t)
    {
        return None;
    }
    let s = lifted.last_buoyant;
    // Index 1 of the parcel's profile is level k.
    let below_lcl = |s: usize| ec.lev.p[k + s - 1] > lifted.base.p_lcl;
    if !ec.chain.straight && (below_lcl(s) || below_lcl(s + 1)) {
        return None;
    }
    let above_parcel = s >= 2 && !below_lcl(s);
    Some(above_parcel.then_some(lifted.el_p))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::met::thermo::cape_cin_core_reference;

    fn exact_tv(p: f64, thetam: f64) -> f64 {
        let t = satlift(p, thetam);
        virtual_temp(t, p, t)
    }

    /// Deterministic numbers in [0, 1).
    fn random(seed: u64) -> impl FnMut() -> f64 {
        let mut state = seed;
        move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    #[test]
    fn moist_table_error_is_below_the_margin() {
        let table = MoistTable::get();
        let mut rnd = random(1);
        for j in 0..TAB_NTH - 1 {
            let mut worst = 0.0_f64;
            for i in 0..TAB_NPW - 1 {
                // the middle of the cell and two random places
                for s in 0..3 {
                    let (x, y) = if s == 0 { (0.5, 0.5) } else { (rnd(), rnd()) };
                    let thetam = TAB_TH0 + (j as f64 + y) / TAB_TH_PER_K;
                    let pwrp = TAB_PW0 + (i as f64 + x) / TAB_PW_PER_UNIT;
                    let p = 1000.0 * pwrp.powf(1.0 / ROCP);
                    let got = table.adiabat(thetam).unwrap().tv(p, cell(p, pwrp));
                    let miss = (got - exact_tv(p, thetam)).abs();
                    assert!(miss.is_finite());
                    worst = worst.max(miss);
                }
            }
            let thetam = TAB_TH0 + j as f64 / TAB_TH_PER_K;
            assert!(
                worst < 0.5 * margin(thetam).table,
                "thetam {thetam}: {worst}"
            );
        }
    }

    #[test]
    fn moist_table_increases_with_thetam_and_pressure() {
        let table = MoistTable::get();
        for j in 0..TAB_NTH {
            let row = table.row(j);
            assert!(row.windows(2).all(|w| w[0] < w[1]), "row {j}");
            if j > 0 {
                assert!(
                    row.iter().zip(table.row(j - 1)).all(|(a, b)| a > b),
                    "row {j}"
                );
            }
        }
        // Where the table is not used: 1000 hPa and more.
        for j in 0..TAB_NTH {
            let thetam = TAB_TH0 + j as f64 / TAB_TH_PER_K;
            let at_1000 = virtual_temp(thetam, 1000.0, thetam);
            for p in [1000.5, 1010.0, 1040.0, 1080.0] {
                assert!(virtual_temp(thetam, p, thetam) <= at_1000);
                assert!(
                    virtual_temp(thetam, p, thetam) < virtual_temp(thetam + 0.25, p, thetam + 0.25)
                );
            }
        }
    }

    #[test]
    fn node_error_is_below_the_margin() {
        let table = MoistTable::get();
        let mut rnd = random(2);
        for n in 0..NODES - 1 {
            let (cooler, warmer) = (node_thetam(n), node_thetam(n + 1));
            let (lo, hi) = (
                table.adiabat(cooler).unwrap(),
                table.row((n + 1) * NODE_ROWS),
            );
            let mut worst = 0.0_f64;
            for i in 0..4 * TAB_NPW {
                let p = if i < 3 * TAB_NPW {
                    let pwrp =
                        TAB_PW0 + (1.0 - TAB_PW0) * (i as f64 + rnd()) / (3 * TAB_NPW) as f64;
                    1000.0 * pwrp.powf(1.0 / ROCP)
                } else {
                    1000.0 + 100.0 * rnd()
                };
                let y = if i % 2 == 0 { 0.5 } else { rnd() };
                let thetam = cooler + y * (warmer - cooler);
                let c = cell(p, (p / 1000.0).powf(ROCP));
                // both ends as `sum_node` has them
                let (a, b) = if p >= 1000.0 {
                    (
                        virtual_temp(cooler, p, cooler),
                        virtual_temp(warmer, p, warmer),
                    )
                } else {
                    let k = c.i as usize;
                    if k >= TAB_NPW - 1 {
                        continue;
                    }
                    (
                        lo.tv(p, c),
                        hi[k] as f64 + c.x as f64 * (hi[k + 1] as f64 - hi[k] as f64),
                    )
                };
                worst = worst.max((a + y * (b - a) - exact_tv(p, thetam)).abs());
            }
            assert!(
                worst < 0.5 * margin(warmer).node,
                "thetam {cooler}: {worst}"
            );
        }
    }

    #[test]
    fn parcel_is_concave_in_pressure() {
        let mut rnd = random(3);
        for i in 0..200_000 {
            let thetam = TAB_TH0 + 115.0 * rnd();
            let below = 1080.0 * (4.0_f64 / 1080.0).powf(rnd());
            // mostly layers as thin as a model's
            let depth = if i % 4 == 0 { MAX_DEPTH } else { 0.15 } * rnd();
            let above = below * (-depth).exp();
            let part = rnd();
            let p = above + part * (below - above);
            let line = part * exact_tv(below, thetam) + (1.0 - part) * exact_tv(above, thetam);
            let miss = line - exact_tv(p, thetam);
            assert!(
                miss < 0.5 * margin(thetam).concave,
                "{thetam} {below} {above} {p}: {miss}"
            );
        }
    }

    #[test]
    fn temperature_bend_is_below_its_bound() {
        // ln p against its straight line in p, over a layer of each depth
        for d in 1..=69 {
            let depth = d as f64 / 100.0;
            let above = 1.0;
            let below = depth.exp();
            let most = (0..=1000)
                .map(|i| {
                    let part = i as f64 / 1000.0;
                    let p: f64 = above + part * (below - above);
                    p.ln() / depth - part
                })
                .fold(0.0_f64, f64::max);
            assert!(
                most > 0.0 && most <= depth * (1.0 + depth) / 8.0,
                "{depth}: {most}"
            );
        }
    }

    /// Soundings of every kind the bounds have to cope with: cold and warm,
    /// dry, moist and saturated, inversions, thin and thick layers.
    fn sounding(rnd: &mut impl FnMut() -> f64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let levels = 20 + (60.0 * rnd()) as usize;
        let top = 10.0 + 90.0 * rnd();
        let mut p = vec![850.0 + 200.0 * rnd()];
        let mut t = vec![-35.0 + 75.0 * rnd()];
        let humid = rnd();
        let mut td = vec![t[0] - 20.0 * (1.0 - humid) * rnd()];
        let step = (p[0] / top).ln() / levels as f64;
        let lapse = 0.15 + 0.17 * rnd();
        let (inversion, tropopause) = (0.4 * rnd(), 0.65 + 0.2 * rnd());
        for k in 1..=levels {
            let x = k as f64 / levels as f64;
            let dlnp = step * (0.5 + rnd());
            p.push(p[k - 1] * (-dlnp).exp());
            let gradient = if x > tropopause {
                -0.02
            } else if (x - inversion).abs() < 0.05 {
                -0.2 * rnd()
            } else {
                lapse * (0.8 + 0.4 * rnd())
            };
            // dT = gradient * T * dlnp
            t.push(t[k - 1] - gradient * (t[k - 1] + ZEROCNK) * dlnp);
            let depression = if rnd() < 0.2 {
                0.0
            } else {
                30.0 * (1.0 - humid) * rnd()
            };
            td.push(t[k] - depression);
        }
        (p, t, td)
    }

    /// Spoil the fall of pressure with height: 0 not at all, 1 a level or a few
    /// with a pressure equal to or within 0.02 hPa of the one below, 2 a surface
    /// with a lower pressure than the levels above it, 3 zigzag at some levels,
    /// 4 at all of them.
    fn fold(p: &mut [f64], kind: usize, rnd: &mut impl FnMut() -> f64) {
        let n = p.len();
        match kind {
            0 => {}
            1 => {
                for _ in 0..1 + (4.0 * rnd()) as usize {
                    let k = 1 + ((n - 1) as f64 * rnd()) as usize;
                    p[k] = p[k - 1]
                        + if rnd() < 0.3 {
                            0.0
                        } else {
                            0.04 * (rnd() - 0.5)
                        };
                }
            }
            2 => p[0] = p[1] * (1.0 - 0.02 * rnd()),
            _ => {
                let size = 0.06 * rnd();
                for pk in p.iter_mut() {
                    if kind == 4 || rnd() < 0.2 {
                        *pk *= 1.0 + size * (rnd() - 0.5);
                    }
                }
            }
        }
    }

    /// The layer from the reference: every parcel lifted.
    fn layer_by_reference(p: &[f64], t: &[f64], td: &[f64], h: &[f64]) -> Option<LayerScan> {
        let mut layer: Option<LayerScan> = None;
        for k in 0..p.len() - 1 {
            let (cape, cin, _, _) = cape_cin_core_reference(
                &p[k..],
                &t[k..],
                &td[k..],
                &h[k..],
                p[k],
                t[k],
                td[k],
                "sb",
                100.0,
                300.0,
                None,
            );
            if cape >= 100.0 && cin >= -250.0 {
                let l = layer.get_or_insert(LayerScan {
                    base: k,
                    top: k,
                    mu: k,
                    mu_cape: 0.0,
                    mu_el: None,
                });
                l.top = k;
                if cape > l.mu_cape {
                    (l.mu_cape, l.mu) = (cape, k);
                }
            } else if layer.is_some() {
                break;
            }
        }
        layer
    }

    /// The layer [`scan`] finds, after comparing it with the reference.
    fn checked_scan(p: &[f64], t: &[f64], td: &[f64]) -> Option<LayerScan> {
        let h: Vec<f64> = p.iter().map(|pk| 8000.0 * (p[0] / pk).ln()).collect();
        let key = |l: &LayerScan| (l.base, l.top, l.mu, l.mu_cape.to_bits());
        let mut ec = EffectiveColumnScratch::default();
        let got = scan(&mut ec, p, t, td, &h, 100.0, -250.0);
        assert_eq!(
            got.as_ref().map(key),
            layer_by_reference(p, t, td, &h).as_ref().map(key),
            "{p:?} {t:?} {td:?}"
        );
        got
    }

    /// The highest pressures below 1000 hPa: `(p / 1000)^ROCP` rounds to 1.
    #[test]
    fn a_level_a_rounding_below_1000_hpa_is_in_the_table() {
        let mut p = 1000.0_f64;
        let mut rounded = 0;
        for _ in 0..50 {
            p = f64::from_bits(p.to_bits() - 1);
            let c = cell(p, (p / 1000.0).powf(ROCP));
            rounded += (c.i == CELL_BELOW_1000) as usize;
            for thetam in [-40.0, 0.3, 27.9] {
                let got = MoistTable::get().adiabat(thetam).unwrap().tv(p, c);
                assert!((got - exact_tv(p, thetam)).abs() < margin(thetam).table);
            }
        }
        assert!(rounded > 0);

        let below = f64::from_bits(1000.0_f64.to_bits() - 1);
        let layer = checked_scan(
            &[
                1018.32, below, 720.51, 630.0, 472.7, 331.9, 224.8, 148.0, 90.5, 43.2, 20.6, 9.8,
            ],
            &[
                -19.96, -36.34, -42.89, -37.08, -49.15, -60.23, -91.75, -113.25, -115.70, -114.31,
                -115.34, -112.87,
            ],
            &[
                -26.73, -121.6, -121.6, -121.6, -121.6, -121.6, -122.1, -123.6, -125.2, -127.8,
                -141.7, -112.87,
            ],
        );
        assert_eq!(layer.map(|l| (l.base, l.top)), Some((0, 0)));

        let mut rnd = random(7);
        for _ in 0..3_000 {
            let (mut p, t, td) = sounding(&mut rnd);
            let k = 1 + (3.0 * rnd()) as usize;
            let to_1000 = below / p[k];
            p.iter_mut().for_each(|pk| *pk *= to_1000);
            p[k] = below;
            checked_scan(&p, &t, &td);
        }
    }

    /// A sub-step or level outside the table leaves the parcel to the exact
    /// ascent: tops from 30 hPa to 0.01 hPa.
    #[test]
    fn nothing_outside_the_table_becomes_a_bound() {
        let mut rnd = random(8);
        for _ in 0..3_000 {
            let (mut p, t, td) = sounding(&mut rnd);
            let n = p.len();
            let squeeze = (30.0_f64 * 3.0e-4_f64.powf(rnd()) / p[n - 1]).ln() / n as f64;
            for (k, pk) in p.iter_mut().enumerate() {
                *pk *= (squeeze * (k + 1) as f64).exp();
            }
            checked_scan(&p, &t, &td);
        }

        let mut ec = EffectiveColumnScratch::default();
        let (p, t, td) = ([5.0, 4.0, 3.0, 2.0], [-20.0; 4], [-60.0; 4]);
        ec.load(&p, &t, &td);
        let ad = MoistTable::get().adiabat(10.0).unwrap();
        assert_eq!(ec.lcl_part(2, &ad), UNBOUNDED);
        assert_eq!(ec.el_part(2, &ad), UNBOUNDED);
    }

    #[test]
    fn vapour_shortcut_agrees_with_the_mixing_ratio() {
        for i in 0..=2_600 {
            let td = -200.0 + 0.1 * i as f64;
            for j in 0..300 {
                let p = 4.0 * (1.02_f64).powi(j);
                let thin = (0.0..=MAX_MIXRATIO).contains(&mixratio(p, td));
                assert_eq!(vapour_is_thin(p, td), thin, "{p} hPa, {td} C");
            }
        }
    }

    /// Vapour pressures near and above the pressure, which no atmosphere has.
    #[test]
    fn vapour_pressure_near_the_pressure() {
        let layer = checked_scan(
            &[1049.09, 433.71, 220.88, 196.08, 126.44],
            &[-32.07, 29.34, 82.28, 71.86, 34.86],
            &[-38.38, 27.77, 79.65, 66.75, 31.88],
        );
        assert!(layer.is_none());

        let mut rnd = random(9);
        for i in 0..5_000 {
            let (mut p, mut t, mut td) = sounding(&mut rnd);
            fold(&mut p, i % 5, &mut rnd);
            let n = p.len();
            for k in 0..n {
                if rnd() < 0.3 {
                    // the dewpoint at which the vapour pressure is a share of
                    // the pressure (Magnus)
                    let x = ((0.2 + rnd()) * p[k] / 6.112).ln();
                    td[k] = 243.5 * x / (17.67 - x);
                    t[k] = t[k].max(td[k] + 3.0 * rnd());
                }
            }
            checked_scan(&p, &t, &td);
        }
    }

    /// The layer of 5,000 soundings, in most of which pressure does not fall
    /// from every level to the next, against the reference.
    #[test]
    fn scan_finds_the_layer_of_the_reference() {
        let mut rnd = random(5);
        let mut ec = EffectiveColumnScratch::default();
        let (mut layers, mut own_el) = ([0; 5], [0; 5]);
        for i in 0..5_000 {
            let kind = i % 5;
            let (mut p, t, td) = sounding(&mut rnd);
            let h: Vec<f64> = p.iter().map(|pk| 8000.0 * (p[0] / pk).ln()).collect();
            fold(&mut p, kind, &mut rnd);
            let want = layer_by_reference(&p, &t, &td, &h);
            let got = scan(&mut ec, &p, &t, &td, &h, 100.0, -250.0);
            let key = |l: &LayerScan| (l.base, l.top, l.mu, l.mu_cape.to_bits());
            assert_eq!(
                got.as_ref().map(key),
                want.as_ref().map(key),
                "kind {kind}: {p:?} {t:?} {td:?}"
            );
            let Some(got) = got else { continue };
            layers[kind] += 1;
            if let Some(el_p) = got.mu_el {
                let el = crate::met::thermo::el(&p[got.mu..], &t[got.mu..], &td[got.mu..]);
                assert_eq!(
                    el_p.map(f64::to_bits),
                    el.map(|e| e.0.to_bits()),
                    "kind {kind}: {p:?} {t:?} {td:?}"
                );
                own_el[kind] += 1;
            }
        }
        eprintln!("layers by kind {layers:?}, with the EL of the ascent {own_el:?}");
        assert!(layers.iter().all(|&n| n > 100) && own_el.iter().all(|&n| n > 50));
    }

    /// CAPE, CIN, LCL and LFC of the usual parcels where pressure does not fall
    /// from every level to the next, against the reference.
    #[test]
    fn parcels_of_folded_columns_match_the_reference() {
        let mut rnd = random(6);
        for i in 0..5_000 {
            let (mut p, t, td) = sounding(&mut rnd);
            let h: Vec<f64> = p.iter().map(|pk| 8000.0 * (p[0] / pk).ln()).collect();
            fold(&mut p, i % 5, &mut rnd);
            for (parcel, top) in [
                ("sb", None),
                ("ml", None),
                ("mu", None),
                ("ml", Some(3000.0)),
            ] {
                let run = |f: fn(
                    &[f64],
                    &[f64],
                    &[f64],
                    &[f64],
                    f64,
                    f64,
                    f64,
                    &str,
                    f64,
                    f64,
                    Option<f64>,
                ) -> (f64, f64, f64, f64)| {
                    let v = f(
                        &p[1..],
                        &t[1..],
                        &td[1..],
                        &h[1..],
                        p[0],
                        t[0],
                        td[0],
                        parcel,
                        100.0,
                        300.0,
                        top,
                    );
                    [v.0, v.1, v.2, v.3].map(f64::to_bits)
                };
                assert_eq!(
                    run(cape_cin_core),
                    run(cape_cin_core_reference),
                    "{parcel} {top:?}: {p:?} {t:?} {td:?}"
                );
            }
        }
    }

    /// Every bound of every parcel of 5,000 soundings against the CAPE and CIN
    /// of the reference.
    #[test]
    fn bounds_enclose_every_parcel() {
        let mut rnd = random(4);
        let mut ec = EffectiveColumnScratch::default();
        let (mut by_column, mut by_parcel, mut never_buoyant) = ([0; 5], 0, 0);
        let mut whole = 0;
        for i in 0..5_000 {
            let kind = i % 5;
            let (mut p, t, td) = sounding(&mut rnd);
            let h: Vec<f64> = p.iter().map(|pk| 8000.0 * (p[0] / pk).ln()).collect();
            fold(&mut p, kind, &mut rnd);
            // As `scan` has it: nothing is asked of the levels below.
            let from = usable_from(&p, &t, &td);
            whole += (from == 0) as usize;
            let (p, t, td, h) = (&p[from..], &t[from..], &td[from..], &h[from..]);
            ec.load(p, t, td);
            for k in 0..p.len() - 1 {
                let (cape, cin, _, _) = cape_cin_core_reference(
                    &p[k..],
                    &t[k..],
                    &td[k..],
                    &h[k..],
                    p[k],
                    t[k],
                    td[k],
                    "sb",
                    100.0,
                    300.0,
                    None,
                );
                let top = match ec.column_stage(k, f64::NEG_INFINITY) {
                    ColumnStage::Out => {
                        assert_eq!(cape, 0.0, "level {k} of {p:?} {t:?} {td:?}");
                        never_buoyant += 1;
                        continue;
                    }
                    ColumnStage::Bounded(top, b) => {
                        // A parcel with no buoyant level has CIN 0 there.
                        assert!(
                            b.cape_lo <= cape
                                && cape <= b.cape_hi
                                && (cape == 0.0 || (b.cin_lo <= cin && cin <= b.cin_hi)),
                            "level {k}: {b:?}, {cape} {cin}, {p:?} {t:?} {td:?}"
                        );
                        by_column[kind] += 1;
                        top
                    }
                    ColumnStage::Open(top) => top,
                };
                let Some(lifted) = ec.lift(k, top, f64::NEG_INFINITY) else {
                    assert_eq!(cape, 0.0);
                    continue;
                };
                if let Some(b) = ec.own_bounds(&lifted) {
                    assert!(
                        b.cape_lo <= cape && cape <= b.cape_hi,
                        "level {k}: {b:?} {cape}"
                    );
                    assert!(b.cin_lo <= cin && cin <= b.cin_hi, "level {k}: {b:?} {cin}");
                    by_parcel += 1;
                }
            }
        }
        eprintln!("bounded by column {by_column:?}, by parcel {by_parcel}, out {never_buoyant}");
        assert!(whole > 4_900);
        assert!(by_column.iter().all(|&n| n > 1_000) && by_parcel > 5_000 && never_buoyant > 5_000);
    }
}
