//! The pressure at the ground, where a parcel starts and a column's profile
//! begins: which grids take it from their lowest level, and how.

/// Dry-air gas constant, J/(kg K).
const RD: f64 = 287.04;
/// Gravity, m/s^2.
const G: f64 = 9.80665;
/// The standard-atmosphere lapse rate, K/m.
const LAPSE: f64 = 0.0065;

/// How high above the ground (m) the lowest level may lie for its pressure to
/// stand for the ground's. The lowest level of a whole model column lies far
/// under this; a file that keeps only some levels can begin kilometres up.
pub const LOWEST_LEVEL_MAX_ABOVE_GROUND_M: f64 = 500.0;

/// Grid spacing (m) from which on parcels start from the file's PSFC. On a
/// finer grid they start from the pressure of the lowest level
/// ([`ground_pressure_pa`]).
///
/// Breakage this prevents: some models write the weight of the air column as
/// PSFC. Inside a storm on a fine grid that is not the pressure at the ground.
/// In files of 111 m and 333 m grids it was up to 11.5 hPa away. In one of
/// them, where it was up to 5.5 hPa, a surface parcel started from it had its
/// LCL up to 60 m and its CAPE up to 106 J/kg (12 on average) off that of the
/// sounding's own surface parcel. No run between 1 km and 3 km was measured;
/// 2 km is a choice inside that gap.
pub const PSFC_FROM_GRID_M: f64 = 2_000.0;

/// Whether the parcels of a grid of `grid_m` metres start from the pressure of
/// its lowest level (else from PSFC). A spacing that is not known, or is in
/// degrees, is no fine grid.
pub fn starts_from_lowest_level(grid_m: f64) -> bool {
    (1.0..PSFC_FROM_GRID_M).contains(&grid_m)
}

/// Pressure at the ground (Pa) from the lowest model level: that level's
/// pressure brought down to the ground with its own temperature (K) and water
/// vapour mixing ratio (kg/kg), 6.5 K/km warmer on the way.
///
/// `above_ground_m` is half the geopotential thickness of the lowest layer over
/// 9.80665, not a height above sea level less the terrain height: a file's
/// geopotential is often made with 9.81 m/s^2, and at 3,000 m that difference
/// alone is a metre, 0.1 hPa.
///
/// `None` where the level cannot stand for the ground: no usable pressure or
/// temperature, a level under the ground, or one more than
/// [`LOWEST_LEVEL_MAX_ABOVE_GROUND_M`] above it.
pub fn ground_pressure_pa(
    p_lowest_pa: f64,
    t_lowest_k: f64,
    qv_lowest: f64,
    above_ground_m: f64,
) -> Option<f64> {
    let usable = p_lowest_pa.is_finite()
        && p_lowest_pa > 10_000.0
        && t_lowest_k.is_finite()
        && t_lowest_k > 100.0
        && (0.0..=LOWEST_LEVEL_MAX_ABOVE_GROUND_M).contains(&above_ground_m);
    usable.then(|| {
        let tv = t_lowest_k * (1.0 + 0.608 * qv_lowest.max(0.0));
        p_lowest_pa * (G * above_ground_m / (RD * (tv + 0.5 * LAPSE * above_ground_m))).exp()
    })
}
