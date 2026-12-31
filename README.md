# wrf-rust

Rust-powered WRF post-processing with Python bindings. 96 diagnostic variables, built-in plotting, and parallel computation.

## Install

```bash
python -m pip install --force-reinstall "wrf-rust==0.2.54"
```

Pre-built wheels for Python 3.10-3.14 on Linux, macOS, and Windows. No Rust toolchain, no system libraries, no conda required.

`0.2.54` is the current release of the `0.2.x` compatibility line for
applications built against `0.2.35` and later, including WRF-Runner. An
unpinned `pip install -U wrf-rust` selects it; pinning the exact version as
shown above keeps a plotting setup reproducible. The step from `0.2.39` to
`0.2.50` is only a numbering choice: there are no `0.2.40` to `0.2.49`
releases.

## 0.2.54 Parcels Start at the Ground on Fine Grids

Values change on grids finer than 2 km (`DX` and `DY` both under 2000 m). On
grids of 2 km and coarser every value compared is bit-identical to `0.2.53`.

Parcels and column profiles used to start at the file's `PSFC`. Some models
write the weight of the air column there, and inside a storm on a fine grid that
is not the pressure at the ground: in files of 111 m and 333 m grids it was up to
11.5 hPa away. On fine grids they now start at the pressure of the lowest level,
`P` + `PB`, brought down over the lower half of the lowest layer with that
level's own temperature and moisture.

This moves CAPE, CIN, LCL, LFC, EL, ECAPE, the effective inflow layer, helicity
and Bunkers storm motion (where they are weighted by pressure, the default), and
the indices made of them: STP, SCP, EHI, SHIP, BRN, critical angle, TEHI, TTS and
VTP. `PSFC`, `slp`, `dp2m`, `rh2m` and the fire weather indices do not change.
`PSFC` stays the start where the file has no `DX` or lacks one of `P`, `PB`, `T`,
`QVAPOR`, `PH`, `PHB`.

How far the values move, on all 164,025 columns of a storm on a 111 m grid:

| | mean in `0.2.53` | mean size of the change | largest |
| --- | --- | --- | --- |
| `sbcape` | 1621 J/kg | 12.0 | 106 |
| `mlcape` | 1558 J/kg | 0.3 | 162 |
| `mucape` | 1765 J/kg | 4.1 | 428 |
| `lcl` | 312 m | 6.3 | 60 |
| `srh1` | 420 m2/s2 | 0.16 | 10.4 |

A file of the original WRF model changes little, because its `PSFC` already
belongs to its `P`: with the grid spacing of a 12 km file set to 1 km, `PSFC` was
0.16 hPa off on average, and `sbcape` moved by 0.5 J/kg on average (mean 165) and
by up to 73. `mlcape` moved by 0.1 J/kg on average, by more than 50 J/kg in 67 of
126,776 columns, and by 399 in one.

Also fixed: `mean_wind` ended in a Rust panic where a column has no heights, as in
files brought from another mesh onto a latitude-longitude grid, whose edges are
missing. Such a column is now missing (NaN) in the result, and the others get their
wind. The optional `netcdf-backend` feature of the `wrf-core` crate compiles again;
the wheels use the Rust-only readers and are not affected.

How it was checked: at 24 columns of the 111 m file `sbcape` equals the CAPE of
a parcel handed in by hand with the pressure at the ground worked out separately.
On two files of 3 km grids and one of 12 km all products gave the same bytes as
`0.2.53`, except `mean_wind` of the one on which it used to panic.

Time on a file of 1000 x 1000 columns and 59 levels with a 111 m grid, 8 threads,
medians of 8 and 9 runs on a busy shared machine: `cape_2d` 5.22 s (`0.2.53`:
5.14 s), `srh1` 4.32 s (4.20 s), which now also reads the lowest level of `T` and
`QVAPOR`.

## 0.2.53 Faster Effective Inflow Layer on Nest Start Files, Same Values

Every value compared is bit-identical to `0.2.52`, and nothing changes in
behaviour, arguments or defaults.

Faster: the effective inflow layer, and with it `effective_cape`,
`effective_srh`, `ebwd` and the effective-layer forms of STP and SCP, in columns
where pressure rises with height at some levels. The first file of a nest can be
like that, when its state is interpolated from a grid with other levels. On one
such file (360 x 360 columns, 64 levels, rising pressure in every column), CPU
time:

| `effective_inflow` | `0.2.52` | `0.2.53` |
| --- | --- | --- |
| 1 thread | 61.2 s | 4.1 s |
| 4 threads | 64.2 s | 5.0 s |

That is the variable alone, after its input fields were read, on a busy shared
x86-64 machine with AVX2; one run with 1 thread, the better of two with 4. Files
in which pressure falls throughout were fast already.

What changed: the bounds that settle most parcels needed every level to have a
lower pressure than the one below it, so in such columns the parcels were lifted
one by one. The bounds now follow the levels at which the ascent really stops.

How identical was checked: 17 outputs of that file gave the same bytes as
`0.2.51`, and `0.2.52` and `0.2.53` gave the same maps and soundings files, byte
for byte, for a block of its columns and for seven other files. The effective
layer was also compared with lifting every parcel, on all 428,985 columns of
five real files and on 1.78 million made-up soundings, the pressures of four in
five of them disturbed: 0 differences.

## 0.2.52 Faster Effective Inflow Layer, Same Values

Every value compared is bit-identical to `0.2.51`. The only change in
behaviour: `slp` and `pvo` of a file with a single model level raise an error
that says so, where `0.2.51` ended with a Rust panic.

Faster: the effective inflow layer, and with it `effective_cape`,
`effective_srh`, `ebwd` and the effective-layer forms of STP and SCP. On one
real wrfout file (360 x 360 columns, 64 levels, 333 m grid spacing, an
effective layer in every column), wall time:

| `effective_inflow` | `0.2.50` | `0.2.51` | `0.2.52` |
| --- | --- | --- | --- |
| 1 thread | 115.2 s | 38.4 s | 4.6 s |
| 4 threads | 29.9 s | 13.3 s | 1.8 s |

On the same file, one thread, `cape` for the surface-based, mixed-layer,
most-unstable and mixed-layer 0-3 km parcels together takes 5.7 s of CPU time
instead of 9.0 s. On two small 49-level files, one with an effective layer in
82 % of its columns and one with none, `effective_inflow` takes 4.3x and 4.8x
less CPU time than in `0.2.51`. All times are the variable alone, after its
input fields were read; those of the large file are the better of two runs on a
busy shared x86-64 machine with AVX2. The times of `0.2.52` were taken before a
last correction that makes `effective_inflow` about 3 % slower (four paired
runs). Speed on processors without AVX2 and on ARM was not measured.

What changed: the search for the layer used to lift a parcel from level after
level to its equilibrium level. Now most parcels are settled by upper and lower
bounds on their CAPE and CIN, and only a parcel the bounds cannot settle, and
the most unstable one, is lifted. Every value returned still comes from the
same full ascent as before.

How identical was checked: 18 outputs (the effective layer and the fields that
use it, and CAPE, CIN, LCL and LFC of the usual parcels) of four real wrfout
files gave the same bytes as `0.2.51`, NaN included. The effective layer and
CAPE/CIN/LCL/LFC were also compared column by column with the parcel code of
`0.2.50` on all 299,385 columns of those files, 0 differences. The margins of
the bounds are twice the largest error allowed in a dense sampling, which the
tests repeat; they are not a formal proof. No floating-point sum behind a
returned value is reordered and no fused multiply-add is used.

## 0.2.51 Faster Parcels, Reflectivity and Reads, Same Values

Every value is bit-identical to `0.2.50`. The only change in behaviour: a
compressed chunk whose stream is cut short (a damaged file) now raises
`corrupt deflate stream: a chunk inflated to N bytes, it holds M` where
`0.2.50` returned that chunk with zeros where the data was missing.

Faster, one thread, on real 49-level wrfout files: the effective inflow
layer (and `ebwd` and effective SRH, which use it) about 3x (18.5 s to
6.1 s on one file, 23.8 s to 8.0 s on another; a later change in this
release took another 7-8 % off); the parcel loops of `cape`/`cin`/`lcl`/`lfc`
(surface-based, mixed-layer, most-unstable, mixed-layer 0-3 km) 1.7x to
1.9x; `dbz` and `maxdbz` about 2x; reading and decompressing a file's
variables 2.45x (0.85 s to 0.34 s for 13 variables), which makes `slp` and
`pressure` about 1.9x faster from a fresh handle. Updraft helicity, `slp`
and `omega` columns run on all threads.

Compressed variables are now inflated by
[zlib-rs](https://crates.io/crates/zlib-rs) (pure Rust, Zlib licence)
through flate2 instead of miniz_oxide. No C compiler or system library is
needed.

How identical was checked: every variable and every diagnostic of 62 files
(9 real wrfout files of 5 kinds and 53 written stress files: odd chunkings,
compression levels, NaN, dry, saturated and extreme columns, damaged
chunks) gave the same bytes as `0.2.50` (41,096 variable reads and 13,024
diagnostic calls, NaN payloads and -0.0 included) at 1, 3 and 16 threads,
except the cut-short chunks above, which now raise. The effective layer and
CAPE/CIN/LCL/LFC were also compared column by column on four real files
(4 x 117,180 columns, 0 differences). No floating-point sum is reordered
and no fused multiply-add is used.

## 0.2.50 Vorticity Fix, Fork-Safe Workers, Faster Frames

`avo` and `pvo` give different values from this release on, because the old
values were wrong: up to `0.2.39` both computed `du/dx - dv/dy` instead of the
relative vorticity `dv/dx - du/dy`, so troughs and closed lows did not show up
as vorticity maxima. `avo` now follows wrf-python's staggered form (map
factors, the file's `F`, still in s^-1) and matches wrf-python 1.3.4.1 to a
relative RMS of 3.7e-8 on a Lambert wrfout. On latitude-longitude (global)
files `avo` and `pvo` use `MAPFAC_MX` and `MAPFAC_MY`, the spherical curl. On
conformal grids `pvo` still uses no map factors (about 1.5 % in its relative
vorticity part where the map factor is 0.985).

Also fixed: worker processes that `ProcessPoolExecutor` forks on Linux no
longer hang when the parent computed a diagnostic first; a `WrfFile` opened
before the fork reads correctly in the workers; `dp2m` stays missing where
`Q2` or `PSFC` is missing instead of showing about -121 C (missing `Q2`) or
-138 C (missing `PSFC`); a history file without `T` opens.

Faster, with the same values: `interplevel` (720 calls: 48.8 s to 13.3 s,
bit-identical including NaN positions), multi-threaded unit conversions, wind
rotation, `wspd`, `td`, `rh`, destaggering and full-field maps, and `dbz`
kept per file and time so `maxdbz` reuses it. A WRF-Runner frame with 3 plot
workers on a busy 8-core share of a Linux host went from 241 s to 153 s
(global T383) and from 67 s to 46 s (450x360 Lambert), medians of 3 runs.

All 96 registered diagnostics on a Lambert and a global latitude-longitude
wrfout are bit-identical to `0.2.39` except `avo` and `pvo`. A full
WRF-Runner frame wrote the same files, byte-identical except the Vorticity
products and their readouts.

## 0.2.38 Reflectivity Parity Fix

This release retains the `0.2.37` Python API, NumPy return contract, performance
work, Formula Lab crate, and all-Rust NetCDF readers. It corrects simulated
`dbz`/`maxdbz` parity with NCAR wrf-python: the exact gas constant is used,
an all-zero `QSNOW` field follows wrf-python's no-snow branch, non-finite
hydrometeor cells are not silently converted into false echoes, `QRAIN` remains
required, and genuine read errors are no longer mistaken for absent optional
snow or graupel fields. The Solar7 lowest-level `dbz` plot is also labeled
accurately instead of being described as a 1 km AGL product.

Raw model-native `REFL_10CM` is intentionally distinct from the generic
wrf-python-compatible `dbz` diagnostic and may differ according to the WRF
microphysics scheme. `maxdbz` remains the vertical maximum of generic `dbz`.

## 0.2.37 Compatibility, Formula Lab, and Readers

This release starts from `v0.2.36`, preserving its Python API and numerical
diagnostics. It adds the standalone Rust `wrf-formula` crate, restores the
all-Rust classic NetCDF reader for CDF-1/2/5 WRF files, and repairs decoding of
fixed-width scalar HDF5 string attributes such as `START_DATE`. Formula Lab has
no Python bindings on this compatibility line, and numerical science files are
unchanged from `v0.2.36`.

The underlying `v0.2.36` release starts from the `v0.2.35` source and backports
only output-preserving performance work: effective-inflow caching, parallel
depth-limited CAPE and EL columns, cached CAPE reuse in severe composites,
parallel HDF5 chunk decoding, reduced CAPE allocations, and removal of full
rotated-wind volume copies. It does not include the later science-formula,
diagnostic-registry, ECAPE-dependency, or Python return-contract changes.

Validation on a real 2.39 GB, 800 x 800 x 79 WRF file found byte-identical
results for all 96 registered diagnostics versus `v0.2.35`. A representative
WRF-Runner batch with 18 plot workloads and six process workers improved from
48.27 s to 35.25 s on a 24-thread Linux system (1.37x), while sampled aggregate
peak RSS fell from 23.38 GB to 22.68 GB. The larger approximately 3.25x result
measured elsewhere is a single-process, shared-`WrfFile` diagnostic benchmark;
it is not an end-to-end WRF-Runner claim.

## Community Guide

The repo now includes a full WRF community setup guide for Windows, WSL 2, real-data initialization, domain sizing, and troubleshooting:

- Manual-first Pages guide: [docs/index.html](docs/index.html)
- Starter files: [docs/starter-files/README.md](docs/starter-files/README.md)
- Optional Codex skill: [skills/wrf-community-onboarding/SKILL.md](skills/wrf-community-onboarding/SKILL.md)

## Scientific Notes

Recent correctness work tightened the severe-weather diagnostics without changing the basic `getvar()` workflow:

- `effective_inflow` now returns the actual effective inflow base/top heights, not the MU parcel EL.
- Effective `stp` and `scp` now use effective SRH plus effective bulk wind difference (EBWD).
- `bri` now uses BRN shear instead of plain 0-6 km bulk shear.
- Raw staggered fields (`U`, `V`, `W`) keep their native WRF shapes, and `ALL_TIMES` stacking now runs in Rust.

## Usage

```python
import numpy as np
from wrf import WrfFile, getvar

f = WrfFile("wrfout_d01_2024-06-01_00:00:00")

# Basic fields
temp = getvar(f, "temp", units="degC")
slp  = getvar(f, "slp",  units="hPa")
wspd = getvar(f, "wspd", units="knots")

# CAPE with parcel selection
sbcape = getvar(f, "sbcape")
mlcape = getvar(f, "mlcape")
mucape = getvar(f, "mucape")
sb3cap = getvar(f, "sbcape", top_m=3000)           # 0-3 km CAPE

# Custom parcel
cape = getvar(f, "cape", parcel_pressure=850,
              parcel_temperature=20, parcel_dewpoint=15)

# ECAPE family
ecape = getvar(f, "ecape", storm_motion_type="bunkers_rm",
               entrainment_rate=0.0005, pseudoadiabatic=False)
ecin  = getvar(f, "ecin", storm_motion_type="mean_wind")

# SRH with Bunkers storm motion
srh1 = getvar(f, "srh1")                            # 0-1 km
srh3 = getvar(f, "srh3")                            # 0-3 km
srh  = getvar(f, "srh", depth_m=1500, storm_motion=(12, 8))
srh_pw = getvar(f, "srh1", storm_motion_method="pressure_weighted")

# Per-grid custom storm motion
sm_u = np.full((f.ny, f.nx), 12.0)
sm_v = np.full((f.ny, f.nx), 8.0)
srh_custom = getvar(f, "srh", depth_m=1500, storm_motion=(sm_u, sm_v))

# Effective inflow layer
eff_srh  = getvar(f, "effective_srh")
eff_cape = getvar(f, "effective_cape")

# Severe composites
stp     = getvar(f, "stp")                           # fixed-layer
stp_eff = getvar(f, "stp", layer_type="effective")   # effective-layer
scp     = getvar(f, "scp")
ehi     = getvar(f, "ehi", depth_m=3000)             # 0-3 km EHI

# Configurable layers
shear = getvar(f, "bulk_shear", bottom_m=1000, top_m=6000)
mw    = getvar(f, "mean_wind",  bottom_m=0, top_m=6000)
lr    = getvar(f, "lapse_rate", bottom_p=700, top_p=500)
lr_v  = getvar(f, "lapse_rate", bottom_m=0, top_m=3000, use_virtual=True)

# Lake interpolation (removes 2m artifacts over water bodies)
cape = getvar(f, "sbcape", lake_interp=1000)         # interp lakes < 1000 km2

# All timesteps
slp_all = getvar(f, "slp", timeidx=None)             # shape (nt, ny, nx)
```

Also accepts `netCDF4.Dataset` directly:

```python
from netCDF4 import Dataset
slp = getvar(Dataset("wrfout_d01..."), "slp")
```

Note: dataset inputs are reopened by filepath under the hood. On Windows,
do not keep a `netCDF4.Dataset` open while calling wrf-rust on that same
file, especially in subprocesses. Close the dataset first or pass a file
path / `WrfFile` instead.

## Plotting

```python
from wrf import plot_field, plot_wind, plot_skewt, panel

plot_field(f, "sbcape")                               # auto colormap + cartopy
plot_field(f, "sbcape", style="solar7")               # Solarpower07 colormaps
plot_wind(f)                                           # wind barbs
plot_skewt(f, point=(35.0, -97.5))                    # Skew-T with hodograph
panel(f, ["sbcape", "srh1", "stp", "shear_0_6km"])   # multi-panel

# Multi-timestep with consistent scale + GIF
from wrf.plot import render_timesteps
render_timesteps(f, "sbcape", timesteps=[0,1,2,3],
                 gif=True, fixed_scale=True)
```

## CLI

```bash
python -m wrf info  wrfout_d01_2024-06-01_00:00:00
python -m wrf stats wrfout_d01_2024-06-01_00:00:00 sbcape slp temp
python -m wrf plot  wrfout_d01_2024-06-01_00:00:00 slp -o slp.png
python -m wrf panel wrfout_d01_2024-06-01_00:00:00 sbcape srh1 stp -o severe.png
```

## Benchmark vs wrf-python

Benchmarked on a 199x199x79 WRF grid. The fields below matched wrf-python on that case, but broader scientific equivalence still depends on variable and workflow.

| Variable | wrf-python | wrf-rust | Speedup |
|---|---|---|---|
| Temperature | 0.268s | 0.004s | **76x** |
| Potential temp | 0.088s | 0.003s | **26x** |
| Abs. vorticity | 0.173s | 0.015s | **11x** |
| Relative humidity | 0.353s | 0.097s | **4x** |
| Precipitable water | 0.224s | 0.077s | **3x** |
| Reflectivity | 0.494s | 0.234s | **2x** |
| SLP | 0.517s | 0.497s | 1x |
| Wind destagger | 0.089s | 0.081s | 1x |

Plus 23 variables wrf-python doesn't have (STP, SCP, EHI, critical angle, ECAPE, shear, Bunkers, lapse rates, fire indices, effective inflow layer).

## Variables

96 diagnostic variables. All support `units=` parameter.

### Thermodynamics

`temp` `tc` `theta` `theta_e` `theta_w` `tv` `twb` `td` `rh`

### Pressure & height

`pressure` `slp` `height` `height_agl` `terrain` `geopt` `omega`

`pressure` defaults to hPa for wrf-python compatibility. Use `pres` / `p` or `units="Pa"` when you want Pascals.

### Moisture

`pw` `rh2m` `dp2m` `mixing_ratio` `specific_humidity`

### CAPE & convection

`sbcape` `sbcin` `mlcape` `mlcin` `mucape` `mucin` `cape` `cin` `lcl` `lfc` `el` `effective_cape` `effective_inflow` `cape2d` `cape3d`

All CAPE variables support `top_m` for truncated integration (e.g. `top_m=3000` for 3CAPE). Generic `cape`/`cin` accept `parcel_type` or custom parcel (`parcel_pressure`, `parcel_temperature`, `parcel_dewpoint`). `effective_inflow` returns a two-plane output: effective layer base followed by effective layer top, both in meters AGL.

ECAPE-family variables use the same `getvar()` entry point but also accept `storm_motion_type`, `entrainment_rate`, and `pseudoadiabatic`. They support `parcel_type="sb"`, `"ml"`, or `"mu"`, but they do not currently support the generic custom parcel thermodynamics (`parcel_pressure`, `parcel_temperature`, `parcel_dewpoint`).

Parcels start at the pressure at the ground. On grids of 2 km and coarser that is the file's `PSFC`. On finer grids (`DX` and `DY` both under 2000 m) it is the pressure of the lowest level, `P` + `PB`, brought down to the ground, because some models write the weight of the air column as `PSFC`, which inside storms is not the pressure at the ground. The helicity and storm-motion variables weight their layers from the same pressure. `PSFC` stays in use where the file has no `DX` or lacks one of `P`, `PB`, `T`, `QVAPOR`, `PH`, `PHB`. `getvar(f, "PSFC")` always returns the file's own values.

### Wind

`ua` `va` `wa` `wspd` `wdir` `wspd10` `wdir10` `uvmet` `uvmet10`

### SRH & shear

`srh1` `srh3` `srh` `effective_srh` `shear_0_1km` `shear_0_6km` `bulk_shear` `mean_wind` `bunkers_rm` `bunkers_lm` `mean_wind_0_6km`

SRH/Bunkers diagnostics default to pressure-weighted Bunkers layer means when pressure is available. Set `storm_motion_method="non_pressure_weighted"` (or `"classic"`) to force the non-pressure-weighted path. `storm_motion=(u, v)` accepts either scalar components or `(ny, nx)` component grids.

### Severe composites

`stp` `stp_fixed` `stp_effective` `scp` `ehi` `tehi` `tts` `vtp_mod` `critical_angle` `ship` `bri`

STP supports `layer_type="effective"` for the 5-term formula with MLCIN. Effective `stp` uses ESRH + EBWD, and `scp` uses MUCAPE + effective SRH + EBWD. `tehi` and `tts` mirror the SPC beta Tornadic 0-1 km EHI and Tornadic Tilting and Stretching products. `vtp_mod` is the modified violent tornado parameter using MLCAPE, ESRH, EBWD, MLLCL, MLCIN, 0-3 km MLCAPE, and 700-500 hPa lapse rate.

### ECAPE

`ecape` `ncape` `ecape_cape` `ecape_cin` `ecape_lfc` `ecape_el`

ECAPE diagnostics accept `parcel_type`, `storm_motion` or `storm_motion_type`, `entrainment_rate`, and `pseudoadiabatic`.

### Radar & cloud

`dbz` `maxdbz` `ctt` `cloudfrac` `uhel`

### Vorticity

`avo` `pvo`

### Lapse rates & levels

`lapse_rate_700_500` `lapse_rate_0_3km` `lapse_rate` `freezing_level` `wet_bulb_0`

Generic `lapse_rate` accepts `bottom_m`/`top_m` or `bottom_p`/`top_p`, plus `use_virtual=True`.

### Fire weather

`fosberg` `haines` `hdw`

## Parameters

| Parameter | Description |
|---|---|
| `units` | Output unit conversion (every variable) |
| `parcel_type` | `"sb"`, `"ml"`, `"mu"` for CAPE |
| `parcel_pressure/temperature/dewpoint` | Custom parcel (hPa, degC, degC) |
| `top_m` / `bottom_m` | Layer bounds in m AGL |
| `top_p` / `bottom_p` | Layer bounds in hPa |
| `depth_m` | SRH/EHI depth (m AGL) |
| `storm_motion` | Custom storm motion `(u, v)` in m/s; each component may be a scalar or `(ny, nx)` grid |
| `storm_motion_method` | Default Bunkers method: `"pressure_weighted"` (default) or `"non_pressure_weighted"` / `"classic"` |
| `storm_motion_type` | ECAPE storm-motion type: `"bunkers_rm"`, `"bunkers_lm"`, or `"mean_wind"` |
| `entrainment_rate` | ECAPE entrainment rate passed through to the core implementation |
| `pseudoadiabatic` | ECAPE pseudoadiabatic toggle |
| `layer_type` | `"fixed"` or `"effective"` for STP |
| `use_virtual` | Virtual temperature for lapse rates |
| `lake_interp` | Interpolate 2m fields over lakes < N km2 |

## Unit strings

Every registered variable supports `units=`. Raw WRF variables (RAINNC, T2, PSFC, etc.) also support conversion when their default unit is known. Case-insensitive.

| Category | Strings | Example |
|---|---|---|
| Temperature | `K`, `degC`, `C`, `celsius`, `degF`, `F`, `fahrenheit` | `units="degF"` |
| Pressure | `Pa`, `hPa`, `mb`, `mbar`, `inHg` | `units="hPa"` |
| Speed | `m/s`, `knots`, `kt`, `kts`, `mph`, `kph`, `km/h` | `units="knots"` |
| Length/Height | `m`, `ft`, `km`, `mi`, `dam` | `units="dam"` |
| Depth | `mm`, `in`, `inches` | `units="in"` |
| Moisture | `kg/kg`, `g/kg` | `units="g/kg"` |

### Raw WRF variables

Any variable name not in the computed registry is read directly from the file. Common ones:

| Variable | Default unit | Description |
|---|---|---|
| `RAINNC` | mm | Grid-scale accumulated precipitation |
| `RAINC` | mm | Convective accumulated precipitation |
| `T2` | K | 2-m temperature (also available as `t2`) |
| `PSFC` | Pa | Surface pressure |
| `TSK` | K | Skin temperature |
| `SST` | K | Sea surface temperature |
| `PBLH` | m | PBL height |
| `HFX` | W/m2 | Sensible heat flux |
| `LH` | W/m2 | Latent heat flux |
| `SWDOWN` | W/m2 | Downwelling shortwave |
| `GLW` | W/m2 | Downwelling longwave |
| `OLR` | W/m2 | Outgoing longwave |
| `UST` | m/s | Friction velocity |
| `SNOWH` | m | Snow depth |
| `LU_INDEX` | -- | Land use category |
| `U10` / `V10` | m/s | 10-m wind components |

```python
# These all work:
rain = getvar(f, "RAINNC", units="in")     # accumulated precip in inches
tsk  = getvar(f, "TSK", units="degF")      # skin temp in Fahrenheit
pblh = getvar(f, "PBLH", units="ft")       # PBL height in feet
```

## Building from source

Only needed for development. Users should `pip install wrf-rust`.

```bash
git clone https://github.com/FahrenheitResearch/wrf-rust.git
cd wrf-rust
pip install maturin
maturin develop --release
```

## Acknowledgments

Special thanks to Solarpower07 for the underlying Solar7 colormaps and product
definitions, and for substantial guidance on severe-weather diagnostics, storm
motion, SRH, and ECAPE. A lot of the recent correctness work in `wrf-rust` is
better because of that help.

## License

MIT
