# Disk density presets

Reference configurations for the volumetric accretion disk. Each preset
captures: (a) the `DiskConfig` values used in `tools/test_disk_volume.cpp`,
(b) the relevant magic numbers inside `disk_density()` in
`src/geometry/disk.cpp`, and (c) a one-line description of the look.

To restore a preset: copy its `DiskConfig` block into the test tool (and/or
`src/main.cpp`) and update the marked constants in `disk_density()`.

---

## v1_discrete_puffs (2026-05-08)

Cellular Worley puffs clearly readable as discrete gas clumps with dark
voids between them. Reads more like scattered nebula lumps than a
continuous accretion disk. Bright filaments visible cutting across pockets.

**`DiskConfig` (test tool):**
```
r_inner             = 3.0 * r_s
r_outer             = 12.0 * r_s
thickness           = 0.6
h0                  = 0.45
flare               = 0.4
noise_amplitude     = 0.9
noise_r_freq        = 0.4
noise_phi_freq      = 3.0
t_speed             = 0.1
temp_noise_amplitude= 0.35
temp_noise_r_freq   = 0.6
temp_noise_phi_freq = 5.0
```

**Camera:**
```
edge_on        pos=( 1.0, 19.0,  3.5)  fov=38°
three_quarter  pos=(11.0,-11.0,  9.0)  fov=42°
top_down       pos=( 2.5,  2.5, 17.0)  fov=45°
close_low      pos=(-7.0, -6.0,  2.0)  fov=55°
```

**`disk_density()` magic numbers (`src/geometry/disk.cpp`):**
```
f_low               = 0.6  * fr   // base cloud frequency
f_med               = 1.6  * fr   // ridged filaments
f_high              = 4.0  * fr   // erosion detail
WARP                = 0.6
worley_fbm3 octaves = 3 (base) / 2 (detail)
ridged_fbm3 octaves = 4
erosion threshold   = detail * 0.35  // <-- main "ocean continuity" knob
filament boost      = 1.0 + 0.8 * ridge*ridge
turb floor          = (1.0 - amp) * 0.6
turb gain           = amp * 4.0 * cloud
```

**Disk envelope (`disk_contains`):** `|z| < 3.5 * h`

---

## v5_flat_opaque (2026-05-08) — current

Like v4_flat_gargantua but with stronger gas presence — outer regions
no longer feel transparent, disk reads as substantial mass with cloud
texture. Inner ring unchanged. Still razor-flat silhouette.

**`DiskConfig` — diff vs v4:**
```
thickness           = 0.18   (was 0.15) — slight bump for more steps integrated
h0                  = 0.15   (was 0.12) — h/r_inner ≈ 0.05 (still thin)
```

**`disk_density()` magic numbers — diff vs v4:**
```
radial profile      = pow(r/r_inner, -1.5)   (was -2.0) — outer regions opaque
turb formula        = 0.45 + amp * 3.0 * cloud_sharp   (was 0.25 + ...)
```

---

## v4_flat_gargantua (2026-05-08)

Geometrically thin (Shakura-Sunyaev style) accretion disk matching the
proportions of Gargantua from Interstellar. Razor-flat silhouette
edge-on, bright lensed ring wrapping over the top of the BH, cloud
texture preserved across the disk surface via a Z_STRETCH trick that
keeps Worley noise sampling multiple cells through the thin slab.

**`DiskConfig`:**
```
thickness           = 0.15   (was 0.6 in v3)
h0                  = 0.12   (was 0.45 in v3) — h/r_inner ≈ 0.04
flare               = 0.55   (was 0.4 in v3)
all other fields    = identical to v3
```

**Camera:** identical to v1.

**`disk_density()` magic numbers — diff vs v3:**
```
Z_STRETCH           = 8.0    // multiply z before noise sampling, so cloud
                             // cells stay visible in the thin slab
all other fields    = identical to v3
```

---

## v3_textured_ocean (2026-05-08)

Continuous gas across the entire disk (no genuine voids) but with clearly
readable cloud-puff texture. Middle ground between v1 (discrete clumps with
voids) and v2 (smooth haze, no texture). Closest match so far to a
Gargantua-style "ocean of clouds".

**`DiskConfig`:** identical to v1.

**Camera:** identical to v1.

**`disk_density()` magic numbers (`src/geometry/disk.cpp`):**
```
f_low               = 0.85 * fr   // mid cell density
f_med               = 1.7  * fr
f_high              = 3.8  * fr
WARP                = 0.6
worley_fbm3 octaves = 3 (base) / 2 (detail)
ridged_fbm3 octaves = 4
erosion threshold   = detail * 0.32
contrast curve      = pow(cloud, 0.6)   // gamma-sharpen mids → extremes
filament boost      = 1.0 + 0.85 * ridge*ridge
turb formula        = 0.25 + amp * 3.0 * cloud_sharp
                       (no hard floor needed; min ≈ 0.25)
```

---

## v2_continuous_ocean (2026-05-08)

Continuous gas covering the entire disk extent. Cloud texture sculpts
contour and brightness variation across a fully populated accretion disk
rather than carving voids. Reads as an ocean of clouds with bright
filaments and subtle puff structure. Closest match to Gargantua.

**`DiskConfig`:** identical to v1.

**Camera:** identical to v1.

**`disk_density()` magic numbers (`src/geometry/disk.cpp`) — diff vs v1:**
```
f_low               = 1.1  * fr   // (was 0.6) — denser, smaller cells
f_med               = 1.8  * fr   // (was 1.6)
f_high              = 3.5  * fr   // (was 4.0)
erosion threshold   = detail * 0.18  // (was 0.35) — sculpt, don't carve
filament boost      = 1.0 + 0.7 * ridge*ridge  // (was 0.8)
turb formula        = 1.0 + amp * (3.0 * cloud - 0.6)
turb floor          = std::max(turb, 0.25)  // hard floor: gas everywhere
```

---
