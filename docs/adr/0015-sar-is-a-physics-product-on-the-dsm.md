# ADR-0015: SAR is a physics product on the DSM, one generic sensor

- Status: Accepted (2026-12-07, Jian's brief); scope for FRK-179 to FRK-182
- Date: 2026-12-07
- Deciders: Jian

## Context

Real SAR training data is scarce and hard to label. Our world already holds what a SAR simulator
needs: a DSM (terrain plus building and tree heights), land cover and building classes on a common
grid, and exact labels. PLAN.md lists SAR under "Later bets" and says it needs an ADR. SAR is not an
optical image with a different palette: brightness comes from geometry (incidence angle, layover,
shadow) and surface roughness and moisture, and the noise is multiplicative.

## Decision

1. **One generic product, not a named satellite.** A SAR scene is defined by: band (default C, 5.4 GHz;
   X and L are parameters that change roughness scaling only), one polarisation (default VV),
   look azimuth (compass bearing the radar looks towards), nominal incidence angle at scene centre
   (default 35 degrees), and pixel spacing (default 5 m, ground range). No orbit, no antenna pattern,
   no named-mission parameters. Users who want Sentinel-1 like data get its band, polarisation and
   spacing as a preset, not its sensor model.
2. **Ground-range, flat geometry.** We work on the optical grid in ground range. Slant-range
   resampling is not done; layover and shadow are computed in ground range (FRK-180).
3. **Backscatter is a kernel** in `src/fraktal/kernels/sar.py`: arrays in, arrays out, golden test
   (ADR-0005). It returns linear power sigma0 (m2/m2), never dB. dB scaling, noise and quantisation
   belong to the sensor chain (FRK-181).
4. **Model.** Per-pixel local incidence angle from the DSM surface normal and the look vector, then
   sigma0 = `sigma_ref * (cos(theta_local) / cos(theta_nominal)) ** n` (a Lambertian-family model:
   flat ground at the nominal angle returns exactly `sigma_ref`, the class's level, and `n` sets how
   fast it falls off). Water is specular: a large `n`. Double bounce at wall-ground corners, layover
   and shadow come in FRK-180. The kernel is class-blind (it takes per-pixel `sigma_ref` and `n`
   arrays); `fraktal.sar` maps world classes to them. The coefficients are plausible textbook values written down in code with their source category,
   not fits to a dataset. Nothing here uses real SAR chips.
5. **Files.** A single-band float32 GeoTIFF (linear sigma0) on the same grid as the optical tile, so the
   two pair by position. Metadata tags carry band, polarisation, look azimuth and incidence angle.
6. **Determinism.** The kernel is pure. Randomness (speckle) enters only in FRK-181, through
   `fraktal.ids.substream`.
7. **What we can label exactly:** building footprints, flood or water extent, layover and shadow
   masks. What we cannot: ship detection at sea (no sea), vegetation biomass. FRK-182 records this
   against public datasets, looked at only (licence permitting).

## Consequences

- Backscatter values are plausible, not calibrated. Say so on any dataset card.
- Real SAR chips, if we ever look at some, are evaluation only, like optical (ADR-0006).
- The optical renderers are untouched; SAR reads the 2.5D world rasters, so Blender is not involved.

## Alternatives considered

| Option | Why not |
|---|---|
| Ray-traced SAR in Blender | Slow, and radar needs range-coherent geometry Cycles does not give |
| Model a named satellite (Sentinel-1, Capella) | Binds us to sensor details we cannot verify; one generic product first |
| Learned optical-to-SAR translation | Needs real paired data we do not have, and hides the physics |
