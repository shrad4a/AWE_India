# Scientific assumptions and known limitations (v0.1)

1. Reanalysis grid-column values represent grid-box averages; point-scale differences are part of validation error.
2. ARCO-ERA5 0.25° stores are regridded products (not native ERA5 resolution).
3. ERA5 pressure-level data give ~200–250 m vertical spacing in the lowest kilometre; model levels are preferred for AWE heights.
4. Geometric-height conversion assumes a spherical Earth with constant g₀ in the geopotential definition.
5. IGRA heights: GPH (geopotential, MSL) → geometric, minus station elevation; balloon drift ignored (launch position).
6. MERRA-2 `H` treated as geopotential height; verify against the MERRA-2 File Specification for a publication run.
7. No turbulence quantities from hourly/3-hourly data. Wind gust fields, when present, are model diagnostics.
8. AWE cycle model: massless, straight tether, azimuth 0, steady states; transition phases, gravity, inertia, launch and
   landing neglected — expected to bias cycle power (direction and size not quantified here).
9. The kite flies at a single mean height per scan point; wind variation over the stroke is ignored.
10. Air density from model T, q, p; when unavailable a constant 1.225 kg m⁻³ is used and stated.
11. Configuration `demo-assumed-25m2` uses analyst-assumed aerodynamic and operational values for demonstration.
12. The published partial configuration (`tud-v3-25m2-partial`) intentionally leaves unknowns null; Table 1 vs Sect. 3.2
    inconsistencies in the source are recorded, not resolved.
13. Monte Carlo covers only parameters with specified uncertainty plus a wind-scale factor; all fixed parameters are listed.
14. GIS screening is not legal advice, not aviation clearance, and not grid-capacity assessment.
15. Offshore sites require separate assumptions (not implemented in v0.1 beyond keeping the toggle separate).
