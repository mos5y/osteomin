# GelMA material-property data

This directory separates source data from processed training data:

- `raw/`: extracted values kept close to the original paper or figure.
- `processed/`: curated CSV rows used for fitting.
- `metadata/`: DOI, measurement conditions, inclusion decisions, and notes.

Do not fill unknown values with zero or estimates. The processed CSV must use
the following columns:

```text
dataset_id,source_id,gelatin_source,gelatin_type,bloom,concentration_wv,
dom_percent,uv_time_s,uv_wavelength_nm,uv_intensity_mw_cm2,photoinitiator,
photoinitiator_concentration,measurement_method,measurement_state,property_type,
property_value_kpa,property_sd_kpa,n,temperature_c,notes
```

The initial model target is hydrated `Youngs_modulus` measured by
`indentation`. Other measurement methods or targets must be filtered into a
separate model rather than mixed automatically.

