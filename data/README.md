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
property_value_kpa,youngs_modulus_kpa,property_sd_kpa,n,temperature_c,notes
```

When fitting `Youngs_modulus`, `youngs_modulus_kpa` is the training target and
`property_value_kpa` is retained as the source measurement for comparison.
Rows with a missing or non-numeric converted value are skipped. The source
`property_type` is retained as metadata and does not control extraction.
