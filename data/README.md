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
property_value,youngs_modulus_kpa,property_sd_kpa,n,temperature_c,notes
```

When fitting `Youngs_modulus`, `youngs_modulus_kpa` is the training target and
`property_value` is retained as the source measurement for comparison.
Rows with a missing or non-numeric converted value are skipped. The current
Nichol2010 compression rows intentionally leave `youngs_modulus_kpa` blank
until a documented compression-to-Young's conversion is supplied; they are
therefore retained as source records but are not training rows. The source
`property_type` and `measurement_method` are retained as metadata and do not
control extraction. The loader defaults to `dataset_mode=all`, which does not
filter on any of them; `dataset_mode=filtered` applies the requested method,
property type, and state filters.
