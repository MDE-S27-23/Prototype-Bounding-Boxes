# Tobacco Vision v4.6 — Soil spill suppression and conservative presence

- Replaced permissive region growth with texture-filtered bright-green cores and
  locally calibrated color limits for each cell.
- Added spatially bounded leaf expansion and rejection of ragged/weakly
  supported components. This directly targets spill into greenish soil.
- Increased minimum evidence for a seedling: tiny or unsupported green patches
  now produce a yellow `NO_SEEDLING` cell rather than a false green seedling.
- Preserved lot-stake exclusion, which produces yellow cells and zero area.
- Preserved red review cells, green accepted seedlings, grid mesh/rotation,
  full-resolution measurements and exact area reconciliation.
- Added four regression tests for colored soil spill, speck-only empty cells,
  pale leaves and area reconciliation.

This is not a validated biological classifier. Compare new leaf masks against
manually labeled foliage, especially in cells with very small true seedlings.
