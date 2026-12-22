# pixel-patrol-tomography

PixelPatrol extension for tomography data in MRC format - e.g. soft X-ray tilt series (`.st`) and their
reconstructions (`.rec`, `.mrc`). Based on the the [`mrcfile`](https://github.com/ccpem/mrcfile).

* supported file extensions: `mrc`, `mrcs`, `st`, `ali`, `preali`, `rec`, `map`
* dimension orders: either `AYX` for image stacks/tilt series, `ZYX` for volumes or `YX` for single images.
* pixel sizes are by convention in Angstrom
* processor `axis-profile`: adds `x_profile_columns_mean` and `y_profile_rows_mean` (mean intensity per column/row, averaged over
  all other dimensions) to the global row of every image, e.g. to spot dead sensor rows or columns at the borders.
  profiles with more than 96 values are simplified; `x_profile_columns_index` / `y_profile_rows_index` then hold the coordinate of
  each stored value (empty for profiles stored unchanged), and `x_profile_overall_median` / `y_profile_overall_median` the median of
  the full profile.
* viewer widget "Row & Column Profiles" (Dataset Stats)
* not supported:
  * complex data (real+imaginary parts)
  * non-standard axis mapping (array order is different to real order)
  * 4D volumes