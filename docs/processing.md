# Processing

Processing scans your images and writes a `.parquet` table. See [Quickstart](index.md) for the basic command, or [CLI reference](cli.md#pixel-patrol-process) for every flag.

---

## Project configuration

Every run needs a **base directory** and an **output path**. Add `--loader` to read image data (otherwise only basic file info is collected), and optionally `-p` paths (conditions), `--name`, `--description`, and `--flavor`.

### Base directory and paths

By default, every supported file under the base directory (including subdirectories) is processed. Pass `-p` to process only specific subdirectories — each becomes a default group in the viewer (you can regroup interactively later):

```
my-dataset/
├── control/
│   └── batch_1/
│       └── img_001.tif
└── treated/
    └── img_001.tif
```

```bash
pixel-patrol process my-dataset/ -o results.parquet --loader bioio \
  -p control -p treated
```

Paths are relative to the base directory, or can be absolute.

---

## Loaders

Loaders open image files and extract metadata (`dtype`, `dim_order`, pixel sizes, acquisition fields, ...). Without a loader, only filesystem metadata is collected. Multi-image container formats emit one set of rows per sub-image, identified by `child_id`.

Installed with `pixel-patrol`:

| Loader ID | What it reads | Package |
|---|---|---|
| `bioio` | TIFF, CZI, ND2, LIF, PNG, JPG, and more via BioIO | `pixel-patrol-loader-bio` |
| `zarr` | Zarr datasets | `pixel-patrol-loader-bio` |
| `h5` | HDF5, BigDataViewer/BDV, and Imaris IMS files | `pixel-patrol-loader-bio` |
| `tifffile` | TIFF only, lightweight | `pixel-patrol-loader-bio` |
| `nifti` | NIfTI volumes | `pixel-patrol-loader-medical` |
| `dicom` | DICOM files and series | `pixel-patrol-loader-medical` |
| `geospatial` | GeoTIFF, NetCDF, and other geospatial rasters | `pixel-patrol-geospatial` |
| *(none)* | Basic file info only (name, size, extension) | `pixel-patrol-base` |

Additional loaders are available in the [GitHub repository](https://github.com/ida-mdc/pixel-patrol), and you can build your own - see [Extensions](extensions.md).

### File extensions

By default, the loader processes all file extensions it supports. Restrict to specific types with `-e`:

```bash
pixel-patrol process my-data/ -o results.parquet --loader bioio -e tif -e nd2 -e czi
```

---

## Processors

Processors compute metrics from loaded pixel data and add columns to the table. All installed processors run by default; filter them with `--processors-include` or `--processors-exclude` (cannot be combined; `--processors-include` auto-enables required dependencies, `--processors-exclude` skips dependents with a warning):

```bash
pixel-patrol process my-data/ -o results.parquet --processors-include raster-basic --processors-include thumbnail
pixel-patrol process my-data/ -o results.parquet --processors-exclude raster-quality
```

### Available processors

| Processor ID | Package | Columns added to parquet |
|---|---|---|
| `raster-basic` | `pixel-patrol-base` | `min_intensity`, `max_intensity`, `mean_intensity`, `std_intensity`, `finite_pixel_count` |
| `raster-histogram` | `pixel-patrol-base` | `histogram_min`, `histogram_max`, `histogram_nan_count`, `histogram_counts` |
| `thumbnail` | `pixel-patrol-base` | `thumbnail`, `thumbnail_norm_min`, `thumbnail_norm_max`, `thumbnail_dtype` |
| `raster-quality` | `pixel-patrol-base` | `laplacian_variance`, `spectral_slope`, `dark_clipping_fraction`, `bright_clipping_fraction` |
| `nodata-statistics` | `pixel-patrol-geospatial` | `nodata_count` |

Additional processors are available in the [GitHub repository](https://github.com/ida-mdc/pixel-patrol). You can also build your own - see [Extensions](extensions.md).

### How processors see the image

- **Leaf processors** (`raster-basic`, `raster-histogram`, `raster-quality`) run per **leaf block** (by default one 2D plane: one Z/T/C slice) and roll up to `obs_level=0`. Control block sizes with `--slice-size`.
- **Memory processors** (`thumbnail`) run per **memory chunk** (the full image if it fits in RAM; assembled across chunks if split) and write to `obs_level=0`.

---

## The parquet file

The output `.parquet` file is the PixelPatrol table. Its columns come from three sources: the file system (always), the loader (if specified), and each processor.

### Row structure

An image does not always map to a single row. The parquet uses an `obs_level` column to represent a hierarchy of observations:

- **`obs_level = 0`** - full-image aggregate: one row per image (or per sub-image in a container), with statistics aggregated over all dimensions.
- **`obs_level = 1`** - per single dimension: one row per Z slice (aggregated over all other dims), one row per C slice (aggregated over all other dims), etc. The `dim_z`, `dim_t`, `dim_c`, `dim_s` columns identify which dimension value the row belongs to; the others are `null`.
- **`obs_level = 2` (and higher)** - combinations of dimensions: one row per unique combination of active dimension values (e.g. each individual Z×C pair).

A simple 2D image produces a single row at obs_level 0. Container files produce rows for each sub-image, linked by a `child_id` column.

**Example: a TIFF with size_Z=2, size_C=2** would produce the following rows (among many other columns):

| `path` | `obs_level` | `dim_z` | `dim_c` | `size_Z` | `size_C` | `mean_intensity` |
|---|---|---|---|---|---|---|
| `condition_a/img01.tif` | `0` | `null` | `null` | `2` | `2` | `285.1` |
| `condition_a/img01.tif` | `1` | `0` | `null` | `1` | `2` | `271.3` |
| `condition_a/img01.tif` | `1` | `1` | `null` | `1` | `2` | `289.4` |
| `condition_a/img01.tif` | `1` | `null` | `0` | `2` | `1` | `280.2` |
| `condition_a/img01.tif` | `1` | `null` | `1` | `2` | `1` | `290.0` |
| `condition_a/img01.tif` | `2` | `0` | `0` | `1` | `1` | `265.1` |
| `condition_a/img01.tif` | `2` | `0` | `1` | `1` | `1` | `277.5` |
| `condition_a/img01.tif` | `2` | `1` | `0` | `1` | `1` | `288.2` |
| `condition_a/img01.tif` | `2` | `1` | `1` | `1` | `1` | `291.4` |

### Columns

Key columns that are always present:

| Column | Description |
|---|---|
| `path` | Path to the source file, relative to the base directory |
| `obs_level` | Observation level (0 = full-image aggregate, 1 = per single dim, 2+ = dim combinations) |
| `name` | Filename |
| `file_extension` | File extension |
| `size_bytes` | File size in bytes |
| `imported_path` | The `-p` path (or `.`) under which this file was found, relative to the base directory |
| `imported_path_short` | Short label for the import base, used as the default grouping column when multiple `-p` paths are given |
| `dim_z`, `dim_t`, `dim_c`, `dim_s` | Slice index for this row (null for level-0 aggregate rows) |
| `child_id` | Sub-image identifier for container files |

**Image metadata columns** (when a loader is used) are extracted by the loader and include dimension sizes (`size_X`, `size_Y`, `size_Z`, `size_T`, `size_C`), `dtype`, pixel size, `dim_order`, and any embedded acquisition metadata. Some of these are shown in the viewer header.

**`size_*` columns at higher obs levels:** For `obs_level=0`, all `size_*` values reflect the full image (e.g. `size_Z=2`). For per-dimension rows, the `size_*` shows its slice size instead.

**Processor columns** are listed in the [Processors](#processors) section above.

### Paths in the table

All path columns (`path`, `imported_path`) are stored **relative to the base directory**, so the table does not contain absolute filesystem paths. A file at `/data/images/condition_a/img01.tif` processed with base directory `/data/images/` is stored as `condition_a/img01.tif`. Each directory level of the path is available as a separate `parent0`, `parent1`, … column (if the image is in a subdirectory).

### Project metadata

Project metadata (name, description, version, processing stats, base directory, paths) is embedded in the parquet file's own metadata fields, not as data columns. It is accessible via `api.load()` and shown in the viewer footer. See the [privacy policy](privacy.md) for what a table contains before sharing it.

To omit the base directory from the parquet metadata (for example when sharing a table without revealing local filesystem paths):

```bash
pixel-patrol process my-data/ -o results.parquet --omit-base-dir
```

```python
api.process_files(project, omit_base_dir=True)
```

---

## Parallelism

Processing runs in parallel via Dask. Locally, PixelPatrol picks worker count from available CPUs and RAM; override with `--max-workers` (`--max-workers 1` for single-process debugging):

```bash
# Override the default worker count:
pixel-patrol process my-data/ -o results.parquet --max-workers 8

# Disable parallelism (single process, useful for debugging):
pixel-patrol process my-data/ -o results.parquet --max-workers 1
```

### Connecting to an external Dask cluster

```bash
pixel-patrol process my-data/ -o results.parquet --scheduler tcp://hostname:8786
```

From the Python API:

```python
from dask.distributed import Client
from pixel_patrol_base import api

project = api.create_project("my-project", base_dir="my-data/", loader="bioio")
with Client("tcp://hostname:8786"):
    api.process_files(project)
```

### SLURM clusters (`pixel-patrol-slurm`)

The `pixel-patrol-slurm` package provides a single command that launches a Dask `SLURMCluster`, waits for workers to come online, and then runs `pixel-patrol process` - no manual cluster setup needed.

```bash
pixel-patrol-slurm \
  --jobs 8 --cores 4 --memory 16GB \
  --partition gpu --walltime 02:00:00 \
  -- my-data/ -o results.parquet --loader bioio
```

Everything before `--` controls the SLURM cluster (number of jobs, cores per job, memory, partition, walltime). Everything after `--` is forwarded verbatim to `pixel-patrol process`; the `--scheduler` argument is injected automatically.

---

## Task sizing & tuning

Work is grouped into **batch tasks** (small files together), **memory-chunk tasks** (large images split when uncompressed size exceeds `mb_per_worker / 8`), and **container tasks** (batches of sub-images).

- `--mb-per-worker` (default `4096`): increase (e.g. `16384`) to keep large images whole or avoid worker memory restarts; decrease (e.g. `1024`) for more parallel workers on small images. On a cluster, don't exceed worker memory.
- `--max-images-per-task`: smaller values create more, smaller tasks.
- `--parquet-row-group-size`: smaller row groups speed up thumbnail loading in the viewer.
- `--log-file`: writes a debug log next to the output parquet.

See the [CLI reference](cli.md#pixel-patrol-process) for all flags (including `--rows-per-part`).

---

## Parquet metadata

Embed project metadata into the parquet file - some fields are shown in the viewer header, all are accessible via `api.load()`:

```bash
pixel-patrol process my-data/ -o results.parquet \
  --name "Experiment 42" \
  --description "Treated vs control, 3 replicates" \
  --flavor "fluorescence"
```

From the API:

```python
api.process_files(
    project,
    flavor="fluorescence",
    description="Treated vs control, 3 replicates",
)
```
