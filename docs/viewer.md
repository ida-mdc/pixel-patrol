# Viewer

The PixelPatrol viewer is a browser dashboard for `.parquet` tables, powered by [DuckDB](https://duckdb.org/) and [Plotly](https://plotly.com/javascript/).

---

## Opening a table

The viewer runs in two modes:

- **Python-served (recommended for large files):** `pixel-patrol view` starts a local Python HTTP server backed by native DuckDB (SQL runs server-side).
  ```bash
  pixel-patrol view results.parquet
  ```
- **Static (browser-only, no server):** runs locally in your browser using DuckDB WASM — no data is uploaded, but browser memory limits it to a few GB.
  - **Hosted viewer:** open [pixelpatrol.app/viewer](https://pixelpatrol.app/viewer/) and drop in your `.parquet` file, or pass `?data=<url>`.
  - **Built HTML / static site:** package the viewer for sharing or hosting (see the [Sharing tutorial](tutorials/sharing.md)):
    ```bash
    pixel-patrol build-viewer-html -o viewer.html            # light (~7 MB, DuckDB WASM via CDN)
    pixel-patrol build-viewer-html -o viewer.html --offline  # fully offline (~50 MB+)
    pixel-patrol build-viewer-html -o site/                  # static site folder (site/viewer/)
    ```

!!! warning
    Static mode may fail on `.parquet` files larger than a few GB — use `pixel-patrol view` for large tables. Check the [privacy policy](privacy.md) before sharing a table.

---

## The interface

### View modes

The topbar has an **Overview / Full** toggle.

- **Overview** (default) - widgets appear as a grid of tiles. Each tile shows a short summary and a preview plot. Click a tile to expand it in place; click again (or use **Collapse all**) to close it.
- **Full** - the classic layout: all widgets shown full-width, one after another.

### Sidebar

- **Group by** - choose any column to split the data into groups. Each distinct value becomes a group with its own color across all plots. Defaults to `imported_path_short` when `-p` paths were used, or `name` for small single-directory tables (≤4 files).
- **Filter** - restrict the data to rows matching a column/operator/value combination.
- **Dimension selectors** - for multi-dimensional data (Z, T, C, S), select which slice to display across widgets.
- **Show significance** - toggle statistical significance brackets on violin plots (Mann-Whitney U test, Bonferroni corrected).
- **Save** - export the current data as a `.parquet` or `.csv` file.
- **Widget list** - show or hide individual widgets.

---

## Available widgets

See the [Interactive Report tutorial](tutorials/interactive_report.md) for screenshots and what to look for in each widget.

| ID | Widget | Description |
|---|---|---|
| `summary` | File Data Summary | Dataset-wide counts, total size, extensions, and per-group breakdown. |
| `image-table` | Image Table | Sortable, searchable per-image table (excludes binary/array columns). |
| `file-stats` | File Statistics | File counts, sizes, extensions, and modification timeline. |
| `sunburst` | File Structure Sunburst | Zoomable sunburst of the folder hierarchy by count or size. |
| `metadata` | Metadata | `dtype`, `dim_order`, and shared image properties (needs loader). |
| `dim-size` | Dimensionality | X/Y scatter and per-dimension size strip plots (needs loader). |
| `histogram` | Pixel Value Histograms | Per-group mean intensity histograms (256 bins; optional dtype-normalized range). |
| `mosaic` | Image Thumbnails | Thumbnail grid, sortable by any metric to inspect outliers visually. |
| `violin-basic` | Pixel Value Statistics | Violin/box plots of mean, std, min, max intensity (supports **Slice by**). |
| `violin-quality` | Image Quality Metrics | Violin/box plots of sharpness, spectral slope, and clipping (supports **Slice by**). |
| `stats-across-dims-basic` | Basic Statistics Across Dimensions | Intensity stats across Z, T, C, or S slices. |
| `stats-across-dims-quality` | Quality Metrics Across Dimensions | Quality metrics across Z, T, C, or S slices. |
| `custom-plot` | Custom Plot | Build custom scatter, violin, bar, count, or heatmap plots and export as a plugin. |

---

## Widget data resolution

Each card shows a scope badge indicating what one datapoint represents:

- 📄 **per file** — one file (e.g. File Structure Sunburst).
- 🖼️ **per image** — one image, including each sub-image in a container (e.g. Image Table, Thumbnails).
- 🧩 **per slice** — one Z-plane, channel, or timepoint slice (e.g. Statistics Across Dimensions).

Widgets with **Slice by** toggles (or a pinned sidebar dimension) switch between **per image** and **per slice** and update their badge automatically.

---

## Extensibility

Widgets are JavaScript ES modules loaded at runtime from `extension.json` manifests, querying the DuckDB table `pp_data` — no viewer rebuild needed. See [Extensions](extensions.md).
