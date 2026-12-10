# Extensions

PixelPatrol can be extended with custom loaders, processors, and viewer widgets as standalone Python packages — no fork required.

[`pixel-patrol-example-extension`](https://github.com/ida-mdc/pixel-patrol-example-extension) (`pixel-patrol-tomato`) is a working template using a synthetic **Tomato Harvest** dataset:

- A **loader** (reads RGB `.npz` images and `season` metadata)
- A **processor** (counts unripe, midripe, and ripe tomato pixels)
- Two **viewer widgets** (tomato coverage with a warning, and ripeness by season)

Each piece is independent — ship only what you need. Contracts are [`typing.Protocol`](https://docs.python.org/3/library/typing.html#typing.Protocol)s in `pixel_patrol_base.core.contracts`, so your classes don't need to inherit from `pixel_patrol_base`.

---

## How extensions are discovered

PixelPatrol uses Python entry points. When your package is installed in the same environment, its loaders, processors, and viewer plugins are discovered automatically at runtime.

Register them in your `pyproject.toml`:

```toml
[project.entry-points."pixel_patrol.loader_plugins"]
my_extension_loaders = "my_package.plugin_registry:register_loader_plugins"

[project.entry-points."pixel_patrol.processor_plugins"]
my_extension_processors = "my_package.plugin_registry:register_processor_plugins"

[project.entry-points."pixel_patrol.viewer_extensions"]
my_extension_viewer = "my_package.plugin_registry:get_viewer_extension_dir"
```

You only need to declare the groups your extension actually uses. Each register function returns a list of classes (for loaders/processors) or a `Path` (for the viewer extension directory):

```python
# my_package/plugin_registry.py
from pathlib import Path
from my_package.my_loader import MyLoader
from my_package.my_processor import MyProcessor

def register_loader_plugins():
    return [MyLoader]

def register_processor_plugins():
    return [MyProcessor]

def get_viewer_extension_dir():
    return Path(__file__).parent / "viewer"
```

---

## Loader

Implement `PixelPatrolLoader` to support a new file format or custom metadata extraction:

- **Required:** `NAME`, `DESCRIPTION`, `SUPPORTED_EXTENSIONS`, `OUTPUT_SCHEMA`, `OUTPUT_SCHEMA_DESCRIPTIONS`, `read_header`, `load`, `load_range`.
- **Optional:** `FOLDER_EXTENSIONS`, `CONTAINER_EXTENSIONS`, `OUTPUT_SCHEMA_PATTERNS`, `is_folder_supported` (plus `FOLDER_FILE_EXTENSION` if folder datasets have no suffix).

Key rules:

- **Set `dim_order` in both `read_header` (`FileInfo`) and `load` (`meta`)** — the pipeline never carries one to the other. Length must match `array.ndim`, and spatial images need at least `X` or `Y` (map `H`/`W` → `Y`/`X`).
- **RGB channels:** set `channel_names` to `["R", "G", "B"]` (or `"Red"`, `"Green"`, `"Blue"`) in `meta` so `record_from()` adds the `rgb:C` capability automatically.
- **Folder datasets:** return `True` from `is_folder_supported(path)` to pass the directory as-is to `read_header`/`load` without descending into it.
- **Packed dims (optional):** set `FileInfo.deferred_dims` (e.g. `"C"`) to avoid splitting packed channels during memory chunking until other dims are exhausted.
- **Metadata pass-through:** `shape`, `dtype`, `ndim`, `num_pixels`, `size_<axis>`, `dim_<axis>`, and filesystem columns (`path`, `name`, `parent<N>`, `size_bytes`, ...) are overwritten by the pipeline. Everything else in `meta` reaches the table whether or not it's in `OUTPUT_SCHEMA` (which is for the [schema catalog](schema.md)).

---

## Processor

Implement `PixelPatrolProcessor` to compute new metrics on loaded records — required members: `NAME`, `DESCRIPTION`, `CHUNK_KIND`, `INPUT`, `OUTPUT`, `OUTPUT_SCHEMA`, `OUTPUT_SCHEMA_DESCRIPTIONS`, `run_chunk`, `get_aggregation` (`REQUIRED_PROCESSORS` is optional).

If your `LEAF` processor needs outputs from another `LEAF` processor, set `REQUIRED_PROCESSORS = ("other-processor",)`. Those processors run first and their chunk outputs are available in `record.features`.

---

## Viewer plugin

A viewer plugin is a JS ES module rendered in the viewer with SQL access to the `pp_data` DuckDB table. Register its folder via the `pixel_patrol.viewer_extensions` entry point and add an `extension.json` manifest:

**Option A - explicit list** (recommended; required for static hosting like GitHub Pages):

```json
{
  "name": "My Extension",
  "plugins": ["./plugin_foo.js", "./plugin_bar.js"]
}
```

**Option B - auto-detect** (local Python server only; loads every `plugin_*.js` in the directory):

```json
{
  "name": "My Extension",
  "auto_detect": true
}
```

`render(container, ctx)` receives a `ctx` object:

- `ctx.queryRows(sql)` - run a DuckDB query, returns plain JS objects
- `ctx.where` / `ctx.sql` - active filter SQL clause and query helpers (`andWhere`, `groupExpr`, ...)
- `ctx.schema` - available columns (`metricCols`, `groupCols`, `allCols`, ...)
- `ctx.state` - current viewer state (active group, filter, palette, dimensions)
- `ctx.colorMap` / `ctx.groups` - active group values and their palette colors
- `ctx.totalRows` / `ctx.filteredCount` - row counts
- `ctx.plot` - plotting and DOM helpers (`append`, `appendMany`, `appendMini`, `prependWarning`, ...)

Optional plugin fields: `info` (short card description), `scope` (`'file' | 'image' | 'slice'` badge; call `ctx.plot.setScopeBadge()` if a card control changes it at runtime), `overviewMessage(ctx)` (string or `{ text, warning: true }`), and `overviewPlot(container, ctx)` for Overview tiles.

---

## Licensing

Use a permissive license (MIT, BSD, Apache-2.0), add a `LICENSE` file, and declare it in `pyproject.toml`:

```toml
[project]
license = "MIT"
license-files = ["LICENSE"]
```

Avoid copyleft licenses (GPL, AGPL) and check your own dependencies' licenses (e.g. with `pip-licenses`).

---

!!! tip
    See the [`pixel-patrol-example-extension` README](https://github.com/ida-mdc/pixel-patrol-example-extension/blob/main/README.md) for the full protocol tables and `ctx` reference.
