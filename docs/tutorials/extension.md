# Create an Extension

PixelPatrol is built to be extended - without forking it. An **extension** is a regular, installable Python package that can add any combination of:

- a custom **loader** - read a file format PixelPatrol doesn't support out of the box
- a custom **processor** - compute new metrics and add them as table columns
- custom **viewer plugins** - visualize anything in the interactive report with your own widgets

All three are optional, and one package can mix and match freely. The contracts for each (`PixelPatrolLoader`, `PixelPatrolProcessor`, the plugin object shape) are defined as [`typing.Protocol`](https://docs.python.org/3/library/typing.html#typing.Protocol)s in `pixel_patrol_base.core.contracts`, not base classes - your classes just need to match the expected shape (the right `NAME`, methods, attributes, ...), with no import or inheritance from `pixel_patrol_base` required. That's what keeps extensions standalone, decoupled packages.

This page walks through all three pieces using **[pixel-patrol-example-extension](https://github.com/ida-mdc/pixel-patrol-example-extension)** (`pixel-patrol-tomato`) - a minimal standalone template built around synthetic tomato-plant RGB `.npz` images and `season` metadata. Clone it alongside this page and follow along.

---

<div class="wc-setup" id="ext-setup-panel">
  <div class="wc-setup-title">⚙ What are you building?</div>
  <p style="font-size:0.82rem;margin:0 0 0.7rem;opacity:0.8">Answer the three questions below and the cards for pieces you don't need will dim out - so you can focus on the ones that matter for your extension.</p>
  <div class="wc-setup-row">
    <span class="wc-setup-q">Do you need to read a file format PixelPatrol doesn't support yet?</span>
    <span class="wc-setup-btns">
      <button class="wc-setup-btn" data-key="loader" data-val="yes" onclick="extSetup(this)">Yes</button>
      <button class="wc-setup-btn" data-key="loader" data-val="no"  onclick="extSetup(this)">No</button>
    </span>
  </div>
  <div class="wc-setup-row">
    <span class="wc-setup-q">Do you want to compute your own metrics from the image data?</span>
    <span class="wc-setup-btns">
      <button class="wc-setup-btn" data-key="processor" data-val="yes" onclick="extSetup(this)">Yes</button>
      <button class="wc-setup-btn" data-key="processor" data-val="no"  onclick="extSetup(this)">No</button>
    </span>
  </div>
  <div class="wc-setup-row">
    <span class="wc-setup-q">Do you want a custom chart or visualization in the report viewer?</span>
    <span class="wc-setup-btns">
      <button class="wc-setup-btn" data-key="viewer" data-val="yes" onclick="extSetup(this)">Yes</button>
      <button class="wc-setup-btn" data-key="viewer" data-val="no"  onclick="extSetup(this)">No</button>
    </span>
  </div>
</div>

<p style="font-size:0.82rem;margin:0.5rem 0;opacity:0.8">Click the ✓ in the corner of each card to mark it as reviewed and track your progress.</p>

<div class="wc-progress-wrap">
  <div class="wc-progress-label" id="ext-prog-label">0 / 5 pieces reviewed</div>
  <div class="wc-progress-bar"><div class="wc-progress-fill" id="ext-prog-fill"></div></div>
</div>

---

<div class="wc" data-ext-req="" id="ext-anatomy">
<div class="wc-head">
<span class="wc-icon">📦</span>
<span class="wc-name">Anatomy of an Extension</span>
<span class="wc-pill wc-pill-always">always relevant</span>
<button class="wc-check" data-ext="anatomy" onclick="extCheck(this)" title="Mark as reviewed"></button>
</div>
<div class="wc-body">

<p>Any extension is a regular, installable Python package. Here's the example layout:</p>

<pre class="wiz-code-pre">pixel_patrol_tomato/
├── tomato_npz_loader.py          custom loader    - reads RGB .npz files &amp; season metadata
├── tomato_ripeness_processor.py  custom processor - counts unripe, midripe &amp; ripe pixels
├── plugin_registry.py            registers loader, processor, and viewer extension
└── viewer/
    ├── extension.json                    manifest listing the viewer plugins
    ├── plugin_tomato_pixel_count.js      tomato coverage by season (with warning)
    └── plugin_tomato_ripeness.js         ripeness shares by season</pre>

<p>PixelPatrol finds all of this through Python <strong>entry points</strong>: three optional groups in <code>pyproject.toml</code>, each pointing at a function in your <code>plugin_registry</code> module.</p>

```toml
[project.entry-points."pixel_patrol.loader_plugins"]
my_extension_loaders = "my_package.plugin_registry:register_loader_plugins"

[project.entry-points."pixel_patrol.processor_plugins"]
my_extension_processors = "my_package.plugin_registry:register_processor_plugins"

[project.entry-points."pixel_patrol.viewer_extensions"]
my_extension_viewer = "my_package.plugin_registry:get_viewer_extension_dir"
```

```python
# plugin_registry.py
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

<div class="wc-flags">
<div class="wc-flag wc-flag-blue"><span class="fi">💡</span><div>You only need to declare the entry-point groups your extension actually uses. A viewer-only extension can omit the loader/processor groups entirely - and a loader-only one can skip the viewer group just as easily.</div></div>
<div class="wc-flag wc-flag-green"><span class="fi">✅</span><div>Once your package is installed in the same environment as <code>pixel_patrol_base</code>, everything is discovered automatically at runtime - no explicit registration or path needed when you call <code>create_project(..., loader="your-loader-name")</code> or <code>serve_viewer(report_path)</code>.</div></div>
</div>

</div>
</div>

---

<div class="wc" data-ext-req="loader" id="ext-loader">
<div class="wc-head">
<span class="wc-icon">📥</span>
<span class="wc-name">The Loader</span>
<button class="wc-check" data-ext="loader" onclick="extCheck(this)" title="Mark as reviewed"></button>
</div>
<div class="wc-body">

<div class="wc-flags">
<div class="wc-flag wc-flag-blue"><span class="fi">🧭</span><div><strong>Build this if</strong> PixelPatrol can't read your file format - or doesn't read it (and its metadata) the way you want. Maybe your images live in a proprietary instrument format, a database export, or - like here - something delightfully unconventional.</div></div>
</div>

<p>A loader turns a file into a <code>Record</code> - pixel data plus metadata - that the rest of the pipeline can work with. Implement the <code>PixelPatrolLoader</code> protocol:</p>

<table>
<thead><tr><th>Member</th><th>Type</th><th>Required?</th><th>Purpose</th></tr></thead>
<tbody>
<tr><td><code>NAME</code></td><td><code>str</code></td><td>yes</td><td>unique identifier passed to <code>create_project(..., loader=...)</code></td></tr>
<tr><td><code>SUPPORTED_EXTENSIONS</code></td><td><code>set[str]</code></td><td>yes</td><td>file extensions this loader can read (lower-case, no dot)</td></tr>
<tr><td><code>DESCRIPTION</code></td><td><code>str</code></td><td>yes</td><td>one-line description of the loader, shown in the schema catalog</td></tr>
<tr><td><code>OUTPUT_SCHEMA</code></td><td><code>dict[str, type]</code></td><td>yes</td><td>extra metadata columns this loader adds to the table, with their types</td></tr>
<tr><td><code>OUTPUT_SCHEMA_DESCRIPTIONS</code></td><td><code>dict[str, str]</code></td><td>yes</td><td>one-line description for each column declared in <code>OUTPUT_SCHEMA</code></td></tr>
<tr><td><code>read_header(path)</code></td><td><code>(Path) -> FileInfo</code></td><td>yes</td><td>cheap shape/dtype/dim-order probe, <strong>no pixel data loaded</strong>. Optionally set <code>deferred_dims</code> on the returned <code>FileInfo</code> to hint dims that should be split last in memory chunking (e.g. packed colour channels)</td></tr>
<tr><td><code>load(path)</code></td><td><code>(Path) -> Record</code></td><td>yes</td><td>loads one image and returns a <code>Record</code>; the metadata passed to <code>record_from()</code> must include <code>dim_order</code> with at least <code>X</code> and/or <code>Y</code> for spatial images</td></tr>
<tr><td><code>load_range(path, start, stop)</code></td><td><code>(Path, int, int) -> Iterator[(str, Record)]</code></td><td>yes</td><td>yields sub-images for container formats; raise <code>NotImplementedError</code> otherwise</td></tr>
<tr><td><code>FOLDER_EXTENSIONS</code></td><td><code>set[str]</code></td><td>no</td><td>"extensions" that mark a <em>folder</em> as one loadable unit (e.g. OME-Zarr stores); defaults to empty</td></tr>
<tr><td><code>CONTAINER_EXTENSIONS</code></td><td><code>set[str]</code></td><td>no</td><td>extensions that may contain more than one image (multi-series OME-TIFF, LMDB, ...); defaults to empty</td></tr>
<tr><td><code>OUTPUT_SCHEMA_PATTERNS</code></td><td><code>list[tuple[str, type]]</code></td><td>no</td><td>regex/type pairs for dynamically-named metadata columns (e.g. <code>pixel_size_X</code>); defaults to empty</td></tr>
<tr><td><code>is_folder_supported(path)</code></td><td><code>(Path) -> bool</code></td><td>no</td><td>whether a <em>folder</em> (not a file) should be treated as one image; only relevant if <code>FOLDER_EXTENSIONS</code> is non-empty</td></tr>
</tbody>
</table>

<p><code>TomatoLoader</code> (<code>NAME = "tomato"</code>) reads only the <code>.npy</code> header in <code>read_header()</code> (no pixels loaded) and returns an RGB <code>Record</code> with <code>season</code> metadata in <code>load()</code>:</p>

```python
class TomatoLoader:
    NAME = "tomato"
    DESCRIPTION = "Reads tomato RGB images and season metadata from NPZ files."

    SUPPORTED_EXTENSIONS = {"npz"}
    FOLDER_EXTENSIONS    = set()
    CONTAINER_EXTENSIONS = set()

    OUTPUT_SCHEMA              = {"season": str}
    OUTPUT_SCHEMA_PATTERNS     = []
    OUTPUT_SCHEMA_DESCRIPTIONS = {"season": "Season associated with the tomato image."}

    def is_folder_supported(self, path):
        return False

    def read_header(self, file_path):
        # Read only the .npy header - no pixels loaded (keeps scanning & chunk planning fast).
        with zipfile.ZipFile(file_path) as zf, zf.open("image.npy") as f:
            version = npy_format.read_magic(f)
            read_hdr = (
                npy_format.read_array_header_1_0
                if version == (1, 0)
                else npy_format.read_array_header_2_0
            )
            shape, _, dtype = read_hdr(f)
        return FileInfo(shape=shape, dtype=dtype, dim_order="YXC")

    def load(self, file_path):
        with np.load(file_path, allow_pickle=False) as data:
            pixels = data["image"]
            season = str(data["season"].item())

        meta = {"season": season, "dim_order": "YXC", "channel_names": ["R", "G", "B"]}
        return record_from(pixels, meta, kind="intensity")

    def load_range(self, file_path, start, stop):
        raise NotImplementedError("tomato is not a container format")
```

<div class="wc-flags">
<div class="wc-flag wc-flag-green"><span class="fi">✅</span><div><code>kind="intensity"</code> lets built-in processors (stats, histogram, thumbnail) run automatically, and <code>channel_names=["R", "G", "B"]</code> tells <code>record_from()</code> to tag the record with <code>rgb:C</code>.</div></div>
<div class="wc-flag wc-flag-blue"><span class="fi">💡</span><div>Keep <code>read_header</code> cheap — return shape, dtype, and <code>dim_order</code> without loading pixel data.</div></div>
<div class="wc-flag wc-flag-red"><span class="fi">⚠️</span><div><strong>Set <code>dim_order</code> in both <code>read_header</code> and <code>load</code>.</strong> <code>FileInfo.dim_order</code> is only used for task planning and is not copied into the <code>Record</code>. Include at least <code>X</code> and/or <code>Y</code> for spatial images (map format-specific names like <code>H</code>/<code>W</code> → <code>Y</code>/<code>X</code>).</div></div>
<div class="wc-flag wc-flag-blue"><span class="fi">💡</span><div><code>shape</code>, <code>dtype</code>, <code>ndim</code>, <code>num_pixels</code>, <code>size_*</code>, <code>dim_*</code>, and filesystem columns are set by the pipeline automatically. Any other field in <code>meta</code> passes straight through to the table.</div></div>
</div>

</div>
</div>

---

<div class="wc" data-ext-req="processor" id="ext-processor">
<div class="wc-head">
<span class="wc-icon">⚙️</span>
<span class="wc-name">The Processor</span>
<button class="wc-check" data-ext="processor" onclick="extCheck(this)" title="Mark as reviewed"></button>
</div>
<div class="wc-body">

<div class="wc-flags">
<div class="wc-flag wc-flag-blue"><span class="fi">🧭</span><div><strong>Build this if</strong> you want to compute a metric on images - any images, regardless of who loaded them. Quality scores, object counts, anything beyond what the built-in processors already cover.</div></div>
</div>

<p>A processor receives loaded records and returns derived values that get merged into the table as new columns. Implement the <code>PixelPatrolProcessor</code> protocol - every member below is required:</p>

<table>
<thead><tr><th>Member</th><th>Type</th><th>Purpose</th></tr></thead>
<tbody>
<tr><td><code>NAME</code></td><td><code>str</code></td><td>unique identifier (shown in pipeline logs)</td></tr>
<tr><td><code>CHUNK_KIND</code></td><td><code>ChunkKind</code></td><td><code>LEAF</code> (user-configured tiles/slices) or <code>MEMORY</code> (whole record, memory-safe chunking)</td></tr>
<tr><td><code>INPUT</code></td><td><code>RecordSpec</code></td><td>which records this processor runs on (<code>kinds</code>, <code>axes</code>, <code>capabilities</code>, ...)</td></tr>
<tr><td><code>OUTPUT</code></td><td><code>"features" | "record"</code></td><td>whether <code>run_chunk</code> returns columns to merge, or a brand-new <code>Record</code></td></tr>
<tr><td><code>DESCRIPTION</code></td><td><code>str</code></td><td>one-line description of the processor, shown in the schema catalog</td></tr>
<tr><td><code>OUTPUT_SCHEMA</code></td><td><code>dict[str, type]</code></td><td>the columns this processor adds, with their types</td></tr>
<tr><td><code>OUTPUT_SCHEMA_DESCRIPTIONS</code></td><td><code>dict[str, str]</code></td><td>one-line description for each column declared in <code>OUTPUT_SCHEMA</code></td></tr>
<tr><td><code>run_chunk(record)</code></td><td><code>(Record) -> dict</code></td><td>does the actual computation on one chunk</td></tr>
<tr><td><code>get_aggregation(name)</code></td><td><code>(str) -> Callable | None</code></td><td>how to combine multiple chunks' values for column <code>name</code> into the per-image value</td></tr>
</tbody>
</table>

<p><code>TomatoRipenessProcessor</code> (<code>NAME = "tomato-ripeness"</code>) runs only on intensity RGB records, reads channels via <code>record.dim_order</code>, and adds four pixel-count columns:</p>

```python
class TomatoRipenessProcessor:
    NAME        = "tomato-ripeness"
    DESCRIPTION = "Counts tomato pixels by ripeness category."

    # Most metric processors use ChunkKind.LEAF (one slice/channel at a time).
    # We use MEMORY here so R, G, and B channels stay together in each chunk.
    CHUNK_KIND = ChunkKind.MEMORY
    INPUT      = RecordSpec(axes={"X", "Y"}, kinds={"intensity"}, capabilities={"rgb:C"})
    OUTPUT     = "features"

    OUTPUT_SCHEMA = {
        "n_unripe_pixels":  int,
        "n_midripe_pixels": int,
        "n_ripe_pixels":    int,
        "n_tomato_pixels":  int,
    }
    OUTPUT_SCHEMA_PATTERNS     = []
    OUTPUT_SCHEMA_DESCRIPTIONS = {
        "n_unripe_pixels":  "Number of unripe green tomato pixels.",
        "n_midripe_pixels": "Number of mid-ripe orange tomato pixels.",
        "n_ripe_pixels":    "Number of ripe red tomato pixels.",
        "n_tomato_pixels":  "Total number of classified tomato pixels.",
    }

    def run_chunk(self, record):
        arr = record.data.compute() if hasattr(record.data, "compute") else np.asarray(record.data)
        c_ax = record.dim_order.index("C")
        red   = np.take(arr, 0, axis=c_ax).astype(np.float32)
        green = np.take(arr, 1, axis=c_ax).astype(np.float32)
        blue  = np.take(arr, 2, axis=c_ax).astype(np.float32)

        tomato_mask   = (red > 120) & (red > blue)
        unripe_count  = int(np.sum(tomato_mask & (green > red)))
        midripe_count = int(np.sum(tomato_mask & (green <= red) & (green > 0.45 * red)))
        ripe_count    = int(np.sum(tomato_mask & (green <= 0.45 * red)))
        return {
            "n_unripe_pixels":  unripe_count,
            "n_midripe_pixels": midripe_count,
            "n_ripe_pixels":    ripe_count,
            "n_tomato_pixels":  unripe_count + midripe_count + ripe_count,
        }

    def get_aggregation(self, col):
        if col not in self.OUTPUT_SCHEMA:
            return None
        return lambda rows, g_dims: sum(row[col] for row in rows)
```

<div class="wc-flags">
<div class="wc-flag wc-flag-blue"><span class="fi">💡</span><div><strong><code>LEAF</code> vs <code>MEMORY</code>:</strong> Use <code>ChunkKind.LEAF</code> for most metrics (it tiles/slices large images per channel/plane). Use <code>ChunkKind.MEMORY</code> only when you need channels together (like RGB here) or the full spatial extent (like thumbnails).</div></div>
<div class="wc-flag wc-flag-blue"><span class="fi">💡</span><div>Use <code>INPUT</code> (<code>RecordSpec</code>) to skip unsupported images cleanly instead of raising errors, and read axes via <code>record.dim_order</code> rather than assuming one axis order.</div></div>
</div>

</div>
</div>

---

<div class="wc" data-ext-req="viewer" id="ext-viewer">
<div class="wc-head">
<span class="wc-icon">📊</span>
<span class="wc-name">The Viewer Plugin</span>
<button class="wc-check" data-ext="viewer" onclick="extCheck(this)" title="Mark as reviewed"></button>
</div>
<div class="wc-body">

<div class="wc-flags">
<div class="wc-flag wc-flag-blue"><span class="fi">🧭</span><div><strong>Build this if</strong> you want to visualise interactive report data in the browser - your own extension's columns, anyone else's, or any mix - with a chart the built-in widgets don't cover.</div></div>
</div>

<p>A viewer plugin is a small JavaScript module that renders a custom widget in the report viewer's sidebar, with full access to the interactive report's data through an in-browser DuckDB instance (the table is always called <code>pp_data</code>). It exports one default object:</p>

```js
export default {
  id:    'my-widget',               // unique across all loaded plugins
  label: 'My Widget',               // shown in the sidebar widget list
  group: 'My Extension Name',       // optional - gives the widget its own sidebar section
  scope: 'image',                   // optional - 'file' | 'image' | 'slice' badge
  info:  'What this widget shows.', // optional - short description in the card header

  requires(schema) {
    // return false to hide the widget when its columns are absent
    return schema.allCols.includes('my_column');
  },

  async render(container, ctx) {
    const rows = await ctx.queryRows(`
      SELECT my_column, COUNT(*) AS cnt
      FROM pp_data
      ${ctx.where}
      GROUP BY 1 ORDER BY 2 DESC
    `);
    // write into `container` using plain DOM, Plotly (window.Plotly), or any CDN library
  },

  // To show your widget correctly in Overview mode (the default tile-gallery view),
  // also define these. Both optional:

  async overviewMessage(ctx) {
    // short summary line on the tile, or { text, warning: true } for a ⚠️ badge
    return 'Found some matches.';
  },

  async overviewPlot(container, ctx) {
    // small preview plot drawn into the tile; return false to skip it.
    // Apply ctx.where here too - it's a separate query path from render(),
    // so filters aren't inherited automatically.
  },
};
```

<table>
<thead><tr><th><code>ctx</code> field</th><th>Type</th><th>Description</th></tr></thead>
<tbody>
<tr><td><code>ctx.queryRows(sql)</code></td><td><code>async → object[]</code></td><td>query returning plain JS objects</td></tr>
<tr><td><code>ctx.query(sql)</code></td><td><code>async → Arrow Table</code></td><td>raw Arrow result (for binary/blob columns)</td></tr>
<tr><td><code>ctx.querySample(cols, n)</code></td><td><code>async → object[]</code></td><td>sampled scalar shorthand</td></tr>
<tr><td><code>ctx.schema</code></td><td><code>object</code></td><td><code>{ metricCols, groupCols, dimensionInfo, allCols, blobCols }</code></td></tr>
<tr><td><code>ctx.state</code></td><td><code>object</code></td><td><code>{ palette, groupCol, filter, dimensions }</code></td></tr>
<tr><td><code>ctx.colorMap</code></td><td><code>object</code></td><td><code>{ groupValue: hexColor }</code> - matches the colors used everywhere else in the interactive report</td></tr>
<tr><td><code>ctx.color.getColors(palette, n)</code></td><td><code>(string, number) -&gt; string[]</code></td><td><code>n</code> colors from the named palette - for ad-hoc groupings (e.g. a column other than the active group-by) not covered by <code>colorMap</code></td></tr>
<tr><td><code>ctx.color.getPaletteNames()</code></td><td><code>() -&gt; string[]</code></td><td>palette names accepted by <code>ctx.color.getColors</code></td></tr>
<tr><td><code>ctx.where</code> / <code>ctx.sql</code></td><td><code>string</code> / <code>object</code></td><td>active filter SQL clause and helpers (<code>andWhere</code>, <code>groupExpr</code>, <code>q</code>, ...)</td></tr>
<tr><td><code>ctx.groups</code> / <code>ctx.groupLabel(g)</code></td><td><code>string[]</code> / <code>fn</code></td><td>distinct values of the active group column and display labels</td></tr>
<tr><td><code>ctx.filteredCount</code> / <code>ctx.totalRows</code></td><td><code>number</code></td><td>row counts</td></tr>
<tr><td><code>ctx.plot</code></td><td><code>object</code></td><td>plotting/DOM helpers (<code>append</code>, <code>appendMany</code>, <code>appendMini</code>, <code>groupedBarTraces</code>, <code>prependWarning</code>, <code>escapeHtml</code>, ...)</td></tr>
</tbody>
</table>

<p>The example ships two widgets. Here's a trimmed view of <code>plugin_tomato_pixel_count.js</code> — it aggregates in SQL, uses <code>ctx.plot.groupedBarTraces()</code> so it adapts to the active group &amp; palette, and shows a warning when any images have zero tomatoes:</p>

```js
const SEASON_ORDER = ['spring', 'summer', 'autumn', 'winter'];

export default {
  id: 'tomato-by-season',
  label: 'Tomato Coverage',
  group: 'Tomato Harvest',
  scope: 'image',
  info: 'Average tomato pixel count per season.',

  requires(schema) {
    return ['season', 'n_tomato_pixels'].every(c => schema.allCols.includes(c));
  },

  async render(container, ctx) {
    const { andWhere, groupExpr } = ctx.sql;
    const rows = await ctx.queryRows(`
      SELECT "season" AS season, ${groupExpr()}, AVG("n_tomato_pixels") AS avg_pixels
      FROM pp_data
      ${andWhere(ctx.where, '"season" IS NOT NULL AND "n_tomato_pixels" IS NOT NULL')}
      GROUP BY 1, 2
    `);
    const seasons = SEASON_ORDER.filter(s => rows.some(r => r.season === s));
    const byKey = new Map(rows.map(r => [`${r.season}|${r.__group__}`, Number(r.avg_pixels)]));

    ctx.plot.append(
      container,
      ctx.plot.groupedBarTraces(seasons, (s, g) => byKey.get(`${s}|${g}`) ?? 0),
      { title: { text: 'Average Tomato Coverage by Season' }, barmode: 'group' },
    );
  },
};
```

<p>List your plugin files in <code>viewer/extension.json</code> (required for static hosts like GitHub Pages):</p>

```json
{
  "name": "PixelPatrol Tomato Example Extension",
  "plugins": [
    "./plugin_tomato_pixel_count.js",
    "./plugin_tomato_ripeness.js"
  ]
}
```

<p>During local development with <code>serve_viewer</code>, you can also use <code>"auto_detect": true</code> instead of listing each file.</p>

<div class="wc-flags">
<div class="wc-flag wc-flag-green"><span class="fi">✅</span><div>Both plugins declare <code>group: 'Tomato Harvest'</code> so they appear under their own sidebar section instead of "Other Widgets".</div></div>
<div class="wc-flag wc-flag-blue"><span class="fi">💡</span><div>See the <a href="https://github.com/ida-mdc/pixel-patrol/blob/main/viewer/README.md" target="_blank">viewer README</a> for the full plugin guide and <code>ctx</code> reference.</div></div>
</div>

</div>
</div>

---

<div class="wc" data-ext-req="" id="ext-run">
<div class="wc-head">
<span class="wc-icon">🚀</span>
<span class="wc-name">Run, Package &amp; Share</span>
<span class="wc-pill wc-pill-always">always relevant</span>
<button class="wc-check" data-ext="run" onclick="extCheck(this)" title="Mark as reviewed"></button>
</div>
<div class="wc-body">

<p>PixelPatrol discovers loaders, processors, and viewer extensions through Python entry points - which only works if your package is installed in the <em>same environment</em> as <code>pixel_patrol_base</code>. So first, make sure you're in that environment, then install this package into it:</p>

```sh
uv pip install -e .
```

<p>Then try it locally - this (re)generates the tiny dataset (if missing), processes it with the custom loader and processor, and opens the viewer with both widgets loaded:</p>

```bash
uv run python create_and_show_report.py
```

<p>Once it works, two ways to get it in front of others:</p>

<div class="wc-shots two-col" style="display:grid;grid-template-columns:1fr 1fr;gap:1rem">
  <div class="wc-shot" style="border:1px solid var(--wc-border);border-radius:8px;padding:0.9rem 1rem">
    <div style="font-weight:700;margin-bottom:0.35rem">📦 Pip package</div>
    <div style="font-size:0.85rem;line-height:1.6">Because the JS viewer plugins are bundled <em>inside</em> the Python package, a recipient just installs it - <code>pip install pixel-patrol-tomato</code> - and any interactive report opened with <code>serve_viewer(...)</code> picks up the plugins automatically. No extra arguments, no separate hosting.</div>
  </div>
  <div class="wc-shot" style="border:1px solid var(--wc-border);border-radius:8px;padding:0.9rem 1rem">
    <div style="font-weight:700;margin-bottom:0.35rem">🌐 GitHub Pages</div>
    <div style="font-size:0.85rem;line-height:1.6">No Python required on the recipient's side. A bundled GitHub Actions workflow deploys the <code>viewer/</code> folder; the manifest then lives at a public URL you can pass straight to the hosted viewer:<br><code>?extension=https://&lt;org&gt;.github.io/&lt;repo&gt;/extension.json</code> (repeat <code>&amp;extension=</code> to chain several).</div>
  </div>
</div>

<div class="wc-flags">
<div class="wc-flag wc-flag-blue"><span class="fi">🌱</span><div><strong>Ready to grow your own?</strong> Clone <a href="https://github.com/ida-mdc/pixel-patrol-example-extension">pixel-patrol-example-extension</a>, decide which piece(s) you actually need (see the questions at the top of this page), update the <code>pyproject.toml</code> metadata, and replace the example identifiers with your own - one piece at a time. The protocols will tell you exactly what's still missing as you go, and nothing stops you from running an unfinished extension while you build it out.</div></div>
</div>

</div>
</div>

---

<script>
/* ── Setup toggle (mirrors the Exploring the Report tutorial) ── */
const extState = { loader: null, processor: null, viewer: null };

function extSetup(btn) {
  const key = btn.dataset.key;
  const val = btn.dataset.val;
  extState[key] = val;
  document.querySelectorAll('.wc-setup-btn[data-key="' + key + '"]').forEach(b => {
    b.classList.toggle('sel', b.dataset.val === val);
  });
  extApply();
}

function extApply() {
  document.querySelectorAll('.wc[data-ext-req]').forEach(card => {
    const req = card.dataset.extReq;
    card.classList.toggle('wc-unavailable', !!req && extState[req] === 'no');
  });
}

/* ── Progress tracker ─────────────────────────────────────── */
const EXT_TOTAL = 5;
const EXT_KEY   = 'pp-extension-progress';

function extCheck(btn) {
  const id = btn.dataset.ext;
  const on = btn.classList.toggle('checked');
  btn.textContent = on ? '✓' : '';
  const saved = JSON.parse(localStorage.getItem(EXT_KEY) || '{}');
  saved[id] = on;
  localStorage.setItem(EXT_KEY, JSON.stringify(saved));
  extUpdateProgress();
}

function extUpdateProgress() {
  const saved = JSON.parse(localStorage.getItem(EXT_KEY) || '{}');
  const done  = Object.values(saved).filter(Boolean).length;
  const pct   = Math.round(done / EXT_TOTAL * 100);
  const fill  = document.getElementById('ext-prog-fill');
  const label = document.getElementById('ext-prog-label');
  if (fill)  fill.style.width  = pct + '%';
  if (label) label.textContent = done + ' / ' + EXT_TOTAL + ' pieces reviewed';
}

function extInit() {
  const saved = JSON.parse(localStorage.getItem(EXT_KEY) || '{}');
  document.querySelectorAll('.wc-check').forEach(btn => {
    if (saved[btn.dataset.ext]) {
      btn.classList.add('checked');
      btn.textContent = '✓';
    }
  });
  extUpdateProgress();
}

document.addEventListener('DOMContentLoaded', extInit);
</script>
