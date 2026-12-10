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
  <p style="font-size:0.82rem;margin:0 0 0.7rem;opacity:0.8">Answer below to dim out pieces you don't need.</p>
  <div class="wc-setup-row">
    <span class="wc-setup-q">Custom file format (loader)?</span>
    <span class="wc-setup-btns">
      <button class="wc-setup-btn" data-key="loader" data-val="yes" onclick="extSetup(this)">Yes</button>
      <button class="wc-setup-btn" data-key="loader" data-val="no"  onclick="extSetup(this)">No</button>
    </span>
  </div>
  <div class="wc-setup-row">
    <span class="wc-setup-q">Custom metrics on image data (processor)?</span>
    <span class="wc-setup-btns">
      <button class="wc-setup-btn" data-key="processor" data-val="yes" onclick="extSetup(this)">Yes</button>
      <button class="wc-setup-btn" data-key="processor" data-val="no"  onclick="extSetup(this)">No</button>
    </span>
  </div>
  <div class="wc-setup-row">
    <span class="wc-setup-q">Custom viewer chart (viewer plugin)?</span>
    <span class="wc-setup-btns">
      <button class="wc-setup-btn" data-key="viewer" data-val="yes" onclick="extSetup(this)">Yes</button>
      <button class="wc-setup-btn" data-key="viewer" data-val="no"  onclick="extSetup(this)">No</button>
    </span>
  </div>
</div>

---

<div class="wc" data-ext-req="" id="ext-anatomy">
<div class="wc-head">
<span class="wc-icon">📦</span>
<span class="wc-name">Anatomy of an Extension</span>
<span class="wc-pill wc-pill-always">always relevant</span>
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
</div>
<div class="wc-body">

<p>Implement <code>PixelPatrolLoader</code> to read a new file format or extract custom metadata (see the <a href="https://github.com/ida-mdc/pixel-patrol-example-extension#the-loader" target="_blank">example README</a> for the full protocol table).</p>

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
</div>
<div class="wc-body">

<p>Implement <code>PixelPatrolProcessor</code> to compute new columns from loaded image records (see the <a href="https://github.com/ida-mdc/pixel-patrol-example-extension#the-processor" target="_blank">example README</a> for the full protocol table).</p>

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
<div class="wc-flag wc-flag-blue"><span class="fi">💡</span><div>Need outputs from another processor? Set <code>REQUIRED_PROCESSORS = ("raster-basic",)</code> (<code>LEAF</code> only) and read them from <code>record.features</code>.</div></div>
</div>

</div>
</div>

---

<div class="wc" data-ext-req="viewer" id="ext-viewer">
<div class="wc-head">
<span class="wc-icon">📊</span>
<span class="wc-name">The Viewer Plugin</span>
</div>
<div class="wc-body">

<p>A viewer plugin is a JS ES module that queries the DuckDB table <code>pp_data</code> and draws a custom widget in the browser (see the <a href="https://github.com/ida-mdc/pixel-patrol-example-extension#ctx-reference" target="_blank">example README</a> for the full <code>ctx</code> reference):</p>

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

<p>The example ships two widgets. Here's a trimmed view of <code>plugin_tomato_pixel_count.js</code> — it aggregates in SQL and uses <code>ctx.plot.groupedBarTraces()</code> so it adapts to the active group &amp; palette:</p>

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
</div>
<div class="wc-body">

<p>Install into the same environment as <code>pixel_patrol_base</code> so entry points are discovered, then run the example:</p>

```sh
uv pip install -e .
uv run python create_and_show_report.py
```

<p>Two ways to share your extension:</p>

<div class="wc-shots two-col" style="display:grid;grid-template-columns:1fr 1fr;gap:1rem">
  <div class="wc-shot" style="border:1px solid var(--wc-border);border-radius:8px;padding:0.9rem 1rem">
    <div style="font-weight:700;margin-bottom:0.35rem">📦 Pip package</div>
    <div style="font-size:0.85rem;line-height:1.6">Users run <code>pip install pixel-patrol-tomato</code> and <code>serve_viewer(...)</code> discovers the bundled viewer plugins automatically.</div>
  </div>
  <div class="wc-shot" style="border:1px solid var(--wc-border);border-radius:8px;padding:0.9rem 1rem">
    <div style="font-weight:700;margin-bottom:0.35rem">🌐 GitHub Pages</div>
    <div style="font-size:0.85rem;line-height:1.6">Deploy <code>viewer/</code> statically and pass the manifest URL to the hosted viewer:<br><code>?extension=https://&lt;org&gt;.github.io/&lt;repo&gt;/extension.json</code></div>
  </div>
</div>

</div>
</div>

---

<script>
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
</script>
