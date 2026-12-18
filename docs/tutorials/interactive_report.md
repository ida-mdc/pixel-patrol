# Exploring the Interactive Report

Open your report alongside this page, or follow along with the <a href="https://pixelpatrol.app/viewer/?data=../example.parquet&group=imported_path_short" target="_blank">example report</a> (BBBC006 cell focus series: 4 focus conditions as multi-channel `.ome.tif` stacks).

- **Overview vs. Full view:** opens as a tile grid (click any tile to expand); switch to **Full** in the top right to see every widget at once. Each widget's **ⓘ** button explains what it shows.
- **Constant properties collapse into a table** instead of showing a flat chart.
- **Sidebar controls** (grouping, filtering, dimension sliders) update every widget live.

<div class="wc-legend">
  <div><span class="wc-pill wc-pill-always">always shown</span> &nbsp;visible in every report</div>
  <div><span class="wc-pill wc-pill-loader">needs loader</span> &nbsp;requires an image loader</div>
  <div><span class="wc-pill wc-pill-dim">multidim only</span> &nbsp;requires Z/T/C/S with &gt;1 slice</div>
</div>

<div class="wc-legend">
  <div><span class="wc-scope">📄 per file</span> &nbsp;one file</div>
  <div><span class="wc-scope">🖼️ per image</span> &nbsp;one image</div>
  <div><span class="wc-scope">🧩 per slice</span> &nbsp;one slice (Z/T/C/S)</div>
  <div><span class="wc-scope">🖼️/🧩</span> &nbsp;switchable via <strong>Slice by</strong></div>
</div>

---

## Opening a report

```bash
pixel-patrol view results.parquet
```

Or drag a `.parquet` file into [pixelpatrol.app/viewer/](https://pixelpatrol.app/viewer/) (small/medium files up to a few GB). See [CLI reference](../cli.md#pixel-patrol-view) for launch flags like `--group-by`, `--filter-*`, `--dim`, and `--significance`.

---

## Widget walkthrough

<div class="wc-setup" id="wc-setup-panel">
  <div class="wc-setup-title">⚙ What's in your table?</div>
  <p style="font-size:0.82rem;margin:0 0 0.7rem;opacity:0.8">Answer below to dim out widgets that don't apply to your data.</p>
  <div class="wc-setup-row">
    <span class="wc-setup-q">Processed with an image loader?</span>
    <span class="wc-setup-btns">
      <button class="wc-setup-btn" data-key="loader" data-val="yes" onclick="wcSetup(this)">Yes</button>
      <button class="wc-setup-btn" data-key="loader" data-val="no"  onclick="wcSetup(this)">No</button>
    </span>
  </div>
  <div class="wc-setup-row">
    <span class="wc-setup-q">Multidimensional images (Z, T, C, or S)?</span>
    <span class="wc-setup-btns">
      <button class="wc-setup-btn" data-key="dim" data-val="yes" onclick="wcSetup(this)">Yes</button>
      <button class="wc-setup-btn" data-key="dim" data-val="no"  onclick="wcSetup(this)">No</button>
    </span>
  </div>
</div>

---

<div class="wc" data-wc-req="" id="wc-summary">
<div class="wc-head">
<span class="wc-icon">📋</span>
<span class="wc-name">File Data Summary</span>
<span class="wc-scope" title="One datapoint = one file">📄 per file</span>
<span class="wc-pill wc-pill-always">always shown</span>
</div>
<div class="wc-body">

<p>Dataset-wide totals (files, images, disk size, extensions) and a per-group breakdown table.</p>

<div class="wc-shots">
  <div class="wc-shot">
    <img src="../../assets/screenshots/summary.png" alt="File Data Summary">
    <figcaption>Groups have 2, 2, 3, and 6 files, and <code>near_focus</code> is much larger on disk — uneven group sizes caught immediately.</figcaption>
  </div>
</div>

<div class="wc-flags">
<div class="wc-flag wc-flag-red"><span class="fi">🚩</span><div>Uneven group sizes can skew statistics and significance tests.</div></div>
<div class="wc-flag wc-flag-yellow"><span class="fi">⚠️</span><div>Same file count but very different disk sizes usually means mismatched dimensions, dtype, or compression.</div></div>
</div>

</div>
</div>

---

<div class="wc" data-wc-req="" id="wc-image-table">
<div class="wc-head">
<span class="wc-icon">📋</span>
<span class="wc-name">Image Table</span>
<span class="wc-scope" title="One row = one image">🖼️ per image</span>
<span class="wc-pill wc-pill-always">always shown</span>
</div>
<div class="wc-body">

<p>Sortable, searchable table with one row per image (excludes binary/array columns). Sort by any metric to inspect the exact numbers behind outliers.</p>

</div>
</div>

---

<div class="wc" data-wc-req="" id="wc-file-stats">
<div class="wc-head">
<span class="wc-icon">📁</span>
<span class="wc-name">File Statistics</span>
<span class="wc-scope" title="One datapoint = one file">📄 per file</span>
<span class="wc-pill wc-pill-always">always shown</span>
</div>
<div class="wc-body">

<p>File count and disk size by extension, size distribution, and modification timeline (filesystem metadata only).</p>

<div class="wc-shots">
  <div class="wc-shot">
    <img src="../../assets/screenshots/file_stats.png" alt="File Statistics">
    <figcaption>Yellow banner flags uneven group counts (&gt;1.5×). All files are <code>.ome.tif</code>, so extension collapses into the shared-properties table.</figcaption>
  </div>
</div>

<div class="wc-flags">
<div class="wc-flag wc-flag-red"><span class="fi">🚩</span><div><strong>Mixed extensions across conditions</strong> can indicate duplicate exports or mixed formats.</div></div>
<div class="wc-flag wc-flag-yellow"><span class="fi">⚠️</span><div><strong>Spread-out modification dates</strong> across groups may point to batch effects.</div></div>
</div>

</div>
</div>

---

<div class="wc" data-wc-req="" id="wc-sunburst">
<div class="wc-head">
<span class="wc-icon">🌀</span>
<span class="wc-name">File Structure Sunburst</span>
<span class="wc-scope" title="One segment = one file">📄 per file</span>
<span class="wc-pill wc-pill-always">always shown</span>
</div>
<div class="wc-body">

<p>Folder hierarchy sized by <strong>file count</strong> or <strong>total size</strong>. Click a segment to zoom in; click the center to zoom out.</p>

<div class="wc-shots">
  <div class="wc-shot">
    <img src="../../assets/screenshots/burst.png" alt="File Structure Sunburst">
    <figcaption>The 4 conditions sit on the inner ring with their stacks on the outer ring.</figcaption>
  </div>
</div>

</div>
</div>

---

<div class="wc" data-wc-req="loader" id="wc-metadata">
<div class="wc-head">
<span class="wc-icon">🧬</span>
<span class="wc-name">Metadata</span>
<span class="wc-scope" title="One datapoint = one image">🖼️ per image</span>
<span class="wc-pill wc-pill-loader">needs loader</span>
</div>
<div class="wc-body">

<p>Distributions of <code>dtype</code> and <code>dim_order</code> across groups, plus a table of shared properties (<code>ndim</code>, pixel sizes, etc.).</p>

<div class="wc-flags">
<div class="wc-flag wc-flag-red"><span class="fi">🚩</span><div><strong>Mixed <code>dtype</code>, <code>dim_order</code>, or <code>ndim</code>:</strong> e.g. <code>uint8</code> [0–255] vs <code>uint16</code> [0–65535] are not directly comparable.</div></div>
</div>

</div>
</div>

---

<div class="wc" data-wc-req="loader" id="wc-dim-size">
<div class="wc-head">
<span class="wc-icon">📐</span>
<span class="wc-name">Dimensionality</span>
<span class="wc-scope" title="One point = one image">🖼️ per image</span>
<span class="wc-pill wc-pill-loader">needs loader</span>
</div>
<div class="wc-body">

<p>X/Y scatter plot plus strip plots for non-spatial axes (Z, T, C, S).</p>

<div class="wc-shots small">
  <div class="wc-shot">
    <img src="../../assets/screenshots/z_size.png" alt="Z size distribution">
    <figcaption>X and Y are constant (696×520), but Z varies between 5 and 8 planes across stacks.</figcaption>
  </div>
</div>

<div class="wc-flags">
<div class="wc-flag wc-flag-red"><span class="fi">🚩</span><div><strong>Multiple X/Y clusters or single outliers</strong> often mean mixed instruments, different crop/binning settings, or stray preview images.</div></div>
</div>

</div>
</div>

---

<div class="wc" data-wc-req="loader" id="wc-mosaic">
<div class="wc-head">
<span class="wc-icon">🖼️</span>
<span class="wc-name">Image Thumbnails</span>
<span class="wc-scope" title="One thumbnail = one image">🖼️ per image</span>
<span class="wc-pill wc-pill-loader">needs loader</span>
</div>
<div class="wc-body">

<p>One normalized thumbnail per image (border color = group), sortable by any metric so you can visually verify statistical outliers.</p>

<div class="wc-shots">
  <div class="wc-shot">
    <img src="../../assets/screenshots/mos.png" alt="Image Thumbnails">
    <figcaption>Sort by <code>laplacian_variance</code> ascending to surface blurry/out-of-focus images first.</figcaption>
  </div>
</div>

<div class="wc-flags">
<div class="wc-flag wc-flag-blue"><span class="fi">💡</span><div>Sort by <code>laplacian_variance</code> ↑ for blur, <code>bright_clipping_fraction</code> ↓ for saturation, or <code>dark_clipping_fraction</code> ↓ for dark/empty frames.</div></div>
</div>

</div>
</div>

---

<div class="wc" data-wc-req="loader" id="wc-violin-basic">
<div class="wc-head">
<span class="wc-icon">📈</span>
<span class="wc-name">Pixel Value Statistics</span>
<span class="wc-scope" title="Switch with the Slice by toggle">🖼️/🧩 per image / slice</span>
<span class="wc-pill wc-pill-loader">needs loader</span>
</div>
<div class="wc-body">

<p>Violin/box plots for <code>mean_intensity</code>, <code>std_intensity</code>, <code>min_intensity</code>, and <code>max_intensity</code>. Use <strong>Slice by</strong> toggles to split per slice.</p>

<div class="wc-shots">
  <div class="wc-shot">
    <img src="../../assets/screenshots/max_intensity.png" alt="Max Intensity violin">
    <figcaption>Most images peak at 4095 (12-bit ceiling) despite being stored as <code>uint16</code> (max 65535).</figcaption>
  </div>
</div>

<div class="wc-flags">
<div class="wc-flag wc-flag-red"><span class="fi">🚩</span><div><strong><code>max_intensity</code> pinned at 255 or 65535:</strong> possible sensor saturation — confirm in Histograms and Thumbnails.</div></div>
<div class="wc-flag wc-flag-yellow"><span class="fi">⚠️</span><div><strong>Wide <code>mean_intensity</code> spread within one group:</strong> inconsistent illumination or staining.</div></div>
</div>

</div>
</div>

---

<div class="wc" data-wc-req="loader" id="wc-histogram">
<div class="wc-head">
<span class="wc-icon">📊</span>
<span class="wc-name">Pixel Value Histograms</span>
<span class="wc-scope" title="One histogram = one image, then averaged per group">🖼️ per image</span>
<span class="wc-pill wc-pill-loader">needs loader</span>
</div>
<div class="wc-body">

<p>Area-normalized 256-bin intensity histograms averaged per group. Integer and float images get separate plots; integer plots can toggle to a dtype-normalized range to compare across bit depths.</p>

<div class="wc-shots">
  <div class="wc-shot">
    <img src="../../assets/screenshots/hist.png" alt="Intensity histograms">
    <figcaption>Background peak sits around ~130 (camera offset) and signal caps at 4095 (12-bit data in <code>uint16</code>).</figcaption>
  </div>
</div>

<div class="wc-flags">
<div class="wc-flag wc-flag-yellow"><span class="fi">⚠️</span><div><strong>Shifted distributions or ceiling spikes:</strong> check for exposure changes, clipping, or acquisition drift between groups.</div></div>
</div>

</div>
</div>

---

<div class="wc" data-wc-req="loader" id="wc-violin-quality">
<div class="wc-head">
<span class="wc-icon">🎯</span>
<span class="wc-name">Image Quality Metrics</span>
<span class="wc-scope" title="Switch with the Slice by toggle">🖼️/🧩 per image / slice</span>
<span class="wc-pill wc-pill-loader">needs loader</span>
</div>
<div class="wc-body">

<p>Four whole-image quality metrics (see <a href="../../schema/">Table Schema</a> for exact definitions). <strong>Only compare images at the same magnification/pixel size</strong> for sharpness metrics.</p>

<ul style="font-size:0.9rem;line-height:1.6">
<li><strong>Laplacian variance:</strong> high-frequency content — drops with blur, rises with sharpness or noise (inflated by clipping).</li>
<li><strong>Spectral slope:</strong> power-spectrum slope (typically −2 to −4) — more negative = blurrier, closer to 0 = noisier (NaN below 32×32 px).</li>
<li><strong>Dark clipping fraction:</strong> share of pixels at dtype minimum (e.g. 0 for unsigned int) — flags dark background, underexposure, or nodata.</li>
<li><strong>Bright clipping fraction:</strong> share of pixels at dtype maximum (e.g. 255 / 65535) — flags sensor saturation. Sub-dtype ceilings (like 12-bit 4095 in <code>uint16</code>) trigger a separate warning.</li>
</ul>

</div>
</div>

---

<div class="wc" data-wc-req="dim" id="wc-stats-basic">
<div class="wc-head">
<span class="wc-icon">📉</span>
<span class="wc-name">Basic Statistics Across Dimensions</span>
<span class="wc-scope" title="One point = one dimension slice, averaged across images">🧩 per slice</span>
<span class="wc-pill wc-pill-dim">multidim only</span>
</div>
<div class="wc-body">

<p>How <code>mean</code>, <code>std</code>, <code>min</code>, and <code>max</code> vary along non-spatial axes (Z, T, C, S). The dashed line shows the % of images that have each slice index.</p>

<div class="wc-shots compact">
  <div class="wc-shot">
    <img src="../../assets/screenshots/stats_per_dim.png" alt="Max and mean intensity across C and Z slices">
    <figcaption>Channel 1 is brighter than channel 0; the dashed line drops after Z=5 because stack depths vary from 5 to 8.</figcaption>
  </div>
</div>

<div class="wc-flags">
<div class="wc-flag wc-flag-red"><span class="fi">🚩</span><div><strong><code>mean_intensity</code> falling over T:</strong> photobleaching. <strong><code>std_intensity</code> rising over T:</strong> growing noise or drift.</div></div>
<div class="wc-flag wc-flag-yellow"><span class="fi">⚠️</span><div><strong>Dashed line dropping below 100%:</strong> images in that group don't all have the same number of slices.</div></div>
</div>

</div>
</div>

---

<div class="wc" data-wc-req="loader,dim" id="wc-stats-quality">
<div class="wc-head">
<span class="wc-icon">🎨</span>
<span class="wc-name">Quality Metrics Across Dimensions</span>
<span class="wc-scope" title="One point = one dimension slice, averaged across images">🧩 per slice</span>
<span class="wc-pill wc-pill-loader">needs loader</span>
<span class="wc-pill wc-pill-dim" style="margin-left:4px">multidim only</span>
</div>
<div class="wc-body">

<p>How quality metrics change across Z, T, C, or S — great for spotting focus planes across Z or channel-specific clipping.</p>

<div class="wc-shots compact">
  <div class="wc-shot">
    <img src="../../assets/screenshots/lap_per_dim.png" alt="Laplacian variance across C and Z slices">
    <figcaption><code>near_focus</code> (green) peaks sharply at Z=6 (in-focus plane), while out-of-focus groups stay flat.</figcaption>
  </div>
</div>

<div class="wc-flags">
<div class="wc-flag wc-flag-blue"><span class="fi">💡</span><div>Find the sharpest Z plane here, then pin that Z in the sidebar dimension selector to compare conditions in focus.</div></div>
</div>

</div>
</div>

---

<div class="wc" data-wc-req="" id="wc-custom-plot">
<div class="wc-head">
<span class="wc-icon">🧪</span>
<span class="wc-name">Custom Plot</span>
<span class="wc-scope" title="Depends on the columns and Slice by toggle you pick">📄/🖼️/🧩 varies</span>
<span class="wc-pill wc-pill-always">always shown</span>
</div>
<div class="wc-body">

<p>Pick any X and Y columns (or <code>(count)</code>) and PixelPatrol chooses scatter, violin/bar, count bar, or heatmap automatically. Supports custom <strong>Color by</strong>, <strong>Slice by</strong>, multiple plots (<strong>＋ Add plot</strong>), and <strong>↓ Export plugin</strong> to save a plot as a reusable viewer plugin.</p>

</div>
</div>

---

## Working with the sidebar

- **Group by:** split and color all plots by a column with 2–12 distinct values (defaults to `imported_path_short` when `-p` paths were used).
- **Filter:** restrict all widgets by column + operator + value (e.g. `dtype eq uint16`, `laplacian_variance gt 500`, `file_extension not_contains .tif`).
- **Dimension selectors:** pin a Z/T/C/S slice across all widgets.
- **Show significance:** Mann-Whitney U brackets (Bonferroni corrected) on violin plots.
- **Save:** export the current (filtered) view as **Parquet** (re-openable in the viewer) or **CSV**. Check the [privacy policy](../privacy.md) before sharing.
- **Widget list:** show or hide individual widgets.

---

<script>
const wcState = { loader: null, dim: null };

function wcSetup(btn) {
  const key = btn.dataset.key;
  const val = btn.dataset.val;
  wcState[key] = val;
  document.querySelectorAll('.wc-setup-btn[data-key="' + key + '"]').forEach(b => {
    b.classList.toggle('sel', b.dataset.val === val);
  });
  wcApply();
}

function wcApply() {
  document.querySelectorAll('.wc[data-wc-req]').forEach(card => {
    const req = card.dataset.wcReq;
    let unavail = false;
    if (req.includes('loader') && wcState.loader === 'no') unavail = true;
    if (req.includes('dim')    && wcState.dim    === 'no') unavail = true;
    card.classList.toggle('wc-unavailable', unavail);
  });
}
</script>
