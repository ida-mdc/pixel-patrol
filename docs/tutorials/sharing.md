# Sharing a Table

A PixelPatrol table is a single `.parquet` file containing metrics, thumbnails, and metadata. Check the [privacy policy](../privacy.md) before sharing it.

---

## Which method fits you?

<div class="wc-setup" id="sh-setup-panel">
  <div class="wc-setup-title">📤 Filter by your setup</div>
  <p style="font-size:0.82rem;margin:0 0 0.7rem;opacity:0.8">Answer below to dim out methods that don't fit.</p>
  <div class="wc-setup-row">
    <span class="wc-setup-q">Table size?</span>
    <span class="wc-setup-btns">
      <button class="wc-setup-btn" data-key="size" data-val="small" onclick="shSetup(this)">Under a few GB</button>
      <button class="wc-setup-btn" data-key="size" data-val="large" onclick="shSetup(this)">More than a few GB</button>
    </span>
  </div>
  <div class="wc-setup-row">
    <span class="wc-setup-q">Need custom widgets?</span>
    <span class="wc-setup-btns">
      <button class="wc-setup-btn" data-key="custom" data-val="yes" onclick="shSetup(this)">Yes</button>
      <button class="wc-setup-btn" data-key="custom" data-val="no"  onclick="shSetup(this)">No, built-ins only</button>
    </span>
  </div>
  <div class="wc-setup-row">
    <span class="wc-setup-q">Audience?</span>
    <span class="wc-setup-btns">
      <button class="wc-setup-btn" data-key="goal" data-val="person"  onclick="shSetup(this)">One person / small group</button>
      <button class="wc-setup-btn" data-key="goal" data-val="publish" onclick="shSetup(this)">Publishing publicly</button>
    </span>
  </div>
</div>

---

<div class="wc" id="sh-dragdrop">
<div class="wc-head">
<span class="wc-icon">🖱️</span>
<span class="wc-name">Drag &amp; drop into the hosted viewer</span>
</div>
<div class="wc-body">

<p>Send your collaborator the <code>.parquet</code> file and point them to <strong><a href="https://pixelpatrol.app/viewer/" target="_blank">pixelpatrol.app/viewer/</a></strong>. Everything runs locally in their browser — nothing is uploaded and nothing needs to be installed.</p>

<div class="wc-flags">
<div class="wc-flag wc-flag-yellow"><span class="fi">⚠️</span><div><strong>Size &amp; widget limits:</strong> browser WASM caps out at a few GB (use <code>pixel-patrol view</code> for larger files) and only includes built-in widgets.</div></div>
<div class="wc-flag wc-flag-blue"><span class="fi">💡</span><div><strong>Best for:</strong> quick sharing with someone who doesn't have PixelPatrol installed.</div></div>
</div>

</div>
</div>

---

<div class="wc" id="sh-view">
<div class="wc-head">
<span class="wc-icon">💻</span>
<span class="wc-name">Run <code>pixel-patrol view</code> locally</span>
</div>
<div class="wc-body">

<p>If your collaborator has PixelPatrol installed (<a href="../installation/">installation tutorial</a>), they can open any <code>.parquet</code> file with native DuckDB — no browser memory limit:</p>

```bash
pixel-patrol view results.parquet
```

<div class="wc-flags">
<div class="wc-flag wc-flag-green"><span class="fi">✅</span><div><strong>Recommended for files over a few GB.</strong></div></div>
<div class="wc-flag wc-flag-blue"><span class="fi">💡</span><div><strong>Custom widgets:</strong> works if your collaborator also installs your extension package.</div></div>
</div>

</div>
</div>

---

<div class="wc" id="sh-html">
<div class="wc-head">
<span class="wc-icon">📄</span>
<span class="wc-name">Build a self-contained HTML viewer</span>
</div>
<div class="wc-body">

<p>Bundle the viewer (including any installed extensions) into a single HTML file:</p>

```bash
pixel-patrol build-viewer-html -o viewer.html            # ~7 MB (DuckDB WASM loads from CDN)
pixel-patrol build-viewer-html -o viewer.html --offline  # ~50 MB+ (fully offline)
```

<p>Send both <code>viewer.html</code> and <code>results.parquet</code>. They open <code>viewer.html</code> in any browser and pick the parquet file.</p>

<div class="wc-flags">
<div class="wc-flag wc-flag-blue"><span class="fi">💡</span><div><strong>Best for:</strong> sharing by email, drive, or USB with custom widgets included.</div></div>
</div>

</div>
</div>

---

<div class="wc" id="sh-static">
<div class="wc-head">
<span class="wc-icon">🌐</span>
<span class="wc-name">Host on a static server</span>
</div>
<div class="wc-body">

<p>Deploy a static viewer site (GitHub Pages, institutional server, S3) with any installed extensions bundled in:</p>

```bash
# 1. Build the viewer site (writes site/viewer/)
pixel-patrol build-viewer-html -o site/

# 2. Place your parquet alongside it (or host at any public URL)
cp results.parquet site/viewer/
```

<p>Then link directly via <code>?data=</code>:</p>

```
https://your-host.com/site/viewer/?data=https://your-host.com/site/viewer/results.parquet
```

<div class="wc-flags">
<div class="wc-flag wc-flag-blue"><span class="fi">💡</span><div><strong>No custom widgets?</strong> Skip hosting and link straight to the hosted viewer: <code>https://pixelpatrol.app/viewer/?data=https://your-server.com/results.parquet</code>.</div></div>
<div class="wc-flag wc-flag-blue"><span class="fi">💡</span><div><strong>Best for:</strong> papers, project pages, or public dashboards.</div></div>
</div>

</div>
</div>

---

## Tips before sharing

- **Share a filtered subset:** filter in the viewer sidebar, then click **Save as Parquet** (re-openable in the viewer) or **Save as CSV**.
- **Label your report:** pass `--name` and `--description` to `pixel-patrol process` so recipients see context at the top of the viewer.

---

<script>
const shState = { size: null, custom: null, goal: null };

function shSetup(btn) {
  const key = btn.dataset.key;
  const val = btn.dataset.val;
  shState[key] = val;
  document.querySelectorAll('.wc-setup-btn[data-key="' + key + '"]').forEach(b => {
    b.classList.toggle('sel', b.dataset.val === val);
  });
  shApply();
}

function shApply() {
  const dim = (id, unavailable) => {
    const card = document.getElementById(id);
    if (card) card.classList.toggle('wc-unavailable', unavailable);
  };
  dim('sh-dragdrop', shState.size === 'large' || shState.custom === 'yes' || shState.goal === 'publish');
  dim('sh-view',     shState.goal === 'publish');
  dim('sh-html',     shState.size === 'large' || shState.goal === 'publish');
  dim('sh-static',   shState.goal === 'person');
}
</script>
