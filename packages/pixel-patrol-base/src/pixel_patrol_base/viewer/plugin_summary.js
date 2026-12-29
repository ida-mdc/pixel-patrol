import { MIXED_GROUP_WARNING } from './shared.js';

export default {
  id: 'summary',
  required_inputs: ['size_bytes', 'file_extension'],
  inputs: ['path'],
  label: 'File Data Summary',
  group: 'Summary',
  pinned: true,
  info: 'High-level overview of the dataset: total number of files and images, total size, ' +
    'file extensions, and (when grouped) a per-group breakdown.',

  requiresData: (ctx) => !ctx.singleImage,   // totals over one file say nothing; the image information widget replaces them

  requires(schema) {
    return schema.allCols.includes('size_bytes') &&
           schema.allCols.includes('file_extension');
  },

  async overviewMessage(ctx) {
    try {
      const [row = {}] = await ctx.queryRows(`
        SELECT ${TOTALS} FROM ${ctx.sql.perFile(ctx.where)}
      `);
      const fileCount  = Number(row.file_count ?? 0);
      const imageCount = Number(row.image_count ?? 0);

      let text = `Pixel Patrol scanned <strong>${fileCount.toLocaleString()} file${fileCount === 1 ? '' : 's'}</strong>`;
      if (imageCount > 0 && imageCount !== fileCount) {
        text += ` containing <strong>${imageCount.toLocaleString()} image${imageCount === 1 ? '' : 's'}</strong> in total.`;
      } else {
        text += ` - one image per file.`;
      }
      return text;
    } catch { return null; }
  },

  async render(container, ctx) {
    try {
      const [rows, totals] = await fetchSummary(ctx);
      if (!rows.length) {
        container.innerHTML = '<div class="no-data">No data available after filtering.</div>';
        return;
      }
      const summary = summarize(ctx, rows, totals);

      // In overview mode the summary is a bare header; the uneven-group warning
      // is surfaced in the File Metadata tile instead.
      if (summary.nGroups > 1 && !ctx.state.overviewMode && !ctx.withinFileGroupVariation) prependUnevenGroupWarning(container, ctx, rows);
      renderKpis(container, ctx, summary);
      renderMetaLines(container, ctx, summary);
      if (ctx.withinFileGroupVariation && summary.nGroups > 1) {
        ctx.plot.prependWarning(container, { level: 'yellow', html: MIXED_GROUP_WARNING });
        container.appendChild(container.firstChild); // move from top to after KPI/meta lines
      }
      if (summary.nGroups > 1) {
        const mixed = ctx.withinFileGroupVariation;
        const imageCounts = (mixed && summary.hasContainerFiles)
          ? await fetchImageCountsPerGroup(ctx)
          : null;
        renderGroupTable(container, ctx, rows, summary, { mixed, imageCounts });
      }
    } catch {
      container.innerHTML = '<div class="no-data">Failed to load data.</div>';
    }
  },
};

const TOTALS = `COUNT(*) AS file_count, SUM(__n_images__) AS image_count,
                SUM("size_bytes") AS total_bytes`;

// Per-group totals, plus the same totals dataset-wide for the headline numbers.
function fetchSummary(ctx) {
  const src = ctx.sql.perFile(ctx.where);
  return Promise.all([
    ctx.queryRows(`
      SELECT ${ctx.sql.groupCol()} AS __group__, ${TOTALS},
             LIST(DISTINCT "file_extension") AS file_types
      FROM ${src} GROUP BY 1 ORDER BY 1
    `),
    ctx.queryRows(`SELECT ${TOTALS} FROM ${src}`),
  ]);
}

// Image count per group queried directly from pp_data (accurate even for mixed-group files).
async function fetchImageCountsPerGroup(ctx) {
  const rows = await ctx.queryRows(
    `SELECT ${ctx.sql.groupCol()} AS g, COUNT(*) AS n FROM pp_data ${ctx.where} GROUP BY 1`
  );
  return Object.fromEntries(rows.map(r => [String(r.g), Number(r.n)]));
}

// Derive the headline numbers and labels the view needs.
function summarize(ctx, rows, [totals = {}]) {
  const extensions = new Set();
  for (const r of rows) for (const ext of (r.file_types ?? [])) if (ext) extensions.add(ext);

  const groupCol            = ctx.state.groupCol ?? 'group';
  const isImportedPathShort = groupCol === 'imported_path_short';
  const totalFiles          = Number(totals.file_count ?? 0);
  const totalImages         = Number(totals.image_count ?? 0);

  return {
    nGroups:       rows.length,
    extensions,
    totalFiles,
    totalImages,
    totalBytes:    Number(totals.total_bytes ?? 0),
    hasContainerFiles: totalImages > totalFiles,
    isImportedPathShort,
    groupColLabel: isImportedPathShort ? groupCol : ctx.plot.niceName(groupCol),
  };
}

// Yellow banner when the largest group has ≥1.5× the files of the smallest.
function prependUnevenGroupWarning(container, ctx, rows) {
  const biggest  = rows.reduce((a, b) => Number(a.file_count) >= Number(b.file_count) ? a : b);
  const smallest = rows.reduce((a, b) => Number(a.file_count) <= Number(b.file_count) ? a : b);
  if (Number(biggest.file_count) / Number(smallest.file_count) < 1.5) return;
  const { escapeHtml } = ctx.plot;
  ctx.plot.prependWarning(container, {
    level: 'yellow',
    html: `Group sizes differ a fair bit: <code>${escapeHtml(ctx.groupLabel(String(biggest.__group__)))}</code> ` +
      `has ${Number(biggest.file_count).toLocaleString()} files, while ` +
      `<code>${escapeHtml(ctx.groupLabel(String(smallest.__group__)))}</code> has ` +
      `${Number(smallest.file_count).toLocaleString()}. That's not necessarily an issue, but uneven group ` +
      `sizes can affect statistics and significance tests - worth a quick check that it's what you expect.`,
  });
}

// The Files / Images / Total Size / Extensions tiles.
function renderKpis(container, ctx, s) {
  const { escapeHtml, formatBytes } = ctx.plot;
  const kpis = [{ label: 'Files', value: s.totalFiles.toLocaleString() }];
  // Show the image count alongside the file count whenever the two differ
  // (e.g. multi-image stacks/series); when it's one-image-per-file the extra
  // tile would just repeat the file count, so it's omitted.
  if (s.totalImages > 0 && s.totalImages !== s.totalFiles) {
    kpis.push({ label: 'Images', value: s.totalImages.toLocaleString() });
  }
  kpis.push({ label: 'Total Size', value: formatBytes(s.totalBytes) });
  kpis.push({ label: 'File Extensions', value: formatFileTypes(s.extensions) });

  const kpiRow = document.createElement('div');
  kpiRow.className = 'kpi-row';
  kpiRow.innerHTML = kpis.map(k => `
    <div class="kpi-tile">
      <div class="kpi-value">${escapeHtml(k.value)}</div>
      <div class="kpi-label">${escapeHtml(k.label)}</div>
    </div>
  `).join('');
  container.appendChild(kpiRow);
}

// "Grouped by:" context line below the tiles.
function renderMetaLines(container, ctx, s) {
  const { escapeHtml } = ctx.plot;
  if (s.nGroups > 1) {
    const div = document.createElement('div');
    div.className = 'summary-meta-line';
    div.innerHTML = `<strong>Grouped by:</strong> <code>${escapeHtml(s.groupColLabel)}</code>` +
      (s.isImportedPathShort
        ? ' &mdash; the import folder each file came from, relative to the base directory'
        : '');
    container.appendChild(div);
  }
}

// Per-group breakdown table with inline bar cells for file count, images, and size.
// When mixed=true (files span multiple groups), Files and Size columns are hidden.
// imageCounts, if provided, overrides the per-row image_count with accurate pp_data counts.
function renderGroupTable(container, ctx, rows, s, { mixed = false, imageCounts = null } = {}) {
  const { escapeHtml, formatBytes } = ctx.plot;
  const showExtCol    = s.extensions.size > 1;
  const showImages    = s.hasContainerFiles;
  const showFilesSize = !mixed;
  const getImageCount = r => imageCounts ? (imageCounts[String(r.__group__)] ?? 0) : Number(r.image_count ?? 0);

  const maxFileCount  = showFilesSize ? Math.max(...rows.map(r => Number(r.file_count))) : 0;
  const maxBytes      = showFilesSize ? Math.max(...rows.map(r => Number(r.total_bytes ?? 0))) : 0;
  const maxImageCount = showImages    ? Math.max(...rows.map(getImageCount)) : 0;

  const table = document.createElement('table');
  table.className = 'stat-table';
  table.innerHTML = `
    <thead>
      <tr>
        <th>${escapeHtml(s.groupColLabel)}</th>
        ${showFilesSize ? '<th>Files</th>' : ''}
        ${showImages    ? '<th>Images</th>' : ''}
        ${showFilesSize ? '<th>Size</th>' : ''}
        ${showExtCol    ? '<th>File Extension</th>' : ''}
      </tr>
    </thead>
    <tbody>
      ${rows.map(r => {
        const color      = ctx.color.group(String(r.__group__));
        const fileCount  = Number(r.file_count);
        const imageCount = getImageCount(r);
        const bytes      = Number(r.total_bytes ?? 0);
        return `
        <tr>
          <td><span class="group-color-dot" style="background:${color}"></span>${escapeHtml(ctx.groupLabel(String(r.__group__)))}</td>
          ${showFilesSize ? `<td>${barCell(fileCount, maxFileCount, color, fileCount.toLocaleString())}</td>` : ''}
          ${showImages    ? `<td>${barCell(imageCount, maxImageCount, color, imageCount.toLocaleString())}</td>` : ''}
          ${showFilesSize ? `<td>${barCell(bytes, maxBytes, color, formatBytes(bytes))}</td>` : ''}
          ${showExtCol    ? `<td>${escapeHtml(formatFileTypes(r.file_types))}</td>` : ''}
        </tr>
      `;
      }).join('')}
    </tbody>
  `;
  container.appendChild(table);
}


function barCell(value, maxValue, color, label) {
  const pct = maxValue > 0 ? Math.max(0, Math.min(100, (value / maxValue) * 100)) : 0;
  return `<div class="bar-cell"><div class="bar-cell-fill" style="width:${pct}%;background:${color}"></div><span class="bar-cell-value">${label}</span></div>`;
}

function formatFileTypes(val) {
  if (!val) return '-';
  if (typeof val === 'string') return val;
  let arr;
  try {
    arr = [...val].filter(Boolean);
  } catch {
    return String(val);
  }
  return arr.length ? arr.sort().join(', ') : '-';
}
