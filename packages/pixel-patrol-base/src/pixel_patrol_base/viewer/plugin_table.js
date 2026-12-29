const SKIP_COLS = new Set([
  'thumbnail', 'histogram_counts', 'channel_names', 'obs_level',
  'histogram_min', 'histogram_max', 'histogram_nan_count', 'file_row_number',
]);
const PAGE_SIZE   = 10;
const LARGE_TABLE = 10_000;

// Priority columns shown first; rest sorted alphabetically
const PRIORITY_COLS = ['path', 'child_id'];

// Escape a string for use inside `ILIKE '%...%' ESCAPE '\'` - quotes for SQL,
// and %/_ (LIKE wildcards) so a literal search term matches literally.
function escSql(str) {
  return String(str).replace(/'/g, "''").replace(/[\\%_]/g, c => '\\' + c);
}

function orderBy(col, dir) {
  return `ORDER BY "${col.replaceAll('"', '""')}" ${dir} ${dir === 'ASC' ? 'NULLS FIRST' : 'NULLS LAST'}`;
}

// Date/timestamp columns are formatted to readable strings in SQL, so cell
// values arrive already-formatted rather than as raw epoch numbers.
function selectList(q, cols, dateCols) {
  return cols.map(c => dateCols.has(c)
    ? `STRFTIME(${q(c)}, '%Y-%m-%d %H:%M:%S') AS ${q(c)}`
    : q(c)).join(', ');
}

export default {
  id: 'image-table',
  // One row per image showing every column except the binary / per-row ones it
  // can't render - declared as "everything minus those", straight from SKIP_COLS.
  inputs: ['*', ...[...SKIP_COLS].map(c => '!' + c)],
  label: 'Image Table',
  shortLabel: 'Table',
  group: 'Summary',
  scope: 'image',
  requiresData: (ctx) => !ctx.singleImage,   // comparisons across images
  info: 'Full-image statistics — one row per image, no per-slice or per-channel rows. ' +
        'Click a column header to sort. ' +
        'Search (Enter): substring match across all columns for small datasets, ' +
        'path and child_id only for large ones (≥10k images).',

  requires(schema) {
    return schema.allCols.length > 0;
  },

  async overviewMessage(ctx) {
    try {
      const [{ n }] = await ctx.queryRows(`SELECT COUNT(*) AS n FROM pp_data ${ctx.where}`);
      const count = Number(n ?? 0);
      return `This table lists <strong>${count.toLocaleString()} image${count === 1 ? '' : 's'}</strong> - click a column header to sort, or search for a filename.`;
    } catch { return null; }
  },

  // Hero "plot" for the overview gallery tile: an actual cropped peek at the
  // data — the first few rows/columns — instead of a generic table icon. The
  // tile clips overflow, so a wide/tall table reads as a cropped preview.
  async overviewPlot(container, ctx) {
    try {
      const { q } = ctx.sql;
      const available = ctx.schema.allCols.filter(c => !SKIP_COLS.has(c));
      const dateCols  = new Set(ctx.schema.dateCols ?? []);
      const front     = PRIORITY_COLS.filter(c => available.includes(c));
      const rest      = available.filter(c => !front.includes(c)).sort();
      const cols      = [...front, ...rest].slice(0, 3);
      if (!cols.length) return false;

      const sortCol = available.includes('path') ? 'path' : cols[0];
      // Pull more rows than visibly fit so the table fills the tile's height;
      // the plot area clips the overflow, reading as a cropped peek.
      const rows = await ctx.queryRows(`
        SELECT ${selectList(q, cols, dateCols)} FROM pp_data ${ctx.where}
        ${orderBy(sortCol, 'ASC')}
        LIMIT 12
      `);
      if (!rows.length) return false;

      const fmt = (v) => {
        if (v == null)               return '';
        if (typeof v === 'bigint')   return v.toLocaleString();
        if (typeof v === 'number')   return Number.isInteger(v) ? v.toLocaleString() : Number(v.toPrecision(4)).toString();
        const s = String(v);
        return s.length > 18 ? '…' + s.slice(-15) : s;
      };
      const esc = (s) => String(s).replace(/[&<>]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]));

      const thead = `<tr>${cols.map(c => `<th>${esc(c.replace(/_/g, ' '))}</th>`).join('')}</tr>`;
      const tbody = rows.map(r => `<tr>${cols.map(c => `<td>${esc(fmt(r[c]))}</td>`).join('')}</tr>`).join('');

      container.classList.add('widget-tile-plot-table');
      container.innerHTML =
        `<table class="widget-tile-table-preview"><thead>${thead}</thead><tbody>${tbody}</tbody></table>`;
      return true;
    } catch { return false; }
  },

  async render(container, ctx) {
    const available   = ctx.schema.allCols.filter(c => !SKIP_COLS.has(c));
    const dateCols    = new Set(ctx.schema.dateCols ?? []);
    const front       = PRIORITY_COLS.filter(c => available.includes(c));
    const rest        = available.filter(c => !front.includes(c)).sort();
    const displayCols = [...front, ...rest];

    if (!displayCols.length) {
      container.innerHTML = '<div class="no-data">No displayable columns found.</div>';
      return;
    }

    // Total once — drives pagination and picks the search strategy (all columns
    // for small tables, id columns only for large ones).
    const [{ n: totalCount }] = await ctx.queryRows(`SELECT COUNT(*) AS n FROM pp_data ${ctx.where}`);
    const total0 = Number(totalCount ?? 0);

    const idCols     = PRIORITY_COLS.filter(c => available.includes(c));
    const searchCols = total0 < LARGE_TABLE ? displayCols : idCols;
    const searchHint = total0 >= LARGE_TABLE
      ? `Search sub-string (Enter) — ${idCols.join(', ')} only`
      : 'Search sub-string (Enter)';

    // Mutable view state; every control mutates it and calls doRender().
    const view = {
      page:    0,
      sortCol: available.includes('path') ? 'path' : displayCols[0],
      sortDir: 'ASC',
      search:  '',
    };

    async function doRender() {
      container.innerHTML = '<div class="no-data">Loading…</div>';
      try {
        const { total, rows, isSearching } = await fetchPage(ctx, { displayCols, searchCols, total0, view, dateCols });
        const totalPages = Math.max(1, Math.ceil(total / PAGE_SIZE));
        if (view.page >= totalPages) view.page = totalPages - 1;

        container.innerHTML = '';
        container.appendChild(buildToolbar({ view, searchCols, searchHint, isSearching, total }, {
          onSearch: v => { view.search = v;  view.page = 0; doRender(); },
          onClear:  () => { view.search = ''; view.page = 0; doRender(); },
        }));

        if (!rows.length) {
          container.insertAdjacentHTML('beforeend',
            `<div class="no-data">${isSearching ? 'No matching images.' : 'No data.'}</div>`);
          return;
        }

        container.appendChild(buildTable(displayCols, rows, view, col => {
          if (view.sortCol === col) view.sortDir = view.sortDir === 'ASC' ? 'DESC' : 'ASC';
          else { view.sortCol = col; view.sortDir = 'ASC'; }
          view.page = 0;
          doRender();
        }));

        const pagination = buildPagination(view.page, totalPages, p => { view.page = p; doRender(); });
        if (pagination) container.appendChild(pagination);
      } catch (e) {
        container.innerHTML = '<div class="no-data">Failed to load table data.</div>';
        console.error('[image-table]', e);
      }
    }

    await doRender();
  },
};

// The page of rows plus its total, applying the current sort and search.
async function fetchPage(ctx, { displayCols, searchCols, total0, view, dateCols }) {
  const { q, andWhere } = ctx.sql;
  const isSearching = Boolean(view.search.trim() && searchCols.length);
  const likes = isSearching
    ? searchCols.map(c => `CAST(${q(c)} AS VARCHAR) ILIKE '%${escSql(view.search)}%' ESCAPE '\\'`).join(' OR ')
    : null;
  const wh = isSearching ? andWhere(ctx.where, `(${likes})`) : ctx.where;

  const [total, rows] = await Promise.all([
    isSearching
      ? ctx.queryRows(`SELECT COUNT(*) AS n FROM pp_data ${wh}`).then(r => Number(r[0]?.n ?? 0))
      : Promise.resolve(total0),
    ctx.queryRows(`
      SELECT ${selectList(q, displayCols, dateCols)} FROM pp_data ${wh}
      ${orderBy(view.sortCol, view.sortDir)}
      LIMIT ${PAGE_SIZE} OFFSET ${view.page * PAGE_SIZE}
    `),
  ]);
  return { total, rows, isSearching };
}

// Search box + clear button + result count. Callbacks drive the re-render.
function buildToolbar({ view, searchCols, searchHint, isSearching, total }, { onSearch, onClear }) {
  const searchInput = Object.assign(document.createElement('input'), {
    type:        'text',
    placeholder: searchCols.length ? searchHint : 'No text columns to search',
    value:       view.search,
    disabled:    !searchCols.length,
  });
  searchInput.style.cssText = 'padding:4px 8px;border:1px solid #dee2e6;border-radius:4px;font-size:13px;min-width:320px';
  searchInput.addEventListener('keydown', e => {
    if (e.key === 'Enter')  onSearch(searchInput.value);
    if (e.key === 'Escape') { searchInput.value = ''; onClear(); }
  });

  const clearBtn = Object.assign(document.createElement('button'), { textContent: '✕', title: 'Clear search' });
  clearBtn.style.cssText = 'padding:3px 8px;border:1px solid #dee2e6;border-radius:4px;background:#fff;cursor:pointer;font-size:12px';
  clearBtn.style.display = view.search ? 'inline-block' : 'none';
  clearBtn.addEventListener('click', onClear);

  const countLabel = Object.assign(document.createElement('span'), {
    textContent: `${total.toLocaleString()} ${isSearching ? 'match' : 'image'}${total !== 1 ? 's' : ''}`,
  });
  countLabel.style.cssText = 'font-size:13px;color:#6c757d';

  const toolbar = document.createElement('div');
  toolbar.style.cssText = 'display:flex;align-items:center;gap:8px;margin-bottom:10px;flex-wrap:wrap';
  toolbar.append(searchInput, clearBtn, countLabel);
  return toolbar;
}

// Sortable header + one formatted row per record, wrapped for horizontal scroll.
function buildTable(displayCols, rows, view, onSort) {
  const thead = document.createElement('thead');
  thead.appendChild(displayCols.reduce((tr, col) => {
    const arrow = col === view.sortCol ? (view.sortDir === 'ASC' ? ' ▲' : ' ▼') : '';
    const th = Object.assign(document.createElement('th'), { textContent: col.replace(/_/g, ' ') + arrow, title: `Sort by ${col}` });
    th.style.cssText = 'cursor:pointer;user-select:none';
    th.addEventListener('click', () => onSort(col));
    tr.appendChild(th);
    return tr;
  }, document.createElement('tr')));

  const tbody = document.createElement('tbody');
  for (const row of rows) {
    const tr = document.createElement('tr');
    for (const col of displayCols) {
      const td = document.createElement('td');
      const { text, title, style } = formatVal(row[col]);
      td.textContent = text;
      if (style) td.style.cssText = style;
      if (title) td.title = title;
      tr.appendChild(td);
    }
    tbody.appendChild(tr);
  }

  const table = Object.assign(document.createElement('table'), { className: 'stat-table' });
  table.style.cssText = 'font-size:13px;white-space:nowrap';
  table.append(thead, tbody);

  const wrapper = document.createElement('div');
  wrapper.style.cssText = 'overflow-x:auto;margin-bottom:10px';
  wrapper.appendChild(table);
  return wrapper;
}

// Prev / page-indicator / Next, or null when there's only one page.
function buildPagination(page, totalPages, onPage) {
  if (totalPages <= 1) return null;
  const mkBtn = (label, disabled, cb) => {
    const b = Object.assign(document.createElement('button'), { textContent: label, disabled });
    b.style.cssText = `padding:3px 10px;border:1px solid #dee2e6;border-radius:4px;background:#fff;` +
                      `cursor:${disabled ? 'default' : 'pointer'};font-size:12px;opacity:${disabled ? 0.4 : 1}`;
    b.addEventListener('click', cb);
    return b;
  };
  const pageLabel = Object.assign(document.createElement('span'), { textContent: `Page ${page + 1} of ${totalPages}` });
  const pagRow = document.createElement('div');
  pagRow.style.cssText = 'display:flex;align-items:center;gap:8px;font-size:13px;margin-top:4px';
  pagRow.append(
    mkBtn('‹ Prev', page === 0,             () => onPage(page - 1)),
    pageLabel,
    mkBtn('Next ›', page >= totalPages - 1, () => onPage(page + 1)),
  );
  return pagRow;
}

// A cell's display text + alignment style (numbers right-aligned, long strings truncated).
function formatVal(val) {
  if (val == null) return { text: '', style: 'color:#aaa' };
  if (typeof val === 'bigint') {
    return { text: val.toLocaleString(), style: 'text-align:right;font-variant-numeric:tabular-nums' };
  }
  if (typeof val === 'number') {
    const text = Number.isInteger(val) ? val.toLocaleString() : Number(val.toPrecision(4)).toString();
    return { text, style: 'text-align:right;font-variant-numeric:tabular-nums' };
  }
  const str = String(val);
  return str.length > 60
    ? { text: '…' + str.slice(-57), title: str, style: '' }
    : { text: str, style: '' };
}
