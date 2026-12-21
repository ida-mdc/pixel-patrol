// Shared helpers for the label widgets: label ID discovery, SQL expressions for excluding
// label IDs, size unit, and UI controls. No assumptions are made about background label IDs.

const PAGE_SIZE = 100;

// Validate and deduplicate label IDs. IDs stay strings to keep the precision of uint64 values.
function normalizeLabelIds(ids) {
  return [...new Set(ids.map(id => {
    const value = String(id);
    if (!/^-?\d+$/.test(value)) throw new Error(`Invalid label ID: ${value}`);
    return BigInt(value).toString();
  }))];
}

// Compare label IDs numerically without losing integer precision.
export function compareLabelIds(a, b) {
  const x = BigInt(a), y = BigInt(b);
  return x < y ? -1 : x > y ? 1 : 0;
}

export function sortLabelIds(ids) {
  return [...ids].sort(compareLabelIds);
}

// Distinct label IDs in the active selection; the label lists themselves stay in DuckDB.
export async function queryLabelIds(ctx) {
  const rows = await ctx.queryRows(`
    SELECT DISTINCT CAST(label_id AS VARCHAR) AS label_id
    FROM (
      SELECT UNNEST("label_ids") AS label_id
      FROM pp_data ${ctx.sql.andWhere(ctx.where, '"label_ids" IS NOT NULL')}
    ) AS expanded_labels
    WHERE label_id IS NOT NULL
  `);
  return sortLabelIds(normalizeLabelIds(rows.map(r => r.label_id)));
}

// SQL list of validated IDs; HUGEINT covers both signed int64 and unsigned uint64 IDs.
// TODO: long lists are slow because list_contains scans the list per label
//  (SUIM, 62k IDs excluded: ~115 s in native DuckDB). Ideas: filter by the shorter
//  list (excluded or remaining IDs), or join against an ID table instead.
function excludedIdsSql(excludedIds) {
  return `[${normalizeLabelIds(excludedIds).map(id => `'${id}'::HUGEINT`).join(', ')}]`;
}

export function filteredLabelIdsExpr(excludedIds = []) {
  if (!excludedIds.length) return '"label_ids"';
  return `list_filter("label_ids", id -> NOT list_contains(${excludedIdsSql(excludedIds)}, id::HUGEINT))`;
}

// Label IDs and label areas are aligned by their list indices.
export function filteredLabelAreasExpr(excludedIds = []) {
  if (!excludedIds.length) return '"label_areas"';
  return `list_filter("label_areas", (area, i) -> NOT list_contains(${excludedIdsSql(excludedIds)}, "label_ids"[i]::HUGEINT))`;
}

// Reuses the precomputed label count when no IDs are excluded.
export function filteredLabelCountExpr(excludedIds = []) {
  if (!excludedIds.length) return '"label_count"';
  return `len(${filteredLabelIdsExpr(excludedIds)})`;
}

// Size unit for the active selection: pixels (2D), voxels (3D) or both.
// An image counts as 3D only if its Z axis has more than one slice.
export async function querySizeUnit(ctx) {
  if (!ctx.schema.allCols.includes('size_Z')) return 'pixels';

  const [row] = await ctx.queryRows(`
    SELECT bool_or(coalesce("size_Z", 1) > 1) AS any_3d, bool_and(coalesce("size_Z", 1) > 1) AS all_3d
    FROM pp_data ${ctx.sql.andWhere(ctx.where, '"label_areas" IS NOT NULL')}
  `);
  if (!row?.any_3d) return 'pixels';
  return row.all_3d ? 'voxels' : 'pixels / voxels';
}

export function buildControlsContainer(container) {
  const controls = document.createElement('div');
  controls.style.cssText = 'display:flex;align-items:center;flex-wrap:wrap;gap:20px;margin-bottom:14px;font-size:0.88em';
  container.appendChild(controls);
  return controls;
}

// Remove all plots in root and release their Plotly resources before redrawing.
export function clearPlots(root) {
  for (const plot of root.querySelectorAll('.js-plotly-plot')) Plotly.purge(plot);
  root.replaceChildren();
}

// Up to this count, a count axis gets one tick per whole number; auto ticks would
// otherwise fall between integers and repeat labels after rounding (1, 1, 2, 2).
const MAX_LINEAR_TICK_COUNT = 10;

// Tick spacing for an axis of whole-number counts up to maxCount.
export function integerTicks(maxCount) {
  return maxCount <= MAX_LINEAR_TICK_COUNT ? { tickmode: 'linear', tick0: 0, dtick: 1 } : { tickmode: 'auto' };
}

// Switch the given count axes to whole-number ticks when zoomed in to a few values. Ticks are
// reset before a double-click reset; otherwise Plotly would briefly draw one tick per value.
export function keepIntegerTicksOnZoom(plot, axes) {
  plot.on('plotly_doubleclick', () => {
    Plotly.relayout(plot, Object.fromEntries(axes.map(axis => [`${axis}.tickmode`, 'auto'])));
  });

  plot.on('plotly_relayout', event => {
    const update = {};
    for (const axis of axes) {
      if (!(`${axis}.range[0]` in event || `${axis}.autorange` in event)) continue;

      const [start, end] = plot.layout[axis].range;
      const ticks = integerTicks(end - start);
      if (plot.layout[axis].tickmode === ticks.tickmode) continue;

      for (const [key, value] of Object.entries(ticks)) update[`${axis}.${key}`] = value;
    }
    if (Object.keys(update).length) Plotly.relayout(plot, update);
  });
}

// Labeled switch ("left ◯ right"); returns its checkbox input.
export function buildToggle(container, { leftLabel, rightLabel, checked = false }) {
  const wrap = document.createElement('div');
  wrap.style.cssText = 'display:flex;align-items:center;gap:10px';

  const switchWrap = Object.assign(document.createElement('div'), { className: 'form-check form-switch mb-0' });
  const toggle = Object.assign(document.createElement('input'), { className: 'form-check-input', type: 'checkbox', checked });
  toggle.setAttribute('role', 'switch');
  toggle.setAttribute('aria-label', rightLabel);
  toggle.style.cursor = 'pointer';
  switchWrap.appendChild(toggle);

  wrap.append(
    Object.assign(document.createElement('span'), { textContent: leftLabel }),
    switchWrap,
    Object.assign(document.createElement('span'), { textContent: rightLabel }),
  );
  container.appendChild(wrap);
  return toggle;
}

function makeButton(text, className = 'btn btn-outline-secondary btn-sm') {
  return Object.assign(document.createElement('button'), { type: 'button', className, textContent: text });
}

// Searchable, paged multi-select for excluding label IDs. Changes only take effect on Apply;
// onApply receives the excluded IDs as sorted strings.
export function buildLabelIdSelector(container, labelIds, onApply) {
  const ids = sortLabelIds(normalizeLabelIds(labelIds));
  let applied = new Set();
  let pending = new Set();
  let page = 0;
  let busy = false;

  const root = document.createElement('div');
  root.style.cssText = 'position:relative;display:inline-block;min-width:240px;max-width:100%;margin-bottom:14px;font-size:0.88em';

  const label = Object.assign(document.createElement('div'), { textContent: 'Exclude label IDs' });
  label.style.marginBottom = '4px';

  const toggle = makeButton('No IDs excluded', 'btn btn-outline-secondary btn-sm dropdown-toggle');
  toggle.style.cssText = 'width:100%;text-align:left';
  toggle.setAttribute('aria-expanded', 'false');

  const panel = Object.assign(document.createElement('div'), { className: 'border rounded shadow-sm bg-body', hidden: true });
  panel.style.cssText = 'position:absolute;top:100%;left:0;z-index:1000;width:100%;min-width:240px;padding:10px';

  const search = Object.assign(document.createElement('input'), {
    type: 'search', className: 'form-control form-control-sm', placeholder: 'Search label IDs...',
  });
  search.setAttribute('aria-label', 'Search label IDs');

  const summary = Object.assign(document.createElement('div'), { className: 'text-muted' });
  summary.style.cssText = 'margin:8px 0;font-size:0.9em';

  const list = document.createElement('div');
  list.style.cssText = 'max-height:220px;overflow-y:auto;padding:4px';

  const previous = makeButton('Previous');
  const next = makeButton('Next');
  const pageLabel = Object.assign(document.createElement('span'), { className: 'text-muted' });
  const pagination = document.createElement('div');
  pagination.style.cssText = 'display:flex;align-items:center;justify-content:space-between;gap:8px;margin-top:8px';
  pagination.append(previous, pageLabel, next);

  const selectAll = makeButton('Select all');
  const clear = makeButton('Clear selection');
  const apply = makeButton('Apply', 'btn btn-primary btn-sm');
  const actions = document.createElement('div');
  actions.style.cssText = 'display:flex;justify-content:space-between;gap:8px;margin-top:10px;flex-wrap:wrap';
  actions.append(selectAll, clear, apply);

  panel.append(search, summary, list, pagination, actions);
  root.append(label, toggle, panel);
  container.appendChild(root);

  function updateSummary() {
    summary.textContent = `${pending.size.toLocaleString()} of ${ids.length.toLocaleString()} IDs selected`;
  }

  function updateToggle() {
    toggle.textContent = !applied.size ? 'No IDs excluded'
      : applied.size <= 3 ? `Excluded: ${sortLabelIds([...applied]).join(', ')}`
      : `${applied.size.toLocaleString()} IDs excluded`;
    toggle.title = toggle.textContent;
  }

  // Render the current page of IDs matching the search term.
  function renderOptions() {
    const term = search.value.trim();
    const matching = term ? ids.filter(id => id.includes(term)) : ids;
    const pageCount = Math.max(1, Math.ceil(matching.length / PAGE_SIZE));
    page = Math.min(page, pageCount - 1);
    const visible = matching.slice(page * PAGE_SIZE, (page + 1) * PAGE_SIZE);

    list.replaceChildren();
    if (!visible.length) {
      list.appendChild(Object.assign(document.createElement('div'), { className: 'text-muted', textContent: 'No matching label IDs.' }));
    }

    const fragment = document.createDocumentFragment();
    for (const id of visible) {
      const option = Object.assign(document.createElement('label'), { className: 'form-check mb-1' });
      option.style.cursor = 'pointer';
      const checkbox = Object.assign(document.createElement('input'), {
        type: 'checkbox', className: 'form-check-input', checked: pending.has(id),
      });
      checkbox.addEventListener('change', () => {
        if (checkbox.checked) pending.add(id);
        else pending.delete(id);
        updateSummary();
      });
      option.append(checkbox, Object.assign(document.createElement('span'), { className: 'form-check-label', textContent: `ID ${id}` }));
      fragment.appendChild(option);
    }
    list.appendChild(fragment);

    previous.disabled = page === 0;
    next.disabled = page >= pageCount - 1;
    pageLabel.textContent = `${page + 1} / ${pageCount}`;
    pagination.hidden = pageCount <= 1;
    updateSummary();
  }

  function showPage(newPage) {
    page = newPage;
    renderOptions();
    list.scrollTop = 0;
  }

  // Opening starts from the applied selection; closing discards pending changes.
  function openPanel() {
    if (busy) return;
    pending = new Set(applied);
    search.value = '';
    showPage(0);
    panel.hidden = false;
    toggle.setAttribute('aria-expanded', 'true');
    document.addEventListener('click', closeOnOutsideClick);
    search.focus();
  }

  function closePanel() {
    panel.hidden = true;
    toggle.setAttribute('aria-expanded', 'false');
    document.removeEventListener('click', closeOnOutsideClick);
  }

  function closeOnOutsideClick(event) {
    if (!root.contains(event.target)) closePanel();
  }

  toggle.addEventListener('click', () => (panel.hidden ? openPanel() : closePanel()));
  search.addEventListener('input', () => showPage(0));
  previous.addEventListener('click', () => showPage(page - 1));
  next.addEventListener('click', () => showPage(page + 1));
  selectAll.addEventListener('click', () => { pending = new Set(ids); renderOptions(); });
  clear.addEventListener('click', () => { pending.clear(); renderOptions(); });

  apply.addEventListener('click', async () => {
    if (busy) return;
    const selected = sortLabelIds([...pending]);
    const changed = selected.length !== applied.size || selected.some(id => !applied.has(id));
    closePanel();
    if (!changed) return;

    busy = true;
    toggle.disabled = true;
    try {
      await onApply(selected);
      applied = new Set(selected);
      updateToggle();
    } catch (error) {
      console.error('Could not apply label ID selection:', error);
    } finally {
      busy = false;
      toggle.disabled = false;
    }
  });

  // Close with Escape; keep Tab focus cycling inside the open dropdown.
  root.addEventListener('keydown', event => {
    if (event.key === 'Escape') {
      closePanel();
      toggle.focus();
    }
    if (event.key !== 'Tab' || panel.hidden) return;

    const [edge, wrapTo] = event.shiftKey ? [search, apply] : [apply, search];
    if (event.target === edge) {
      event.preventDefault();
      wrapTo.focus();
    }
  });

  return {
    setDisabled(disabled) {
      toggle.disabled = disabled || busy;
      if (disabled) closePanel();
    },
  };
}
