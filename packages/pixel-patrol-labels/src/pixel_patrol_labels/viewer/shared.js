/**
 * Shared utilities for PixelPatrol label widgets.
 *
 * Provides:
 * - SQL-based discovery of distinct label IDs.
 * - Searchable multi-select for excluding label IDs.
 * - SQL expressions for filtering label IDs and areas.
 *
 * No assumptions are made about background label IDs.
 */

const PAGE_SIZE = 100;


/**
 * Validate and normalize label IDs.
 *
 * IDs are represented as strings to preserve the precision
 * of large integer values, including uint64.
 */
function normalizeLabelIds(ids) {
return [...new Set(
    ids.map(id => {
    const value = String(id);

    if (!/^-?\d+$/.test(value)) {
        throw new Error(`Invalid label ID: ${value}`);
    }

    return BigInt(value).toString();
    })
)];
}


// Compare label IDs numerically without losing integer precision.
export function compareLabelIds(a, b) {
  const x = BigInt(a), y = BigInt(b);
  return x < y ? -1 : x > y ? 1 : 0;
}

export function sortLabelIds(ids) {
  return [...ids].sort(compareLabelIds);
}


/**
 * Query distinct label IDs within the active data selection.
 *
 * Only distinct IDs are transferred to JavaScript.
 * Individual label arrays remain in DuckDB.
 */
export async function queryLabelIds(ctx) {
const { andWhere } = ctx.sql;

const rows = await ctx.queryRows(`
    SELECT DISTINCT
    CAST(label_id AS VARCHAR) AS label_id
    FROM (
    SELECT UNNEST("label_ids") AS label_id
    FROM pp_data
    ${andWhere(ctx.where, '"label_ids" IS NOT NULL')}
    ) AS expanded_labels
    WHERE label_id IS NOT NULL
`);

return sortLabelIds(
    normalizeLabelIds(
    rows.map(row => row.label_id)
    )
);
}


/**
 * Build a SQL list containing validated integer IDs.
 *
 * HUGEINT supports both signed int64 and unsigned uint64 IDs.
 */
function excludedIdsSql(excludedIds) {
const ids = normalizeLabelIds(excludedIds);

return `[${ids.map(id => `'${id}'::HUGEINT`).join(', ')}]`;
}


/**
 * SQL expression for label IDs after excluding selected IDs.
 */
export function filteredLabelIdsExpr(excludedIds = []) {
if (!excludedIds.length) {
    return '"label_ids"';
}

return `
    list_filter(
    "label_ids",
    id -> NOT list_contains(
        ${excludedIdsSql(excludedIds)},
        id::HUGEINT
    )
    )
`;
}


/**
 * SQL expression for label areas after excluding selected IDs.
 *
 * Label IDs and label areas are aligned by their list indices.
 */
export function filteredLabelAreasExpr(excludedIds = []) {
if (!excludedIds.length) {
    return '"label_areas"';
}

return `
    list_filter(
    "label_areas",
    (area, i) -> NOT list_contains(
        ${excludedIdsSql(excludedIds)},
        "label_ids"[i]::HUGEINT
    )
    )
`;
}


/**
 * SQL expression for the number of remaining label IDs.
 *
 * Reuse the precomputed label count when no IDs are excluded.
 */
export function filteredLabelCountExpr(excludedIds = []) {
if (!excludedIds.length) {
    return '"label_count"';
}

return `len(${filteredLabelIdsExpr(excludedIds)})`;
}


/**
 * Size unit for the active data selection: pixels (2D), voxels (3D) or both.
 *
 * An image counts as 3D only if its Z axis has more than one slice.
 */
export async function querySizeUnit(ctx) {
  if (!ctx.schema.allCols.includes('size_Z')) {
    return 'pixels';
  }

  const [row] = await ctx.queryRows(`
    SELECT
      bool_or(coalesce("size_Z", 1) > 1)  AS any_3d,
      bool_and(coalesce("size_Z", 1) > 1) AS all_3d
    FROM pp_data
    ${ctx.sql.andWhere(ctx.where, '"label_areas" IS NOT NULL')}
  `);

  if (!row?.any_3d) return 'pixels';
  return row.all_3d ? 'voxels' : 'pixels / voxels';
}


/**
 * Build a shared container for widget controls.
 */
export function buildControlsContainer(container) {
  const controls = document.createElement('div');

  controls.style.cssText = `
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 20px;
    margin-bottom: 14px;
    font-size: 0.88em;
  `;

  container.appendChild(controls);

  return controls;
}


/**
 * Build a labeled switch and return its input element.
 */
export function buildToggle(
  container,
  { leftLabel, rightLabel, checked = false }
) {
  const wrap = document.createElement('div');

  wrap.style.cssText = `
    display: flex;
    align-items: center;
    gap: 10px;
  `;

  const left = document.createElement('span');
  left.textContent = leftLabel;

  const switchWrap = document.createElement('div');
  switchWrap.className = 'form-check form-switch mb-0';

  const toggle = document.createElement('input');

  toggle.className = 'form-check-input';
  toggle.type = 'checkbox';
  toggle.checked = checked;
  toggle.setAttribute('role', 'switch');
  toggle.setAttribute('aria-label', rightLabel);

  switchWrap.appendChild(toggle);

  const right = document.createElement('span');
  right.textContent = rightLabel;

  wrap.append(left, switchWrap, right);
  container.appendChild(wrap);

  return toggle;
}


/**
 * Build a searchable multi-select for excluding label IDs.
 *
 * Selection changes are only applied after clicking Apply.
 * The list is rendered in pages to limit DOM size.
 *
 * onApply receives an array of excluded IDs as strings.
 */
export function buildLabelIdSelector(
container,
labelIds,
onApply
) {
const ids = sortLabelIds(normalizeLabelIds(labelIds));

let applied = new Set();
let pending = new Set();

let page = 0;
let busy = false;


// Root container.
const root = document.createElement('div');

root.style.cssText = `
    position: relative;
    display: inline-block;
    min-width: 240px;
    max-width: 100%;
    margin-bottom: 14px;
    font-size: 0.88em;
`;


// Dropdown label.
const label = document.createElement('div');

label.textContent = 'Exclude label IDs';
label.style.marginBottom = '4px';


// Dropdown button.
const toggle = document.createElement('button');

toggle.type = 'button';
toggle.className =
    'btn btn-outline-secondary btn-sm dropdown-toggle';

toggle.style.cssText = `
    width: 100%;
    text-align: left;
`;

toggle.textContent = 'No IDs excluded';
toggle.setAttribute('aria-expanded', 'false');


// Dropdown panel.
const panel = document.createElement('div');

panel.className = 'border rounded shadow-sm bg-body';

panel.style.cssText = `
    position: absolute;
    top: 100%;
    left: 0;
    z-index: 1000;
    width: 100%;
    min-width: 240px;
    padding: 10px;
`;

panel.hidden = true;


// Search input.
const search = document.createElement('input');

search.type = 'search';
search.className = 'form-control form-control-sm';
search.placeholder = 'Search label IDs...';
search.setAttribute('aria-label', 'Search label IDs');


// Selection summary.
const summary = document.createElement('div');

summary.className = 'text-muted';

summary.style.cssText = `
    margin: 8px 0;
    font-size: 0.9em;
`;


// Scrollable list of label IDs.
const list = document.createElement('div');

list.style.cssText = `
    max-height: 220px;
    overflow-y: auto;
    padding: 4px;
`;


// Pagination controls.
const pagination = document.createElement('div');

pagination.style.cssText = `
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-top: 8px;
`;

const previous = document.createElement('button');

previous.type = 'button';
previous.className = 'btn btn-outline-secondary btn-sm';
previous.textContent = 'Previous';

const pageLabel = document.createElement('span');

pageLabel.className = 'text-muted';

const next = document.createElement('button');

next.type = 'button';
next.className = 'btn btn-outline-secondary btn-sm';
next.textContent = 'Next';

pagination.append(previous, pageLabel, next);


// Action buttons.
const actions = document.createElement('div');

actions.style.cssText = `
    display: flex;
    justify-content: space-between;
    gap: 8px;
    margin-top: 10px;
    flex-wrap: wrap;
`;

    const selectAll = document.createElement('button');

    selectAll.type = 'button';
    selectAll.className = 'btn btn-outline-secondary btn-sm';
    selectAll.textContent = 'Select all';

const clear = document.createElement('button');

clear.type = 'button';
clear.className = 'btn btn-outline-secondary btn-sm';
clear.textContent = 'Clear selection';

const apply = document.createElement('button');

apply.type = 'button';
apply.className = 'btn btn-primary btn-sm';
apply.textContent = 'Apply';

actions.append(selectAll, clear, apply);


// Assemble the dropdown.
panel.append(
    search,
    summary,
    list,
    pagination,
    actions
);

root.append(label, toggle, panel);
container.appendChild(root);


/**
 * Update the pending selection summary.
 */
function updateSummary() {
    summary.textContent =
    `${pending.size.toLocaleString()} of ` +
    `${ids.length.toLocaleString()} IDs selected`;
}


/**
 * Update the dropdown button after applying a selection.
 */
function updateToggle() {
    if (!applied.size) {
    toggle.textContent = 'No IDs excluded';

    } else if (applied.size <= 3) {
    toggle.textContent =
        `Excluded: ${sortLabelIds([...applied]).join(', ')}`;

    } else {
    toggle.textContent =
        `${applied.size.toLocaleString()} IDs excluded`;
    }

    toggle.title = toggle.textContent;
}


/**
 * Render the current page of matching label IDs.
 */
function renderOptions() {
    const term = search.value.trim();

    const matching = term
    ? ids.filter(id => id.includes(term))
    : ids;

    const pageCount = Math.max(
    1,
    Math.ceil(matching.length / PAGE_SIZE)
    );

    page = Math.min(page, pageCount - 1);

    const start = page * PAGE_SIZE;

    const visible = matching.slice(
    start,
    start + PAGE_SIZE
    );

    list.replaceChildren();

    if (!visible.length) {
    const empty = document.createElement('div');

    empty.className = 'text-muted';
    empty.textContent = 'No matching label IDs.';

    list.appendChild(empty);
    }

    const fragment = document.createDocumentFragment();

    for (const id of visible) {
    const wrapper = document.createElement('label');

    wrapper.className = 'form-check mb-1';
    wrapper.style.cursor = 'pointer';

    const checkbox = document.createElement('input');

    checkbox.type = 'checkbox';
    checkbox.className = 'form-check-input';
    checkbox.checked = pending.has(id);

    const text = document.createElement('span');

    text.className = 'form-check-label';
    text.textContent = `ID ${id}`;

    checkbox.addEventListener('change', () => {
        if (checkbox.checked) {
        pending.add(id);
        } else {
        pending.delete(id);
        }

        updateSummary();
    });

    wrapper.append(checkbox, text);
    fragment.appendChild(wrapper);
    }

    list.appendChild(fragment);

    previous.disabled = page === 0;
    next.disabled = page >= pageCount - 1;

    pageLabel.textContent = `${page + 1} / ${pageCount}`;

    pagination.hidden = pageCount <= 1;

    updateSummary();
}


/**
 * Open the dropdown with the currently applied selection.
 */
function openPanel() {
    if (busy) {
    return;
    }

    pending = new Set(applied);

    search.value = '';
    page = 0;

    renderOptions();

    panel.hidden = false;
    toggle.setAttribute('aria-expanded', 'true');
    document.addEventListener('click', closeOnOutsideClick);

    search.focus();
}


/**
 * Close the dropdown without applying pending changes.
 */
function closePanel() {
    panel.hidden = true;
    toggle.setAttribute('aria-expanded', 'false');
    document.removeEventListener('click', closeOnOutsideClick);
}


/**
 * Close the dropdown when clicking outside of it.
 */
function closeOnOutsideClick(event) {
    if (!root.contains(event.target)) {
    closePanel();
    }
}


// Dropdown interaction.
toggle.addEventListener('click', () => {
    if (panel.hidden) {
    openPanel();
    } else {
    closePanel();
    }
});


// Search interaction.
search.addEventListener('input', () => {
    page = 0;
    renderOptions();
    list.scrollTop = 0;
});


// Pagination interaction.
previous.addEventListener('click', () => {
    page -= 1;
    renderOptions();
    list.scrollTop = 0;
});

next.addEventListener('click', () => {
    page += 1;
    renderOptions();
    list.scrollTop = 0;
});

// Select all label IDs for exclusion.
selectAll.addEventListener('click', () => {
  pending = new Set(ids);
  renderOptions();
});

// Clear pending selection.
clear.addEventListener('click', () => {
    pending.clear();
    renderOptions();
});


// Apply selection and update the widget.
apply.addEventListener('click', async () => {
    if (busy) {
    return;
    }

    const selected = sortLabelIds([...pending]);

    const changed =
    selected.length !== applied.size ||
    selected.some(id => !applied.has(id));

    closePanel();

    if (!changed) {
    return;
    }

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


// Close with Escape; cycle keyboard focus inside the open dropdown.
root.addEventListener('keydown', event => {
    if (event.key === 'Escape') {
    closePanel();
    toggle.focus();
    }

    if (event.key !== 'Tab' || panel.hidden) {
    return;
    }

    const [edge, wrapTo] = event.shiftKey
    ? [search, apply]
    : [apply, search];

    if (event.target === edge) {
    event.preventDefault();
    wrapTo.focus();
    }
});


return {
    getExcludedIds() {
    return sortLabelIds([...applied]);
    },

    setDisabled(disabled) {
    toggle.disabled = disabled || busy;

    if (disabled) {
        closePanel();
    }
    },
};

}