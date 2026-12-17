import { sortLabelIds, buildControlsContainer, buildToggle, querySizeUnit } from './shared.js';

// Above this many label IDs, the IDs with the smallest total area are combined into "Other".
const MAX_LABEL_IDS = 50;
const OTHER_ID = 'other';
const OTHER_COLOR = '#b0b0b0';

// TODO: make "Other" expandable (e.g. show the next 50 IDs on click).
// Total area per (group, label ID) across the selected masks. Only the MAX_LABEL_IDS largest
// IDs by total area are kept; the rest is summed per group into one row with label_id NULL.
async function queryLabelAreas(ctx) {
  const { andWhere, groupExpr } = ctx.sql;
  return ctx.queryRows(`
    WITH expanded_labels AS (
      SELECT ${groupExpr()}, UNNEST("label_ids") AS label_id, UNNEST("label_areas") AS label_area
      FROM pp_data ${andWhere(ctx.where, '"label_ids" IS NOT NULL AND "label_areas" IS NOT NULL')}
    ),
    label_areas AS (
      SELECT __group__, label_id, SUM(label_area) AS total_area
      FROM expanded_labels
      WHERE label_id IS NOT NULL AND label_area IS NOT NULL
      GROUP BY 1, 2
    ),
    top_labels AS (
      SELECT label_id
      FROM label_areas
      GROUP BY 1
      ORDER BY SUM(total_area) DESC, label_id
      LIMIT ${MAX_LABEL_IDS}
    )
    SELECT
      a.__group__,
      CAST(t.label_id AS VARCHAR) AS label_id,
      SUM(a.total_area) AS total_area,
      (SELECT COUNT(DISTINCT label_id) FROM label_areas) AS label_id_total
    FROM label_areas AS a
    LEFT JOIN top_labels AS t ON a.label_id = t.label_id
    GROUP BY 1, 2
  `);
}

// Sorted label IDs (plus "Other" last) with one color each, groups with positive area
// (and their labels), per-group totals and areas, and the number of IDs in "Other".
function prepareData(ctx, rows) {
  const ids = new Set();
  const totals = new Map();
  const areas = new Map();
  let hasOther = false;
  for (const r of rows) {
    const g = String(r.__group__);
    const isOther = r.label_id == null;
    const id = isOther ? OTHER_ID : String(r.label_id);
    const area = Number(r.total_area);
    if (isOther) hasOther = true;
    else ids.add(id);
    totals.set(g, (totals.get(g) ?? 0) + area);
    if (!areas.has(g)) areas.set(g, new Map());
    areas.get(g).set(id, area);
  }

  const labelIds = sortLabelIds([...ids]);
  const groups = ctx.groups.flatMap(g => (totals.get(String(g)) ?? 0) > 0 ? [String(g)] : []);
  // TODO: fixed palettes cycle through their colors, so different IDs share a color
  //  when there are more IDs than palette colors.
  const colors = ctx.color.getColors(ctx.state.palette, labelIds.length);
  return {
    ids: hasOther ? [...labelIds, OTHER_ID] : labelIds,
    groups,
    groupLabels: groups.map(g => ctx.groupLabel(g)),
    totals,
    areas,
    colors: hasOther ? [...colors, OTHER_COLOR] : colors,
    otherCount: hasOther ? Number(rows[0].label_id_total) - labelIds.length : 0,
  };
}

// Legend and hover name of a trace: "ID 7" or "Other (1,234 IDs)".
function traceName(id, data) {
  return id === OTHER_ID ? `Other (${data.otherCount.toLocaleString()} IDs)` : `ID ${id}`;
}

// One horizontal stacked bar segment per label ID; each bar is one group.
function buildTraces(ctx, data, relative, { mini = false, unit } = {}) {
  const groupColors = mini ? data.groups.map(g => ctx.color.group(g)) : null;

  return data.ids.map((id, index) => {
    const absolute = [], share = [], customdata = [];
    data.groups.forEach((g, i) => {
      const area = data.areas.get(g)?.get(id) ?? 0;
      const fraction = area / data.totals.get(g);
      absolute.push(area);
      share.push(fraction);
      customdata.push([data.groupLabels[i], area, fraction]);
    });

    return {
      type: 'bar',
      orientation: 'h',
      name: traceName(id, data),
      x: relative ? share : absolute,
      y: data.groups,
      marker: mini
        ? { color: groupColors, line: { color: '#ffffff', width: 0.8 } }
        : { color: data.colors[index] },
      customdata,
      ...(mini ? { hoverinfo: 'skip' } : {
        hovertemplate: `%{customdata[0]}<br>${traceName(id, data)}<br>` +
          `Absolute area: %{customdata[1]:,d} ${unit}<br>Relative area: %{customdata[2]:.2%}<extra></extra>`,
      }),
    };
  });
}

// Shared layout for the full plot and the overview tile. The label ID legend sits below the
// x-axis; Plotly positions legends relative to the plot area, so pixels are converted to that unit.
function buildLayout(ctx, data, relative, { mini = false, unit } = {}) {
  const axisSpace = 70;
  const legendSpace = Math.min(160, 20 + Math.ceil(data.ids.length / 8) * 20);
  const plotHeight = Math.max(120, data.groups.length * 55);

  return {
    barmode: 'stack',
    bargap: 0.35,
    xaxis: {
      title: { text: mini ? '' : relative ? `Percentage of ${unit}` : `Number of ${unit}`, standoff: 10 },
      rangemode: 'tozero',
      tickformat: relative ? '.0%' : ',d',
      ...(relative ? { range: [0, 1] } : {}),
    },
    yaxis: {
      type: 'category',
      categoryorder: 'array',
      categoryarray: data.groups,
      autorange: 'reversed',
      tickmode: 'array',
      tickvals: data.groups,
      ticktext: data.groupLabels,
      showticklabels: !mini,
    },
    showlegend: !mini,
    ...(mini ? {} : {
      title: { text: 'Label Area Composition' },
      height: 100 + plotHeight + axisSpace + legendSpace,
      margin: { t: 100, b: axisSpace + legendSpace },
      legend: {
        orientation: 'h', traceorder: 'normal',
        x: 0, xanchor: 'left', y: -axisSpace / plotHeight, yanchor: 'top',
      },
    }),
  };
}

export default {
  id: 'label-area-composition',
  label: 'Label Area Composition',
  shortLabel: 'Label Composition',
  group: 'Labels',
  segmentationTypes: ['semantic'],
  scope: 'image',
  required_inputs: ['label_ids', 'label_areas'],

  info: [
    'Shows the **total area per label ID** summed over all selected masks, one bar per group.',
    '',
    '- **Absolute area** – number of pixels or voxels per ID.',
    '- **Relative area** – share of the group total; sums to 100% per group.',
    '',
    'With more than 50 label IDs, the 50 largest by total area are shown and the rest is combined into **Other**.',
    '',
    'Larger masks contribute more to the composition. Filtering to one mask shows that mask alone.',
  ].join('\n'),

  requires(schema) {
    return schema.allCols.includes('label_ids') && schema.allCols.includes('label_areas');
  },

  async overviewMessage() {
    return 'Absolute or relative area occupied by each label ID.';
  },

  async overviewPlot(container, ctx) {
    const data = prepareData(ctx, await queryLabelAreas(ctx));
    if (!data.ids.length || !data.groups.length) return false;

    ctx.plot.appendMini(container, buildTraces(ctx, data, true, { mini: true }), buildLayout(ctx, data, true, { mini: true }));
    return true;
  },

  async render(container, ctx) {
    const [rows, unit] = await Promise.all([queryLabelAreas(ctx), querySizeUnit(ctx)]);
    const data = prepareData(ctx, rows);
    if (!data.ids.length || !data.groups.length) {
      container.innerHTML = '<div class="no-data">No label area data available.</div>';
      return;
    }

    const relativeToggle = buildToggle(buildControlsContainer(container), {
      leftLabel: 'Absolute area',
      rightLabel: 'Relative area',
      checked: true,
    });

    const plotRoot = document.createElement('div');
    container.appendChild(plotRoot);

    // Data is loaded once; toggling only redraws.
    function draw() {
      const relative = relativeToggle.checked;
      for (const plot of plotRoot.querySelectorAll('.js-plotly-plot')) {
        Plotly.purge(plot);
      }
      plotRoot.replaceChildren();
      ctx.plot.append(plotRoot, buildTraces(ctx, data, relative, { unit }), buildLayout(ctx, data, relative, { unit }));
    }

    relativeToggle.addEventListener('change', draw);
    draw();
  },
};