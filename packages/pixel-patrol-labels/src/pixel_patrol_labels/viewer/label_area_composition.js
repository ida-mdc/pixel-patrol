import { sortLabelIds, buildControlsContainer, buildToggle, querySizeUnit } from './shared.js';

// Total area per (group, label ID) across the selected masks.
async function queryLabelAreas(ctx) {
  const { andWhere, groupExpr } = ctx.sql;
  return ctx.queryRows(`
    WITH expanded_labels AS (
      SELECT ${groupExpr()}, UNNEST("label_ids") AS label_id, UNNEST("label_areas") AS label_area
      FROM pp_data ${andWhere(ctx.where, '"label_ids" IS NOT NULL AND "label_areas" IS NOT NULL')}
    )
    SELECT __group__, CAST(label_id AS VARCHAR) AS label_id, SUM(label_area) AS total_area
    FROM expanded_labels
    WHERE label_id IS NOT NULL AND label_area IS NOT NULL
    GROUP BY 1, 2
  `);
}

// Sorted label IDs with one color each, groups with positive area (and their labels),
// and per-group totals and areas.
function prepareData(ctx, rows) {
  const ids = new Set();
  const totals = new Map();
  const areas = new Map();
  for (const r of rows) {
    const g = String(r.__group__);
    const id = String(r.label_id);
    const area = Number(r.total_area);
    ids.add(id);
    totals.set(g, (totals.get(g) ?? 0) + area);
    if (!areas.has(g)) areas.set(g, new Map());
    areas.get(g).set(id, area);
  }

  const labelIds = sortLabelIds([...ids]);
  const groups = ctx.groups.flatMap(g => (totals.get(String(g)) ?? 0) > 0 ? [String(g)] : []);
  return {
    ids: labelIds,
    groups,
    groupLabels: groups.map(g => ctx.groupLabel(g)),
    totals,
    areas,
    colors: ctx.color.getColors(ctx.state.palette, labelIds.length),
  };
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
      name: `ID ${id}`,
      x: relative ? share : absolute,
      y: data.groups,
      marker: mini
        ? { color: groupColors, line: { color: '#ffffff', width: 0.8 } }
        : { color: data.colors[index] },
      customdata,
      ...(mini ? { hoverinfo: 'skip' } : {
        hovertemplate: `%{customdata[0]}<br>Label ID: ${id}<br>` +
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
    'Shows the absolute or relative area occupied by each label ID.',
    '',
    'Label areas are aggregated across all currently selected records.',
    'Each horizontal bar represents one active group.',
    'Colors represent label IDs rather than groups.',
    '',
    '**Absolute / Relative Area**',
    '',
    '- **Absolute area:** Total number of pixels or voxels assigned to each label ID.',
    '- **Relative area:** Percentage of the total labeled area assigned to each label ID.',
    '',
    'Relative areas are calculated separately for each group.',
    'The relative areas within each group sum to 100%.',
    '',
    'By default, relative areas are displayed.',
    'All observed label IDs are included.',
    'No assumptions are made about which label ID represents the background.',
    '',
    '**Filtering and grouping**',
    '',
    'Without grouping, the composition is aggregated across all selected records.',
    'With grouping, a separate composition is displayed for each group.',
    'Filtering to a single mask shows the composition of that mask.',
    '',
    '**Segmentation type**',
    '',
    'For semantic segmentation, the composition represents the pixel-level or voxel-level class distribution.',
    '',
    'For instance segmentation, interpretation may be limited when instance IDs are assigned independently within each mask.',
    '',
    '**Limitations**',
    '',
    'Larger masks contribute more to the aggregated area composition than smaller masks.',
    'Groups without positive label area are not displayed.',
    'The widget does not describe the distribution of individual label sizes.',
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
