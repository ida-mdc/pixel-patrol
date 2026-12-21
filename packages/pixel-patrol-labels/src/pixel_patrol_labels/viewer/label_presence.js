import { sortLabelIds, buildControlsContainer, buildToggle, integerTicks, keepIntegerTicksOnZoom } from './shared.js';

// The heatmap is shown by default instead of bars from this many groups with label data,
// and this many label IDs, once there are more bars (groups × label IDs) than can be compared.
const MIN_HEATMAP_GROUPS = 4;
const MIN_HEATMAP_IDS = 4;
const MAX_BARS = 50;
const HEATMAP_COLORSCALE = [[0, '#ffffff'], [1, '#2171b5']];

// Per group: number of masks with label data and, per label ID, how many of them contain it.
async function queryLabelPresence(ctx) {
  const { andWhere, groupExpr } = ctx.sql;
  return ctx.queryRows(`
    WITH valid_masks AS (
      SELECT ${groupExpr()}, "label_ids"
      FROM pp_data ${andWhere(ctx.where, '"label_ids" IS NOT NULL')}
    ),
    group_totals AS (
      SELECT __group__, COUNT(*) AS mask_count FROM valid_masks GROUP BY 1
    ),
    expanded_labels AS (
      SELECT __group__, UNNEST(list_distinct("label_ids")) AS label_id FROM valid_masks
    ),
    presence AS (
      SELECT __group__, CAST(label_id AS VARCHAR) AS label_id, COUNT(*) AS presence_count
      FROM expanded_labels
      WHERE label_id IS NOT NULL
      GROUP BY 1, 2
    )
    SELECT g.__group__, g.mask_count, p.label_id, COALESCE(p.presence_count, 0) AS presence_count
    FROM group_totals AS g
    LEFT JOIN presence AS p ON g.__group__ IS NOT DISTINCT FROM p.__group__
  `);
}

// Sorted label IDs, mask totals per group and (group → id → count) presence counts.
function prepareData(rows) {
  const ids = new Set();
  const totals = new Map();
  const frequencies = new Map();
  for (const r of rows) {
    const g = String(r.__group__);
    totals.set(g, Number(r.mask_count));
    if (r.label_id == null) continue;

    const id = String(r.label_id);
    ids.add(id);
    if (!frequencies.has(g)) frequencies.set(g, new Map());
    frequencies.get(g).set(id, Number(r.presence_count));
  }
  return { ids: sortLabelIds([...ids]), totals, frequencies };
}

// Mask count of one label ID in one group, or its fraction of the group's masks.
function presenceValue(data, id, g, relative) {
  const count = data.frequencies.get(String(g))?.get(id) ?? 0;
  const total = data.totals.get(String(g)) ?? 0;
  return relative ? (total > 0 ? count / total : 0) : count;
}

// Groups with label data, in plot order.
function groupsWithData(ctx, data) {
  return ctx.groups.filter((g) => data.totals.has(String(g)));
}

// Highest number of masks containing a single label ID in any group.
function maxPresenceCount(data) {
  let max = 0;
  for (const counts of data.frequencies.values()) {
    for (const count of counts.values()) max = Math.max(max, count);
  }
  return max;
}

// Whether the heatmap is the default view for this data.
function prefersHeatmap(ctx, data) {
  const groups = groupsWithData(ctx, data).length;
  const ids = data.ids.length;
  return groups >= MIN_HEATMAP_GROUPS && ids >= MIN_HEATMAP_IDS && groups * ids > MAX_BARS;
}

// One bar trace per group with label data; values are mask counts or fractions of masks.
function buildTraces(ctx, data, relative, mini = false) {
  const traces = ctx.plot.groupedBarTraces(data.ids, (id, g) => presenceValue(data, id, g, relative), { mini });

  const hovertemplate = 'Label ID: %{x}<br>' +
    (relative ? 'Presence: %{y:.1%}' : 'Number of masks: %{y:d}') + '<extra>%{fullData.name}</extra>';

  return traces.flatMap((trace, i) => data.totals.has(String(ctx.groups[i]))
    ? [mini ? trace : { ...trace, hovertemplate }]
    : []);
}

// Shared layout for the full plot and the overview tile.
function buildLayout(ctx, data, relative, mini = false) {
  const legend = !mini && data.totals.size > 1;
  return {
    barmode: 'group',
    xaxis: { title: 'Label ID', type: 'category', categoryorder: 'array', categoryarray: data.ids },
    yaxis: {
      title: mini ? '' : relative ? 'Percentage of masks' : 'Number of masks',
      rangemode: 'tozero',
      tickformat: relative ? '.0%' : 'd',
      ...(relative ? {} : integerTicks(maxPresenceCount(data))),
      showticklabels: !mini,
      ...(relative ? { range: [0, 1] } : {}),
    },
    showlegend: legend,
    ...(legend ? { legend: ctx.plot.plotlyLegendConfig } : {}),
    ...(mini ? {} : { title: { text: 'Label Presence' }, height: 420 }),
  };
}

// One heatmap trace: a row per group with label data, a column per label ID.
function buildHeatmapTraces(ctx, data, relative, mini = false) {
  const groups = groupsWithData(ctx, data);
  const z = groups.map((g) => data.ids.map((id) => presenceValue(data, id, g, relative)));
  const customdata = groups.map((g) => data.ids.map(() => data.totals.get(String(g))));
  const value = relative ? 'Presence: %{z:.1%}' : 'Number of masks: %{z:d} of %{customdata}';
  return [{
    type: 'heatmap',
    x: data.ids,
    y: groups.map((g) => ctx.groupLabel(g)),
    z,
    customdata,
    colorscale: HEATMAP_COLORSCALE,
    zmin: 0,
    ...(relative ? { zmax: 1 } : {}),
    ...(mini ? {} : { xgap: 1, ygap: 1 }),
    showscale: !mini,
    colorbar: { tickformat: relative ? '.0%' : 'd' },
    ...(mini
      ? { hoverinfo: 'skip' }
      : { hovertemplate: `Group: %{y}<br>Label ID: %{x}<br>${value}<extra></extra>` }),
  }];
}

// Layout for the heatmap; the first group is shown on top.
function buildHeatmapLayout(ctx, data, mini = false) {
  return {
    xaxis: { title: mini ? '' : 'Label ID', type: 'category', showticklabels: !mini },
    yaxis: { type: 'category', autorange: 'reversed', showticklabels: !mini },
    ...(mini ? {} : {
      title: { text: 'Label Presence' },
      height: Math.max(300, 140 + groupsWithData(ctx, data).length * 28),
    }),
  };
}

// Grouped bar chart or heatmap of label presence, or a message when there is nothing to plot.
function renderPresence(container, ctx, data, relative, heatmap) {
  if (!data.totals.size) {
    container.innerHTML = '<div class="no-data">No label data available.</div>';
    return;
  }
  if (!data.ids.length) {
    container.innerHTML = '<div class="no-data">No label IDs present.</div>';
    return;
  }
  if (heatmap) {
    ctx.plot.append(container, buildHeatmapTraces(ctx, data, relative), buildHeatmapLayout(ctx, data));
  } else {
    const plot = ctx.plot.append(container, buildTraces(ctx, data, relative), buildLayout(ctx, data, relative));
    if (!relative) keepIntegerTicksOnZoom(plot, ['yaxis']);
  }
}

export default {
  id: 'label-presence',
  label: 'Label Presence',
  shortLabel: 'Label Presence',
  group: 'Labels',
  segmentationTypes: ['semantic'],
  scope: 'image',
  required_inputs: ['label_ids'],

  info: [
    'Shows **how many masks contain each label ID**, regardless of its size.',
    '',
    '- **Absolute presence** – number of masks containing the ID.',
    '- **Relative presence** – percentage of masks per group containing the ID, including masks without labels.',
    `- **Heatmap** – one row per group, one column per ID; shown by default (relative) from ` +
      `${MIN_HEATMAP_GROUPS} groups and ${MIN_HEATMAP_IDS} IDs on, once there are more than ${MAX_BARS} bars.`,
    '',
    'Percentages do not sum to 100%, since a mask can contain several IDs. IDs absent from a group are shown as zero.',
  ].join('\n'),

  requires(schema) {
    return schema.allCols.includes('label_ids');
  },

  async overviewMessage(ctx) {
    const data = prepareData(await queryLabelPresence(ctx));
    if (!data.totals.size) return 'No label data available.';

    const totalMasks = [...data.totals.values()].reduce((sum, n) => sum + n, 0);
    return `<strong>${data.ids.length.toLocaleString()}</strong> distinct label IDs across ` +
      `<strong>${totalMasks.toLocaleString()}</strong> masks with label data.`;
  },

  async overviewPlot(container, ctx) {
    const data = prepareData(await queryLabelPresence(ctx));
    if (!data.ids.length) return false;

    if (prefersHeatmap(ctx, data)) {
      ctx.plot.appendMini(container, buildHeatmapTraces(ctx, data, true, true), buildHeatmapLayout(ctx, data, true));
    } else {
      ctx.plot.appendMini(container, buildTraces(ctx, data, false, true), buildLayout(ctx, data, false, true));
    }
    return true;
  },

  async render(container, ctx) {
    const data = prepareData(await queryLabelPresence(ctx));
    if (!data.totals.size || !data.ids.length) {
      renderPresence(container, ctx, data, true, false);
      return;
    }

    const heatmap = prefersHeatmap(ctx, data);
    const controls = buildControlsContainer(container);
    const relativeToggle = buildToggle(controls, {
      leftLabel: 'Absolute presence',
      rightLabel: 'Relative presence',
      checked: heatmap,
    });
    const heatmapToggle = buildToggle(controls, {
      leftLabel: 'Bars',
      rightLabel: 'Heatmap',
      checked: heatmap,
    });

    const plotRoot = document.createElement('div');
    container.appendChild(plotRoot);

    // Data is loaded once; toggling only redraws.
    function draw() {
      for (const plot of plotRoot.querySelectorAll('.js-plotly-plot')) {
        Plotly.purge(plot);
      }
      plotRoot.replaceChildren();
      renderPresence(plotRoot, ctx, data, relativeToggle.checked, heatmapToggle.checked);
    }

    relativeToggle.addEventListener('change', draw);
    heatmapToggle.addEventListener('change', draw);
    draw();
  },
};
