import { sortLabelIds, buildControlsContainer, buildToggle } from './shared.js';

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

// One bar trace per group with label data; values are mask counts or fractions of masks.
function buildTraces(ctx, data, relative, mini = false) {
  const traces = ctx.plot.groupedBarTraces(data.ids, (id, g) => {
    const count = data.frequencies.get(String(g))?.get(id) ?? 0;
    const total = data.totals.get(String(g)) ?? 0;
    return relative ? (total > 0 ? count / total : 0) : count;
  }, { mini });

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
      showticklabels: !mini,
      ...(relative ? { range: [0, 1] } : {}),
    },
    showlegend: legend,
    ...(legend ? { legend: ctx.plot.plotlyLegendConfig } : {}),
    ...(mini ? {} : { title: { text: 'Label Presence' }, height: 420 }),
  };
}

// Grouped bar chart of label presence, or a message when there is nothing to plot.
function renderPresence(container, ctx, data, relative) {
  if (!data.totals.size) {
    container.innerHTML = '<div class="no-data">No label data available.</div>';
    return;
  }
  if (!data.ids.length) {
    container.innerHTML = '<div class="no-data">No label IDs present.</div>';
    return;
  }
  ctx.plot.append(container, buildTraces(ctx, data, relative), buildLayout(ctx, data, relative));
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
    'Shows how frequently each label ID occurs across masks.',
    '',
    'Each label ID is counted at most once per mask, regardless of its size.',
    '',
    '**Absolute / Relative Presence**',
    '',
    '- **Absolute presence:** Number of masks containing a label ID.',
    '- **Relative presence:** Percentage of masks containing a label ID.',
    '',
    'Relative presence is calculated separately for each active group.',
    'Only records with valid label data are included in the denominator.',
    'Masks containing no labels are included in the denominator.',
    '',
    'Percentages do not necessarily sum to 100%, since a mask can contain multiple label IDs.',
    '',
    'All observed label IDs are included.',
    'Label IDs absent from a group are displayed with zero presence.',
    '',
    '**Segmentation type**',
    '',
    'For semantic segmentation, label presence indicates how frequently individual classes occur across masks.',
    '',
    'For instance segmentation, interpretation may be limited when instance IDs are assigned independently within each mask.',
    '',
    'Label presence does not provide information about label sizes.',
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

    ctx.plot.appendMini(container, buildTraces(ctx, data, false, true), buildLayout(ctx, data, false, true));
    return true;
  },

  async render(container, ctx) {
    const data = prepareData(await queryLabelPresence(ctx));
    if (!data.totals.size || !data.ids.length) {
      renderPresence(container, ctx, data, true);
      return;
    }

    const relativeToggle = buildToggle(buildControlsContainer(container), {
      leftLabel: 'Absolute presence',
      rightLabel: 'Relative presence',
      checked: false,
    });

    const plotRoot = document.createElement('div');
    container.appendChild(plotRoot);

    // Data is loaded once; toggling only redraws.
    function draw() {
      for (const plot of plotRoot.querySelectorAll('.js-plotly-plot')) {
        Plotly.purge(plot);
      }
      plotRoot.replaceChildren();
      renderPresence(plotRoot, ctx, data, relativeToggle.checked);
    }

    relativeToggle.addEventListener('change', draw);
    draw();
  },
};
