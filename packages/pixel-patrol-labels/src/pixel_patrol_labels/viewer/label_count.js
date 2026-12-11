import { queryLabelIds, buildLabelIdSelector, filteredLabelCountExpr } from './shared.js';

// Label count frequencies per group, counting only the IDs that are not excluded.
async function queryLabelCounts(ctx, excludedIds = []) {
  const { andWhere, groupExpr } = ctx.sql;
  const condition = excludedIds.length
    ? '"label_count" IS NOT NULL AND "label_ids" IS NOT NULL'
    : '"label_count" IS NOT NULL';

  return ctx.queryRows(`
    SELECT ${groupExpr()}, ${filteredLabelCountExpr(excludedIds)} AS label_count, COUNT(*) AS frequency
    FROM pp_data ${andWhere(ctx.where, condition)}
    GROUP BY 1, 2
    ORDER BY 2, 1
  `);
}

// Min/max label count and total number of records from the aggregated frequencies.
function getStats(rows) {
  let min = Infinity, max = -Infinity, total = 0;
  for (const r of rows) {
    const count = Number(r.label_count);
    min = Math.min(min, count);
    max = Math.max(max, count);
    total += Number(r.frequency);
  }
  return { min, max, total };
}

// One bar trace per group; groups without any records are dropped.
function buildTraces(ctx, rows) {
  const counts = new Set();
  const frequencies = new Map();
  for (const r of rows) {
    counts.add(Number(r.label_count));
    frequencies.set(`${r.label_count}\x00${r.__group__}`, Number(r.frequency));
  }

  const traces = ctx.plot.groupedBarTraces(
    [...counts].sort((a, b) => a - b),
    (count, g) => frequencies.get(`${count}\x00${g}`) ?? 0,
  );

  return traces.flatMap(trace => trace.y.some(value => value > 0) ? [{
    ...trace,
    hovertemplate: 'Distinct label IDs: %{x:d}<br>Number of records: %{y:d}<extra>%{fullData.name}</extra>',
  }] : []);
}

// Integer tick labels; Plotly recalculates the spacing on zoom.
function integerAxis(title) {
  return { title, tickformat: 'd', tickmode: 'auto', nticks: 10 };
}

// Switch to whole-number ticks when zoomed in to a few values. Ticks are reset before
// a double-click reset; otherwise Plotly would briefly draw one tick per value.
function keepIntegerTicksOnZoom(plot) {
  plot.on('plotly_doubleclick', () => {
    Plotly.relayout(plot, { 'xaxis.tickmode': 'auto', 'yaxis.tickmode': 'auto' });
  });

  plot.on('plotly_relayout', event => {
    const update = {};
    for (const axis of ['xaxis', 'yaxis']) {
      if (!(`${axis}.range[0]` in event || `${axis}.autorange` in event)) continue;

      const [start, end] = plot.layout[axis].range;
      const tickmode = end - start <= 10 ? 'linear' : 'auto';
      if (plot.layout[axis].tickmode === tickmode) continue;

      Object.assign(update, tickmode === 'linear'
        ? { [`${axis}.tickmode`]: 'linear', [`${axis}.tick0`]: 0, [`${axis}.dtick`]: 1 }
        : { [`${axis}.tickmode`]: 'auto' });
    }
    if (Object.keys(update).length) Plotly.relayout(plot, update);
  });
}

function invariantHeaders(ctx) {
  return ctx.groups.length > 1
    ? ['Group', 'Distinct label IDs', 'Records']
    : ['Distinct label IDs', 'Records'];
}

// Table rows for an invariant label count: one row overall, or one row per group.
function invariantRows(ctx, rows, stats) {
  if (ctx.groups.length <= 1) return [[stats.min.toLocaleString(), stats.total.toLocaleString()]];

  const rowByGroup = new Map(rows.map(r => [String(r.__group__), r]));
  return ctx.groups.flatMap(g => {
    const r = rowByGroup.get(String(g));
    return r ? [[ctx.groupLabel(g), Number(r.label_count).toLocaleString(), Number(r.frequency).toLocaleString()]] : [];
  });
}

// Shared layout for the full plot and the overview tile.
function buildLayout(ctx, mini = false) {
  const legend = !mini && ctx.groups.length > 1;
  return {
    barmode: 'group',
    xaxis: integerAxis(mini ? 'Label count' : 'Number of distinct label IDs'),
    yaxis: { ...integerAxis(mini ? '' : 'Number of records'), rangemode: 'tozero', showticklabels: !mini },
    showlegend: legend,
    ...(legend ? { legend: ctx.plot.plotlyLegendConfig } : {}),
    ...(mini ? {} : { title: { text: 'Label Count Distribution' }, height: 420 }),
  };
}

// Grouped bar chart of label counts, or a table when every record has the same count.
function renderDistribution(container, ctx, rows) {
  if (!rows.length) {
    container.innerHTML = '<div class="no-data">No label data available.</div>';
    return;
  }

  const stats = getStats(rows);
  if (stats.min === stats.max) {
    ctx.plot.invariantTable(container, {
      title: 'Label count with no variance',
      headers: invariantHeaders(ctx),
      rows: invariantRows(ctx, rows, stats),
    });
    return;
  }

  keepIntegerTicksOnZoom(ctx.plot.append(container, buildTraces(ctx, rows), buildLayout(ctx)));
}

export default {
  id: 'label-count',
  label: 'Label Count Distribution',
  shortLabel: 'Label Count',
  group: 'Labels',
  segmentationTypes: ['semantic', 'instance'],
  scope: 'image',
  required_inputs: ['label_count', 'label_ids'],

  info: [
    'Shows the distribution of distinct label counts across records.',
    '',
    '**Exclude label IDs**',
    '',
    'Selected label IDs can be excluded from the label count.',
    'By default, all label IDs are included.',
    '',
    'Only IDs present in a record affect its label count.',
    'Records with no remaining label IDs have a label count of zero.',
    '',
    'Distributions are displayed separately for active groups.',
    '',
    'If all records with label data have the same label count, ' +
    'a table is displayed instead of a plot.',
  ].join('\n'),

  requires(schema) {
    return schema.allCols.includes('label_count') && schema.allCols.includes('label_ids');
  },

  async overviewMessage(ctx) {
    const rows = await queryLabelCounts(ctx);
    if (!rows.length) return 'No label data available.';

    const stats = getStats(rows);
    if (stats.min === stats.max) {
      return `All <strong>${stats.total.toLocaleString()}</strong> records with label data contain exactly ` +
        `<strong>${stats.min.toLocaleString()}</strong> distinct label IDs.`;
    }
    return `Label counts range from <strong>${stats.min.toLocaleString()}</strong> to ` +
      `<strong>${stats.max.toLocaleString()}</strong> across ${stats.total.toLocaleString()} records with label data.`;
  },

  async overviewPlot(container, ctx) {
    const rows = await queryLabelCounts(ctx);
    if (!rows.length) return false;

    const stats = getStats(rows);
    if (stats.min === stats.max) {
      ctx.plot.tilePreviewTable(container, invariantHeaders(ctx), invariantRows(ctx, rows, stats));
    } else {
      ctx.plot.appendMini(container, buildTraces(ctx, rows), buildLayout(ctx, true));
    }
    return true;
  },

  async render(container, ctx) {
    const labelIds = await queryLabelIds(ctx);

    const controlsRoot = document.createElement('div');
    const plotRoot = document.createElement('div');
    container.append(controlsRoot, plotRoot);

    async function draw(excludedIds = []) {
      const rows = await queryLabelCounts(ctx, excludedIds);
      for (const plot of plotRoot.querySelectorAll('.js-plotly-plot')) {
        Plotly.purge(plot);
      }
      plotRoot.replaceChildren();
      renderDistribution(plotRoot, ctx, rows);
    }

    const selector = buildLabelIdSelector(controlsRoot, labelIds, draw);

    // Initial rendering with all label IDs included.
    selector.setDisabled(true);
    try {
      await draw();
    } finally {
      selector.setDisabled(false);
    }
  },
};
