/**
 * Label count distribution plugin.
 *
 * Displays the number of distinct label IDs per record.
  * Selected label IDs can optionally be excluded.
 * Supports PixelPatrol's global grouping and color scheme.
 */

import {queryLabelIds, buildLabelIdSelector, filteredLabelCountExpr,} from './shared.js';

/**
 * Query label count frequencies per group directly in SQL.
 */
async function queryLabelCounts(ctx, excludedIds = []) {
  const { andWhere, groupExpr } = ctx.sql;

  const countExpr = filteredLabelCountExpr(excludedIds);

  const condition = excludedIds.length
    ? '"label_count" IS NOT NULL AND "label_ids" IS NOT NULL'
    : '"label_count" IS NOT NULL';

  return ctx.queryRows(`
    SELECT
      ${groupExpr()},
      ${countExpr} AS label_count,
      COUNT(*) AS frequency
    FROM pp_data
    ${andWhere(ctx.where, condition)}
    GROUP BY 1, 2
    ORDER BY 2, 1
  `);
}

/**
 * Calculate global statistics from aggregated frequencies.
 */
function getStats(rows) {
  let min = Infinity;
  let max = -Infinity;
  let total = 0;

  for (const row of rows) {
    const count = Number(row.label_count);
    const frequency = Number(row.frequency);

    min = Math.min(min, count);
    max = Math.max(max, count);
    total += frequency;
  }

  return { min, max, total };
}

/**
 * Build grouped bar traces using PixelPatrol's plot utilities.
 */
function buildTraces(ctx, rows) {
  const counts = [...new Set(
    rows.map(row => Number(row.label_count))
  )].sort((a, b) => a - b);

  const frequencies = new Map(
    rows.map(row => [
      `${row.__group__}:${row.label_count}`,
      Number(row.frequency),
    ])
  );

  return ctx.plot.groupedBarTraces(
    counts,
    (count, group) =>
      frequencies.get(`${group}:${count}`) ?? 0
  ).filter(trace =>
    trace.y.some(value => value > 0)
  ).map(trace => ({
    ...trace,
    hovertemplate:
      'Distinct label IDs: %{x:d}<br>' +
      'Number of records: %{y:d}' +
      '<extra>%{fullData.name}</extra>',
  }));
}

/**
 * Use integer tick labels; Plotly recalculates the spacing on zoom.
 */
function integerAxis(title) {
  return {
    title,
    tickformat: 'd',
    tickmode: 'auto',
    nticks: 10,
  };
}

/**
 * Switch to whole-number ticks when zoomed in to a few values.
 *
 * Ticks are reset before a double-click reset; otherwise Plotly would
 * briefly draw the full range with one tick per value.
 */
function keepIntegerTicksOnZoom(plot) {
  const autoTicks = {
    'xaxis.tickmode': 'auto',
    'yaxis.tickmode': 'auto',
  };

  plot.on('plotly_doubleclick', () => {
    Plotly.relayout(plot, autoTicks);
  });

  plot.on('plotly_relayout', event => {
    const update = {};

    for (const axis of ['xaxis', 'yaxis']) {
      const zoomed =
        `${axis}.range[0]` in event ||
        `${axis}.autorange` in event;

      if (!zoomed) {
        continue;
      }

      const [start, end] = plot.layout[axis].range;
      const tickmode = end - start <= 10 ? 'linear' : 'auto';

      if (plot.layout[axis].tickmode === tickmode) {
        continue;
      }

      Object.assign(update, tickmode === 'linear'
        ? {
          [`${axis}.tickmode`]: 'linear',
          [`${axis}.tick0`]: 0,
          [`${axis}.dtick`]: 1,
        }
        : { [`${axis}.tickmode`]: 'auto' });
    }

    if (Object.keys(update).length) {
      Plotly.relayout(plot, update);
    }
  });
}

/**
 * Build the table for invariant label counts.
 */
function invariantRows(ctx, rows, stats) {
  if (ctx.groups.length <= 1) {
    return [[
      stats.min.toLocaleString(),
      stats.total.toLocaleString(),
    ]];
  }

  const frequencies = new Map(
    rows.map(row => [
      String(row.__group__),
      row,
    ])
  );

  return ctx.groups
    .filter(g => frequencies.has(String(g)))
    .map(g => {
      const row = frequencies.get(String(g));

      return [
        ctx.groupLabel(g),
        Number(row.label_count).toLocaleString(),
        Number(row.frequency).toLocaleString(),
      ];
    });
}

/**
 * Build table headers depending on active grouping.
 */
function invariantHeaders(ctx) {
  return ctx.groups.length > 1
    ? ['Group', 'Distinct label IDs', 'Records']
    : ['Distinct label IDs', 'Records'];
}

/**
 * Shared plot layout for the full plot and overview.
 */
function buildLayout(ctx, stats, mini = false) {
  return {
    barmode: 'group',

    xaxis: integerAxis(
      mini
        ? 'Label count'
        : 'Number of distinct label IDs',
    ),

    yaxis: {
      ...integerAxis(mini ? '' : 'Number of records'),
      rangemode: 'tozero',
      showticklabels: !mini,
    },

    showlegend: !mini && ctx.groups.length > 1,

    ...(mini ? {} : {
      title: {
        text: 'Label Count Distribution',
      },
      height: 420,
    }),
  };
}


/**
 * Render the label count distribution or invariant table.
 */
function renderDistribution(container, ctx, rows) {
  // No data available.
  if (!rows.length) {
    container.innerHTML =
      '<div class="no-data">No label data available.</div>';

    return;
  }

  const stats = getStats(rows);

  // No variance: reuse PixelPatrol's invariant table.
  if (stats.min === stats.max) {
    ctx.plot.invariantTable(container, {
      title: 'Label count with no variance',
      headers: invariantHeaders(ctx),
      rows: invariantRows(ctx, rows, stats),
    });

    return;
  }

  // Reuse PixelPatrol's standard plot rendering.
  const plot = ctx.plot.append(
    container,
    buildTraces(ctx, rows),
    buildLayout(ctx, stats)
  );

  keepIntegerTicksOnZoom(plot);

  return plot;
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
    return (
      schema.allCols.includes('label_count') &&
      schema.allCols.includes('label_ids')
    );
  },

  async overviewMessage(ctx) {
    const rows = await queryLabelCounts(ctx);

    if (!rows.length) {
      return 'No label data available.';
    }

    const stats = getStats(rows);

    if (stats.min === stats.max) {
      return (
        `All <strong>${stats.total.toLocaleString()}</strong> records ` +
        'with label data contain exactly ' +
        `<strong>${stats.min.toLocaleString()}</strong> distinct label IDs.`
      );
    }

    return (
      'Label counts range from ' +
      `<strong>${stats.min.toLocaleString()}</strong> to ` +
      `<strong>${stats.max.toLocaleString()}</strong> across ` +
      `${stats.total.toLocaleString()} records with label data.`
    );
  },

  async overviewPlot(container, ctx) {
    const rows = await queryLabelCounts(ctx);

    if (!rows.length) {
      return false;
    }

    const stats = getStats(rows);

    // No variance: show a compact table.
    if (stats.min === stats.max) {
      ctx.plot.tilePreviewTable(
        container,
        invariantHeaders(ctx),
        invariantRows(ctx, rows, stats)
      );

      return true;
    }

    // Use the same group traces and colors as the full plot.
    ctx.plot.appendMini(
      container,
      buildTraces(ctx, rows),
      buildLayout(ctx, stats, true)
    );

    return true;
  },

  async render(container, ctx) {
    // Query available label IDs.
    const labelIds = await queryLabelIds(ctx);

    // Separate containers for controls and visualization.
    const controlsRoot = document.createElement('div');
    const plotRoot = document.createElement('div');

    container.append(controlsRoot, plotRoot);

    /**
     * Query and render the distribution for the selected IDs.
     */
    async function draw(excludedIds = []) {

      const rows = await queryLabelCounts(ctx, excludedIds);

      // Clean up previous Plotly plots.
      for (const plot of plotRoot.querySelectorAll('.js-plotly-plot')) {
        Plotly.purge(plot);
      }

      plotRoot.replaceChildren();

      await renderDistribution(plotRoot, ctx, rows);
    }

    // Build the shared label ID selector.
    const selector = buildLabelIdSelector(
      controlsRoot,
      labelIds,
      draw
    );

    // Initial rendering with all label IDs included.
    selector.setDisabled(true);

    try {
      await draw();
    } finally {
      selector.setDisabled(false);
    }
  },
};