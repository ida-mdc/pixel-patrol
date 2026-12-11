import {
  queryLabelIds,
  buildLabelIdSelector,
  filteredLabelAreasExpr,
  querySizeUnit,
} from './shared.js';

const LOAD_ERROR_HTML = '<div class="no-data">Failed to load label statistics.</div>';

// Metric shown in the overview tile, in order of preference.
const OVERVIEW_METRIC_PREF = ['label_median_size', 'label_mean_size'];

// col → label and the list expression used when label IDs are excluded.
const METRICS = [
  { col: 'label_min_size',    label: 'Minimum Label Size',   listExpr: 'list_min' },
  { col: 'label_max_size',    label: 'Maximum Label Size',   listExpr: 'list_max' },
  { col: 'label_mean_size',   label: 'Mean Label Size',      listExpr: 'list_avg' },
  { col: 'label_median_size', label: 'Median Label Size',    listExpr: 'list_median' },
  { col: 'label_size_std',    label: 'Label Size Std. Dev.', listExpr: 'list_stddev_pop' },
];

function availableMetrics(schema) {
  return METRICS.filter(m => schema.allCols.includes(m.col));
}

// Precomputed metrics when no IDs are excluded; otherwise recompute them from the remaining areas.
function buildSource(ctx, metrics, excludedIds = []) {
  if (!excludedIds.length) return { table: 'pp_data', where: ctx.where };

  const replacements = metrics.map(({ col, listExpr }) =>
    `CASE WHEN len(__filtered_areas__) > 0 THEN ${listExpr}(__filtered_areas__) END AS "${col}"`
  ).join(',\n');

  const table = `(
    SELECT * EXCLUDE (__filtered_areas__) REPLACE (${replacements})
    FROM (
      SELECT *, ${filteredLabelAreasExpr(excludedIds)} AS __filtered_areas__
      FROM pp_data ${ctx.where}
    ) AS filtered_masks
  ) AS label_statistics`;

  return { table, where: '' };
}

// Per-group summary stats for all metrics in one query; ROLLUP adds a grand-total row.
async function queryStats(ctx, metrics, source) {
  const { q, groupExpr, groupCol } = ctx.sql;
  const gc = groupCol();

  const statCols = metrics.map(({ col }) => `
    COUNT(${q(col)}) AS "${col}__n",
    MIN(${q(col)}) AS "${col}__min",
    MAX(${q(col)}) AS "${col}__max",
    AVG(${q(col)}) AS "${col}__mean",
    STDDEV(${q(col)}) AS "${col}__sd",
    approx_quantile(${q(col)}, 0.25) AS "${col}__q1",
    approx_quantile(${q(col)}, 0.5) AS "${col}__median",
    approx_quantile(${q(col)}, 0.75) AS "${col}__q3",
    approx_count_distinct(${q(col)}) AS "${col}__nd"`).join(',\n');

  return ctx.queryRows(`
    SELECT ${groupExpr()}, GROUPING(${gc}) AS __is_total__, COUNT(*) AS __row_count__, ${statCols}
    FROM ${source.table} ${source.where}
    GROUP BY ROLLUP(${gc})
  `);
}

// Slice one metric's per-group stats into the shape renderDistribution expects.
function metricStats(statsByGroup, groups, col) {
  return groups.flatMap(g => {
    const r = statsByGroup.get(String(g));
    return Number(r[`${col}__n`]) ? [{
      __group__: g, __cat__: g,
      n: r[`${col}__n`], mn: r[`${col}__min`], mx: r[`${col}__max`],
      mean: r[`${col}__mean`], sd: r[`${col}__sd`],
      q1: r[`${col}__q1`], med: r[`${col}__median`], q3: r[`${col}__q3`],
    }] : [];
  });
}

function formatSize(value) {
  return Number(value).toLocaleString(undefined, { maximumFractionDigits: 4 });
}

async function renderStatistics(container, ctx, unit, excludedIds = []) {
  const metrics = availableMetrics(ctx.schema);
  if (!metrics.length) {
    container.innerHTML = '<div class="no-data">No label statistics available.</div>';
    return;
  }

  const { flexGrid, dataAvailabilityWarning, groupingLabel, engine } = ctx.plot;
  const source = buildSource(ctx, metrics, excludedIds);
  const rows = await queryStats(ctx, metrics, source);

  // Split the grand-total row from the per-group rows in one pass.
  let totalRow;
  const statsByGroup = new Map();
  for (const r of rows) {
    if (Number(r.__is_total__) === 1) totalRow = r;
    else statsByGroup.set(String(r.__group__), r);
  }

  const totalRecords = Number(totalRow?.__row_count__ ?? 0);
  if (!totalRecords) {
    container.innerHTML = '<div class="no-data">No rows match the current filter.</div>';
    return;
  }

  const groups = ctx.groups.filter(g => statsByGroup.has(String(g)));

  const counts = metrics.map(({ col, label }) => ({ label, present: Number(totalRow[`${col}__n`] ?? 0) }));
  dataAvailabilityWarning(container, counts, totalRecords, { unit: 'records' });

  // Split into metrics that vary across records and metrics with a single value.
  const toPlot = [], noVariance = [];
  for (const metric of metrics) {
    const total = Number(totalRow[`${metric.col}__n`]);
    if (!total) continue;
    const min = Number(totalRow[`${metric.col}__min`]);
    const max = Number(totalRow[`${metric.col}__max`]);
    if (min === max) noVariance.push({ ...metric, value: min });
    else toPlot.push({ ...metric, total });
  }

  // Same responsive arrangement as the image statistics widget.
  const plotsPerRow = groups.length <= 2 ? 3 : groups.length === 3 ? 2 : 1;
  const showSignificance = !!ctx.state.showSignificance;

  if (toPlot.length) {
    const { wrap, flexBasisPct } = flexGrid(container, plotsPerRow);

    for (const { col, label, total } of toPlot) {
      const cell = document.createElement('div');
      cell.style.cssText = `flex:0 0 ${flexBasisPct}%;min-width:300px;margin-bottom:20px;box-sizing:border-box`;
      wrap.appendChild(cell);

      await engine.renderDistribution(cell, ctx, {
        numCol: col,
        source,
        catSql: ctx.sql.groupCol(),
        catLabel: groupingLabel(''),
        yLabel: `Size (${unit})`,
        title: `${label}<br><sup>one point per record; n=${total.toLocaleString()}</sup>`,
        showSignificance,
        maxRawPoints: engine.CONSTANTS.MAX_VIOLIN_POINTS,
        series: { isCategory: true },
        categoriesOrder: groups,
        catLabelFn: ctx.groupLabel,
        stats: metricStats(statsByGroup, groups, col),
        distinctCount: Number(totalRow[`${col}__nd`]),
      });
    }
  }

  if (noVariance.length) {
    ctx.plot.invariantTable(container, {
      title: 'Metrics with No Variance',
      headers: ['Metric', `Value (${unit})`],
      rows: noVariance.map(({ label, value }) => [label, formatSize(value)]),
      hr: true,
    });
  }

  if (!toPlot.length && !noVariance.length) {
    const message = document.createElement('div');
    message.className = 'no-data';
    message.textContent = excludedIds.length
      ? 'No label statistics available for the selected IDs.'
      : 'No label statistics available.';
    container.appendChild(message);
  }
}

export default {
  id: 'label-size-statistics',
  label: 'Label Size Statistics',
  shortLabel: 'Label Statistics',
  group: 'Labels',
  segmentationTypes: ['semantic', 'instance'],
  scope: 'image',
  multiPlot: true,
  required_inputs: [...METRICS.map(m => m.col), 'label_ids', 'label_areas'],

  info: [
    'Shows per-mask label size statistics across the dataset.',
    '',
    'Each data point represents one label mask record.',
    '',
    '**Exclude label IDs**',
    '',
    'Selected label IDs can be excluded from all label size statistics.',
    'By default, all label IDs are included.',
    'No assumptions are made about which label ID represents the background.',
    '',
    'All metrics are recalculated using only the remaining labels.',
    'Records with no remaining labels are excluded from the distributions.',
    '',
    'Sizes are measured in pixels or voxels.',
    '',
    '**Metrics**',
    '',
    '- **Minimum:** Size of the smallest label.',
    '- **Maximum:** Size of the largest label.',
    '- **Mean:** Average label size.',
    '- **Median:** Median label size.',
    '- **Standard deviation:** Population standard deviation of label sizes within a mask.',
    '',
    'Distributions are displayed separately for active groups.',
    '',
    'Metrics with no variance across records are displayed in a table.',
    '',
    'The plot type is selected automatically according to the number of data points and distinct values.',
    '',
    '**Segmentation type**',
    '',
    'For instance segmentation, label sizes usually represent individual object sizes.',
    'For semantic segmentation, label sizes represent total class areas or volumes.',
    'Aggregating across classes may obscure class-specific differences.',
    '',
    '**Statistical comparisons**',
    '',
    'Group comparisons can be enabled through the global statistical comparisons setting.',
  ].join('\n'),

  requires(schema) {
    return (
      availableMetrics(schema).length > 0 &&
      schema.allCols.includes('label_ids') &&
      schema.allCols.includes('label_areas')
    );
  },

  async overviewMessage() {
    return 'Compare per-mask label size statistics across groups.';
  },

  async overviewPlot(container, ctx) {
    const available = availableMetrics(ctx.schema);
    const prefCol = OVERVIEW_METRIC_PREF.find(col => ctx.schema.allCols.includes(col));
    const metric = available.find(m => m.col === prefCol) ?? available[0];
    if (!metric) return false;

    return ctx.plot.engine.renderDistribution(container, ctx, {
      numCol: metric.col,
      source: { table: 'pp_data', where: ctx.where },
      catSql: ctx.sql.groupCol(),
      yLabel: metric.label,
      series: { isCategory: true },
      categoriesOrder: ctx.groups,
      catLabelFn: ctx.groupLabel,
      mini: true,
      maxRawPoints: 0,
    });
  },

  async render(container, ctx) {
    try {
      const labelIds = await queryLabelIds(ctx);
      const unit = await querySizeUnit(ctx);

      const controlsRoot = document.createElement('div');
      const plotRoot = document.createElement('div');
      container.append(controlsRoot, plotRoot);

      async function draw(excludedIds = []) {
        for (const plot of plotRoot.querySelectorAll('.js-plotly-plot')) {
          Plotly.purge(plot);
        }
        plotRoot.replaceChildren();

        try {
          await renderStatistics(plotRoot, ctx, unit, excludedIds);
        } catch (error) {
          console.error('Label size statistics:', error);
          plotRoot.innerHTML = LOAD_ERROR_HTML;
        }
      }

      const selector = buildLabelIdSelector(controlsRoot, labelIds, draw);

      // Initial rendering with all label IDs included.
      selector.setDisabled(true);
      try {
        await draw();
      } finally {
        selector.setDisabled(false);
      }
    } catch (error) {
      console.error('Label size statistics:', error);
      container.innerHTML = LOAD_ERROR_HTML;
    }
  },
};
