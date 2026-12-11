import {
  queryLabelIds,
  buildLabelIdSelector,
  filteredLabelIdsExpr,
  filteredLabelAreasExpr,
  sortLabelIds,
  compareLabelIds,
  buildControlsContainer,
  buildToggle,
  querySizeUnit,
} from './shared.js';

const NUM_COL = 'label_size';

// One row per label occurrence; relative sizes are fractions of the original mask size.
function buildSource(ctx, relative = false, excludedIds = []) {
  const { andWhere, groupExpr } = ctx.sql;
  const sizeExpr = relative ? 'label_area::DOUBLE / NULLIF(mask_size, 0)' : 'label_area';

  const table = `(
    SELECT file_row_number, __group__, label_id, ${sizeExpr} AS ${NUM_COL}
    FROM (
      SELECT
        file_row_number,
        ${groupExpr()},
        UNNEST(${filteredLabelIdsExpr(excludedIds)}) AS label_id,
        UNNEST(${filteredLabelAreasExpr(excludedIds)}) AS label_area,
        list_sum("label_areas") AS mask_size
      FROM pp_data ${andWhere(ctx.where, '"label_ids" IS NOT NULL AND "label_areas" IS NOT NULL')}
    ) AS expanded_labels
    WHERE label_id IS NOT NULL AND label_area IS NOT NULL
  ) AS label_data`;

  return { table, where: '' };
}

// Per (group, label ID) summary stats in the shape renderDistribution expects.
async function queryStats(ctx, source) {
  return ctx.queryRows(`
    SELECT
      __group__,
      CAST(label_id AS VARCHAR) AS __cat__,
      COUNT(label_size) AS n,
      MIN(label_size) AS mn,
      MAX(label_size) AS mx,
      AVG(label_size) AS mean,
      STDDEV(label_size) AS sd,
      approx_quantile(label_size, 0.25) AS q1,
      approx_quantile(label_size, 0.5) AS med,
      approx_quantile(label_size, 0.75) AS q3
    FROM ${source.table}
    WHERE label_size IS NOT NULL
    GROUP BY 1, 2
  `);
}

// Total occurrences, global min/max size and sorted label IDs.
function getSummary(stats) {
  let total = 0, min = Infinity, max = -Infinity;
  const ids = new Set();
  for (const r of stats) {
    total += Number(r.n);
    min = Math.min(min, Number(r.mn));
    max = Math.max(max, Number(r.mx));
    ids.add(String(r.__cat__));
  }
  return { total, min, max, ids: sortLabelIds([...ids]) };
}

// Groups color the violins; only groups present in the queried rows are shown.
function buildSeries(ctx) {
  return {
    isCategory: false,
    sql: '__group__',
    build(rows) {
      const present = new Set(rows.map(r => String(r.__group__)));
      return {
        groups: ctx.groups.flatMap(g => present.has(String(g)) ? [String(g)] : []),
        colorFn: g => ctx.color.group(g),
        labelFn: g => ctx.groupLabel(g),
      };
    },
  };
}

function sizeLabel(relative, unit) {
  return relative ? 'Relative label size (%)' : `Label size (${unit})`;
}

function formatSize(value, relative) {
  const number = Number(value);
  return relative ? `${(number * 100).toFixed(2)}%` : number.toLocaleString();
}

function renderInvariantTable(container, ctx, stats, relative, unit) {
  const grouped = ctx.groups.length > 1;
  ctx.plot.invariantTable(container, {
    title: 'Label sizes with no variance',
    headers: ['Label ID', ...(grouped ? ['Group'] : []), sizeLabel(relative, unit), 'Occurrences'],
    rows: [...stats]
      .sort((a, b) => compareLabelIds(a.__cat__, b.__cat__))
      .map(r => [
        String(r.__cat__),
        ...(grouped ? [ctx.groupLabel(String(r.__group__))] : []),
        formatSize(r.mn, relative),
        Number(r.n).toLocaleString(),
      ]),
  });
}

// Violins per label ID, colored by group, or a table when all sizes are equal.
async function renderDistribution(container, ctx, source, stats, relative, unit) {
  const summary = getSummary(stats);
  if (!summary.total) {
    container.innerHTML = '<div class="no-data">No label data available.</div>';
    return;
  }
  if (summary.min === summary.max) {
    renderInvariantTable(container, ctx, stats, relative, unit);
    return;
  }

  await ctx.plot.engine.renderDistribution(container, ctx, {
    numCol: NUM_COL,
    source,
    catSql: 'CAST(label_id AS VARCHAR)',
    catLabel: 'Label ID',
    yLabel: sizeLabel(relative, unit),
    title: 'Label Size Distribution per ID',
    series: buildSeries(ctx),
    stats,
    showSignificance: false,
    maxRawPoints: ctx.plot.engine.CONSTANTS.MAX_VIOLIN_POINTS,
    layout: {
      xaxis: { title: 'Label ID', type: 'category', categoryorder: 'array', categoryarray: summary.ids },
      yaxis: { title: sizeLabel(relative, unit), rangemode: 'tozero', tickformat: relative ? '.1%' : '~s' },
      violinmode: 'group',
      boxmode: 'group',
      height: 420,
    },
  });
}

export default {
  id: 'label-size-distribution-per-id',
  label: 'Label Size Distribution per ID',
  shortLabel: 'Label Sizes per ID',
  group: 'Labels',
  segmentationTypes: ['semantic'],
  scope: 'image',
  required_inputs: ['label_ids', 'label_areas'],

  info: [
    'Shows the distribution of label sizes per label ID across masks.',
    '',
    'Each data point represents the size of a specific label ID within one mask.',
    'Disconnected regions with the same ID in a mask are counted together.',
    'Only masks containing the respective label ID are included.',
    'Missing label IDs are not treated as zero-sized labels.',
    '',
    '**Display mode**',
    '',
    '- **Absolute size** – Number of pixels or voxels per label.',
    '- **Relative size** – Percentage of the total mask area or volume.',
    'Relative label sizes represent the percentage of the original mask occupied by each label.',
    'Excluding label IDs does not change the relative sizes of the remaining labels.',
    '',
    '**Exclude label IDs**',
    '',
    'Selected label IDs can be excluded from the visualization.',
    'By default, all label IDs are included.',
    'No assumptions are made about which label ID represents the background.',
    'Excluding label IDs does not change the total mask size used for relative size calculations.',
    '',
    '**Grouping**',
    '',
    'Distributions are displayed separately for active groups.',
    '',
    '**Segmentation type**',
    '',
    'For semantic segmentation, label sizes represent total class areas or volumes.',
    'This widget is particularly useful there, since label IDs have a consistent meaning across masks.',
    '',
    'For instance segmentation, label sizes usually represent individual object sizes.',
    'Comparisons across masks are only meaningful if label IDs are consistent across those masks.',
  ].join('\n'),

  requires(schema) {
    return schema.allCols.includes('label_ids') && schema.allCols.includes('label_areas');
  },

  async overviewMessage(ctx) {
    const [row] = await ctx.queryRows(`
      SELECT COUNT(DISTINCT label_id) AS label_count, COUNT(*) AS occurrence_count
      FROM ${buildSource(ctx).table}
    `);
    const labelCount = Number(row?.label_count ?? 0);
    const occurrenceCount = Number(row?.occurrence_count ?? 0);
    if (!occurrenceCount) return 'No label data available.';

    return `<strong>${labelCount.toLocaleString()}</strong> distinct label IDs across ` +
      `<strong>${occurrenceCount.toLocaleString()}</strong> label occurrences.`;
  },

  async overviewPlot(container, ctx) {
    const source = buildSource(ctx);
    const stats = await queryStats(ctx, source);
    const summary = getSummary(stats);
    if (!summary.total) return false;

    if (summary.min === summary.max) {
      ctx.plot.tilePreviewTable(container, ['Label IDs', 'Label size', 'Occurrences'], [[
        summary.ids.length.toLocaleString(),
        formatSize(summary.min, false),
        summary.total.toLocaleString(),
      ]]);
      return true;
    }

    await ctx.plot.engine.renderDistribution(container, ctx, {
      numCol: NUM_COL,
      source,
      catSql: 'CAST(label_id AS VARCHAR)',
      catLabel: 'Label ID',
      yLabel: 'Label size',
      series: buildSeries(ctx),
      categoriesOrder: summary.ids,
      stats,
      showSignificance: false,
      mini: true,
      maxRawPoints: 0,
    });
    return true;
  },

  async render(container, ctx) {
    const [labelIds, unit] = await Promise.all([queryLabelIds(ctx), querySizeUnit(ctx)]);

    const controls = buildControlsContainer(container);
    const relativeToggle = buildToggle(controls, { leftLabel: 'Absolute size', rightLabel: 'Relative size', checked: false });

    const plotRoot = document.createElement('div');
    container.appendChild(plotRoot);

    // Stats are cached per display mode for the current ID selection.
    let excludedIds = [];
    const statsCache = new Map();

    async function draw() {
      const relative = relativeToggle.checked;
      relativeToggle.disabled = true;
      selector.setDisabled(true);
      try {
        const source = buildSource(ctx, relative, excludedIds);
        if (!statsCache.has(relative)) statsCache.set(relative, await queryStats(ctx, source));
        const stats = statsCache.get(relative);

        for (const plot of plotRoot.querySelectorAll('.js-plotly-plot')) {
          Plotly.purge(plot);
        }
        plotRoot.replaceChildren();

        if (!stats.length) {
          const message = excludedIds.length
            ? 'No labels remain after excluding the selected IDs.'
            : 'No label data available.';
          plotRoot.innerHTML = `<div class="no-data">${message}</div>`;
          return;
        }

        await renderDistribution(plotRoot, ctx, source, stats, relative, unit);
      } catch (error) {
        console.error('Label size distribution per ID:', error);
        plotRoot.innerHTML = '<div class="no-data">Could not calculate label size distribution per ID.</div>';
      } finally {
        relativeToggle.disabled = false;
        selector.setDisabled(false);
      }
    }

    // A new ID selection invalidates the cached stats.
    const selector = buildLabelIdSelector(controls, labelIds, selectedIds => {
      excludedIds = selectedIds;
      statsCache.clear();
      return draw();
    });

    relativeToggle.addEventListener('change', draw);
    await draw();
  },
};
