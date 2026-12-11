import {
  queryLabelIds,
  buildLabelIdSelector,
  filteredLabelAreasExpr,
  buildControlsContainer,
  buildToggle,
  querySizeUnit,
} from './shared.js';

const MAX_BINS = 100;
const HISTOGRAM_CACHE_SIZE = 8;

// Excluding IDs needs label_ids to filter the areas.
function labelCondition(excludedIds) {
  return excludedIds.length
    ? '"label_areas" IS NOT NULL AND "label_ids" IS NOT NULL'
    : '"label_areas" IS NOT NULL';
}

// Global min/max label size and number of label occurrences, without unnesting the lists.
async function querySizeStats(ctx, excludedIds = []) {
  const [row] = await ctx.queryRows(`
    WITH masks AS (
      SELECT ${filteredLabelAreasExpr(excludedIds)} AS areas
      FROM pp_data ${ctx.sql.andWhere(ctx.where, labelCondition(excludedIds))}
    )
    SELECT MIN(list_min(areas)) AS min_size, MAX(list_max(areas)) AS max_size, SUM(len(areas)) AS label_total
    FROM masks
  `);
  return {
    min: Number(row?.min_size ?? 0),
    max: Number(row?.max_size ?? 0),
    total: Number(row?.label_total ?? 0),
  };
}

// Adaptive bin count for the overview (square-root rule).
function getBinCount(total) {
  return Math.min(MAX_BINS, Math.max(20, Math.ceil(Math.sqrt(total))));
}

// Per-group histogram over shared bin boundaries, binned in DuckDB.
async function queryHistogram(ctx, stats, logarithmic, excludedIds = [], nBins = getBinCount(stats.total)) {
  const { andWhere, groupExpr } = ctx.sql;
  const min = logarithmic ? Math.log10(stats.min) : stats.min;
  const max = logarithmic ? Math.log10(stats.max) : stats.max;
  const step = (max - min) / nBins;
  const valueExpr = logarithmic ? 'LOG10(label_size)' : 'label_size';

  const rows = await ctx.queryRows(`
    WITH labels AS (
      SELECT ${groupExpr()}, UNNEST(${filteredLabelAreasExpr(excludedIds)}) AS label_size
      FROM pp_data ${andWhere(ctx.where, labelCondition(excludedIds))}
    ),
    binned AS (
      SELECT __group__,
        LEAST(${nBins - 1}, GREATEST(0, CAST(FLOOR((${valueExpr} - ${min}) / ${step}) AS INTEGER))) AS bin
      FROM labels
    )
    SELECT __group__, bin, COUNT(*) AS frequency
    FROM binned
    GROUP BY __group__, bin
    ORDER BY __group__, bin
  `);
  return { rows, min, step, nBins };
}

// One filled step line per group, using the shared bin edges.
function buildTraces(ctx, histogram, logarithmic) {
  const { rows, min, step, nBins } = histogram;

  const frequencies = new Map();
  for (const r of rows) {
    const g = String(r.__group__);
    if (!frequencies.has(g)) frequencies.set(g, new Array(nBins).fill(0));
    frequencies.get(g)[Number(r.bin)] = Number(r.frequency);
  }

  const edges = Array.from({ length: nBins + 1 }, (_, i) => {
    const value = min + i * step;
    return logarithmic ? 10 ** value : value;
  });

  return ctx.groups.flatMap(g => {
    const counts = frequencies.get(String(g));
    if (!counts) return [];

    const x = [], y = [], customdata = [];
    for (let i = 0; i < nBins; i++) {
      const range = [edges[i], edges[i + 1]];
      x.push(...range);
      y.push(counts[i], counts[i]);
      customdata.push(range, range);
    }
    return [{
      type: 'scatter', mode: 'lines', fill: 'tozeroy', opacity: 0.6,
      name: ctx.groupLabel(g), x, y, customdata,
      line: { color: ctx.color.group(g), width: 1.5, shape: 'linear' },
      hovertemplate: 'Size range: %{customdata[0]:.4g} – %{customdata[1]:.4g}<br>' +
        'Label occurrences: %{y:d}<extra>%{fullData.name}</extra>',
    }];
  });
}

// Shared layout for the full plot and the overview tile.
function buildLayout(ctx, logarithmic, { mini = false, unit } = {}) {
  const legend = !mini && ctx.groups.length > 1;
  const ticks = mini ? { tickmode: 'auto', nticks: 4 } : logarithmic ? { dtick: 'D2' } : { nticks: 8 };
  return {
    xaxis: {
      title: mini ? 'Label size' : `Label size (${unit})`,
      type: logarithmic ? 'log' : 'linear',
      tickformat: '~s',
      ...ticks,
    },
    yaxis: { title: mini ? '' : 'Number of label occurrences', rangemode: 'tozero', tickformat: 'd', showticklabels: !mini },
    showlegend: legend,
    ...(legend ? { legend: ctx.plot.plotlyLegendConfig } : {}),
    ...(mini ? {} : { title: { text: 'Global Label Size Distribution' }, height: 420 }),
  };
}

function invariantRows(stats) {
  return [[stats.min.toLocaleString(), stats.total.toLocaleString()]];
}

// Linear/logarithmic toggle and bin count slider.
function buildControls(container) {
  const controls = buildControlsContainer(container);
  const logToggle = buildToggle(controls, { leftLabel: 'Linear bins', rightLabel: 'Logarithmic bins', checked: true });

  const binWrap = document.createElement('label');
  binWrap.style.cssText = 'display:flex;align-items:center;gap:8px';

  const binLabel = Object.assign(document.createElement('span'), { textContent: 'Bins:' });
  const binSlider = Object.assign(document.createElement('input'), {
    type: 'range', className: 'form-range', min: '5', max: String(MAX_BINS), step: '1', value: '20',
  });
  binSlider.style.width = '120px';
  binSlider.setAttribute('aria-label', 'Number of bins');

  const binValue = Object.assign(document.createElement('span'), { textContent: binSlider.value });
  binSlider.addEventListener('input', () => { binValue.textContent = binSlider.value; });

  binWrap.append(binLabel, binSlider, binValue);
  controls.appendChild(binWrap);
  return { controls, logToggle, binSlider };
}

export default {
  id: 'label-size-distribution',
  label: 'Global Label Size Distribution',
  shortLabel: 'Label Sizes',
  group: 'Labels',
  segmentationTypes: ['semantic', 'instance'],
  scope: 'image',
  required_inputs: ['label_areas', 'label_ids'],

  info: [
    'Shows the pooled size distribution of label occurrences.',
    'Each label occurrence contributes one size value.',
    'A label occurrence is one label ID in one mask.',
    'Disconnected regions with the same ID in a mask are counted together.',
    'Sizes are measured in pixels or voxels.',
    '',
    '**Segmentation type**',
    'For instance segmentation, label sizes usually represent individual object sizes.',
    'For semantic segmentation, label sizes represent total class areas or volumes.',
    '',
    '**Display mode**',
    '- **Linear** – equally spaced size intervals.',
    '- **Logarithmic** – logarithmically spaced size intervals.',
    '',
    '**Exclude label IDs**',
    'Selected label IDs can be excluded from the distribution.',
    'By default, all label IDs are included.',
    'No assumptions are made about which label ID represents the background.',
    '',
    'The number of bins can be adjusted from 5 to 100.',
    'The overview uses an adaptive bin count.',
    'Group histograms use shared bin boundaries.',
    'If all label occurrences have the same size, a table is shown instead.',
  ].join('\n'),

  requires(schema) {
    return schema.allCols.includes('label_areas') && schema.allCols.includes('label_ids');
  },

  async overviewMessage(ctx) {
    const [stats, unit] = await Promise.all([querySizeStats(ctx), querySizeUnit(ctx)]);
    if (!stats.total) return 'No label data available.';

    if (stats.min === stats.max) {
      return `All <strong>${stats.total.toLocaleString()}</strong> label occurrences have a size of ` +
        `<strong>${stats.min.toLocaleString()}</strong> ${unit}.`;
    }
    return `<strong>${stats.total.toLocaleString()}</strong> label occurrences with sizes ranging from ` +
      `<strong>${stats.min.toLocaleString()}</strong> to <strong>${stats.max.toLocaleString()}</strong> ${unit}.`;
  },

  async overviewPlot(container, ctx) {
    const stats = await querySizeStats(ctx);
    if (!stats.total) return false;

    if (stats.min === stats.max) {
      ctx.plot.tilePreviewTable(container, ['Label size', 'Label occurrences'], invariantRows(stats));
      return true;
    }

    const histogram = await queryHistogram(ctx, stats, true);
    ctx.plot.appendMini(container, buildTraces(ctx, histogram, true), buildLayout(ctx, true, { mini: true }));
    return true;
  },

  async render(container, ctx) {
    const [labelIds, unit] = await Promise.all([queryLabelIds(ctx), querySizeUnit(ctx)]);
    const { controls, logToggle, binSlider } = buildControls(container);

    const plotRoot = document.createElement('div');
    container.appendChild(plotRoot);

    // Stats and histograms are cached for the current ID selection.
    let excludedIds = [];
    let stats = null;
    const histogramCache = new Map();

    async function draw() {
      const logarithmic = logToggle.checked;
      const nBins = Number(binSlider.value);
      const key = `${logarithmic}:${nBins}`;

      logToggle.disabled = true;
      binSlider.disabled = true;
      selector.setDisabled(true);
      try {
        stats ??= await querySizeStats(ctx, excludedIds);

        for (const plot of plotRoot.querySelectorAll('.js-plotly-plot')) {
          Plotly.purge(plot);
        }
        plotRoot.replaceChildren();

        if (!stats.total) {
          const message = excludedIds.length
            ? 'No labels remain after excluding the selected IDs.'
            : 'No label data available.';
          plotRoot.innerHTML = `<div class="no-data">${message}</div>`;
          return;
        }

        if (stats.min === stats.max) {
          ctx.plot.invariantTable(plotRoot, {
            title: 'Label sizes with no variance',
            headers: [`Label size (${unit})`, 'Number of label occurrences'],
            rows: invariantRows(stats),
          });
          return;
        }

        if (!histogramCache.has(key)) {
          histogramCache.set(key, await queryHistogram(ctx, stats, logarithmic, excludedIds, nBins));
          if (histogramCache.size > HISTOGRAM_CACHE_SIZE) histogramCache.delete(histogramCache.keys().next().value);
        }

        ctx.plot.append(plotRoot, buildTraces(ctx, histogramCache.get(key), logarithmic), buildLayout(ctx, logarithmic, { unit }));
      } catch (error) {
        console.error('Label size distribution:', error);
        plotRoot.innerHTML = '<div class="no-data">Could not calculate label size distribution.</div>';
      } finally {
        logToggle.disabled = false;
        binSlider.disabled = false;
        selector.setDisabled(false);
      }
    }

    // A new ID selection invalidates the caches.
    const selector = buildLabelIdSelector(controls, labelIds, selectedIds => {
      excludedIds = selectedIds;
      stats = null;
      histogramCache.clear();
      return draw();
    });

    logToggle.addEventListener('change', draw);
    binSlider.addEventListener('change', draw);
    await draw();
  },
};
