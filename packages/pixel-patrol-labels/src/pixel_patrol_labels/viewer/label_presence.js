import {
  sortLabelIds,
  buildControlsContainer,
  buildToggle,
} from './shared.js';


// ---------------------------------------------------------------------------
// Query label presence
// ---------------------------------------------------------------------------

async function queryLabelPresence(ctx) {
  const { andWhere, groupExpr } = ctx.sql;

  const rows = await ctx.queryRows(`
    WITH valid_masks AS (
      SELECT
        ${groupExpr()},
        "label_ids"
      FROM pp_data
      ${andWhere(ctx.where, '"label_ids" IS NOT NULL')}
    ),

    group_totals AS (
      SELECT
        __group__,
        COUNT(*) AS mask_count
      FROM valid_masks
      GROUP BY 1
    ),

    expanded_labels AS (
      SELECT
        __group__,
        UNNEST(list_distinct("label_ids")) AS label_id
      FROM valid_masks
    ),

    presence AS (
      SELECT
        __group__,
        CAST(label_id AS VARCHAR) AS label_id,
        COUNT(*) AS presence_count
      FROM expanded_labels
      WHERE label_id IS NOT NULL
      GROUP BY 1, 2
    )

    SELECT
      g.__group__,
      g.mask_count,
      p.label_id,
      COALESCE(p.presence_count, 0) AS presence_count
    FROM group_totals AS g
    LEFT JOIN presence AS p
      ON g.__group__ IS NOT DISTINCT FROM p.__group__
  `);

  return rows;
}


// ---------------------------------------------------------------------------
// Prepare presence data
// ---------------------------------------------------------------------------

function prepareData(rows) {
  const ids = new Set();
  const totals = new Map();
  const frequencies = new Map();

  for (const row of rows) {
    const group = String(row.__group__);

    totals.set(group, Number(row.mask_count));

    if (row.label_id == null) {
      continue;
    }

    const id = String(row.label_id);

    ids.add(id);

    if (!frequencies.has(group)) {
      frequencies.set(group, new Map());
    }

    frequencies.get(group).set(
      id,
      Number(row.presence_count)
    );
  }

  return {
    ids: sortLabelIds([...ids]),
    totals,
    frequencies,
  };
}


// ---------------------------------------------------------------------------
// Plot traces
// ---------------------------------------------------------------------------

function buildTraces(ctx, data, relative, mini = false) {
  const traces = ctx.plot.groupedBarTraces(
    data.ids,

    (id, group) => {
      const key = String(group);

      const count =
        data.frequencies.get(key)?.get(id) ?? 0;

      const total = data.totals.get(key) ?? 0;

      return relative
        ? (total > 0 ? count / total : 0)
        : count;
    },

    { mini }
  );

  return traces
    .filter((_, index) =>
      data.totals.has(String(ctx.groups[index]))
    )
    .map(trace => ({
      ...trace,

      ...(mini ? {} : {
        hovertemplate:
          'Label ID: %{x}<br>' +
          (
            relative
              ? 'Presence: %{y:.1%}'
              : 'Number of masks: %{y:d}'
          ) +
          '<extra>%{fullData.name}</extra>',
      }),
    }));
}


// ---------------------------------------------------------------------------
// Plot layout
// ---------------------------------------------------------------------------

function buildLayout(ctx, data, relative, mini = false) {
  const numGroups = ctx.groups.filter(
    group => data.totals.has(String(group))
  ).length;

  return {
    barmode: 'group',

    xaxis: {
      title: 'Label ID',
      type: 'category',
      categoryorder: 'array',
      categoryarray: data.ids,
      automargin: true,
    },

    yaxis: {
      title: mini
        ? ''
        : relative
          ? 'Percentage of masks'
          : 'Number of masks',

      rangemode: 'tozero',

      tickformat: relative ? '.0%' : 'd',

      showticklabels: !mini,

      ...(relative ? {
        range: [0, 1],
      } : {}),
    },

    showlegend: !mini && numGroups > 1,

    ...(mini ? {} : {
      title: {
        text: 'Label Presence',
      },

      height: 420,
    }),
  };
}


// ---------------------------------------------------------------------------
// Full plot
// ---------------------------------------------------------------------------

async function renderPresence(
  container,
  ctx,
  data,
  relative
) {
  if (!data.totals.size) {
    container.innerHTML =
      '<div class="no-data">No label data available.</div>';

    return;
  }

  if (!data.ids.length) {
    container.innerHTML =
      '<div class="no-data">No label IDs present.</div>';

    return;
  }

  return ctx.plot.append(
    container,
    buildTraces(ctx, data, relative),
    buildLayout(ctx, data, relative)
  );
}


// ---------------------------------------------------------------------------
// Widget
// ---------------------------------------------------------------------------

export default {
  id: 'label-presence',
  label: 'Label Presence',
  shortLabel: 'Label Presence',
  group: 'Labels',
  segmentationTypes: ['semantic'],
  scope: 'image',
  required_inputs: [
    'label_ids',
  ],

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


  // -------------------------------------------------------------------------
  // Overview message
  // -------------------------------------------------------------------------

  async overviewMessage(ctx) {
    const rows = await queryLabelPresence(ctx);
    const data = prepareData(rows);

    if (!data.totals.size) {
      return 'No label data available.';
    }

    const totalMasks = [...data.totals.values()]
      .reduce((sum, count) => sum + count, 0);

    return (
      `<strong>${data.ids.length.toLocaleString()}</strong>` +
      ' distinct label IDs across ' +
      `<strong>${totalMasks.toLocaleString()}</strong>` +
      ' masks with label data.'
    );
  },


  // -------------------------------------------------------------------------
  // Overview plot
  // -------------------------------------------------------------------------

  async overviewPlot(container, ctx) {
    const rows = await queryLabelPresence(ctx);
    const data = prepareData(rows);

    if (!data.ids.length) {
      return false;
    }

    await ctx.plot.appendMini(
      container,
      buildTraces(ctx, data, false, true),
      buildLayout(ctx, data, false, true)
    );

    return true;
  },


  // -------------------------------------------------------------------------
  // Full widget
  // -------------------------------------------------------------------------

  async render(container, ctx) {
    const rows = await queryLabelPresence(ctx);
    const data = prepareData(rows);

    if (!data.totals.size || !data.ids.length) {
      await renderPresence(container, ctx, data, true);
      return;
    }

    const controls = buildControlsContainer(container);

    const relativeToggle = buildToggle(controls, {
      leftLabel: 'Absolute presence',
      rightLabel: 'Relative presence',
      checked: false,
    });

    const plotRoot = document.createElement('div');
    container.appendChild(plotRoot);


    async function draw() {
      const relative = relativeToggle.checked;

      relativeToggle.disabled = true;

      try {
        for (const plot of plotRoot.querySelectorAll(
          '.js-plotly-plot'
        )) {
          Plotly.purge(plot);
        }

        plotRoot.replaceChildren();

        await renderPresence(
          plotRoot,
          ctx,
          data,
          relative
        );

      } finally {
        relativeToggle.disabled = false;
      }
    }


    async function redraw() {
      try {
        await draw();

      } catch (error) {
        console.error('Label presence:', error);

        plotRoot.textContent =
          'Could not render label presence.';
      }
    }

    relativeToggle.addEventListener('change', redraw);

    await redraw();
  },
};