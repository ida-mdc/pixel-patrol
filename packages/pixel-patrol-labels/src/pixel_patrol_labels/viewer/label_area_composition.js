import {
sortLabelIds,
buildControlsContainer,
buildToggle,
querySizeUnit,
} from './shared.js';


// ---------------------------------------------------------------------------
// Query label areas
// ---------------------------------------------------------------------------

async function queryLabelAreas(ctx) {
const { andWhere, groupExpr } = ctx.sql;

return ctx.queryRows(`
    WITH expanded_labels AS (
    SELECT
        ${groupExpr()},
        UNNEST("label_ids") AS label_id,
        UNNEST("label_areas") AS label_area
    FROM pp_data
    ${andWhere(
        ctx.where,
        '"label_ids" IS NOT NULL AND "label_areas" IS NOT NULL'
    )}
    )

    SELECT
    __group__,
    CAST(label_id AS VARCHAR) AS label_id,
    SUM(label_area) AS total_area
    FROM expanded_labels
    WHERE label_id IS NOT NULL
    AND label_area IS NOT NULL
    GROUP BY 1, 2
`);
}


// ---------------------------------------------------------------------------
// Prepare composition data
// ---------------------------------------------------------------------------

function prepareData(ctx, rows) {
const ids = new Set();
const totals = new Map();
const areas = new Map();

for (const row of rows) {
    const group = String(row.__group__);
    const id = String(row.label_id);
    const area = Number(row.total_area);

    ids.add(id);

    totals.set(
    group,
    (totals.get(group) ?? 0) + area
    );

    if (!areas.has(group)) {
    areas.set(group, new Map());
    }

    areas.get(group).set(id, area);
}

const groups = ctx.groups
    .map(String)
    .filter(group => (totals.get(group) ?? 0) > 0);

const labelIds = sortLabelIds([...ids]);

const colors = ctx.color.getColors(
    ctx.state.palette,
    labelIds.length
);

return {
    ids: labelIds,
    groups,
    totals,
    areas,
    colors,
};
}


// ---------------------------------------------------------------------------
// Plot traces
// ---------------------------------------------------------------------------

function buildTraces(ctx, data, relative, mini = false, unit = 'pixels / voxels') {
return data.ids.map((id, index) => {
    const absoluteAreas = data.groups.map(group =>
    data.areas.get(group)?.get(id) ?? 0
    );

    const relativeAreas = data.groups.map((group, i) =>
    absoluteAreas[i] / data.totals.get(group)
    );

    return {
    type: 'bar',

    orientation: 'h',

    name: `ID ${id}`,

    x: relative ? relativeAreas : absoluteAreas,

    y: data.groups,

    marker: {
        color: mini
            ? data.groups.map(group => ctx.color.group(group))
            : data.colors[index],

        ...(mini ? {
            line: {
            color: '#ffffff',
            width: 0.8,
            },
        } : {}),
        },

    customdata: data.groups.map((group, i) => [
        ctx.groupLabel(group),
        absoluteAreas[i],
        relativeAreas[i],
    ]),

    ...(mini ? {
        hoverinfo: 'skip',
    } : {
        hovertemplate:
        '%{customdata[0]}<br>' +
        'Label ID: ' + id + '<br>' +
        `Absolute area: %{customdata[1]:,d} ${unit}<br>` +
        'Relative area: %{customdata[2]:.2%}' +
        '<extra></extra>',
    }),
    };
});
}


// ---------------------------------------------------------------------------
// Plot layout
// ---------------------------------------------------------------------------

function buildLayout(ctx, data, relative, mini = false, unit = 'pixels / voxels') {
const groupLabels = data.groups.map(group =>
    ctx.groupLabel(group)
);

// Plotly positions legends relative to the plot area; convert pixels to that unit.
const axisSpace = 70;
const legendRows = Math.ceil(data.ids.length / 8);
const legendSpace = Math.min(160, 20 + legendRows * 20);
const plotHeight = Math.max(120, data.groups.length * 55);

return {
    barmode: 'stack',

    bargap: 0.35,

    xaxis: {
        title: {
        text: mini
            ? ''
            : relative
            ? `Percentage of ${unit}`
            : `Number of ${unit}`,
        standoff: 10,
        },

        automargin: true,

    rangemode: 'tozero',

    tickformat: relative ? '.0%' : ',d',

    ...(relative ? {
        range: [0, 1],
    } : {}),
    },

    yaxis: {
    type: 'category',

    categoryorder: 'array',

    categoryarray: data.groups,

    autorange: 'reversed',

    tickmode: 'array',

    tickvals: data.groups,

    ticktext: groupLabels,

    showticklabels: !mini,
    },

    showlegend: !mini,

    ...(mini ? {} : {
    title: {
        text: 'Label Area Composition',
    },

    height: 100 + plotHeight + axisSpace + legendSpace,

    margin: {
    t: 100,
    b: axisSpace + legendSpace,
    },

    legend: {
    orientation: 'h',
    traceorder: 'normal',
    x: 0,
    xanchor: 'left',
    y: -axisSpace / plotHeight,
    yanchor: 'top',
    },
    }),
};
}


// ---------------------------------------------------------------------------
// Full plot
// ---------------------------------------------------------------------------

function renderComposition(container, ctx, data, relative, unit) {
if (!data.ids.length || !data.groups.length) {
    container.textContent = 'No label area data available.';
    return;
}

return ctx.plot.append(
    container,
    buildTraces(ctx, data, relative, false, unit),
    buildLayout(ctx, data, relative, false, unit)
);
}


// ---------------------------------------------------------------------------
// Widget
// ---------------------------------------------------------------------------

export default {
id: 'label-area-composition',
label: 'Label Area Composition',
shortLabel: 'Label Composition',
group: 'Labels',
segmentationTypes: ['semantic'],
scope: 'image',
required_inputs: [
    'label_ids',
    'label_areas',
],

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
    return (
    schema.allCols.includes('label_ids') &&
    schema.allCols.includes('label_areas')
    );
},


// -------------------------------------------------------------------------
// Overview message
// -------------------------------------------------------------------------

async overviewMessage() {
    return 'Absolute or relative area occupied by each label ID.';
},


// -------------------------------------------------------------------------
// Overview plot
// -------------------------------------------------------------------------

async overviewPlot(container, ctx) {
    const rows = await queryLabelAreas(ctx);
    const data = prepareData(ctx, rows);

    if (!data.ids.length || !data.groups.length) {
    return false;
    }

    ctx.plot.appendMini(
    container,
    buildTraces(ctx, data, true, true),
    buildLayout(ctx, data, true, true)
    );

    return true;
},


// -------------------------------------------------------------------------
// Full widget
// -------------------------------------------------------------------------

async render(container, ctx) {
    const rows = await queryLabelAreas(ctx);
    const data = prepareData(ctx, rows);
    const unit = await querySizeUnit(ctx);

    if (!data.ids.length || !data.groups.length) {
    container.textContent = 'No label area data available.';
    return;
    }

    const controls = buildControlsContainer(container);

    const relativeToggle = buildToggle(controls, {
    leftLabel: 'Absolute area',
    rightLabel: 'Relative area',
    checked: true,
    });

    const plotRoot = document.createElement('div');
    container.appendChild(plotRoot);

    function draw() {
    const relative = relativeToggle.checked;

    for (const plot of plotRoot.querySelectorAll(
        '.js-plotly-plot'
    )) {
        Plotly.purge(plot);
    }

    plotRoot.replaceChildren();

    renderComposition(
        plotRoot,
        ctx,
        data,
        relative,
        unit
    );
    }

    relativeToggle.addEventListener('change', draw);

    draw();
},
};