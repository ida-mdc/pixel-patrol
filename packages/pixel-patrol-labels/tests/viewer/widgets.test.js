import { describe, it, expect } from 'vitest';

import extension from '../../src/pixel_patrol_labels/viewer/extension.json';

const modules = import.meta.glob(
  '../../src/pixel_patrol_labels/viewer/label_*.js',
  { eager: true },
);

const widgets = extension.plugins.map(file => {
  const path = `../../src/pixel_patrol_labels/viewer/${file.replace(/^\.\//, '')}`;
  return modules[path].default;
});

function schema(over = {}) {
  return {
    metricCols: [],
    dimCols: [],
    groupCols: [],
    dimensionInfo: {},
    allCols: [],
    blobCols: [],
    ...over,
  };
}

describe('widget set', () => {
  it('discovers the shipped label widgets', () => {
    expect(widgets.length).toBeGreaterThanOrEqual(6);
  });

  it('every widget has a unique id', () => {
    const ids = widgets.map(plugin => plugin.id);
    expect(new Set(ids).size).toBe(ids.length);
  });
});

describe('widget contract', () => {
  it.each(widgets.map(plugin => [plugin.id, plugin]))(
    '%s satisfies the plugin contract',
    (_name, plugin) => {
      expect(typeof plugin.id).toBe('string');
      expect(plugin.id.length).toBeGreaterThan(0);

      expect(typeof plugin.label).toBe('string');
      expect(plugin.label.length).toBeGreaterThan(0);

      expect(typeof plugin.requires).toBe('function');
      expect(typeof plugin.render).toBe('function');

      if ('overviewMessage' in plugin) {
        expect(typeof plugin.overviewMessage).toBe('function');
      }

      if ('overviewPlot' in plugin) {
        expect(typeof plugin.overviewPlot).toBe('function');
      }
    },
  );

  it('every widget hides itself when given an empty schema', () => {
    for (const plugin of widgets) {
      expect(plugin.requires(schema())).toBe(false);
    }
  });
});

const ENABLING_SCHEMA = {
  'label-presence': {
    allCols: ['label_ids'],
  },
  'label-count': {
    allCols: ['label_count', 'label_ids'],
  },
  'label-size-distribution': {
    allCols: ['label_ids', 'label_areas'],
  },
  'label-size-distribution-per-id': {
    allCols: ['label_ids', 'label_areas'],
  },
  'label-size-statistics': {
    allCols: ['label_ids', 'label_areas', 'label_mean_size'],
    metricCols: ['label_mean_size'],
  },
  'label-area-composition': {
    allCols: ['label_ids', 'label_areas'],
  },
};

describe('widget requires()', () => {
  it('every shipped widget has an enabling-schema case', () => {
    const ids = new Set(widgets.map(plugin => plugin.id));
    expect(new Set(Object.keys(ENABLING_SCHEMA))).toEqual(ids);
  });

  it.each(widgets.map(plugin => [plugin.id, plugin]))(
    '%s shows itself once its required columns are present',
    (id, plugin) => {
      expect(plugin.requires(schema(ENABLING_SCHEMA[id]))).toBe(true);
    },
  );

  it('every label widget stays hidden on an intensity-only schema', () => {
    const intensitySchema = schema({
      allCols: ['mean_intensity', 'min_intensity', 'max_intensity'],
      metricCols: ['mean_intensity', 'min_intensity', 'max_intensity'],
    });

    for (const plugin of widgets) {
      expect(plugin.requires(intensitySchema)).toBe(false);
    }
  });
});