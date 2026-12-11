import { describe, it, expect } from 'vitest';
import {
  sortLabelIds, queryLabelIds,
  filteredLabelIdsExpr, filteredLabelAreasExpr, filteredLabelCountExpr,
} from '../../src/pixel_patrol_labels/viewer/shared.js';

function makeCtx(rows = []) {
  return {
    where: '',
    sql: { andWhere: (where, cond) => (cond ? `WHERE ${cond}` : where) },
    queryRows: async () => rows,
  };
}

describe('sortLabelIds', () => {
  it('sorts label IDs numerically', () => {
    expect(sortLabelIds(['10', '2', '1'])).toEqual(['1', '2', '10']);
  });

  it('handles negative IDs and zero', () => {
    expect(sortLabelIds(['2', '-1', '0', '-10'])).toEqual(['-10', '-1', '0', '2']);
  });

  it('preserves precision for large integer IDs', () => {
    expect(sortLabelIds(['18446744073709551615', '9007199254740993', '9007199254740992']))
      .toEqual(['9007199254740992', '9007199254740993', '18446744073709551615']);
  });

  it('does not mutate the input array', () => {
    const ids = ['10', '2', '1'];
    sortLabelIds(ids);
    expect(ids).toEqual(['10', '2', '1']);
  });

  it('handles an empty list', () => {
    expect(sortLabelIds([])).toEqual([]);
  });
});

describe('queryLabelIds', () => {
  it('returns normalized, unique and sorted label IDs', async () => {
    const ctx = makeCtx([{ label_id: '10' }, { label_id: '2' }, { label_id: '02' }, { label_id: '0' }]);
    expect(await queryLabelIds(ctx)).toEqual(['0', '2', '10']);
  });

  it('returns an empty list when no labels are found', async () => {
    expect(await queryLabelIds(makeCtx())).toEqual([]);
  });
});

describe('label exclusion expressions', () => {
  it('reuses the original columns when no IDs are excluded', () => {
    expect(filteredLabelIdsExpr()).toBe('"label_ids"');
    expect(filteredLabelAreasExpr()).toBe('"label_areas"');
    expect(filteredLabelCountExpr()).toBe('"label_count"');
  });

  it('filters label IDs using the selected exclusions', () => {
    const expr = filteredLabelIdsExpr(['0', '2']);
    expect(expr).toContain('list_filter(');
    expect(expr).toContain('"label_ids"');
    expect(expr).toContain("['0'::HUGEINT, '2'::HUGEINT]");
    expect(expr).toContain('id::HUGEINT');
  });

  it('filters label areas using the corresponding label IDs', () => {
    const expr = filteredLabelAreasExpr(['2']);
    expect(expr).toContain('list_filter(');
    expect(expr).toContain('"label_areas"');
    expect(expr).toContain("['2'::HUGEINT]");
    expect(expr).toContain('"label_ids"[i]::HUGEINT');
  });

  it('counts the remaining label IDs after exclusion', () => {
    expect(filteredLabelCountExpr(['0'])).toBe(`len(${filteredLabelIdsExpr(['0'])})`);
  });

  it('normalizes duplicate IDs and preserves large integer IDs', () => {
    expect(filteredLabelIdsExpr(['02', '2', '18446744073709551615']))
      .toContain("['2'::HUGEINT, '18446744073709551615'::HUGEINT]");
  });

  it.each(['1.5', 'abc'])('rejects invalid label ID %s', id => {
    expect(() => filteredLabelIdsExpr([id])).toThrow('Invalid label ID');
  });
});
