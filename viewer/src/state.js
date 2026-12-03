import { DEFAULT_PALETTE } from './constants.js';

/**
 * Minimal pub/sub state store.
 *
 * Events:
 *   'render'  - re-render all plugins with current state (palette changed, etc.)
 *   'query'   - full re-query + re-render (filter/groupby/dimensions changed)
 */

export const state = {
  palette:          DEFAULT_PALETTE,
  groupCol:         null,     // string|null
  filter:           { col: '', op: '', val: '' },
  dimensions:       {},       // { dimLetter: idx }   e.g. { t: '0', c: '1' }
  showSignificance: false,
  hiddenWidgets:    new Set(), // set of plugin IDs to hide
  openedWidgets:    new Set(), // overview gallery: plugin IDs expanded in place
  /** When true, plugins render an optional friendly intro box before their content. */
  overviewMode:     true,
  /** Default open/closed state for widget info panels; per-widget ⓘ button can still override. */
  showInfo:          true,
  /** Offline snapshot bundle: sidebar is read-only and URL sync is disabled */
  sidebarLocked:    false,
  segmentationType: 'all',
};

const listeners = {};

export function on(event, fn) {
  (listeners[event] ??= new Set()).add(fn);
}

export function off(event, fn) {
  listeners[event]?.delete(fn);
}

export function emit(event) {
  listeners[event]?.forEach(fn => fn());
}

/** Merge patch into state and optionally fire an event. */
export function setState(patch, event = null) {
  Object.assign(state, patch);
  if (event) emit(event);
}

export function resetState(defaultGroupCol) {
  state.palette          = 'tab10';
  state.groupCol         = defaultGroupCol;
  state.filter           = { col: '', op: '', val: '' };
  state.dimensions       = {};
  state.showSignificance = false;
  state.overviewMode     = true;
  state.showInfo          = true;
  state.openedWidgets    = new Set();
  state.hiddenWidgets    = new Set();
  state.segmentationType = 'all';
  emit('query');
}
