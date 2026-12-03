// /**
//  * Check whether a plugin is applicable to the current schema.
//  */
// export function isPluginApplicable(plugin, schema) {
//   try {
//     return plugin.requires(schema);
//   } catch {
//     return false;
//   }
// }

/**
 * Check whether a plugin supports the selected segmentation type.
 * Plugins without segmentation restrictions remain available.
 */
export function isSegmentationCompatible(plugin, segmentationType = 'all') {
  return (
    segmentationType === 'all' ||
    !plugin.segmentationTypes ||
    plugin.segmentationTypes.includes(segmentationType)
  );
}

// /**
//  * Check whether a plugin is visible under the current viewer settings.
//  */
// export function isPluginVisible(plugin, schema, state) {
//   return (
//     isPluginApplicable(plugin, schema) &&
//     !state.hiddenWidgets.has(plugin.id) &&
//     isSegmentationCompatible(plugin, state.segmentationType)
//   );
// }