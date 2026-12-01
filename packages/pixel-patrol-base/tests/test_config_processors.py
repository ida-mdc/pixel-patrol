"""
Tests for processor selection configuration (included/excluded).

Uses processor NAME values ("raster-basic", "raster-histogram", "thumbnail") which is
what the production filtering code in project.py matches against, not class names.
"""

import re

import pytest

from pixel_patrol_base.core.processing_config import ProcessingConfig
from pixel_patrol_base.core.project import _filter_processors as _apply_processor_filter
from pixel_patrol_base.plugin_registry import discover_processor_plugins


class TestProcessorSelection:

    def test_processors_included(self):
        """Only the processor with the matching NAME survives the filter."""
        config = ProcessingConfig(processors_included={"raster-basic"})
        filtered = _apply_processor_filter(discover_processor_plugins(), config)

        assert len(filtered) == 1
        assert filtered[0].NAME == "raster-basic"

    def test_processors_excluded(self):
        """The excluded processor must not appear; others must survive."""
        config = ProcessingConfig(processors_excluded={"raster-histogram"})
        filtered = _apply_processor_filter(discover_processor_plugins(), config)

        names = {p.NAME for p in filtered}
        assert "raster-histogram" not in names
        assert "raster-basic" in names

    def test_processors_default_all(self):
        """Default config returns all processors unchanged."""
        all_processors = discover_processor_plugins()
        filtered = _apply_processor_filter(all_processors, ProcessingConfig())

        assert len(filtered) == len(all_processors)

    def test_processors_included_takes_precedence(self):
        """When both sets are given, included wins and excluded is ignored."""
        config = ProcessingConfig(
            processors_included={"raster-basic"},
            processors_excluded={"raster-basic"},
        )
        filtered = _apply_processor_filter(discover_processor_plugins(), config)

        assert len(filtered) == 1
        assert filtered[0].NAME == "raster-basic"

    @pytest.mark.parametrize("field", ["processors_included", "processors_excluded"])
    def test_unknown_processor_raises_with_available_names(self, field):
        processors = discover_processor_plugins()
        available = ", ".join(sorted(p.NAME for p in processors))
        with pytest.raises(ValueError, match=re.escape(f"Unknown processor(s): nope. Available: {available}.")):
            _apply_processor_filter(processors, ProcessingConfig(**{field: {"nope"}}))

    def test_unknown_name_in_ignored_exclude_list_raises(self):
        processors = discover_processor_plugins()
        config = ProcessingConfig(processors_included={processors[0].NAME}, processors_excluded={"nope"})
        with pytest.raises(ValueError, match="Unknown processor"):
            _apply_processor_filter(processors, config)

    def test_configuration_defaults(self):
        """ProcessingConfig starts with empty include/exclude sets."""
        config = ProcessingConfig()

        assert config.processors_included == set()
        assert config.processors_excluded == set()


class TestProcessorKindSelection:

    def test_label_kind_excludes_intensity_processors(self):
        config = ProcessingConfig(record_kind="label")
        filtered = _apply_processor_filter(
            discover_processor_plugins(), config
        )
        names = {p.NAME for p in filtered}

        assert "raster-basic" not in names
        assert "raster-histogram" not in names
        assert "thumbnail" in names

    def test_intensity_kind_keeps_intensity_processors(self):
        config = ProcessingConfig(record_kind="intensity")
        filtered = _apply_processor_filter(
            discover_processor_plugins(), config
        )
        names = {p.NAME for p in filtered}

        assert "raster-basic" in names
        assert "raster-histogram" in names
        assert "thumbnail" in names

    def test_label_kind_filters_explicitly_included_processor(self):
        config = ProcessingConfig(
            record_kind="label",
            processors_included={"raster-basic"},
        )
        filtered = _apply_processor_filter(
            discover_processor_plugins(), config
        )

        assert filtered == []

    def test_label_kind_filters_mixed_processor_selection(self):
        config = ProcessingConfig(
            record_kind="label",
            processors_included={"raster-basic", "thumbnail"},
        )
        filtered = _apply_processor_filter(
            discover_processor_plugins(), config
        )

        assert len(filtered) == 1
        assert filtered[0].NAME == "thumbnail"

    def test_label_kind_respects_processor_exclusion(self):
        config = ProcessingConfig(
            record_kind="label",
            processors_excluded={"thumbnail"},
        )
        filtered = _apply_processor_filter(
            discover_processor_plugins(), config
        )
        names = {p.NAME for p in filtered}

        assert "thumbnail" not in names
        assert "raster-basic" not in names
        assert "raster-histogram" not in names

    def test_record_kind_default(self):
        assert ProcessingConfig().record_kind is None