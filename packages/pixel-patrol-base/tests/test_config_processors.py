"""
Tests for processor selection configuration (included/excluded).

Uses processor NAME values ("raster-basic", "raster-histogram", "thumbnail") which is
what the production filtering code in project.py matches against, not class names.
"""

import re

import pytest

from pixel_patrol_base.core.contracts import ChunkKind
from pixel_patrol_base.core.processing import resolve_processor_dependencies
from pixel_patrol_base.core.processing_config import ProcessingConfig
from pixel_patrol_base.core.project import _filter_processors as _apply_processor_filter
from pixel_patrol_base.core.specs import RecordSpec
from pixel_patrol_base.exceptions import UserValueError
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


def _proc(name, requires=(), chunk_kind=ChunkKind.LEAF, input_spec=None):
    return type(name, (), {
        "NAME": name,
        "REQUIRED_PROCESSORS": requires,
        "CHUNK_KIND": chunk_kind,
        "INPUT": input_spec or RecordSpec(axes={"X", "Y"}, kinds={"intensity"}),
    })()


class TestProcessorDependencies:

    def test_topological_order(self):
        c = _proc("c", requires=("b",))
        b = _proc("b", requires=("a",))
        a = _proc("a")
        ordered = resolve_processor_dependencies([c, b, a])
        assert [p.NAME for p in ordered] == ["a", "b", "c"]

    def test_missing_dependency_raises_user_error(self):
        b = _proc("b", requires=("a",))
        with pytest.raises(UserValueError, match="requires processor\\(s\\) not enabled: a"):
            resolve_processor_dependencies([b])

    def test_filter_excluding_dependency_raises_user_error(self):
        a = _proc("a")
        b = _proc("b", requires=("a",))
        with pytest.raises(UserValueError, match="requires processor\\(s\\) not enabled: a"):
            _apply_processor_filter([a, b], ProcessingConfig(processors_excluded={"a"}))

    @pytest.mark.parametrize("procs", [
        [_proc("a", requires=("a",))],
        [_proc("a", requires=("b",)), _proc("b", requires=("a",))],
    ], ids=["self_cycle", "mutual_cycle"])
    def test_cycle_raises_value_error(self, procs):
        with pytest.raises(ValueError, match="Cyclic processor dependency") as exc_info:
            resolve_processor_dependencies(procs)
        assert not isinstance(exc_info.value, UserValueError)

    @pytest.mark.parametrize("dep_kind,proc_kind", [
        (ChunkKind.MEMORY, ChunkKind.LEAF),
        (ChunkKind.MEMORY, ChunkKind.MEMORY),
    ], ids=["memory_to_leaf", "memory_to_memory"])
    def test_non_leaf_dependency_raises_value_error(self, dep_kind, proc_kind):
        a = _proc("a", chunk_kind=dep_kind)
        b = _proc("b", requires=("a",), chunk_kind=proc_kind)
        with pytest.raises(ValueError, match="only supported for LEAF processors"):
            resolve_processor_dependencies([a, b])

    @pytest.mark.parametrize("dep_in,proc_in,match", [
        (RecordSpec(axes={"X", "Y", "S"}, kinds={"intensity"}),
         RecordSpec(axes={"X", "Y"}, kinds={"intensity"}),
         "INPUT.axes"),
        (RecordSpec(axes={"X", "Y"}, kinds={"intensity"}, capabilities={"spatial-2d"}),
         RecordSpec(axes={"X", "Y"}, kinds={"intensity"}),
         "INPUT.capabilities"),
        (RecordSpec(axes={"X", "Y"}, kinds={"intensity"}),
         RecordSpec(axes={"X", "Y"}, kinds={"intensity", "label"}),
         "not matched"),
        (RecordSpec(axes={"X", "Y"}, kinds={"intensity"}),
         RecordSpec(axes={"X", "Y"}, kinds={"intensity", "label"}, kind_patterns=[re.compile("intensity")]),
         "not matched"),
        (RecordSpec(axes={"X", "Y"}, kinds={"intensity"}),
         RecordSpec(axes={"X", "Y"}, kinds=None),
         "cannot be unrestricted"),
    ], ids=["missing_axis", "missing_capability", "extra_kind", "extra_kind_with_patterns", "unrestricted_kinds"])
    def test_looser_input_raises_value_error(self, dep_in, proc_in, match):
        a = _proc("a", input_spec=dep_in)
        b = _proc("b", requires=("a",), input_spec=proc_in)
        with pytest.raises(ValueError, match=match):
            resolve_processor_dependencies([a, b])

    @pytest.mark.parametrize("dep_in,proc_in", [
        (RecordSpec(axes=set(), kinds={"intensity"}),
         RecordSpec(axes={"X", "Y"}, kinds={"intensity"}, capabilities={"spatial-2d"})),
        (RecordSpec(axes={"X"}, kinds={"audio/*"}),
         RecordSpec(axes={"X"}, kinds={"audio/mel"})),
    ], ids=["stricter_axes_and_caps", "wildcard_kind_match"])
    def test_stricter_input_is_valid(self, dep_in, proc_in):
        a = _proc("a", input_spec=dep_in)
        b = _proc("b", requires=("a",), input_spec=proc_in)
        assert [p.NAME for p in resolve_processor_dependencies([b, a])] == ["a", "b"]
