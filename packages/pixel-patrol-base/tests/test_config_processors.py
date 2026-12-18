"""
Tests for processor selection configuration (included/excluded).

Uses processor NAME values ("raster-basic", "raster-histogram", "thumbnail") which is
what the production filtering code in project.py matches against, not class names.
"""

import re

import pytest

from pixel_patrol_base.core.contracts import ChunkKind
from pixel_patrol_base.core.processing import (
    filter_processors as _apply_processor_filter,
    resolve_processor_dependencies,
)
from pixel_patrol_base.core.processing_config import ProcessingConfig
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
        """Default config returns every processor that is not opt-in."""
        all_processors = discover_processor_plugins()
        filtered = _apply_processor_filter(all_processors, ProcessingConfig())

        assert {p.NAME for p in filtered} == {p.NAME for p in all_processors if not getattr(p, "OPT_IN", False)}

    def test_processors_both_included_and_excluded_raises(self):
        """Setting both included and excluded raises UserValueError."""
        with pytest.raises(UserValueError, match="Cannot set both processors_included and processors_excluded"):
            ProcessingConfig(
                processors_included={"raster-quality"},
                processors_excluded={"raster-basic"},
            )

    @pytest.mark.parametrize("field", ["processors_included", "processors_excluded"])
    def test_unknown_processor_raises_with_available_names(self, field):
        processors = discover_processor_plugins()
        available = ", ".join(sorted(p.NAME for p in processors))
        with pytest.raises(ValueError, match=re.escape(f"Unknown processor(s): nope. Available: {available}.")):
            _apply_processor_filter(processors, ProcessingConfig(**{field: {"nope"}}))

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

    def test_filter_including_dependent_auto_enables_transitive_deps(self, caplog):
        a = _proc("a")
        b = _proc("b", requires=("a",))
        c = _proc("c", requires=("b",))
        with caplog.at_level("INFO"):
            filtered = _apply_processor_filter([c, b, a], ProcessingConfig(processors_included={"c"}))
        assert [p.NAME for p in filtered] == ["a", "b", "c"]
        assert "Auto-enabling processor 'a'" in caplog.text
        assert "Auto-enabling processor 'b'" in caplog.text

    def test_filter_including_missing_uninstalled_dep_raises_user_error(self):
        b = _proc("b", requires=("missing",))
        with pytest.raises(UserValueError, match="requires processor\\(s\\) not enabled: missing"):
            _apply_processor_filter([b], ProcessingConfig(processors_included={"b"}))

    def test_filter_excluding_dependency_cascades_with_warning(self, caplog):
        a = _proc("a")
        b = _proc("b", requires=("a",))
        c = _proc("c", requires=("b",))
        other = _proc("other")
        with caplog.at_level("WARNING"):
            filtered = _apply_processor_filter([a, b, c, other], ProcessingConfig(processors_excluded={"a"}))
        assert [p.NAME for p in filtered] == ["other"]
        assert "Skipping processor 'b'" in caplog.text
        assert "Skipping processor 'c'" in caplog.text

    def test_filter_explicitly_excluding_dependent_does_not_warn(self, caplog):
        a = _proc("a")
        b = _proc("b", requires=("a",))
        with caplog.at_level("WARNING"):
            filtered = _apply_processor_filter([a, b], ProcessingConfig(processors_excluded={"a", "b"}))
        assert filtered == []
        assert "Skipping processor" not in caplog.text

    def test_builtin_include_and_exclude_dependencies(self, caplog):
        plugins = discover_processor_plugins()
        for target in ("raster-quality", "raster-histogram"):
            filtered = _apply_processor_filter(plugins, ProcessingConfig(processors_included={target}))
            assert [p.NAME for p in filtered] == ["raster-basic", target]

        with caplog.at_level("WARNING"):
            filtered = _apply_processor_filter(plugins, ProcessingConfig(processors_excluded={"raster-basic"}))
        names = {p.NAME for p in filtered}
        assert names.isdisjoint({"raster-basic", "raster-histogram", "raster-quality"})
        assert "Skipping processor 'raster-quality'" in caplog.text
        assert "Skipping processor 'raster-histogram'" in caplog.text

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
