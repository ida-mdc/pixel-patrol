# Benchmarks

Run from `packages/pixel-patrol/tests/benchmarks`:

## `benchmark_pipeline.py`
Dask pipeline throughput, memory, and worker scaling (NullLoader / NumpyLoader). Saves JSON to `results/`.

```bash
python benchmark_pipeline.py                        # all scenarios, 1/2/4 workers
python benchmark_pipeline.py --workers 1 8
python benchmark_pipeline.py --scenarios many_small --skip-file
python benchmark_pipeline.py --scheduler tcp://host:8786
```

## `benchmark_metrics.py`
Isolated `run_chunk()` timing per raster processor on a 512x512 in-memory plane (no Dask, no I/O). Saves a plot to `results/metric_results.png`.

```bash
python benchmark_metrics.py
```
