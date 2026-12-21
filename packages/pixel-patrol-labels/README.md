# PixelPatrol Labels Package (`pixel-patrol-labels`)

Extension for **PixelPatrol** that adds label mask analysis and visualization tools for quality control of semantic and instance segmentation datasets.

- **Label processor** (`label-basic`) for integer label masks: label IDs, number of IDs, size per ID and size statistics. ID 0 is counted like any other ID. RGB masks (`uint8`) are encoded as integer IDs (`#400080` → `0x400080`).
- **Viewer widgets** for label counts, sizes, presence and area composition, for semantic and instance segmentation.

## Installation

```bash
uv pip install pixel-patrol-labels
```

## Usage

```bash
pixel-patrol process /data/masks -o /data/masks/out/results.parquet --labels
```