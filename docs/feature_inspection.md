# Complete evidence-vector inspection

Run commands from the repository root with the dependencies already available
in your approved Python environment. No downloads or hardware are used.

```sh
python -m scripts.inspect_features --image "data/raw/example.png"
python -m scripts.inspect_features --image "data/processed/prepared.npy" --preprocessing-version v1 --prior-resize yes --prior-padding yes
python -m scripts.inspect_features_batch
python -m pytest tests/classification_system/test_image_feature_extractor.py tests/scripts/test_inspect_features.py -q
```

Replace the example input paths with saved files. `--help` lists all controls.
Both inspectors support explicit `--roi X Y WIDTH HEIGHT`, smoothing, region
threshold/area, independent peak baseline and spacing, peak prominence, LoG
response/scale settings, `--no-blobs`, and `--gaussian-fit`. The single inspector
also supports `--show`. Batch folders and counts can be overridden, for example
`--coloured-dir data/raw/examples --coloured-count 2 --slscropped-count 0
--slsfull-count 0`. Marker limits affect plotting only.

## Loading and geometry

The tools reuse `FileImageSource`, `IntensityProcessor` and `ROIExtractor` via
the existing region inspector's loader. RGB luminance is
`0.299 R + 0.587 G + 0.114 B`; alpha is ignored. Decoded uint8 files use the
existing preprocessing defaults (black level 0, signal scale 255), clipped to
`[0, 1]`. Other image depths retain their intensity units. A 2D `.npy` array
is never normalised again. Native intensities need appropriately scaled
detector thresholds; they are not directly comparable to uint8/255 values.

An explicit ROI is the only geometry change. Neither tool resizes nor pads.
All inputs are converted to float32 for the `PreparedImage` contract; rounding
is recorded and out-of-range/non-finite input is rejected. The coordinator
creates float64 analysis copies. For `.npy`, the original preprocessing version
defaults to `unknown-source-npy`; supply `--preprocessing-version` when known.
`--prior-resize` and `--prior-padding` accept `yes`, `no`, or `unknown` (default).
Pixels alone cannot establish this history. Zero padding can bias median/MAD,
and resizing changes pixel-scale measurements.

## Outputs and schema

Single reports and strict JSON are written to
`data/processed/diagnostics/features/` using unique filenames. The eight panels
show actual coordinator outputs: original, smoothed image, candidate threshold
mask, accepted regions, peaks, blobs, all 13 vector entries and warnings/settings.
JSON includes both original measurements and the exported float32 vector, in
`ImageFeatures.FEATURE_NAMES` order. Unavailable optional values use JSON `null`.

Batch outputs under `data/processed/diagnostics/feature_batch/` are:

- Three `*_feature_report.png` folder reports, with complete counts.
- `feature_summary.csv`: one row per selected image, all 13 float32 values,
  identifiers, dimensions, ROI, preprocessing provenance, full `config_json`,
  feature version, quality flags and SNR availability.
- `feature_vectors.npy` and `feature_schema.json`: successful baseline rows
  only, float32 shape `(N, 13)`, with source/CSV row mapping (zero-based data
  rows). No labels or training are created.
- Three `*_feature_sensitivity.png` reports and `feature_sensitivity.csv`:
  baseline and one-setting changes on one small ROI per folder. Defaults use
  192-pixel crops; `--sensitivity-size` changes this, and `--skip-sensitivity`
  disables trials. Central crops follow the peak nearest the image centre in
  the central half of both axes, falling back to a central blob or geometric centre. This reuses
  the spot inspector's deterministic helper; it is not verified trap localisation.
  The full-image group also compares a central crop against
  the corner crop. ROI changes also re-estimate background, so they are not
  simply subsets of the full-image counts.

The sensitivity tables retain all 13 measurements. Heatmap columns show
changes relative to their ROI baseline, scaled independently by each column's
largest absolute change; colours do not compare physical units across columns.
Grey means an unavailable comparison. CSVs retain exact values and all settings.

Failed images have an explicit error and blank measurements, not zero counts.
Batch processing continues for expected input/numerical errors and returns 1
if any image fails; invalid CLI settings return 2. Unexpected runtime algorithm
errors propagate. Reruns replace derived batch files. Images and diagnostics
remain excluded from Git by the existing `data/raw/*` and `data/processed/*`
rules. Do not force-add them.

## Interpretation and current review findings

Background uses unsmoothed pixels. Regions and peaks use the independently
smoothed image. LoG and optional fitting use the original pixels. Region signal
is the sum above background **in the smoothed accepted mask**, not raw photon
counts. LoG circles have display radius `sqrt(2)*sigma`.

The configuration is snapshotted at the start of each extraction, not at
coordinator construction. Changes between calls take effect on the next call;
mutations to the source configuration during a call do not alter its snapshot.

Unavailable fits become NaN in NumPy/CSV. Unavailable SNR is currently **zero**
with `snr_unavailable` and a diagnostic availability boolean. Disabled LoG also
produces zero count/sigma, distinguishable only through the configuration.
Keep this metadata with vectors. A future model needs an explicit missing-data
policy and a fixed configuration; a bare vector does not capture those states.

Global SNR is `(maximum original pixel - background) / noise`, clipped below
at zero, rather than a calibrated photon-counting SNR. Scattering and hot pixels
can dominate it. Zero detections do not prove an empty trap. Fits target the
strongest global peak, and solver convergence does not establish a single
physical source. Historical screenshots have no verified population labels.

The new regression `test_preprocessing_quality_warnings_are_not_lost` identifies
a warning-propagation defect: the coordinator starts a new empty flags list,
discarding `PreparedImage.quality_flags`. The recommended minimal correction
is to start with `list(prepared_image.quality_flags)` before appending extraction
warnings. This production change requires approval and has not been applied.

Extreme finite float32 pixels can produce sums or scaled MAD larger than a
float32 feature. Intermediate float64 results remain finite, and `to_vector()`
rejects overflow rather than exporting infinity. The inspectors report that
failure; they do not silently clip or rescale evidence. It remains an interface
choice whether `extract()` itself should promise immediate vector convertibility.

The synthetic tests check orchestration, diagnostics, optional measurements,
input mutation, configuration snapshots, numerical boundaries and propagation
of unexpected errors. The focused initial run produced 70 passes and one
warning-propagation failure. A further ROI-selection regression passed, bringing
the final unique counts to 71 passed, one failed, zero skipped. Targeted plot
checks were rerun after display fixes; the full suite was not run.
