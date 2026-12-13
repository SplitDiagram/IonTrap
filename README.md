### Feature Extraction — Quick Reference

**Purpose:** Convert a prepared ion-trap image into numerical evidence for future classification.

**Classes**

- `FeatureExtractionConfig` — Stores adjustable CV settings: smoothing, thresholds, peak separation, blob scales and optional fitting.
- `ImageFeatures` — Contains `BackgroundStats`, `RegionStats` and `SpotStats`; exports a fixed 13-element evidence vector.
- `BackgroundEstimator` — Calculates background median and scaled MAD noise on unsmoothed pixels.
- `RegionAnalyzer` — Thresholds a smoothed image, groups connected bright pixels, filters tiny regions and measures their area/signal.
- `SpotAnalyzer` — Detects local peaks on a smoothed image, LoG blobs on original pixels, and optionally fits a Gaussian to the strongest peak.
- `ImageFeatureExtractor` — Coordinates all components, calculates a global SNR proxy, preserves quality flags and assembles `ImageFeatures`.

**Parameters at a glance**

| Parameter | Meaning |
|---|---|
| `gaussian_sigma` | Higher means stronger smoothing, fewer fine details |
| `threshold_k` | Higher means pixels must stand further above background noise; shared by regions, peaks and blobs |
| `min_region_area` | Minimum size of an accepted connected region |
| `min_peak_distance` | Minimum spacing between accepted peaks; also used for blob duplicate suppression |
| `peak_baseline_window` | Local neighbourhood used to measure peak contrast |
| `min_peak_prominence` | Minimum accepted local peak contrast |
| `min_log_response` | Minimum LoG response needed to detect a blob |
| `blob_min_sigma`, `blob_max_sigma` | Spatial size range searched by LoG |
| `enable_blob_detection` | Turns LoG detection on/off |
| `enable_gaussian_fit` | Turns single-spot Gaussian fitting on/off |

**Reading the evidence**

- Background level/noise: Typical brightness and its variation.
- Region count/area/signal: How much significant connected brightness exists.
- Peak count/prominence: How many distinct local brightness maxima are found.
- Blob count/sigma: How many multiscale spot candidates are detected and their scale.
- Gaussian fit width/error: How well a selected feature resembles a Gaussian spot.
- SNR proxy: Brightest pixel's contrast relative to global background variation, not a calibrated camera SNR.
- Quality flags: Warnings about unreliable or unavailable measurements.

**Rules to remember**

- Connected regions, peaks and blobs are **not physical ion counts**.
- The same image can contain one region, several peaks and several blobs.
- Always inspect the ROI and background before tuning thresholds.
- Change one parameter at a time and observe its effect.
- LoG uses original pixels; peaks and regions use a smoothed copy.
- Keep preprocessing settings, feature settings and version metadata consistent.
- Real camera images and verified labels are needed before evaluating classifier accuracy.

**Development flow:** Implement class → run single-image inspector → understand output → vary one parameter → inspect batch → proceed to next class.