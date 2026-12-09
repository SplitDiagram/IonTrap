# Part A — Classical Ion Image Classification System
## Software Architecture and Implementation Guide (V1)

### 1. Project objective

The purpose of this subsystem is to analyse fluorescence images of a strontium-ion trap and classify the observed ion population into four categories:

- **NONE:** No detectable ion fluorescence.
- **SINGLE:** One distinguishable trapped ion (our target state).
- **MULTIPLE:** Multiple distinguishable ions.
- **CLOUD:** An extended or unresolved ion population.

A fifth outcome, **UNCERTAIN**, allows the system to avoid making unreliable classifications when the image quality is poor or the evidence is ambiguous.

This system builds directly on our completed preprocessing pipeline:

```text
ImageFrame
    |
    v
ImagePreprocessor
    |
    v
PreparedImage (160 × 160, float32)
    |
    v
ImageFeatureExtractor
    |
    v
ImageFeatures (evidence vector)
    |
    +----> RuleBasedIonClassifier
    |
    +----> RandomForestIonClassifier (later)
                  |
                  v
           ClassificationResult
```

The aim is to build a **hybrid classical computer-vision system** that uses multiple complementary techniques to extract meaningful image measurements.

Rather than simply counting bright pixels, we'll combine background estimation, Gaussian smoothing, thresholding, connected-component analysis, local peak detection, blob detection and optional Gaussian fitting.

The resulting measurements will support both manually configured classification rules and future machine-learning models.

---

# 2. Feature extraction subsystem

This is the first part we'll implement.

Its responsibility is to transform a `PreparedImage` into a structured set of measurements.

It does **not** decide whether the image contains one ion, multiple ions or a cloud. That decision belongs to the classifier.

## Class 1 — `FeatureExtractionConfig`

**File:** `src/classification_system/feature_extraction_config.py`

**Responsibility:** Stores all adjustable parameters controlling the image-analysis techniques.

Instead of hardcoding smoothing strengths, thresholds or blob sizes, we'll define them in one configuration object, loaded from JSON.

### Important attributes

| Attribute | Type | Purpose |
|---|---|---|
| `gaussian_sigma` | `float` | Controls the strength of Gaussian smoothing, measured in pixels. |
| `background_method` | `str` | Initially `"median_mad"` for robust background estimation. |
| `threshold_k` | `float` | Sets how far above estimated background noise a pixel must be to count as significant. |
| `min_region_area` | `int` | Minimum connected-component area, in pixels, to consider a region significant. |
| `min_peak_distance` | `int` | Minimum permitted separation between local peaks, in pixels. |
| `min_peak_prominence` | `float` | Minimum prominence needed for a peak to qualify. |
| `blob_min_sigma` | `float` | Smallest Gaussian scale searched by the LoG blob detector. |
| `blob_max_sigma` | `float` | Largest Gaussian scale searched by the LoG blob detector. |
| `enable_blob_detection` | `bool` | Enables/disables LoG blob detection. |
| `enable_gaussian_fit` | `bool` | Enables/disables optional 2D Gaussian fitting. |

These parameters will initially be selected experimentally using our processed images. They are **not universal constants** for strontium-ion images.

### Methods

`validate() -> None`

Checks that parameters are valid. For example, `gaussian_sigma >= 0`, `threshold_k > 0`, `min_region_area > 0`, and `blob_max_sigma >= blob_min_sigma`.

`from_json(path: str | Path) -> FeatureExtractionConfig`

Loads configuration settings from `config/feature_extraction.json`.

### Design notes

- Use a Python `@dataclass`, similar to `PreprocessingConfig`.
- All image-analysis methods should use the same configuration for one extraction.
- The configuration must be saved or versioned alongside extracted features and trained models.
- We should be able to turn techniques on and off without changing production code.

**Concepts to understand:** Gaussian smoothing, background-derived thresholds, peak prominence, LoG detection and parameter tuning.

---

## Class 2 — `BackgroundEstimator`

**File:** `src/classification_system/background_estimator.py`

**Responsibility:** Estimates the normal background brightness and noise level of the fluorescence image.

### Why do we need it?

Real ion images contain camera noise, scattered laser light and uneven illumination.

A bright pixel is only meaningful relative to its surrounding background.

For example, a pixel intensity of 0.5 might be highly significant in an image with background intensity 0.05, but much less significant in an image with background intensity 0.45.

### Main method

`estimate(image: np.ndarray, config: FeatureExtractionConfig) -> BackgroundStats`

**Input:** A 2D `float32` image containing the prepared trap ROI, plus the feature-extraction configuration.

**Output:** A `BackgroundStats` data structure containing numerical estimates.

### Output structure — `BackgroundStats`

```python
@dataclass
class BackgroundStats:
    level: float
    noise: float
```

- `level`: Estimated background intensity.
- `noise`: Estimated background variation.

### Initial algorithm

We'll begin with:

- **Median:** Estimates typical image brightness.
- **Median absolute deviation (MAD):** Provides a robust estimate of background variation.

A common robust noise estimate is:

```python
noise = 1.4826 * median(
    abs(image - median(image))
)
```

The factor 1.4826 makes the MAD comparable to standard deviation for normally distributed data.

### Design notes

- No image modifications should occur.
- Return measurements, not a class prediction.
- A broad ion cloud might affect the background estimate because it occupies much of the image.
- We may later add spatial background estimation or background-reference frames.

**Concepts to understand:** Mean, median, MAD, noise distributions and signal-to-noise ratio.

---

## Class 3 — `RegionAnalyzer`

**File:** `src/classification_system/region_analyzer.py`

**Responsibility:** Detects and measures bright connected regions within the image.

### How it works

First, we use the background estimate to calculate a threshold:

```python
threshold = background.level + config.threshold_k * background.noise
```

Pixels brighter than this threshold are selected.

The result is a **binary mask**, containing 0 for background and 1 for candidate fluorescence.

We then perform connected-component analysis to identify groups of neighbouring selected pixels.

### Main method

`analyze(image: np.ndarray, background: BackgroundStats, config: FeatureExtractionConfig) -> RegionStats`

**Inputs:**

- `image`: The smoothed or otherwise selected analysis image.
- `background`: Measurements produced by `BackgroundEstimator`.
- `config`: Threshold and component-size settings.

**Output:** `RegionStats`.

### Output structure — `RegionStats`

```python
@dataclass
class RegionStats:
    region_count: int
    largest_region_area: int
    total_bright_area: int
    total_signal: float
```

- `region_count`: Number of accepted connected bright regions.
- `largest_region_area`: Pixel area of the largest region.
- `total_bright_area`: Total pixel area across accepted regions.
- `total_signal`: Sum of background-corrected intensities over the accepted regions.

### Internal processing

```text
Image
  |
  v
Background-derived threshold
  |
  v
Binary mask
  |
  v
Connected components
  |
  v
Filter tiny components
  |
  v
RegionStats
```

### Design notes

- We should initially use 8-connected pixel neighbourhoods, making diagonal connections count.
- Region sizes depend on image scaling and therefore on our preprocessing configuration.
- Multiple overlapping ions may form one connected region.
- Thresholding alone cannot reliably distinguish SINGLE from CLOUD.

For debugging, retain the binary mask and component labels through an optional diagnostic output. These are useful for visualising what the algorithm detected.

**Concepts to understand:** Thresholding, binary masks, connected-component labelling, component area and region properties.

---

## Class 4 — `SpotAnalyzer`

**File:** `src/classification_system/spot_analyzer.py`

**Responsibility:** Detects local ion-like spots and measures their positions, strengths and shapes.

This is where most of our **peak detection, blob detection and Gaussian fitting** will happen.

Rather than creating a separate class for every technique, we'll group these related operations together and keep them as separate internal methods.

### Why do we need it?

Connected-component detection might identify one large bright region containing two overlapping ions.

Peak detection may reveal two separate intensity maxima within that same region.

Blob detection can identify candidate ion spots at different spatial scales.

Gaussian fitting can then provide additional information about a candidate spot's shape.

### Main method

`analyze(image: np.ndarray, background: BackgroundStats, config: FeatureExtractionConfig) -> SpotStats`

**Inputs:** The analysis image, estimated background statistics, and configuration.

**Output:** `SpotStats`.

### Output structure — `SpotStats`

```python
@dataclass
class SpotStats:
    peak_count: int
    max_peak_prominence: float
    blob_count: int
    largest_blob_sigma: float
    spot_width: float | None
    gaussian_fit_error: float | None
```

### Internal methods

**A. Local peak detection**

`_detect_peaks(image, config)`

Finds local intensity maxima using neighbourhood-based detection.

Parameters include minimum peak separation and a background-derived significance criterion.

A simple 2D peak detector may use `skimage.feature.peak_local_max`.

**B. Blob detection**

`_detect_blobs(image, config)`

Uses a Laplacian of Gaussian detector (`skimage.feature.blob_log`) to find bright structures at different sizes.

It returns candidate positions and characteristic scales.

We can disable this technique through configuration for comparison experiments.

**C. Gaussian fitting**

`_fit_gaussian(image, candidate)`

Optionally fits a 2D Gaussian to a selected spot.

A basic Gaussian model estimates:

- Centre position.
- Amplitude.
- Width along x and y.
- Background offset.
- Residual fitting error.

This is especially useful when evaluating whether a spot resembles the expected single-ion point-spread function.

We do not need to implement Gaussian fitting immediately if peak and blob detection already provide useful measurements.

### Design notes

- Use a lightly smoothed copy for candidate detection.
- Where possible, estimate actual brightness using the unsmoothed input to avoid smoothing-induced intensity changes.
- Two close ions may appear as one blob, so compare local peak count with blob count.
- Clouds may create many irregular peaks; not every peak is necessarily an individual ion.
- Gaussian fitting can fail or be inappropriate for irregular regions. Use `None` for unavailable features rather than inventing values.
- Peak prominence is straightforward in a 1D intensity profile; for 2D images, we must define the measurement clearly, for example by using a defined local-background comparison or extracting calibrated 1D profiles.

**Concepts to understand:** Local maxima, peak prominence, Laplacian of Gaussian, point-spread functions and 2D Gaussian fitting.

---

## Class 5 — `ImageFeatures`

**File:** `src/classification_system/image_features.py`

**Responsibility:** Stores all extracted measurements as one consistent, structured evidence vector.

This is one of the most important data structures in the system.

### Why do we need it?

We want our classical rule-based classifier and future Random Forest to use the same information.

For example, an image may produce:

```python
ImageFeatures(
    source_id="frame_001",
    background_level=0.08,
    background_noise=0.02,
    signal_to_noise=12.5,
    region_count=1,
    largest_region_area=94,
    total_bright_area=125,
    total_signal=54.2,
    peak_count=2,
    max_peak_prominence=0.67,
    blob_count=2,
    largest_blob_sigma=3.8,
    spot_width=5.2,
    gaussian_fit_error=0.12,
    quality_flags=[]
)
```

These are fictional values.

Notice that `region_count=1` but `peak_count=2`. This could indicate two overlapping fluorescent spots within one connected region.

### Attributes

The `ImageFeatures` dataclass combines measurements from:

- `BackgroundStats`
- `RegionStats`
- `SpotStats`

It also stores:

- `source_id: str`: Links to the original `ImageFrame`.
- `quality_flags: list[str]`: Records unreliable or unusual image conditions.
- `feature_version: str`: Identifies the feature definitions and extraction settings.

### Important methods

`to_vector() -> np.ndarray`

Converts the selected numerical measurements into a fixed-order vector for future machine-learning models.

Example:

```python
[0.08, 0.02, 12.5, 1, 94, 125, 54.2, 2, 0.67, 2, 3.8, 5.2, 0.12]
```

`to_dict() -> dict`

Provides a readable representation for diagnostic tools, logs and CSV export.

### Design notes

- Keep feature ordering stable for machine-learning models.
- Explicitly handle missing optional features.
- Do not include the human label inside `ImageFeatures`.
- Feature values should be deterministic for a given image and configuration.
- Later, we'll compare which features are most useful for distinguishing the four ion classes.

---

## Class 6 — `ImageFeatureExtractor`

**File:** `src/classification_system/image_feature_extractor.py`

**Responsibility:** Coordinates the full feature-extraction pipeline and produces `ImageFeatures`.

This is the equivalent of our existing `ImagePreprocessor`.

It doesn't implement every algorithm itself. Instead, it calls the specialist analysis classes in the correct sequence.

### Attributes

```python
config: FeatureExtractionConfig

background_estimator: BackgroundEstimator

region_analyzer: RegionAnalyzer

spot_analyzer: SpotAnalyzer
```

These objects can be created automatically in the constructor or supplied for testing.

### Main method

`extract(image: PreparedImage) -> ImageFeatures`

**Input:** A validated `PreparedImage` from the preprocessing pipeline.

**Output:** A complete `ImageFeatures` object.

### Execution sequence

```text
PreparedImage
    |
    v
Validate input
    |
    v
Estimate background
    |
    v
Apply Gaussian smoothing
    |
    +----------> RegionAnalyzer
    |                  |
    +----------> SpotAnalyzer
                       |
                       v
                Combine measurements
                       |
                       v
                 ImageFeatures
```

### Important implementation detail

Gaussian smoothing belongs here as a **shared preparation step for feature analysis**, rather than being independently applied inside every analyser.

That way, the RegionAnalyzer and SpotAnalyzer can use the same smoothed image, improving consistency.

For V1, smoothing can be implemented using `scipy.ndimage.gaussian_filter`.

We should retain the unsmoothed prepared pixels so selected intensity features can be measured on the original numerical data.

### Design notes

- Validate the feature configuration before extraction.
- Do not mutate the incoming `PreparedImage`.
- Maintain deterministic outputs.
- Preserve intermediate masks, smoothed images and candidate positions for diagnostic visualisation.
- If an optional technique fails, record that condition rather than silently replacing the result with false measurements.
- Initially assume an already-cropped, standardised grayscale image, while remembering that padding can affect background and region measurements.

---

# 3. Classification subsystem

Once feature extraction is working and producing meaningful evidence vectors, we'll implement the classifier classes.

## Class 7 — `IonClassifier` (abstract interface)

**File:** `src/classification_system/ion_classifier.py`

**Responsibility:** Defines the common interface that all feature-based ion classifiers must implement.

### Main method

`predict(features: ImageFeatures) -> ClassificationResult`

The classifier receives extracted measurements rather than a raw image.

### Why use an abstract class?

It means our application can use interchangeable classifiers.

For example:

```python
features = extractor.extract(prepared_image)

result = classifier.predict(features)
```

The caller doesn't need to know whether `classifier` is rule-based or a trained Random Forest.

### Design notes

Use `ABC` and `@abstractmethod`.

Do not require every classifier to implement training because a rule-based classifier doesn't need conventional fitting. Instead, future trainable implementations can expose `fit()` or a separate training interface.

A CNN that operates directly on image pixels may eventually need a different input adapter, but we don't need to solve that now.

---

## Class 8 — `RuleBasedIonClassifier`

**File:** `src/classification_system/rule_based_classifier.py`

**Responsibility:** Converts the evidence vector into an ion-population prediction using configurable rules.

### Attributes

`rules_config`

Stores classification thresholds such as:

- Minimum accepted signal-to-noise ratio.
- Maximum expected single-ion spot width.
- Minimum prominence for valid ion-like peaks.
- Conditions for detecting diffuse cloud fluorescence.
- Conditions requiring an UNCERTAIN result.

These belong in `config/classification_rules.json`.

### Main method

`predict(features: ImageFeatures) -> ClassificationResult`

### Example decision logic

```python
if image_quality_is_unreliable:
    label = "UNCERTAIN"

elif signal_is_below_detection_threshold:
    label = "NONE"

elif several_distinct_ion_peaks:
    label = "MULTIPLE"

elif broad_diffuse_fluorescence:
    label = "CLOUD"

elif one_compact_ion_like_spot:
    label = "SINGLE"

else:
    label = "UNCERTAIN"
```

This is conceptual logic. The real thresholds and decision order must be chosen from experimentally validated image characteristics.

### Design notes

- Classification rules must remain separate from feature extraction.
- We should be able to modify classification thresholds without recalculating all image features.
- Conflicting evidence should result in uncertainty rather than an unsupported confident prediction.
- A false SINGLE result is particularly important because Part B may use it to initiate clock handover.

---

## Class 9 — `ClassificationResult`

**File:** `src/classification_system/classification_result.py`

**Responsibility:** Represents the outcome of classification.

### Attributes

```python
label: IonClass
source_id: str
model_name: str
reason: str
scores: dict | None
```

`IonClass` is an enum with:

- `NONE`
- `SINGLE`
- `MULTIPLE`
- `CLOUD`
- `UNCERTAIN`

`scores` is optional because a rule-based classifier doesn't automatically produce calibrated probabilities.

### Design notes

- Keep this separate from `ImageFeatures`.
- The result describes the prediction, not the underlying image measurements.
- We can later include model version, threshold configuration and diagnostic identifiers.
- Part B will consume this structure when making autonomous decisions.

---

# 4. Future extension — Random Forest

## Class 10 — `RandomForestIonClassifier` (later)

**File:** `src/classification_system/random_forest_classifier.py`

This is not required for the first working classical classifier.

**Responsibility:** Learns relationships between evidence-vector features and human-labelled image classes.

### Methods

`fit(X: np.ndarray, y: np.ndarray) -> None`

Trains a scikit-learn Random Forest using numerical feature vectors and verified labels.

`predict(features: ImageFeatures) -> ClassificationResult`

Predicts the ion class from the same evidence-vector structure used by the rule-based classifier.

`save(path) -> None`

Saves the trained model and relevant feature schema.

`load(path)`

Restores a trained model for inference.

### Key design requirement

The Random Forest must receive **exactly the same feature definitions, ordering and preprocessing configuration** during training and deployment.

Optional missing values must be handled consistently, for example using a fitted imputation strategy, rather than silently substituting arbitrary zeros.

We'll train and compare it once we have enough labelled, independent experimental data.

---

# 5. Class relationships

The main relationships are:

| Relationship | Type | Explanation |
|---|---|---|
| `ImageFeatureExtractor` → `FeatureExtractionConfig` | Association | Uses a validated set of analysis parameters |
| `ImageFeatureExtractor` → `BackgroundEstimator` | Composition | Owns or coordinates background estimation |
| `ImageFeatureExtractor` → `RegionAnalyzer` | Composition | Coordinates region measurements |
| `ImageFeatureExtractor` → `SpotAnalyzer` | Composition | Coordinates peak, blob and Gaussian measurements |
| `ImageFeatureExtractor` → `ImageFeatures` | Dependency | Creates the final evidence vector |
| `IonClassifier` → `RuleBasedIonClassifier` | Inheritance | Rule-based classifier implements the abstract interface |
| `IonClassifier` → `RandomForestIonClassifier` | Inheritance | Future trained classifier implements the same interface |
| Classifiers → `ClassificationResult` | Dependency | Produce a standard prediction result |

The small `BackgroundStats`, `RegionStats` and `SpotStats` data structures can all live inside `image_features.py`. They do not require individual source files.

---

# 6. Repository structure

```text
IonTrapSystem/
├── src/
│   ├── preprocessing/
│   │   └── ... existing classes ...
│   │
│   └── classification_system/
│       ├── __init__.py
│       ├── feature_extraction_config.py
│       ├── background_estimator.py
│       ├── region_analyzer.py
│       ├── spot_analyzer.py
│       ├── image_features.py
│       ├── image_feature_extractor.py
│       ├── ion_classifier.py
│       ├── rule_based_classifier.py
│       ├── classification_result.py
│       └── random_forest_classifier.py  # Later
│
├── config/
│   ├── preprocessing.json
│   ├── feature_extraction.json
│   └── classification_rules.json
│
├── scripts/
│   ├── test_image.py
│   └── inspect_features.py
│
└── tests/
    ├── preprocessing/
    └── classification_system/
```

We will retain our existing `src.preprocessing` imports and use `src.classification_system` for the new subsystem.

We'll also need to add SciPy and scikit-image to our project dependencies once we implement Gaussian smoothing, region measurements and blob detection.

---

# 7. Practical development notes

### Testing without real ion images

Codex can create synthetic NumPy arrays to test individual algorithms:

- Uniform noisy background.
- One compact Gaussian spot.
- Two or more separated spots.
- Two overlapping spots.
- Broad diffuse fluorescence.
- Strong background variation.
- Saturated or low-quality images.

These tests verify that algorithms behave correctly, but they do not establish real-world ion-classification accuracy.

### Debugging and visual inspection

We'll build `scripts/inspect_features.py` to display:

1. Prepared image.
2. Estimated/smoothed background view.
3. Smoothed image.
4. Threshold mask.
5. Detected connected regions.
6. Detected peaks and blobs.
7. Evidence-vector measurements and eventual predicted class.

This will be essential for learning how the techniques respond to your actual DSTG images.

### Comparing feature-extraction techniques

We'll vary configurations to compare:

- Thresholding and connected components alone.
- Gaussian smoothing plus connected components.
- Peak detection.
- Blob detection.
- Combined hybrid features.
- Optional Gaussian fitting.

This allows us to determine whether each technique actually contributes useful information.

### Scientific limitations to remember

A visible bright spot does not always correspond to exactly one trapped ion. Overlapping ions, reflections, defocus and camera saturation may create ambiguous appearances.

Similarly, a low-fluorescence image does not always mean the trap is empty.

Image quality and experimental state must remain distinct from the inferred ion population.

For Part B, uncertain or low-quality observations should trigger further verification or operator review rather than uncontrolled trap operations.

---

# 8. Implementation order

We'll implement and test the system incrementally, just as we did with preprocessing.

| Step | What we implement |
|---|---|
| 1 | `FeatureExtractionConfig`, `ImageFeatures` and supporting stats dataclasses |
| 2 | `BackgroundEstimator` |
| 3 | `RegionAnalyzer` |
| 4 | `SpotAnalyzer` — initially peaks and blobs, then optional Gaussian fitting |
| 5 | `ImageFeatureExtractor` coordinator |
| 6 | `inspect_features.py` diagnostic script |
| 7 | `IonClassifier` and `ClassificationResult` |
| 8 | `RuleBasedIonClassifier` |
| 9 | `RandomForestIonClassifier` when sufficient labelled data is available |

Each production class will have its own pytest tests using synthetic data. We'll continue using Codex for test generation and review, without allowing it to change production code automatically.

**The first major milestone is not classification accuracy. It is reliable and interpretable feature extraction.**

Once we can take a real `PreparedImage` and produce numerical measurements, diagnostic plots and a consistent `ImageFeatures` vector, we'll be able to understand how different ion configurations appear mathematically.

Only then will we make the classification rules and train models using the extracted evidence.