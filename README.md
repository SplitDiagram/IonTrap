For the current complete evidence-vector tools, commands, output schema and
review findings, see [Feature inspection](docs/feature_inspection.md).

These are two really important architecture questions, especially your observation that **multiple ions tend to form a diagonal line**. That gives us useful knowledge about the physical experiment that we can incorporate into our computer vision.

And you're right about LoG: **we shouldn't automatically apply Gaussian smoothing before every algorithm**, because some algorithms already perform their own smoothing.

I'd make two small refinements to our architecture before we start implementing it.

## **1. How do we determine parameters like&#x20;**`threshold_k`**&#x20;and&#x20;**`min_peak_prominence`**?**

There are actually two different kinds of parameters in our system.

| Type                            | Examples                                             | How they're determined                                                                 |
| ------------------------------- | ---------------------------------------------------- | -------------------------------------------------------------------------------------- |
| **Image-processing parameters** | `gaussian_sigma`, `threshold_k`, `min_peak_distance` | Initially informed by image characteristics, then tuned using labelled validation data |
| **Learned model parameters**    | Random Forest decision boundaries, CNN weights       | Automatically learned during model training                                            |

However, image-processing parameters **can also be optimised automatically**. They don't have to remain manually selected.

### **Example:&#x20;**`threshold_k`

Remember that our background-derived threshold is:

\\[ T=B+k\sigma \\]

Where \\(B\\) is the estimated background, \\(\sigma\\) is estimated background noise, and \\(k\\) determines how sensitive our detector is.

Suppose two images have different background conditions:

|                      | Image A | Image B |
| -------------------- | ------- | ------- |
| Background level     | 0.10    | 0.35    |
| Estimated noise      | 0.02    | 0.05    |
| `threshold_k`        | 4       | 4       |
| Calculated threshold | 0.18    | 0.55    |

Notice something:

**We keep&#x20;**`threshold_k = 4`**&#x20;the same, but the actual brightness threshold changes automatically for each image.**

That's why background-relative thresholds can generalise better than using one fixed pixel value, such as `threshold = 0.5`.

But we still have to determine whether `k = 4` is appropriate.

### **How I'd actually tune these values**

Once we have a labelled dataset, we'll use a simple validation experiment.

Illustrative parameter tuning

Detection performance versus threshold multiplier

Hypothetical results, not DSTG measurements

Ion detection recallDetection precision

0%25%50%75%100%23456

Lower thresholds may detect faint ions but also detect more background noise. Higher thresholds can suppress false detections while missing weak signals.

We could test several values of `threshold_k`, `gaussian_sigma`, `min_peak_distance`, and other parameters against labelled images.

Then choose the combination that gives the best validation performance, with special attention to avoiding false SINGLE predictions.

This is called **hyperparameter optimisation**.

We can start with a small grid search or random search using scikit-learn or our own experiment script.

Importantly, we don't manually tune parameters on the final test set. We tune on training/validation data and reserve independent experimental runs for final evaluation.

### **What about&#x20;**`min_peak_prominence`**?**

This measures how much a peak stands out from its surrounding signal.

The current `SpotAnalyzer` uses independent controls: `peak_baseline_window`
(default 9, a positive odd integer) sets the local median-filter size,
`min_peak_distance` controls spatial suppression, and `min_peak_prominence`
sets the minimum local peak contrast. LoG has its own finite, non-negative
`min_log_response` (default 0.05), with the existing numerical floor of `1e-12`.
LoG spatial suppression still uses the existing `min_peak_distance` setting.
Older JSON configurations that omit the new fields receive their defaults.
Both spot inspection commands support `--peak-baseline-window` and
`--min-log-response`, and report their values in the diagnostics.

Rather than requiring every peak to exceed a fixed intensity of, say, 0.3, we could express its required strength relative to background noise.

For example:

\\[ P\_{\min}=k_p\sigma \\]

This gives the algorithm some ability to adapt to different noise levels.

But peak prominence depends on how we define it in 2D. We'd need to implement a consistent definition and then tune its multiplier.

**The takeaway:** We'll start with physically reasonable defaults, make everything configurable, and later tune them systematically on labelled data. We don't have to guess one perfect value for every image.

## **2. Your observation: multiple ions tend to form a diagonal line**

This is potentially very useful.

If the trap confines multiple ions along a preferred axis, the fluorescent spots may form a roughly straight line rather than appearing randomly throughout the image.

Illustrative multiple-ion fluorescence geometry

Synthetic example of a diagonal ion chain. Actual alignment and spacing depend on the trap and imaging geometry.

This means we can potentially add **geometric evidence** to our feature vector.

For example:

- How many bright peaks are detected?
- Are their centres approximately collinear?
- Do they lie along the expected trap axis?
- How far apart are neighbouring peaks?
- How far does the fluorescent region extend along that axis?

These features might help distinguish MULTIPLE from random scattered light.

### **Should this go in&#x20;**`RegionAnalyzer`**?**

I would keep the responsibilities slightly different:

`RegionAnalyzer` detects connected bright regions and measures their area, extent and shape.

`SpotAnalyzer` identifies individual peak/blob centres and can analyse whether those centres form a line.

That makes more sense because peak positions are the evidence needed to determine alignment.

A region might be diagonal simply because of scattered light, but several compact peaks aligned along the known trap axis are stronger evidence of a multiple-ion chain.

### **A useful future technique: image projection**

Once we know the trap's typical diagonal direction, we could rotate a *copy* of the image so the chain becomes approximately horizontal, then sum pixel intensities perpendicular to the chain.

This produces a one-dimensional intensity profile.

Instead of finding peaks across the whole 2D image, we're finding peaks along the trap axis.

That can make closely spaced ions easier to analyse.

I wouldn't implement this immediately, but I would allow for an optional `trap_axis_angle` in the feature-extraction configuration later.

## **3. You're correct about LoG and Gaussian smoothing**

This is an important distinction. Our earlier pipeline diagram was a little too simplistic because it implied every detector receives the same smoothed image.

Different algorithms should receive the image representation that suits them.

### **Why?**

**Gaussian smoothing** uses a Gaussian filter to reduce high-frequency noise.

**Laplacian of Gaussian (LoG)** first smooths the image with a Gaussian at a particular scale and then applies the Laplacian operator to identify spot-like structures.

So if we heavily smooth the image first and then run LoG, we're effectively smoothing twice. That could cause closely spaced ions to merge.

Our revised flow should look like this:

\#chatgpt-mermaid-\_r_74i\_{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:16px;fill:rgb(13, 13, 13);}@keyframes edge-animation-frame{from{stroke-dashoffset:0;}}@keyframes dash{to{stroke-dashoffset:0;}}#chatgpt-mermaid-\_r_74i\_ .edge-animation-slow{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 50s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-\_r_74i\_ .edge-animation-fast{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 20s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-\_r_74i\_ .error-icon{fill:rgb(243, 243, 243);}#chatgpt-mermaid-\_r_74i\_ .error-text{fill:rgb(13, 13, 13);stroke:rgb(13, 13, 13);}#chatgpt-mermaid-\_r_74i\_ .edge-thickness-normal{stroke-width:1px;}#chatgpt-mermaid-\_r_74i\_ .edge-thickness-thick{stroke-width:3.5px;}#chatgpt-mermaid-\_r_74i\_ .edge-pattern-solid{stroke-dasharray:0;}#chatgpt-mermaid-\_r_74i\_ .edge-thickness-invisible{stroke-width:0;fill:none;}#chatgpt-mermaid-\_r_74i\_ .edge-pattern-dashed{stroke-dasharray:3;}#chatgpt-mermaid-\_r_74i\_ .edge-pattern-dotted{stroke-dasharray:2;}#chatgpt-mermaid-\_r_74i\_ .marker{fill:rgb(143, 143, 143);stroke:rgb(143, 143, 143);}#chatgpt-mermaid-\_r_74i\_ .marker.cross{stroke:rgb(143, 143, 143);}#chatgpt-mermaid-\_r_74i\_ svg{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:16px;}#chatgpt-mermaid-\_r_74i\_ p{margin:0;}#chatgpt-mermaid-\_r_74i\_ .label{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";color:rgb(13, 13, 13);}#chatgpt-mermaid-\_r_74i\_ .cluster-label text{fill:rgb(13, 13, 13);}#chatgpt-mermaid-\_r_74i\_ .cluster-label span{color:rgb(13, 13, 13);}#chatgpt-mermaid-\_r_74i\_ .cluster-label span p{background-color:transparent;}#chatgpt-mermaid-\_r_74i\_ .label text,#chatgpt-mermaid-\_r_74i\_ span{fill:rgb(13, 13, 13);color:rgb(13, 13, 13);}#chatgpt-mermaid-\_r_74i\_ .node rect,#chatgpt-mermaid-\_r_74i\_ .node circle,#chatgpt-mermaid-\_r_74i\_ .node ellipse,#chatgpt-mermaid-\_r_74i\_ .node polygon,#chatgpt-mermaid-\_r_74i\_ .node path{fill:rgb(222, 234, 251);stroke:rgb(83, 154, 248);stroke-width:1px;}#chatgpt-mermaid-\_r_74i\_ .rough-node .label text,#chatgpt-mermaid-\_r_74i\_ .node .label text,#chatgpt-mermaid-\_r_74i\_ .image-shape .label,#chatgpt-mermaid-\_r_74i\_ .icon-shape .label{text-anchor:middle;}#chatgpt-mermaid-\_r_74i\_ .node .katex path{fill:#000;stroke:#000;stroke-width:1px;}#chatgpt-mermaid-\_r_74i\_ .rough-node .label,#chatgpt-mermaid-\_r_74i\_ .node .label,#chatgpt-mermaid-\_r_74i\_ .image-shape .label,#chatgpt-mermaid-\_r_74i\_ .icon-shape .label{text-align:center;}#chatgpt-mermaid-\_r_74i\_ .node.clickable{cursor:pointer;}#chatgpt-mermaid-\_r_74i\_ .root .anchor path{fill:rgb(143, 143, 143)!important;stroke-width:0;stroke:rgb(143, 143, 143);}#chatgpt-mermaid-\_r_74i\_ .arrowheadPath{fill:rgb(143, 143, 143);}#chatgpt-mermaid-\_r_74i\_ .edgePath .path{stroke:rgb(143, 143, 143);stroke-width:1px;}#chatgpt-mermaid-\_r_74i\_ .flowchart-link{stroke:rgb(143, 143, 143);fill:none;}#chatgpt-mermaid-\_r_74i\_ .edgeLabel{background-color:rgb(252, 252, 252);text-align:center;}#chatgpt-mermaid-\_r_74i\_ .edgeLabel p{background-color:rgb(252, 252, 252);}#chatgpt-mermaid-\_r_74i\_ .edgeLabel rect{opacity:0.5;background-color:rgb(252, 252, 252);fill:rgb(252, 252, 252);}#chatgpt-mermaid-\_r_74i\_ .labelBkg{background-color:rgba(252, 252, 252, 0.5);}#chatgpt-mermaid-\_r_74i\_ .cluster rect{fill:rgb(243, 243, 243);stroke:rgba(0, 0, 0, 0.1);stroke-width:1px;}#chatgpt-mermaid-\_r_74i\_ .cluster text{fill:rgb(13, 13, 13);}#chatgpt-mermaid-\_r_74i\_ .cluster span{color:rgb(13, 13, 13);}#chatgpt-mermaid-\_r_74i\_ div.mermaidTooltip{position:absolute;text-align:center;max-width:200px;padding:2px;font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:12px;background:rgb(243, 243, 243);border:1px solid rgba(0, 0, 0, 0.1);border-radius:2px;pointer-events:none;z-index:100;}#chatgpt-mermaid-\_r_74i\_ .flowchartTitleText{text-anchor:middle;font-size:18px;fill:rgb(13, 13, 13);}#chatgpt-mermaid-\_r_74i\_ rect.text{fill:none;stroke-width:0;}#chatgpt-mermaid-\_r_74i\_ .icon-shape,#chatgpt-mermaid-\_r_74i\_ .image-shape{background-color:rgb(252, 252, 252);text-align:center;}#chatgpt-mermaid-\_r_74i\_ .icon-shape p,#chatgpt-mermaid-\_r_74i\_ .image-shape p{background-color:rgb(252, 252, 252);padding:2px;}#chatgpt-mermaid-\_r_74i\_ .icon-shape .label rect,#chatgpt-mermaid-\_r_74i\_ .image-shape .label rect{opacity:0.5;background-color:rgb(252, 252, 252);fill:rgb(252, 252, 252);}#chatgpt-mermaid-\_r_74i\_ .label-icon{display:inline-block;height:1em;overflow:visible;vertical-align:-0.125em;}#chatgpt-mermaid-\_r_74i\_ .node .label-icon path{fill:currentColor;stroke:revert;stroke-width:revert;}#chatgpt-mermaid-\_r_74i\_ .node .neo-node{stroke:rgb(83, 154, 248);}#chatgpt-mermaid-\_r_74i\_ [data-look="neo"].node rect,#chatgpt-mermaid-\_r_74i\_ [data-look="neo"].cluster rect,#chatgpt-mermaid-\_r_74i\_ [data-look="neo"].node polygon{stroke:url(#chatgpt-mermaid-\_r_74i\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_74i\_ [data-look="neo"].swimlane.cluster rect{filter:none;}#chatgpt-mermaid-\_r_74i\_ [data-look="neo"].node path{stroke:url(#chatgpt-mermaid-\_r_74i\_-gradient);stroke-width:1px;}#chatgpt-mermaid-\_r_74i\_ [data-look="neo"].node .outer-path{filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_74i\_ [data-look="neo"].node .neo-line path{stroke:rgb(83, 154, 248);filter:none;}#chatgpt-mermaid-\_r_74i\_ [data-look="neo"].node circle{stroke:url(#chatgpt-mermaid-\_r_74i\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_74i\_ [data-look="neo"].node circle .state-start{fill:#000000;}#chatgpt-mermaid-\_r_74i\_ [data-look="neo"].icon-shape .icon{fill:url(#chatgpt-mermaid-\_r_74i\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_74i\_ [data-look="neo"].icon-shape .icon-neo path{stroke:url(#chatgpt-mermaid-\_r_74i\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_74i\_ .node text{font-size:14px;font-weight:600;letter-spacing:normal;fill:rgb(65, 65, 65);}#chatgpt-mermaid-\_r_74i\_ .edgeLabels text{font-size:13px;font-weight:600;letter-spacing:-0.08px;fill:rgb(65, 65, 65);}#chatgpt-mermaid-\_r_74i\_ .node tspan[font-weight="normal"],#chatgpt-mermaid-\_r_74i\_ .edgeLabels tspan[font-weight="normal"]{font-weight:600;}#chatgpt-mermaid-\_r_74i\_ .edgeLabel .label rect{opacity:1;rx:13px;ry:13px;fill:rgb(252, 252, 252);stroke:rgb(219, 219, 219);stroke-width:1px;}#chatgpt-mermaid-\_r_74i\_ .node rect,#chatgpt-mermaid-\_r_74i\_ .node circle,#chatgpt-mermaid-\_r_74i\_ .node ellipse,#chatgpt-mermaid-\_r_74i\_ .node polygon,#chatgpt-mermaid-\_r_74i\_ .node path{fill:rgb(243, 243, 243);stroke:rgba(0, 0, 0, 0.1);stroke-width:1px;}#chatgpt-mermaid-\_r_74i\_ .node rect{rx:16px;ry:16px;}#chatgpt-mermaid-\_r_74i\_ .mermaid-decision .label-container{fill:rgb(249, 249, 249);stroke:rgb(219, 219, 219);stroke-dasharray:2,2;}#chatgpt-mermaid-\_r_74i\_ .edgePaths .flowchart-link{stroke:rgb(143, 143, 143);stroke-width:1px;stroke-linecap:round;stroke-linejoin:round;}#chatgpt-mermaid-\_r_74i\_ .marker{fill:rgb(143, 143, 143);stroke:rgb(143, 143, 143);}#chatgpt-mermaid-\_r_74i\_ :root{--mermaid-font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";}PreparedImageBackgroundEstimatorOriginal image copyGaussian smoothingBackground statisticsThreshold + RegionAnalyzerLocal peak detectionLoG blob detectionOptional Gaussian fittingImageFeatures

The original image is preserved. Different analysis techniques use different working representations.

I'd use the following policy initially:

| Technique                 | Image input                                                     |
| ------------------------- | --------------------------------------------------------------- |
| Background estimation     | Original prepared image, excluding known padding where possible |
| Gaussian smoothing        | Original image → separate smoothed copy                         |
| Thresholding / components | Smoothed copy                                                   |
| Local peak detection      | Smoothed copy                                                   |
| LoG blob detection        | Original image or background-corrected unsmoothed image         |
| Gaussian fitting          | Original unsmoothed pixels around a candidate                   |
| Brightness measurements   | Original pixels, with background correction where appropriate   |

This is a sensible default, not an absolute rule. We can compare alternatives experimentally.

### **Does this mean we need more classes?**

**No. Our existing architecture is still good.**

We just need `ImageFeatureExtractor` to prepare and pass the right images to the analysis components.

And `SpotAnalyzer` should separate its internal methods:

```
class SpotAnalyzer:    def detect_peaks(self, smoothed_image, config):        ...    def detect_blobs(self, original_image, config):        ...    def fit_gaussians(self, original_image, candidates, config):        ...
```

Then the coordinator might conceptually do:

```
original = prepared_image.pixelsbackground = background_estimator.estimate(original)smoothed = gaussian_filter(    original,    sigma=config.gaussian_sigma)regions = region_analyzer.analyze(    smoothed, background, config)spots = spot_analyzer.analyze(    original_image=original,    smoothed_image=smoothed,    background=background,    config=config)features = combine_features(    background, regions, spots)
```

We don't need to change all our UML relationships; just clarify the inputs to `SpotAnalyzer`.

## **4. Two changes I'd make to our architecture before coding**

**Change 1 — Configurable and eventually tunable parameters**

Keep `FeatureExtractionConfig` as planned, but design it so a future experiment runner can systematically evaluate different settings.

We can start with rough values, compare intermediate visual outputs and later optimise them using labelled validation data.

**Change 2 — Separate original and smoothed analysis images**

`ImageFeatureExtractor` should preserve the original, generate a smoothed working copy, and explicitly choose which representation each algorithm receives.

We should also keep the eventual trap-axis alignment analysis inside `SpotAnalyzer`, rather than adding a new class now.

One additional consideration: a consistent `threshold_k` doesn't guarantee consistent behaviour if the background estimator is unreliable. For example, a large cloud covering most of the ROI could push the estimated background upward and hide itself. We'll specifically test that case rather than relying only on parameter tuning.

## **5. What this means for the Random Forest**

Your future Random Forest can learn how to combine the measurements:

\\[ \mathbf{x}= [\text{peak count},\text{region area},\text{blob count},\text{SNR},\ldots] \\]

But it does **not automatically optimise the earlier feature-extraction parameters**.

Those belong to the image-processing pipeline.

Eventually we can jointly compare preprocessing parameter configurations and Random Forest hyperparameters using appropriate cross-validation, but initially I'd keep these two problems separate. It will make failures easier to diagnose with your limited dataset.

**My recommendation:** keep the class architecture we designed, update `SpotAnalyzer` to accept both original and smoothed images, and add alignment/spacing measurements as optional future features. Then start implementing `FeatureExtractionConfig` and the evidence data structures.

That gives us a flexible pipeline without complicating the architecture before we've seen enough actual DSTG images.
