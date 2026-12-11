"""Validation and export-schema tests using synthetic numerical measurements."""

from dataclasses import asdict, replace

import numpy as np
import pytest

from src.classification_system.feature_extraction.image_features import (
    BackgroundStats,
    ImageFeatures,
    RegionStats,
    SpotStats,
)


EXPECTED_FEATURE_NAMES = (
    "background_level",
    "background_noise",
    "signal_to_noise",
    "region_count",
    "largest_region_area",
    "total_bright_area",
    "total_signal",
    "peak_count",
    "max_peak_prominence",
    "blob_count",
    "largest_blob_sigma",
    "spot_width",
    "gaussian_fit_error",
)


@pytest.fixture
def features():
    return ImageFeatures(
        source_id="synthetic-001",
        background=BackgroundStats(level=-0.25, noise=0.5),
        regions=RegionStats(
            region_count=2, largest_region_area=6,
            total_bright_area=10, total_signal=42.25,
        ),
        spots=SpotStats(
            peak_count=3, max_peak_prominence=0.75,
            blob_count=1, largest_blob_sigma=1.25,
            spot_width=2.5, gaussian_fit_error=0.125,
        ),
        signal_to_noise=7.5,
        feature_version="features-v2",
        quality_flags=["low_signal"],
    )


REAL_FIELDS = [
    ("background", "level"), ("background", "noise"),
    ("regions", "total_signal"),
    ("spots", "max_peak_prominence"), ("spots", "largest_blob_sigma"),
    ("spots", "spot_width"), ("spots", "gaussian_fit_error"),
    ("image", "signal_to_noise"),
]

COUNT_FIELDS = [
    ("regions", "region_count"), ("regions", "largest_region_area"),
    ("regions", "total_bright_area"),
    ("spots", "peak_count"), ("spots", "blob_count"),
]


@pytest.fixture(params=REAL_FIELDS, ids=lambda field: ".".join(field))
def real_field(request, features):
    """Supply a valid instance and the numeric field whose constructor is tested."""
    section, name = request.param
    instance = features if section == "image" else getattr(features, section)
    return instance, name


@pytest.fixture(params=COUNT_FIELDS, ids=lambda field: ".".join(field))
def count_field(request, features):
    section, name = request.param
    return getattr(features, section), name


def test_valid_construction_of_all_four_dataclasses(features):
    assert asdict(features.background) == {"level": -0.25, "noise": 0.5}
    assert asdict(features.regions) == {
        "region_count": 2, "largest_region_area": 6,
        "total_bright_area": 10, "total_signal": 42.25,
    }
    assert asdict(features.spots) == {
        "peak_count": 3, "max_peak_prominence": 0.75,
        "blob_count": 1, "largest_blob_sigma": 1.25,
        "spot_width": 2.5, "gaussian_fit_error": 0.125,
    }
    assert features.source_id == "synthetic-001"
    assert features.signal_to_noise == 7.5
    assert features.feature_version == "features-v2"
    assert features.quality_flags == ["low_signal"]


def test_zero_boundaries_and_default_metadata():
    features = ImageFeatures(
        source_id="empty-synthetic",
        background=BackgroundStats(0, 0),
        regions=RegionStats(0, 0, 0, 0),
        spots=SpotStats(0, 0, 0, 0, spot_width=0, gaussian_fit_error=0),
        signal_to_noise=0,
    )

    np.testing.assert_array_equal(features.to_vector(), np.zeros(13, dtype=np.float32))
    assert features.feature_version == "v1"
    assert features.quality_flags == []


def test_single_pixel_region_and_positive_blob_sigma_are_valid():
    assert RegionStats(1, 1, 1, 0.125).largest_region_area == 1
    spots = SpotStats(1, 0.25, 1, 1e-6)

    assert spots.spot_width is None
    assert spots.gaussian_fit_error is None


@pytest.mark.parametrize("value", [1, 1.25])
def test_real_fields_accept_python_ints_and_floats(real_field, value):
    instance, name = real_field

    result = replace(instance, **{name: value})

    assert getattr(result, name) == value


@pytest.mark.parametrize("value", [True, False, "1", [], {}, 1 + 2j])
def test_real_fields_reject_invalid_types_and_booleans(real_field, value):
    instance, name = real_field

    with pytest.raises(TypeError, match=name):
        replace(instance, **{name: value})


@pytest.mark.parametrize(
    "section, name",
    [entry for entry in REAL_FIELDS if entry[1] not in ("spot_width", "gaussian_fit_error")],
)
def test_required_real_fields_reject_none(features, section, name):
    instance = features if section == "image" else getattr(features, section)

    with pytest.raises(TypeError, match=name):
        replace(instance, **{name: None})


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_real_fields_reject_non_finite_values(real_field, value):
    instance, name = real_field

    with pytest.raises(ValueError, match=f"{name} must be finite"):
        replace(instance, **{name: value})


def test_negative_values_are_allowed_only_for_background_level(real_field):
    instance, name = real_field

    if name == "level":
        assert replace(instance, level=-100.5).level == -100.5
    else:
        with pytest.raises(ValueError, match=f"{name} cannot be negative"):
            replace(instance, **{name: -0.25})


@pytest.mark.parametrize(
    "value", [1.0, "1", None, True, False, [], float("nan"), float("inf"), float("-inf")]
)
def test_counts_and_areas_reject_non_integer_types(count_field, value):
    instance, name = count_field

    with pytest.raises(TypeError, match=f"{name} must be an integer"):
        replace(instance, **{name: value})


def test_counts_and_areas_reject_negative_integers(count_field):
    instance, name = count_field

    with pytest.raises(ValueError, match=f"{name} cannot be negative"):
        replace(instance, **{name: -1})


@pytest.mark.parametrize(
    "count, largest, total, message",
    [
        (1, 5, 4, "cannot exceed total_bright_area"),
        (0, 1, 1, "Region areas must be zero"),
        (0, 0, 1, "Region areas must be zero"),
        (1, 0, 0, "must be positive when regions exist"),
        (1, 0, 2, "must be positive when regions exist"),
    ],
)
def test_rejects_inconsistent_region_counts_and_areas(count, largest, total, message):
    with pytest.raises(ValueError, match=message):
        RegionStats(count, largest, total, total_signal=1)


@pytest.mark.parametrize(
    "count, largest, total", [(3, 1, 2), (2, 5, 5)],
    ids=["more-regions-than-pixels", "no-area-for-remaining-region"],
)
def test_total_area_must_accommodate_all_nonempty_regions(count, largest, total):
    # Each connected component contains at least one pixel. After accounting
    # for the largest component, every remaining component still needs area.
    with pytest.raises(ValueError):
        RegionStats(count, largest, total, total_signal=1)


@pytest.mark.parametrize(
    "count, largest, total",
    [(0, 0, 0), (1, 1, 1), (1, 5, 5), (3, 1, 3), (2, 5, 6), (3, 5, 9)],
)
def test_valid_region_areas_at_and_above_minimum(count, largest, total):
    regions = RegionStats(count, largest, total, total_signal=0)

    assert (regions.region_count, regions.largest_region_area, regions.total_bright_area) == (
        count, largest, total,
    )
    assert regions.total_signal == 0


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"peak_count": 0}, "max_peak_prominence must be zero"),
        ({"blob_count": 0}, "largest_blob_sigma must be zero"),
    ],
)
def test_zero_spot_counts_require_zero_corresponding_measurements(features, changes, message):
    with pytest.raises(ValueError, match=message):
        replace(features.spots, **changes)


@pytest.mark.parametrize("counts", [(0, 0, 1, 1.5), (2, 0.5, 0, 0)])
def test_peaks_and_blobs_can_be_detected_independently(counts):
    spots = SpotStats(*counts)

    assert (spots.peak_count, spots.max_peak_prominence) == counts[:2]
    assert (spots.blob_count, spots.largest_blob_sigma) == counts[2:]


def test_detected_blobs_require_positive_largest_sigma():
    # A detected LoG blob needs a positive scale, as required by the blob
    # sigma bounds in FeatureExtractionConfig.
    with pytest.raises(ValueError):
        SpotStats(peak_count=0, max_peak_prominence=0, blob_count=1, largest_blob_sigma=0)


@pytest.mark.parametrize(
    "peak_count, prominence, blob_count, sigma",
    [(0, 0, 0, 0), (1, 0, 0, 0), (0, 0, 1, 1e-12), (3, 0.5, 4, 2.5)],
)
def test_valid_spot_combinations_remain_accepted(peak_count, prominence, blob_count, sigma):
    spots = SpotStats(peak_count, prominence, blob_count, sigma)

    assert asdict(spots) == {
        "peak_count": peak_count, "max_peak_prominence": prominence,
        "blob_count": blob_count, "largest_blob_sigma": sigma,
        "spot_width": None, "gaussian_fit_error": None,
    }


@pytest.mark.parametrize(
    "width, error", [(None, None), (None, 0.125), (2.5, None), (0, 0), (2.5, 0.125)]
)
def test_optional_measurements_preserve_none_and_export_it_as_nan(features, width, error):
    features = replace(features, spots=replace(features.spots, spot_width=width, gaussian_fit_error=error))
    original = asdict(features)

    data = features.to_dict()
    vector = features.to_vector()

    assert data["spot_width"] == width
    assert data["gaussian_fit_error"] == error
    assert vector.shape == (13,)
    assert vector.dtype == np.float32
    expected_missing = np.array([False] * 11 + [width is None, error is None])
    np.testing.assert_array_equal(np.isnan(vector), expected_missing)
    assert np.isfinite(vector[:11]).all()
    for index, value in [(11, width), (12, error)]:
        if value is not None:
            assert vector[index] == np.float32(value)
    assert asdict(features) == original


@pytest.mark.parametrize("name", ["source_id", "feature_version"])
@pytest.mark.parametrize("value", ["", " ", "\t\n", None, 42, True, b"text", []])
def test_rejects_invalid_source_ids_and_feature_versions(features, name, value):
    with pytest.raises(ValueError, match=f"{name} must be a non-empty string"):
        replace(features, **{name: value})


@pytest.mark.parametrize("name", ["background", "regions", "spots"])
@pytest.mark.parametrize("value", [None, {}])
def test_requires_statistics_instances(features, name, value):
    with pytest.raises(TypeError, match=name):
        replace(features, **{name: value})


@pytest.mark.parametrize("name", ["background", "regions", "spots"])
def test_rejects_wrong_statistics_dataclass(features, name):
    wrong_stats = features.regions if name == "background" else features.background

    with pytest.raises(TypeError, match=name):
        replace(features, **{name: wrong_stats})


def test_default_quality_flag_lists_are_independent(features):
    arguments = {
        "source_id": "synthetic", "background": features.background,
        "regions": features.regions, "spots": features.spots,
        "signal_to_noise": features.signal_to_noise,
    }
    first = ImageFeatures(**arguments)
    second = ImageFeatures(**arguments)

    assert first.quality_flags == second.quality_flags == []
    assert first.quality_flags is not second.quality_flags
    first.quality_flags.append("test_warning")
    assert second.quality_flags == []


@pytest.mark.parametrize("flags", [[], ["low_signal"], ["low_signal", "fit_failed"]])
def test_preserves_explicit_quality_flags(features, flags):
    result = replace(features, quality_flags=flags)

    assert result.quality_flags == flags
    assert result.to_dict()["quality_flags"] == flags


@pytest.mark.parametrize("flags", [None, "warning", ("warning",), {"warning"}, 42])
def test_quality_flags_must_be_a_list(features, flags):
    with pytest.raises(TypeError, match="quality_flags must be a list"):
        replace(features, quality_flags=flags)


@pytest.mark.parametrize("flag", ["", " ", "\t", None, 42, True, [], b"warning"])
def test_quality_flags_must_contain_non_blank_strings(features, flag):
    with pytest.raises(ValueError, match="quality_flags must contain non-empty strings"):
        replace(features, quality_flags=["valid_warning", flag])


def test_to_dict_has_exact_flattened_schema_and_preserves_measurements(features):
    original = asdict(features)

    data = features.to_dict()

    assert data == {
        "source_id": "synthetic-001",
        "background_level": -0.25,
        "background_noise": 0.5,
        "signal_to_noise": 7.5,
        "region_count": 2,
        "largest_region_area": 6,
        "total_bright_area": 10,
        "total_signal": 42.25,
        "peak_count": 3,
        "max_peak_prominence": 0.75,
        "blob_count": 1,
        "largest_blob_sigma": 1.25,
        "spot_width": 2.5,
        "gaussian_fit_error": 0.125,
        "feature_version": "features-v2",
        "quality_flags": ["low_signal"],
    }
    assert isinstance(data["region_count"], int)
    assert asdict(features) == original


def test_modifying_exported_dictionary_and_flags_does_not_change_internal_data(features):
    original = asdict(features)
    data = features.to_dict()
    other = features.to_dict()

    assert data is not other
    assert data["quality_flags"] is not features.quality_flags
    assert data["quality_flags"] is not other["quality_flags"]
    data["quality_flags"].append("external_warning")
    data["background_level"] = 999
    data["source_id"] = "changed"

    assert asdict(features) == original
    assert other == features.to_dict()


def test_vector_has_fixed_13_field_order_and_float32_dtype(features):
    original = asdict(features)

    vector = features.to_vector()

    assert ImageFeatures.FEATURE_NAMES == EXPECTED_FEATURE_NAMES
    assert vector.shape == (13,)
    assert vector.dtype == np.float32
    expected = np.array(
        [-0.25, 0.5, 7.5, 2, 6, 10, 42.25, 3, 0.75, 1, 1.25, 2.5, 0.125],
        dtype=np.float32,
    )
    np.testing.assert_array_equal(vector, expected)
    data = features.to_dict()
    for name, value in zip(EXPECTED_FEATURE_NAMES, vector):
        assert value == np.float32(data[name])
    assert asdict(features) == original


@pytest.mark.parametrize("missing_optional", [False, True])
def test_repeated_conversions_are_deterministic_and_vectors_are_independent(features, missing_optional):
    if missing_optional:
        features = replace(features, spots=replace(features.spots, spot_width=None, gaussian_fit_error=None))
    original = asdict(features)

    first = features.to_vector()
    second = features.to_vector()
    first_dict = features.to_dict()
    second_dict = features.to_dict()

    np.testing.assert_array_equal(first, second)
    assert first_dict == second_dict
    assert not np.shares_memory(first, second)
    first[0] = 999
    assert second[0] == -0.25
    assert asdict(features) == original


def test_unusual_finite_measurements_within_float32_range(features):
    features = replace(
        features,
        background=BackgroundStats(-1e6, 1e-6),
        regions=RegionStats(1024, 1024, 2**20, 1e20),
        spots=SpotStats(1024, 1e-10, 1024, 1e3, spot_width=1e-3, gaussian_fit_error=1e-12),
        signal_to_noise=1e12,
    )
    original = asdict(features)

    vector = features.to_vector()

    assert vector.dtype == np.float32
    assert np.isfinite(vector).all()
    np.testing.assert_allclose(
        vector,
        [-1e6, 1e-6, 1e12, 1024, 1024, 2**20, 1e20, 1024, 1e-10, 1024, 1e3, 1e-3, 1e-12],
        rtol=1e-6, atol=0,
    )
    assert asdict(features) == original


def test_float32_rounding_does_not_change_original_float_or_integer_measurements(features):
    count = 2**24 + 1  # float32 cannot represent every integer above 2**24.
    features = replace(
        features, background=BackgroundStats(0.1, 0.5),
        regions=RegionStats(count, 1, count, 42.25),
    )
    original = asdict(features)

    vector = features.to_vector()

    assert vector[0] == np.float32(0.1)
    assert int(vector[3]) == 2**24
    assert features.to_dict()["region_count"] == count
    assert features.to_dict()["background_level"] == 0.1
    assert asdict(features) == original


@pytest.mark.parametrize("section, name", REAL_FIELDS)
def test_vector_rejects_overflow_in_every_real_measurement(features, section, name):
    if section == "image":
        features = replace(features, **{name: 1e40})
    else:
        stats = replace(getattr(features, section), **{name: 1e40})
        features = replace(features, **{section: stats})
    original = asdict(features)
    original_dict = features.to_dict()
    exported_name = f"background_{name}" if section == "background" else name

    # Treat a NumPy overflow warning as an error: validation must happen
    # before the float32 cast, not after an infinity has been produced.
    with np.errstate(over="raise"):
        with pytest.raises(ValueError, match=f"{exported_name} exceeds the float32 range"):
            features.to_vector()

    assert asdict(features) == original
    assert features.to_dict() == original_dict
    assert original_dict[exported_name] == 1e40


@pytest.mark.parametrize("name", [name for _, name in COUNT_FIELDS])
def test_vector_rejects_overflow_in_integer_measurements(features, name):
    large = 10**40
    if name == "region_count":
        features = replace(features, regions=RegionStats(large, 1, large, 1))
    elif name == "largest_region_area":
        features = replace(features, regions=RegionStats(1, large, large, 1))
    elif name == "total_bright_area":
        features = replace(features, regions=RegionStats(1000, 10**38, large, 1))
    else:
        features = replace(features, spots=replace(features.spots, **{name: large}))
    original = asdict(features)

    with np.errstate(over="raise"):
        with pytest.raises(ValueError, match=f"{name} exceeds the float32 range"):
            features.to_vector()

    assert asdict(features) == original


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("at_limit", [False, True], ids=["just-inside", "at-limit"])
def test_vector_accepts_float32_range_boundaries(features, sign, at_limit):
    maximum = float(np.finfo(np.float32).max)
    magnitude = maximum if at_limit else float(np.nextafter(maximum, 0.0))
    value = sign * magnitude
    features = replace(features, background=BackgroundStats(value, 0))
    original = asdict(features)

    with np.errstate(over="raise"):
        vector = features.to_vector()

    assert vector.shape == (13,)
    assert vector.dtype == np.float32
    assert np.isfinite(vector).all()
    assert vector[0] == np.float32(value)
    assert asdict(features) == original


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("near_limit", [False, True], ids=["far-outside", "just-outside"])
def test_vector_rejects_both_sides_of_float32_range(features, sign, near_limit):
    maximum = float(np.finfo(np.float32).max)
    magnitude = float(np.nextafter(maximum, np.inf)) if near_limit else 1e40
    value = sign * magnitude
    features = replace(features, background=BackgroundStats(value, 0))
    original = asdict(features)

    with np.errstate(over="raise"):
        with pytest.raises(ValueError, match="background_level exceeds the float32 range"):
            features.to_vector()

    assert asdict(features) == original


def test_vector_rejects_integer_just_above_float32_maximum(features):
    count = int(np.finfo(np.float32).max) + 1
    features = replace(features, spots=replace(features.spots, peak_count=count))

    with pytest.raises(ValueError, match="peak_count exceeds the float32 range"):
        features.to_vector()

    assert features.spots.peak_count == count
