import numpy as np
import pytest

from brainglobe_template_builder.postprocess import (
    halve_template,
    reconstruct_template_from_half,
)


@pytest.mark.parametrize("width", [5, 6])
def test_halve_template_returns_right_half_and_midline_flag(width):
    template = np.random.default_rng(width).random((3, 4, width))

    right_half, has_midline = halve_template(template)

    half_width = (width + 1) // 2
    assert has_midline is (width % 2 == 1)
    np.testing.assert_array_equal(right_half, template[:, :, :half_width])


@pytest.mark.parametrize("has_midline", [False, True])
def test_reconstruct_template_from_half_mirrors_right_half(has_midline):
    right_half = np.random.default_rng(0).random((3, 4, 4))

    left_half = (
        right_half[:, :, -2::-1] if has_midline else right_half[:, :, ::-1]
    )
    expected = np.concatenate((right_half, left_half), axis=2)

    reconstructed = reconstruct_template_from_half(right_half, has_midline)

    np.testing.assert_array_equal(reconstructed, expected)


@pytest.mark.parametrize("width", [5, 6])
def test_halve_and_reconstruct_round_trip(width):
    has_midline = width % 2 == 1
    right_half = np.random.default_rng(width).random((3, 4, (width + 1) // 2))
    left_half = (
        right_half[:, :, -2::-1] if has_midline else right_half[:, :, ::-1]
    )
    symmetric_template = np.concatenate((right_half, left_half), axis=2)

    halved, actual_has_midline = halve_template(symmetric_template)
    reconstructed = reconstruct_template_from_half(halved, actual_has_midline)

    assert actual_has_midline is has_midline
    np.testing.assert_array_equal(halved, right_half)
    np.testing.assert_array_equal(reconstructed, symmetric_template)
