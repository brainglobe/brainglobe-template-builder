import numpy as np


def halve_template(template):
    """Return the right half and whether it contains the midline voxel.

    Odd widths include the midline; even widths do not.
    """
    extent_LR = template.shape[2]
    has_midline = extent_LR % 2 == 1
    half_image = (extent_LR + 1) // 2

    right_hemi_template = template[:, :, 0:half_image]
    return right_hemi_template, has_midline


def reconstruct_template_from_half(right_hemi_template, has_midline):
    """Reconstruct a full template by mirroring its right half.

    The midline voxel is not duplicated when ``has_midline`` is true.
    """
    if has_midline:
        left_hemi_template = right_hemi_template[:, :, -2::-1]
    else:
        left_hemi_template = right_hemi_template[:, :, ::-1]

    return np.concatenate((right_hemi_template, left_hemi_template), axis=2)
