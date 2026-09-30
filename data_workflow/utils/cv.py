from typing import List, Union

import numpy as np
from skimage import color


def ihc_to_hematoxylin_dab(
        image_array: np.ndarray
) -> (np.ndarray, np.ndarray):
    """Calculates the Hematoxylin and DAB masks based on the IHC image using IHCCH formular
    Args:
        image_array (np.ndarray): input IHC image
    Returns:
        (np.ndarray, np.ndarray): Hematoxylin and DAB masks of the IHC image
    """
    lab = color.rgb2lab(image_array)
    b = lab[..., 2]
    histogram = b.flatten()
    histogram, bins = np.histogram(histogram, bins=int(histogram.max() - histogram.min() + 1))
    threshold = get_histogram_threshold(histogram, bins)
    hematoxylin_mask = np.clip(threshold - b, a_min=0, a_max=None) / np.abs(b.flatten().min())
    dab_mask = np.clip(b - threshold, a_min=0, a_max=None) / np.abs(b.flatten().max())
    return hematoxylin_mask, dab_mask


def get_histogram_threshold(
        histogram: Union[np.ndarray, List],
        bins: Union[np.ndarray, List]
) -> int:
    """Calculates the IHCCH optimal threshold as mentioned in
    https://www.frontiersin.org/articles/10.3389/fbioe.2019.00226/full#F3

    Args:
        histogram (np.ndarray or list): histogram of colors
        bins (np.ndarray or list): list of the bins
    Returns:
        (int) optimal threshold
    """
    if isinstance(histogram, list):
        histogram = np.array(histogram)
    if isinstance(bins, list):
        bins = np.array(bins)
    total_weight = histogram.sum()
    current_weight, threshold = 0, 0
    for i in range(len(bins)):
        diff = total_weight / 2 - current_weight
        if abs(diff) < abs(diff - histogram[i]):
            break
        threshold = bins[i]
        current_weight += histogram[i]
    return threshold
