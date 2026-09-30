from pathlib import Path
from typing import Tuple, Union

import numpy as np
import skimage
from histocartography.pipeline import PipelineStep


class NucleiExtractorPrecomputed(PipelineStep):
    """Nuclei extraction from precomuted masks"""

    def __init__(self, **kwargs) -> None:
        """Create a nuclei extractor

        Args:
            model_path (str): Path to a pre-trained model. If none, the checkpoint specified in pretrained_data will be used. Default to None.
        """
        super().__init__(**kwargs)

    def _process(  # type: ignore[override]
            self,
            input_image: np.ndarray,
            instance_mask: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Extract nuclei from the input_image
        Args:
            input_image (np.array): Original RGB image
            instance_mask (np.array): instance mask of the image
        Returns:
            Tuple[np.ndarray, np.ndarray, np.ndarray]: instance_map, instance_centroids
        """
        return self._extract_nuclei(input_image, instance_mask)

    def _extract_nuclei(
            self,
            input_image: np.ndarray,
            instance_mask: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Extract features from the input_image for the defined structure

        Args:
            input_image (np.array): Original RGB image
            instance_mask (np.ndarray): instance mask of the image

        Returns:
            Tuple[np.ndarray, np.ndarray]: instance_map, instance_centroids
        """
        assert instance_mask is not None, 'instance mask should not be none'
        # extract the centroid location in the instance map
        regions = skimage.measure.regionprops(instance_mask)
        instance_centroids = np.empty((len(regions), 2))
        for i, region in enumerate(regions):
            center_y, center_x = region.centroid  # row, col
            center_x = int(round(center_x))
            center_y = int(round(center_y))
            instance_centroids[i, 0] = center_x
            instance_centroids[i, 1] = center_y
        return instance_mask, instance_centroids

    def precompute(
            self,
            link_path: Union[None, str, Path] = None,
            precompute_path: Union[None, str, Path] = None,
    ) -> None:
        """Precompute all necessary information"""
        pass
