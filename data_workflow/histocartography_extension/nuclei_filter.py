import numpy as np
import pandas as pd
from skimage.measure import regionprops
from skimage.measure._regionprops import RegionProperties, regionprops_table

from data_workflow.utils.cv import ihc_to_hematoxylin_dab


class NucleiFilter:
    """
    Filter nuclei based on criteria
    """

    def __init__(
            self,
            smallest_area: int = None,
            largest_area: int = None,
            ihc_stain_ratio: float = None
    ) -> None:
        """Create a nuclei filder

        Args:
            smallest_area (int): smallest possible area in pixels
            largest_area (int): largest possible area in pixels
            ihc_stain_ratio (float): ratio of stain validity for IHC stain thresholding
        """
        self.smallest_area = smallest_area
        self.largest_area = largest_area
        self.ihc_stain_ratio = ihc_stain_ratio

    def process(
            self,
            image: np.ndarray,
            instance_map: np.ndarray,
            return_filtered_index: bool = False
    ) -> np.ndarray:
        """
        Process the input image with the filter
        Args:
            image (np.ndarray): input image
            instance_map (np.ndarray): instance map of the input image
            return_filtered_index (bool): return filtered nuclei indexes
        Returns:
             (np.ndarray) new instance map with nuclei filtered
        """
        filtered_index = []
        hematoxylin_mask, dab_mask, vectorize = None, None, True
        if self.ihc_stain_ratio is not None and self.ihc_stain_ratio > 0:
            hematoxylin_mask, dab_mask = ihc_to_hematoxylin_dab(image)
            vectorize = False

        if vectorize:
            regions = regionprops_table(instance_map, properties=['label', 'area'])
            regions = pd.DataFrame(regions)
            drop_idx = []
            if self.smallest_area:
                drop_idx += regions[regions.area < self.smallest_area].index.tolist()
            if self.largest_area:
                drop_idx += regions[regions.area > self.largest_area].index.tolist()
            new_instance_map = instance_map.copy()
            for label in regions.loc[drop_idx, 'label'].values:
                new_instance_map[new_instance_map == label] = 0
            filtered_index = regions.loc[drop_idx].index.tolist()
        else:
            new_instance_map = np.zeros_like(instance_map)
            for i, region in enumerate(regionprops(instance_map)):
                if self.smallest_area and region.area < self.smallest_area:
                    filtered_index.append(i)
                    continue
                if self.largest_area and region.area > self.largest_area:
                    filtered_index.append(i)
                    continue
                if hematoxylin_mask is not None and dab_mask is not None:
                    is_valid = self._is_stain_valid(region, instance_map, hematoxylin_mask, dab_mask)
                    if not is_valid:
                        filtered_index.append(i)
                        continue
                new_instance_map += instance_map * (instance_map == region.label)
        if return_filtered_index:
            return new_instance_map, filtered_index
        return new_instance_map

    def _is_stain_valid(
            self,
            region: RegionProperties,
            instance_mask: np.ndarray,
            hematoxylin_mask: np.ndarray,
            dab_mask: np.ndarray,
    ) -> bool:
        instance_mask = (instance_mask == region.label)
        hematoxylin_mask = hematoxylin_mask * instance_mask
        dab_mask = dab_mask * instance_mask
        area_threshold = self.ihc_stain_ratio * region.area
        if hematoxylin_mask.sum() > area_threshold or dab_mask.sum() > area_threshold:
            return True
        return False
