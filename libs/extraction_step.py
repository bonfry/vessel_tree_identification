'''
This module contains functions for extracting features from retinal images, 
specifically the vessel tree structure from the optic disk region.
'''
import cv2
import numpy as np
import cv2.typing as cvt

def extract_vessel_tree(im: cvt.MatLike, 
                        center: cvt.Point, 
                        radius: int,
                        clahe_clip_limit=3.0,
                        clahe_grid_size=(8, 8),
                        threshold_value=180,
                        erosion_kernel_size=2) -> cvt.MatLike:
    '''
    Extracts the vessel tree structure from the optic disk region of interest (ROI).
    
    The process involves:
    1. Masking the optic disk region.
    2. Applying CLAHE for contrast enhancement.
    3. Thresholding to isolate dark structures (vessels).
    4. Morphological erosion to refine the structure.

    :param im: Gray-scale input image
    :param center: Center coordinates of the optic disk
    :param radius: Radius of the optic disk
    :param clahe_clip_limit: Clip limit for CLAHE contrast enhancement
    :param clahe_grid_size: Grid size for CLAHE
    :param threshold_value: Threshold value for binary segmentation (0-255)
    :param erosion_kernel_size: Size of the kernel for morphological erosion
    :return: Processed image containing the extracted vessel tree
    '''

    mask = np.zeros_like(im)
    cv2.circle(mask, center, radius, (255, 255, 255), -1)

    disk = cv2.bitwise_and(mask, im)

    min_x, max_x = center[0] - radius, center[0] + radius
    min_y, max_y = center[1] - radius, center[1] + radius

    disk = disk[min_y:max_y+1, min_x:max_x+1]
    clahe = cv2.createCLAHE(clahe_clip_limit, clahe_grid_size)
    disk = clahe.apply(disk)

    _, thresh = cv2.threshold(
        disk, threshold_value, 255, cv2.THRESH_BINARY_INV)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_ERODE, np.ones((erosion_kernel_size, erosion_kernel_size)))
    vessel = cv2.bitwise_and(thresh, disk)
    
    return vessel