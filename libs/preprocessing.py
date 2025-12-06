'''
This module contains functions for image preprocessing, including intensity range removal and CLAHE/denoising.
'''
import cv2
import cv2.typing as cvt
import numpy as np

def remove_intensity_out_from_range(im: cvt.MatLike, low: int, high: int) -> cvt.MatLike:
    '''
    Generates and applies a mask for removing pixels inside an intensity range between low and high
    
    :param im: Gray-scale image
    :param low: lowest threshold
    :param high: highest threshold
    :return: Image with pixels inside the range removed
    '''
    mask = cv2.inRange(im, np.array([low]), np.array([high]))
    mask = cv2.bitwise_not(mask)
    res = cv2.bitwise_and(im, mask)
    
    return res

def preprocess_image(im: cvt.MatLike, kernel_size=7, clip_limit=2.0, tile_grid_size=(8, 8)) -> cvt.MatLike:
    '''
    Applies a preprocessing step to the image (CLAHE histogram equalization and denoising)
    
    :param im: Gray-scale image
    :param kernel_size: Gaussian Filter Kernel Size
    :param clip_limit: CLAHE clipLimit
    :param tile_grid_size: CLAHE tileGridSize
    :return: Preprocessed image
    '''

    clahe = cv2.createCLAHE(clip_limit, tile_grid_size)
    hist_equalized = clahe.apply(im)
    blurred = cv2.GaussianBlur(hist_equalized, 
                               (kernel_size, kernel_size),
                               0)
    
    return blurred