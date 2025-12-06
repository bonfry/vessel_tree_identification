'''
This module contains functions for detecting the optic disk in retinal images using template matching.
'''
import cv2
import numpy as np
from enum import Enum
import cv2.typing as cvt
from typing import cast


class ScoringMethod(Enum):
    '''
    Identifies template scoring methods
    '''

    PATTERN_SCORE = 1
    INTENSITY_SCORE = 2


def single_template_search(im: cvt.MatLike, template:cvt.MatLike, method: int) -> tuple[cvt.Point, cvt.Point, float]:
    '''
    Applies a single template search 

    :param im: Gray-scale input image
    :param template: Template image
    :param method: OpenCV template matching method
    :return: three elements: top-left point, bottom-right point and score of the optic disk found
    :rtype: tuple[Point, Point, float]
    '''

    res = cv2.matchTemplate(im, template, method)
    res_normalized = cv2.normalize(
        res, None, 0, 1, cv2.NORM_MINMAX, cv2.CV_32F)  # type: ignore

    _, _, min_loc, max_loc = cv2.minMaxLoc(res)
    w, h = template.shape[::-1]
    score: float = 0

    if method in [cv2.TM_SQDIFF, cv2.TM_SQDIFF_NORMED]:
        top_left = min_loc
    else:
        top_left = max_loc

    score = res_normalized[top_left[1], top_left[0]]

    bottom_right : cvt.Point = (top_left[0] + w, top_left[1] + h)
    return (top_left, bottom_right, score)


def detect_optic_disk(im: cvt.MatLike, method: int, template_size=167, template_white_intensity=200) -> tuple[cvt.Point, int, float]:
    '''
    Detects the optic disk inside the image

    :param im: Gray-scale input image
    :param method: OpenCV Template matching method
    :param template_size: Size of the disk used for pattern matching
    :param template_white_intensity: White intensity of template disk used for pattern matching
    :return: center, radius and score from the optic disk found
    :rtype: tuple[cvt.Point, int, float]
    '''
    radius = int(template_size/2)

    if template_size % 2 == 0:
        radius -= 1

    template_disk = np.zeros((template_size, template_size), dtype=np.uint8)
    cv2.circle(template_disk, (radius+1, radius+1),
               radius, template_white_intensity, -1)

    tl, br, score = single_template_search(im, template_disk, method)

    center = (int((tl[0] + br[0])/2), int((tl[1] + br[1])/2))
    radius = np.abs(tl[0] - center[0])

    return center, radius, score


def compute_intensity_score(im: cvt.MatLike, center: cvt.Point, radius: int) -> float:
    '''
    Computes the detection score using the optic disk's mean intensity

    :param im: Gray-scale input image
    :param center: Predicted optic disk center
    :param radius: Predicted optic disk radius
    :return: Intensity mean score
    :rtype: float
    '''

    mask = np.zeros_like(im)
    cv2.circle(mask, center, radius, 255, -1)

    intensity_mean = cast(tuple[float], cv2.mean(im, mask))[0]

    return intensity_mean


def bruteforce_detect_optic_disk(im:cvt.MatLike,
                                 methods: list[int],
                                 template_sizes: list[int],
                                 template_intensity: list[int],
                                 score_method=ScoringMethod.INTENSITY_SCORE) -> tuple[cvt.Point, int]:
    '''
    Apply a brute force approach to detect the optic disk inside the image

    :param im: Gray-scale input image
    :param methods: All OpenCV template search to use
    :param template_sizes: All template size to use for searching the optic disk
    :param template_intensity: All template disk intensity [0,255] for template matching
    :param score_method: Which score method adopted to choose the best parameters for optic disc
    :return: Optic disc center and radius
    :rtype: tuple[int, int]
    '''
    best_score, current_score = -1, -1
    best_params: tuple[cvt.Point, int] = ((0, 0), -1)

    for method in methods:
        for size in template_sizes:
            for intensity in template_intensity:
                c, r, pattern_score = detect_optic_disk(
                    im, method, size, intensity)
                intensity_score = compute_intensity_score(im, c, r)

                if score_method == ScoringMethod.INTENSITY_SCORE:
                    current_score = intensity_score
                elif score_method == ScoringMethod.PATTERN_SCORE:
                    current_score = pattern_score
                else:
                    current_score = -1

                if best_score < current_score:
                    best_score = current_score
                    best_params = (c, r)

    return best_params
