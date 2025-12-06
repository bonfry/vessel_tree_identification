'''
This module contains functions for computing similarities between images by using AKAZE 
point-wise descriptors.
'''

import cv2
import numpy as np
import cv2.typing as cvt
from typing import Sequence

detector = cv2.AKAZE.create() 

def _compute_detections_similarity(kp1: Sequence[cv2.KeyPoint], 
                                   desc1: cvt.MatLike, 
                                   kp2: Sequence[cv2.KeyPoint], 
                                   desc2: cvt.MatLike,
                                   ratio_threshold=0.7,
                                   ransac_threshold=5.0) -> float:
    '''
    Computes the similarity between two images using their AKAZE detections.
    
    The similarity is calculated by:
    1. Matching descriptors using Brute-Force Hamming matcher with KNN (k=2).
    2. Filtering matches using Lowe's ratio test.
    3. Finding the Homography between matched points using RANSAC.
    4. Calculating the ratio of inliers to total good matches.

    :param kp1: Keypoints from first image
    :param desc1: Descriptors from first image
    :param kp2: Keypoints from second image
    :param desc2: Descriptors from second image
    :param ratio_threshold: Threshold for Lowe's ratio test
    :param ransac_threshold: Threshold for RANSAC reprojection error
    :return: Similarity score (ratio of inliers)
    '''
    matcher = cv2.DescriptorMatcher.create(
        cv2.DescriptorMatcher_BRUTEFORCE_HAMMING)
    nn_matches = matcher.knnMatch(desc1, desc2, 2)

    good_matches: list[cv2.DMatch] = []
    for m, n in nn_matches:
        if m.distance < ratio_threshold * n.distance:
            good_matches.append(m)

    if len(good_matches) > 4:
        src_pts = [kp1[m.queryIdx].pt for m in good_matches]
        src_pts = np.array(src_pts).astype(np.float32).reshape(-1, 1, 2)

        dst_pts = [kp2[m.trainIdx].pt for m in good_matches]
        dst_pts = np.array(dst_pts).astype(np.float32).reshape(-1, 1, 2)

        _, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, ransac_threshold)
        if mask is not None:
            matchesMask = mask.ravel().tolist()
        else:
            matchesMask = None
    else:
        matchesMask = None

    if matchesMask is not None:
        num_inliers = np.sum(matchesMask)
        total_matches = len(good_matches)
        if total_matches > 0:
            similarity_score = num_inliers / total_matches
            return float(similarity_score)
        else:
            return 0.0
    else:
        return 0.0


def compute_detections(im: cvt.MatLike) -> tuple[Sequence[cv2.KeyPoint], cvt.MatLike]:
    '''
    Detects image features from given image by using AKAZE algorithm
    
    :param im: Input image
    :return: Keypoints and descriptors detected from image
    '''

    return detector.detectAndCompute(im, np.ones_like(im))


def test_vessel(test_detections: tuple[Sequence[cv2.KeyPoint], cvt.MatLike], 
                refs_detections: list[tuple[Sequence[cv2.KeyPoint], cvt.MatLike]]) -> np.ndarray:
    '''
    Given a detection from test, check the similarity between 
    all reference images detections by using AKAZE keypoint-wise 
    feature detector.

    :param test_detections: Keypoints and descriptors from test image
    :param refs_detections: Keypoints and descriptors from all reference images
    :return: Array of similarity scores between test image and all reference images
    '''

    kp, desc = test_detections
    scores = np.zeros((len(refs_detections)))

    for i, (ref_kp, ref_desc) in enumerate(refs_detections):
        scores[i] = _compute_detections_similarity(kp, desc, ref_kp, ref_desc)

    return scores
