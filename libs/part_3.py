import cv2
import numpy as np

detector = cv2.AKAZE_create()


def check_similarity(kp1, desc1, kp2, desc2):
    matcher = cv2.DescriptorMatcher_create(
        cv2.DescriptorMatcher_BRUTEFORCE_HAMMING)
    nn_matches = matcher.knnMatch(desc1, desc2, 2)

    good_matches = []
    for m, n in nn_matches:
        if m.distance < 0.7 * n.distance:
            good_matches.append(m)

    if len(good_matches) > 4:
        src_pts = np.float32(
            [kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32(
            [kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

        M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        matchesMask = mask.ravel().tolist()
    else:
        matchesMask = None

    if matchesMask is not None:
        num_inliers = np.sum(matchesMask)
        total_matches = len(good_matches)
        similarity_score = num_inliers / total_matches

        return similarity_score
    else:
        return 0.0


def test_vessel(im, ref_imgs):

    scores = np.zeros((len(ref_imgs),))
    kp, desc = detector.detectAndCompute(im, None)

    for i, ref_im in enumerate(ref_imgs):
        ref_kp, ref_desc = detector.detectAndCompute(ref_im, None)
        scores[i] = check_similarity(kp, desc, ref_kp, ref_desc)
    
    return scores