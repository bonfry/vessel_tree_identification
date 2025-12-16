'''
Functions for extracting structures from retinal images, with a focus on the
optic disk region and its vessel tree.
'''
import cv2
import numpy as np
import cv2.typing as cvt


def extract_optic_disk(im: cvt.MatLike,
                       center: cvt.Point,
                       radius: int,) -> cvt.MatLike:
    '''
    Build a circular mask from the provided center and radius, apply it to the
    grayscale image, and crop to the optic disk area.

    :param im: Grayscale input image
    :param center: Center of the optic disk (x, y)
    :param radius: Radius of the optic disk in pixels
    :return: Cropped optic disk extracted via the generated mask
    '''

    mask = np.zeros_like(im)
    cv2.circle(mask, center, radius, (255, 255, 255), -1)

    return extract_from_mask(im, mask)


def extract_from_mask(im: cvt.MatLike, mask: cvt.MatLike) -> cvt.MatLike:
    '''
    Apply a binary mask to the image and crop the result to the minimal bounding
    box enclosing the mask contours.

    :param im: Grayscale input image
    :param mask: Binary mask (0 background, 255 foreground) matching ``im`` shape
    :return: Masked image cropped to the mask bounding box
    '''
    
    im_masked = np.bitwise_and(im, mask)

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE)
    contours = contours[0]

    top_left = contours.min(0).reshape(-1)
    bottom_right = contours.max(0).reshape(-1)

    im_crop = im_masked[
        int(top_left[1]):int(bottom_right[1]),
        int(top_left[0]):int(bottom_right[0])]

    return im_crop


def extract_vessel_tree(im: cvt.MatLike,
                        threshold_value=180,
                        erosion_kernel_size=2) -> cvt.MatLike:
    '''
    Segment vessel-like dark structures from a grayscale optic disk ROI using a
    binary inverse threshold followed by morphological erosion.

    Steps:
    1. Inverse binary threshold to highlight dark vessels.
    2. Erode to thin/clean small artifacts.
    3. Bitwise-AND the mask with the original ROI to keep vessel intensities.

    :param im: Grayscale optic disk ROI (single channel)
    :param threshold_value: Threshold for binary segmentation (0-255)
    :param erosion_kernel_size: Square kernel size for erosion in pixels
    :return: Image with vessel structures preserved, background suppressed
    '''

    _, thresh = cv2.threshold(
        im, threshold_value, 255, cv2.THRESH_BINARY_INV)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_ERODE, np.ones(
        (erosion_kernel_size, erosion_kernel_size)))
    vessel = cv2.bitwise_and(thresh, im)

    return vessel