import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.exposure import rescale_intensity

def single_template_search(im, template, method):
    res = cv2.matchTemplate(im, template, method)
    _, _, min_loc, max_loc = cv2.minMaxLoc(res)
    w, h = template.shape[::-1]

    top_left = min_loc \
        if method in [cv2.TM_SQDIFF, cv2.TM_SQDIFF_NORMED] \
        else max_loc

    bottom_right = (top_left[0] + w, top_left[1] + h)

    return (top_left, bottom_right)

def match_disk(im_original, im_search, method):
    
    # template_disk = np.zeros((163, 163), dtype=np.uint8)
    # cv2.circle(template_disk, (81,81), 80, 255, -1)
    template_disk = np.zeros((167, 167), dtype=np.uint8)
    cv2.circle(template_disk, (84,84), 83, 200, -1)
    
    tl,br = single_template_search(im_search, template_disk, method) 
    imcolor = cv2.cvtColor(im_original, cv2.COLOR_GRAY2RGB)
    cv2.rectangle(imcolor, tl, br, (255,0,0))
    
    plt.imshow(imcolor)
    plt.show()

def grayscale_custom_transformation(img: cv2.Mat, x, y) -> cv2.Mat:
    assert (y > x)

    hist_count, _ = np.histogram(img, 256, (0, 256))

    hist_valorized_counts = np.where(hist_count > 0)
    im_darkest, im_lightest = np.min(
        hist_valorized_counts), np.max(hist_valorized_counts)
    im_range = im_lightest - im_darkest

    im_min = im_darkest + int(im_range*x)
    im_max = im_darkest + int(im_range*y)

    output = rescale_intensity(img, in_range=(
        im_min, im_max), out_range=(0, 255)).astype(np.uint8)
    return output


def filter_circle(image):
    # Step 1: Apply Gaussian Blur to reduce noise and smooth the image
    blurred = cv2.GaussianBlur(image, (9, 9), 0)

    # Step 2: Apply a binary threshold to isolate bright regions
    _, binary_thresh = cv2.threshold(blurred, 100, 255, cv2.THRESH_BINARY)

    # Step 3: Identify the largest bright region (the disk)
    contours, _ = cv2.findContours(binary_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    circular_mask = np.zeros_like(image)

    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        # Calculate the minimum enclosing circle for the largest contour
        (x, y), radius = cv2.minEnclosingCircle(largest_contour)
        center = (int(x), int(y))
        radius = int(radius * 1.2)  # Slightly expand the radius to ensure full coverage

        # Draw the circular mask
        cv2.circle(circular_mask, center, radius, 255, thickness=cv2.FILLED)

    # Step 4: Apply the circular mask to isolate the disk
    circular_disk = cv2.bitwise_and(image, circular_mask)

    # Step 5: Enhance the isolated disk region using CLAHE (Contrast Limited Adaptive Histogram Equalization)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced_circular_disk = clahe.apply(circular_disk)
    
    return enhanced_circular_disk

def detect_optic_disk(im: cv2.Mat, gray_thresh_up, gray_thresh_down):
    filtered = cv2.medianBlur(im, 5)

    # plt.subplot(1, 3, 1), plt.title('Initial'), plt.imshow(im, cmap="gray")

    res = grayscale_custom_transformation(
        filtered, gray_thresh_down, gray_thresh_up)

    
    # plt.subplot(1, 3, 2), plt.title(
    #     'Color rescale'), plt.imshow(res, cmap="gray")

    filtered = filter_circle(res)

    _, thresh = cv2.threshold(
        filtered,  0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel = np.ones((5, 5), np.uint8)
    closing = cv2.morphologyEx(thresh, cv2.MORPH_DILATE, kernel, iterations=5)
    closing = cv2.morphologyEx(closing, cv2.MORPH_CLOSE, kernel, iterations=5)

    plt.figure(figsize=(20,10))
    plt.subplot(1,2,1)
    plt.imshow(filtered)
    plt.subplot(1,2,2)
    match_disk(im, filtered, cv2.TM_CCOEFF)
    # plt.subplot(1, 3, 3), plt.title('Morphing'), plt.imshow(closing, cmap="gray")
    # plt.show()
    
REF_IMG = "images/ref_images"
TEST_IMG = "images/test_images"

im1 = cv2.imread(f"{TEST_IMG}/R075.pgm", cv2.IMREAD_GRAYSCALE)
im2 = cv2.imread(f"{TEST_IMG}/R119.pgm", cv2.IMREAD_GRAYSCALE)
im3 = cv2.imread(f"{TEST_IMG}/R143.pgm", cv2.IMREAD_GRAYSCALE)
im4 = cv2.imread(f"{TEST_IMG}/R159.pgm", cv2.IMREAD_GRAYSCALE)
im5 = cv2.imread(f"{TEST_IMG}/R192.pgm", cv2.IMREAD_GRAYSCALE)
im6 = cv2.imread(f"{TEST_IMG}/R218.pgm", cv2.IMREAD_GRAYSCALE)
    

print(detect_optic_disk(im1, gray_thresh_up= 0.8, gray_thresh_down=0.79))
print(detect_optic_disk(im2, gray_thresh_up= 0.8, gray_thresh_down=0.79))
print(detect_optic_disk(im3, gray_thresh_up= 0.9, gray_thresh_down=0.83))
print(detect_optic_disk(im4, gray_thresh_up= 0.8, gray_thresh_down=0.7))
print(detect_optic_disk(im5, gray_thresh_up= 0.8, gray_thresh_down=0.68))
print(detect_optic_disk(im6, gray_thresh_up=1, gray_thresh_down=0.55))
