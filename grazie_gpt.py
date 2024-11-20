# Complete refined code for isolating and enhancing the disk
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.exposure import rescale_intensity

REF_IMG = "images/ref_images"
TEST_IMG = "images/test_images"

imgs = [
    cv2.imread(f"{TEST_IMG}/R075.pgm", cv2.IMREAD_GRAYSCALE),
    cv2.imread(f"{TEST_IMG}/R119.pgm", cv2.IMREAD_GRAYSCALE),
    cv2.imread(f"{TEST_IMG}/R143.pgm", cv2.IMREAD_GRAYSCALE),
    cv2.imread(f"{TEST_IMG}/R159.pgm", cv2.IMREAD_GRAYSCALE),
    cv2.imread(f"{TEST_IMG}/R192.pgm", cv2.IMREAD_GRAYSCALE),
    cv2.imread(f"{TEST_IMG}/R218.pgm", cv2.IMREAD_GRAYSCALE)
]


def imshow(im, title=None,  vmin=0, vmax=255):
    if title:
        plt.title(title)
    # normalized = cv2.normalize(
    #         im, None, vmin, vmax, cv2.NORM_MINMAX, dtype=cv2.CV_8UC1)
    plt.imshow(im, cmap='gray', vmin=vmin, vmax=vmax)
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


def compute_circularity(contour):
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)

    if area <= 0 or perimeter <= 0:
        return 0
    
    return 4 * np.pi * (area / (perimeter ** 2))


def detect_optic_disk(im: cv2.Mat, gray_thresh_up, gray_thresh_down):
    plt.figure(figsize=(21, 14))
    # imshow(im, 'Initial')
    equalized = cv2.equalizeHist(im)
    # imshow(equalized, 'Equalized')
    # normalized = cv2.normalize(
    #         im, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8UC1)
    # hist_count, _ = np.histogram(im, 256, [0, 256])
    # plt.bar(range(0, 256), hist_count), plt.show()

    filtered = cv2.medianBlur(im, 5)
    # imshow(filtered, 'Filtered')

    # plt.subplot(1, 3, 1), plt.title('Initial'), plt.imshow(im, cmap="gray")

    res = grayscale_custom_transformation(
        filtered, gray_thresh_down, gray_thresh_up)

    # Step 2: Apply a binary threshold to isolate bright regions
    _, binary_thresh = cv2.threshold(res, 0, 255, cv2.THRESH_BINARY)
    # imshow(binary_thresh)
    # Step 3: Identify the largest bright region (the disk)
    contours, _ = cv2.findContours(
        binary_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    circular_mask = np.zeros_like(res)

    if not contours:
        return None

    largest_contour = max(contours, key=cv2.contourArea)
    # Calculate the minimum enclosing circle for the largest contour
    (x, y), radius = cv2.minEnclosingCircle(largest_contour)
    center = (int(x), int(y))
    # Slightly expand the radius to ensure full coverage
    radius = int(radius * 1.2)
    cv2.circle(circular_mask, center, radius, 255, thickness=cv2.FILLED)

    # Step 4: Apply the circular mask to isolate the disk
    circular_disk = cv2.bitwise_and(res, circular_mask)

    # Step 5: Enhance the isolated disk region using CLAHE (Contrast Limited Adaptive Histogram Equalization)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced_circular_disk = clahe.apply(circular_disk)

    _, thresh = cv2.threshold(
        enhanced_circular_disk,  0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    final_contours, _ = cv2.findContours(
        thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not final_contours:
        return

    best_contour = max(final_contours,
                       key=compute_circularity)
    
    (x, y), radius = cv2.minEnclosingCircle(best_contour)
    
    center = (int(x), int(y))
    radius = int(radius)
    return center, radius

def detect_and_show(im, gray_thresh_up, gray_thresh_down):
    res = detect_optic_disk(im, gray_thresh_up, gray_thresh_down)
    image_result = im.copy()

    if res:
        (x, y), radius = res
        image_result = cv2.cvtColor(image_result, cv2.COLOR_GRAY2RGB)
        image_result = cv2.circle(
            image_result, (x, y), radius, (255, 255, 0), 2)

    imshow(image_result)


detect_and_show(imgs[0], gray_thresh_up=0.8, gray_thresh_down=0.79)
detect_and_show(imgs[1], gray_thresh_up=0.8, gray_thresh_down=0.79)
detect_and_show(imgs[2], gray_thresh_up=0.9, gray_thresh_down=0.83)
detect_and_show(imgs[3], gray_thresh_up=0.8, gray_thresh_down=0.7)
detect_and_show(imgs[4], gray_thresh_up=1, gray_thresh_down=0.7)
detect_and_show(imgs[5], gray_thresh_up=1, gray_thresh_down=0.55)
