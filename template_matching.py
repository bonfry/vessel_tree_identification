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

def find_optical_disk(img, method):
    
    # template_disk = np.zeros((163, 163), dtype=np.uint8)
    # cv2.circle(template_disk, (81,81), 80, 255, -1)
    template_disk = np.zeros((167, 167), dtype=np.uint8)
    cv2.circle(template_disk, (84,84), 83, 200, -1)
    
    tl,br = single_template_search(img, template_disk, method) 
    imcolor = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    cv2.rectangle(imcolor, tl, br, (255,0,0))
    
    plt.figure(figsize=(15,15))
    plt.imshow(imcolor)
    plt.show()
    

REF_IMG = "images/ref_images"
TEST_IMG = "images/test_images"

im1 = cv2.imread(f"{TEST_IMG}/R075.pgm", cv2.IMREAD_GRAYSCALE)
im2 = cv2.imread(f"{TEST_IMG}/R119.pgm", cv2.IMREAD_GRAYSCALE)
im3 = cv2.imread(f"{TEST_IMG}/R143.pgm", cv2.IMREAD_GRAYSCALE)
im4 = cv2.imread(f"{TEST_IMG}/R159.pgm", cv2.IMREAD_GRAYSCALE)
im5 = cv2.imread(f"{TEST_IMG}/R192.pgm", cv2.IMREAD_GRAYSCALE)
im6 = cv2.imread(f"{TEST_IMG}/R218.pgm", cv2.IMREAD_GRAYSCALE)
    

# find_optical_disk(im1, cv2.TM_CCORR)
# find_optical_disk(im2, cv2.TM_CCORR)
# find_optical_disk(im3, cv2.TM_CCORR)
# find_optical_disk(im4, cv2.TM_SQDIFF)
# find_optical_disk(im5, cv2.TM_CCOEFF)
# find_optical_disk(im6, cv2.TM_CCOEFF_NORMED)
    
    