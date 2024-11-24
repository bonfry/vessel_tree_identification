import cv2
import numpy as np
import matplotlib.pyplot as plt

def preprocess_image(im, kernel_size=7, clipLimit=2.0, tileGridSize=(8, 8)):
    clahe = cv2.createCLAHE(clipLimit,tileGridSize)
    hist_equalized = clahe.apply(im)
    blurred = cv2.GaussianBlur(hist_equalized, 
                               (kernel_size, kernel_size),
                               0)
    
    return blurred

def remove_in_range(im, low, high):
    mask = cv2.inRange(im, low, high)
    mask = cv2.bitwise_not(mask)
    res = cv2.bitwise_and(im, mask)
    
    return res

def single_template_search(im, template, method):
    res = cv2.matchTemplate(im, template, method)
    _, _, min_loc, max_loc = cv2.minMaxLoc(res)
    w, h = template.shape[::-1]

    top_left = min_loc \
        if method in [cv2.TM_SQDIFF, cv2.TM_SQDIFF_NORMED] \
        else max_loc

    bottom_right = (top_left[0] + w, top_left[1] + h)

    return (top_left, bottom_right)

def detect_optic_disk(im, method, template_size=167, template_color=200):
    radius = int(template_size/2)
    
    if template_size %2 == 0:
        radius -= 1
        
    template_disk = np.zeros((template_size, template_size), dtype=np.uint8)
    cv2.circle(template_disk, (radius+1, radius+1), radius, template_color, -1)

    tl, br = single_template_search(im, template_disk, method)
    imcolor = cv2.cvtColor(im, cv2.COLOR_GRAY2RGB)

    center = (int((tl[0] + br[0])/2), int((tl[1] + br[1])/2))
    radius = np.abs(tl[0] - center[0])

    cv2.rectangle(imcolor, tl, br, (255, 0, 0))
    cv2.circle(imcolor, center, radius, (0, 255, 0))

    plt.figure(figsize=(15, 15))
    plt.imshow(imcolor)
    plt.show()

    return center, radius
