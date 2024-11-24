import cv2
import numpy as np

def extract_vessel_tree(im, center, radius):
    mask = np.zeros_like(im)
    cv2.circle(mask, center, radius, (255, 255, 255), -1)

    disk = cv2.bitwise_and(mask, im)

    min_x, max_x = center[0] - radius, center[0] + radius
    min_y, max_y = center[1] - radius, center[1] + radius

    disk = disk[min_y:max_y+1, min_x:max_x+1]
    clahe = cv2.createCLAHE(3,(8,8))
    disk = clahe.apply(disk)

    _, thresh = cv2.threshold(
        disk, 180, 255, cv2.THRESH_BINARY_INV)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_ERODE, np.ones((2,2)))
    vessel = cv2.bitwise_and(thresh,disk)
    
    return vessel