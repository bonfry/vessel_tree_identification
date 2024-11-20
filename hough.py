import numpy as np
import cv2 as cv


def find_optic_disk(im):
    im = cv.medianBlur(im,5)
    cimg = cv.cvtColor(im,cv.COLOR_GRAY2BGR)
    circles = cv.HoughCircles(im,cv.HOUGH_GRADIENT,1,50,
                                param1=50,param2=30,minRadius=30,maxRadius=100)
    
    if circles is None:
        return
    
    circles = np.uint16(np.around(circles))
    for i in circles[0,:]:
        # draw the outer circle
        cv.circle(cimg,(i[0],i[1]),i[2],(0,255,0),2)
        # draw the center of the circle
        cv.circle(cimg,(i[0],i[1]),2,(0,0,255),3)
    cv.imshow('detected circles',cimg)

REF_IMG = "images/ref_images"
TEST_IMG = "images/test_images"

im1 = cv.imread(f"{TEST_IMG}/R075.pgm", cv.IMREAD_GRAYSCALE)
im2 = cv.imread(f"{TEST_IMG}/R119.pgm", cv.IMREAD_GRAYSCALE)
im3 = cv.imread(f"{TEST_IMG}/R143.pgm", cv.IMREAD_GRAYSCALE)
im4 = cv.imread(f"{TEST_IMG}/R159.pgm", cv.IMREAD_GRAYSCALE)
im5 = cv.imread(f"{TEST_IMG}/R192.pgm", cv.IMREAD_GRAYSCALE)
im6 = cv.imread(f"{TEST_IMG}/R218.pgm", cv.IMREAD_GRAYSCALE)

# find_optic_disk(im1)
# find_optic_disk(im2)
find_optic_disk(im3)
# find_optic_disk(im4)
# find_optic_disk(im5)
# find_optic_disk(im6)

cv.waitKey(0)
cv.destroyAllWindows()