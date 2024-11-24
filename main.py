import cv2
import numpy as np
from libs.part_1 import detect_optic_disk, preprocess_image, remove_in_range
from libs.part_2 import extract_vessel_tree
from libs.part_3 import test_vessel

REF_IMG = "images/ref_images"
TEST_IMG = "images/test_images"

im1 = cv2.imread(f"{TEST_IMG}/R075.pgm", cv2.IMREAD_GRAYSCALE)
im2 = cv2.imread(f"{TEST_IMG}/R119.pgm", cv2.IMREAD_GRAYSCALE)
im3 = cv2.imread(f"{TEST_IMG}/R143.pgm", cv2.IMREAD_GRAYSCALE)
im4 = cv2.imread(f"{TEST_IMG}/R159.pgm", cv2.IMREAD_GRAYSCALE)
im5 = cv2.imread(f"{TEST_IMG}/R192.pgm", cv2.IMREAD_GRAYSCALE)
im6 = cv2.imread(f"{TEST_IMG}/R218.pgm", cv2.IMREAD_GRAYSCALE)
imref1 = cv2.imread(f"{REF_IMG}/R074.pgm", cv2.IMREAD_GRAYSCALE)
imref2 = cv2.imread(f"{REF_IMG}/R118.pgm", cv2.IMREAD_GRAYSCALE)
imref3 = cv2.imread(f"{REF_IMG}/R142.pgm", cv2.IMREAD_GRAYSCALE)
imref4 = cv2.imread(f"{REF_IMG}/R158.pgm", cv2.IMREAD_GRAYSCALE)
imref5 = cv2.imread(f"{REF_IMG}/R191.pgm", cv2.IMREAD_GRAYSCALE)
imref6 = cv2.imread(f"{REF_IMG}/R217.pgm", cv2.IMREAD_GRAYSCALE)

# PREPROCESSING STEP
im1 = preprocess_image(im1, kernel_size=3)
im2 = preprocess_image(im2, kernel_size=3)
im3 = preprocess_image(im3, kernel_size=3)
im4 = preprocess_image(im4, kernel_size=3)
im5 = preprocess_image(im5, kernel_size=3)
im6 = preprocess_image(im6, kernel_size=3)

imref1 = preprocess_image(imref1, kernel_size=3)
imref2 = preprocess_image(imref2, kernel_size=3)
imref3 = preprocess_image(imref3, kernel_size=3)
imref4 = preprocess_image(imref4, kernel_size=3)
imref5 = preprocess_image(imref5, kernel_size=3)
imref6 = preprocess_image(imref6, kernel_size=3,
                          clipLimit=3, tileGridSize=(10, 10))

im1_center, im1_radius = detect_optic_disk(im1, cv2.TM_CCORR)
im2_center, im2_radius = detect_optic_disk(
    im2, cv2.TM_CCORR, template_size=180)
im3_center, im3_radius = detect_optic_disk(im3, cv2.TM_CCORR)
im4_center, im4_radius = detect_optic_disk(im4, cv2.TM_SQDIFF)
im5_center, im5_radius = detect_optic_disk(im5, cv2.TM_CCOEFF)
im6_center, im6_radius = detect_optic_disk(im6, cv2.TM_CCOEFF)

imr1_center, imr1_radius = detect_optic_disk(imref1, cv2.TM_CCORR)
imr2_center, imr2_radius = detect_optic_disk(
    imref2, cv2.TM_CCORR, template_size=180)
imr3_center, imr3_radius = detect_optic_disk(imref3, cv2.TM_CCORR,)
imr4_center, imr4_radius = detect_optic_disk(imref4, cv2.TM_SQDIFF)
imr5_center, imr5_radius = detect_optic_disk(
    imref5, cv2.TM_CCOEFF, template_size=170)

imref6_without_darkest_regions = remove_in_range(imref6, 0, 150)
imr6_center, imr6_radius = detect_optic_disk(
    imref6_without_darkest_regions, cv2.TM_CCOEFF)

im1_vt = extract_vessel_tree(im1, im1_center, im1_radius)
im2_vt = extract_vessel_tree(im2, im2_center, im2_radius)
im3_vt = extract_vessel_tree(im3, im3_center, im3_radius)
im4_vt = extract_vessel_tree(im4, im4_center, im4_radius)
im5_vt = extract_vessel_tree(im5, im5_center, im5_radius)
im6_vt = extract_vessel_tree(im6, im6_center, im6_radius)

imr1_vt = extract_vessel_tree(imref1, imr1_center, imr1_radius)
imr2_vt = extract_vessel_tree(imref2, imr2_center, imr2_radius)
imr3_vt = extract_vessel_tree(imref3, imr3_center, imr3_radius)
imr4_vt = extract_vessel_tree(imref4, imr4_center, imr4_radius)
imr5_vt = extract_vessel_tree(imref5, imr5_center, imr5_radius)
imr6_vt = extract_vessel_tree(imref6, imr6_center, imr6_radius)

test_vessels = [im1_vt, im2_vt, im3_vt, im4_vt, im5_vt, im6_vt]
ref_vessels = [imr1_vt, imr2_vt, imr3_vt, imr4_vt, imr5_vt, imr6_vt]

similarity_matrix = np.zeros((6, 6))

for i, im in enumerate(test_vessels):
    similarity_matrix[i] = test_vessel(im, ref_vessels)

print(similarity_matrix)