import cv2
import numpy as np
import libs.preprocessing as prep
from libs import experiments_manager as exp
from libs.similarity_step import test_vessel, compute_detections
from libs.detection_step import detect_optic_disk
from libs.extraction_step import extract_vessel_tree, extract_optic_disk

def load_img(path:str, cv2_flags: int) -> cv2.typing.MatLike:
    im = cv2.imread(path, cv2_flags)

    if im is None:
        raise Exception("img not found")

    return im


exp.create_experiment_dir()

REF_IMG = "images/ref_images"
TEST_IMG = "images/test_images"

im1 = load_img(f"{TEST_IMG}/R075.pgm", cv2.IMREAD_GRAYSCALE)
im2 = load_img(f"{TEST_IMG}/R119.pgm", cv2.IMREAD_GRAYSCALE)
im3 = load_img(f"{TEST_IMG}/R143.pgm", cv2.IMREAD_GRAYSCALE)
im4 = load_img(f"{TEST_IMG}/R159.pgm", cv2.IMREAD_GRAYSCALE)
im5 = load_img(f"{TEST_IMG}/R192.pgm", cv2.IMREAD_GRAYSCALE)
im6 = load_img(f"{TEST_IMG}/R218.pgm", cv2.IMREAD_GRAYSCALE)
imref1 = load_img(f"{REF_IMG}/R074.pgm", cv2.IMREAD_GRAYSCALE)
imref2 = load_img(f"{REF_IMG}/R118.pgm", cv2.IMREAD_GRAYSCALE)
imref3 = load_img(f"{REF_IMG}/R142.pgm", cv2.IMREAD_GRAYSCALE)
imref4 = load_img(f"{REF_IMG}/R158.pgm", cv2.IMREAD_GRAYSCALE)
imref5 = load_img(f"{REF_IMG}/R191.pgm", cv2.IMREAD_GRAYSCALE)
imref6 = load_img(f"{REF_IMG}/R217.pgm", cv2.IMREAD_GRAYSCALE)

# PREPROCESSING STEP
im1 = prep.preprocess_image(im1, kernel_size=3)
im2 = prep.preprocess_image(im2, kernel_size=3)
im3 = prep.preprocess_image(im3, kernel_size=3)
im4 = prep.preprocess_image(im4, kernel_size=3)
im5 = prep.preprocess_image(im5, kernel_size=3)
im6 = prep.preprocess_image(im6, kernel_size=3)

imref1 = prep.preprocess_image(imref1, kernel_size=3)
imref2 = prep.preprocess_image(imref2, kernel_size=3)
imref3 = prep.preprocess_image(imref3, kernel_size=3)
imref4 = prep.preprocess_image(imref4, kernel_size=3)
imref5 = prep.preprocess_image(imref5, kernel_size=3)
imref6 = prep.preprocess_image(imref6, kernel_size=3,
                               clip_limit=3, tile_grid_size=(10, 10))

im1_center, im1_radius,_ = detect_optic_disk(im1, cv2.TM_CCORR)
im2_center, im2_radius,_ = detect_optic_disk(
    im2, cv2.TM_CCORR, template_size=180)
im3_center, im3_radius,_ = detect_optic_disk(im3, cv2.TM_CCORR)
im4_center, im4_radius,_ = detect_optic_disk(im4, cv2.TM_SQDIFF)
im5_center, im5_radius,_ = detect_optic_disk(im5, cv2.TM_CCOEFF)
im6_center, im6_radius,_ = detect_optic_disk(im6, cv2.TM_CCOEFF)

imr1_center, imr1_radius,_ = detect_optic_disk(imref1, cv2.TM_CCORR)
imr2_center, imr2_radius,_ = detect_optic_disk(
    imref2, cv2.TM_CCORR, template_size=180)
imr3_center, imr3_radius, _ = detect_optic_disk(imref3, cv2.TM_CCORR,)
imr4_center, imr4_radius, _ = detect_optic_disk(imref4, cv2.TM_SQDIFF)
imr5_center, imr5_radius, _ = detect_optic_disk(
    imref5, cv2.TM_CCOEFF, template_size=170)

imref6_without_darkest_regions = prep.remove_intensity_out_from_range(imref6, 0, 150)
imr6_center, imr6_radius,_ = detect_optic_disk(
    imref6_without_darkest_regions, cv2.TM_CCOEFF)

im1_opt_disk = extract_optic_disk(im1, im1_center, im1_radius)
im2_opt_disk = extract_optic_disk(im2, im2_center, im2_radius)
im3_opt_disk = extract_optic_disk(im3, im3_center, im3_radius)
im4_opt_disk = extract_optic_disk(im4, im4_center, im4_radius)
im5_opt_disk = extract_optic_disk(im5, im5_center, im5_radius)
im6_opt_disk = extract_optic_disk(im6, im6_center, im6_radius)

imr1_opt_disk = extract_optic_disk(imref1, imr1_center, imr1_radius)
imr2_opt_disk = extract_optic_disk(imref2, imr2_center, imr2_radius)
imr3_opt_disk = extract_optic_disk(imref3, imr3_center, imr3_radius)
imr4_opt_disk = extract_optic_disk(imref4, imr4_center, imr4_radius)
imr5_opt_disk = extract_optic_disk(imref5, imr5_center, imr5_radius)
imr6_opt_disk = extract_optic_disk(imref6, imr6_center, imr6_radius)

im1_vt = extract_vessel_tree(im1_opt_disk)
im2_vt = extract_vessel_tree(im2_opt_disk)
im3_vt = extract_vessel_tree(im3_opt_disk)
im4_vt = extract_vessel_tree(im4_opt_disk)
im5_vt = extract_vessel_tree(im5_opt_disk)
im6_vt = extract_vessel_tree(im6_opt_disk)

imr1_vt = extract_vessel_tree(imr1_opt_disk)
imr2_vt = extract_vessel_tree(imr2_opt_disk)
imr3_vt = extract_vessel_tree(imr3_opt_disk)
imr4_vt = extract_vessel_tree(imr4_opt_disk)
imr5_vt = extract_vessel_tree(imr5_opt_disk)
imr6_vt = extract_vessel_tree(imr6_opt_disk)

test_vessels = [im1_vt, im2_vt, im3_vt, im4_vt, im5_vt, im6_vt]
test_detections = [compute_detections(i) for i in test_vessels]

ref_vessels = [imr1_vt, imr2_vt, imr3_vt, imr4_vt, imr5_vt, imr6_vt]
ref_detections = [compute_detections(i) for i in ref_vessels]

similarity_matrix = np.zeros((6, 6))

for i, det in enumerate(test_detections):
    similarity_matrix[i] = test_vessel(det, ref_detections)

exp.save_text_to_experiment(str(similarity_matrix), "similarity_matrix.txt")