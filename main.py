import cv2
import os
import pandas as pd
import libs.preprocessing as prep
from libs import experiments_manager as exp
from libs.extraction_step import extract_vessel_tree, extract_optic_disk
from libs.detection_step import bruteforce_detect_optic_disk
from libs.similarity_step import test_vessel, compute_detections

exp.create_experiment_dir()

TEST_IMG = "images/test_images"
REF_IMG = "images/ref_images"

image_dict = {}


def open_dataset(path, type):
    for i in os.listdir(path):
        if i.endswith('.pgm'):
            image_path = os.path.join(path, i)
            image_dict[i] = {
                'type': type,
                'image': cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            }


def preprocess_dataset(ds):
    for i, img_data in ds.items():
        ds[i]['image'] = prep.preprocess_image(
            img_data['image'],
            kernel_size=3)

    return ds


open_dataset(TEST_IMG, 'test')
open_dataset(REF_IMG, 'reference')

image_dict = preprocess_dataset(image_dict)

for i, img_data in image_dict.items():

    im_center, im_radius = bruteforce_detect_optic_disk(
        img_data['image'],
        methods=[cv2.TM_CCORR, cv2.TM_SQDIFF, cv2.TM_CCOEFF],
        template_sizes=list(range(160, 190, 5)),
        template_intensity=[180, 190, 200])

    im_gray_color = cv2.cvtColor(img_data['image'], cv2.COLOR_GRAY2RGB)
    cv2.circle(im_gray_color, im_center, im_radius, (255, 0, 0))
    cv2.circle(im_gray_color, im_center, im_radius, (255, 0, 0))
    exp.save_image_to_experiment(im_gray_color, i.split('.')[0])
    im_opt_disk = extract_optic_disk(img_data['image'], im_center, im_radius)
    image_dict[i]['vessel_tree'] =  extract_vessel_tree(im_opt_disk)

ref_keys = sorted([k for k, data in image_dict.items() if data['type'] == 'reference'])
test_keys = sorted([k for k, data in image_dict.items() if data['type'] == 'test'])

result_df = pd.DataFrame(
    columns=['\\'] + ref_keys)

ref_detections = [compute_detections(image_dict[k]['vessel_tree']) for k in ref_keys]

for i in test_keys:
    img_detections = compute_detections(image_dict[i]['vessel_tree'])
    res = test_vessel(img_detections, ref_detections)
    result_df.loc[len(result_df)] = [i] + list(res)

exp.save_text_to_experiment(str(result_df), "similarity_matrix.txt")