import os
import cv2
from datetime import datetime

__BASE_EXPERIMENT_PATH__ = "experiments"

def create_experiment_dir():
    global __current_experiment_path__
    
    current_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_path = os.path.join(__BASE_EXPERIMENT_PATH__, current_timestamp)
    os.makedirs(experiment_path, exist_ok=True)

    __current_experiment_path__ = experiment_path

def save_image_to_experiment(image:cv2.Mat, path):
    global __current_experiment_path__
    
    if not os.path.exists(__current_experiment_path__):
        raise Exception("Experiment directory does not exist. Please create it first.")
    
    image_path = os.path.join(__current_experiment_path__, path)
    cv2.imwrite(image_path+".png", image)

def save_text_to_experiment(text:str, path):
    global __current_experiment_path__
    
    if not os.path.exists(__current_experiment_path__):
        raise Exception("Experiment directory does not exist. Please create it first.")
    
    text_path = os.path.join(__current_experiment_path__, path)
    with open(text_path, 'w') as f:
        f.write(text)