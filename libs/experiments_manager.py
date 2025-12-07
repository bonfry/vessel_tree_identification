"""
This module manages the results of each experiment performed.

It provides functionality to create a unique directory for each experiment based on the current timestamp
and to save images and text files within that directory.
"""

import os
import cv2
from datetime import datetime

__BASE_EXPERIMENT_PATH__ = "experiments"


def create_experiment_dir():
    """
    Creates a new directory for the current experiment using the current timestamp.
    
    The directory is created inside the base experiment path defined by __BASE_EXPERIMENT_PATH__.
    Sets the global variable __current_experiment_path__ to the newly created directory.
    """
    global __current_experiment_path__
    
    current_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_path = os.path.join(__BASE_EXPERIMENT_PATH__, current_timestamp)
    os.makedirs(experiment_path, exist_ok=True)

    __current_experiment_path__ = experiment_path


def save_image_to_experiment(image: cv2.Mat, path: str):
    """
    Saves an image to the current experiment directory.

    Args:
        image (cv2.Mat): The image to be saved.
        path (str): The relative path (including filename without extension) where the image should be saved.
                    The '.png' extension will be appended automatically.

    Raises:
        Exception: If the experiment directory has not been created yet.
    """
    global __current_experiment_path__

    if not os.path.exists(__current_experiment_path__):
        raise Exception(
            "Experiment directory does not exist. Please create it first.")

    image_path = os.path.join(__current_experiment_path__, path)
    cv2.imwrite(image_path+".png", image)


def save_text_to_experiment(text: str, path: str):
    """
    Saves text content to a file in the current experiment directory.

    Args:
        text (str): The text content to save.
        path (str): The relative path (including filename) where the text file should be saved.

    Raises:
        Exception: If the experiment directory has not been created yet.
    """
    global __current_experiment_path__

    if not os.path.exists(__current_experiment_path__):
        raise Exception(
            "Experiment directory does not exist. Please create it first.")

    text_path = os.path.join(__current_experiment_path__, path)
    with open(text_path, 'w') as f:
        f.write(text)
