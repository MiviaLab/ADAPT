import warnings, logging
warnings.filterwarnings("ignore", category=Warning)
import torch
import cv2, shutil
import os
import pandas as pd
import argparse
from utils.misc import *
from demo_model import MultimodalModel
from typing import Tuple

def save_pred(filename : str, actual_emo : str, actual_gen : str, model : MultimodalModel, i: int, output_path: str) -> None:
    '''
    Runs inference on a given audio-video sample using a multimodal model,
    prints input information and prediction results, and saves them to a CSV file.

    The function performs the following steps:
    - Builds the paths to the input audio and video files based on the provided filename.
    - Displays scenario information, including file paths and ground-truth labels.
    - Computes model predictions (emotion and gender).
    - Prints predicted values to standard output.
    - Appends the results to a CSV file if it already exists, or creates a new one otherwise.

    Args:
        filename (str): base name of the input sample (without extension). It is used to locate 
                        the corresponding `.wav` and `.mp4` files.
        actual_emo (str): ground-truth emotion label associated with the sample.
        actual_gen (str): ground-truth gender label associated with the sample.
        model (MultimodalModel): the multimodal model used to perform inference. 
        i (int): index of the current sample (used for logging and ordering purposes).
        output_path (str): full path to the output CSV file where predictions are stored.

    '''

    # Paths
    root = get_root_path()
    audio_path = os.path.join(root, "demo", "data", "Audio", f"{filename}.wav")
    video_path = os.path.join(root, "demo", "data", "Video", f"{filename}.mp4")
    print(f"\n------------------------------------ Scenario {i} ------------------------------------") 
    print(f"Input audio: {audio_path}") 
    print(f"Input video: {video_path}")

    print(f"\n[Actual values] \n\tGender: {actual_gen} \n\tEmotion: {actual_emo}")

    # Predictions
    pred, frames, bboxes = predict(model, filename)
    gender_pred = pred.get("gender", "None")
    emotion_pred = pred.get("emotion", "None")
    text_gen = f"Gender: {gender_pred}" 
    text_emo = f"Emotion: {emotion_pred}" 
    print(f"\n[Predicted values] \n\t{text_gen} \n\t{text_emo}")

    # Create row
    row = {
        "index": i,
        "filename": filename,
        "actual_gender": actual_gen,
        "actual_emotion": actual_emo,
        "predicted_gender": gender_pred,
        "predicted_emotion": emotion_pred
    }


    df = pd.DataFrame([row])

    # Write or append
    if not os.path.exists(output_path):
        df.to_csv(output_path, index=False)
    else:
        df.to_csv(output_path, mode='a', header=False, index=False)
   

def predict(model: MultimodalModel, filename: str, **kwargs) -> Tuple[dict, list, list]:
    '''
    This function preprocesses the associated audio and video files having "filename" as name.
    Thus, It gets the corresponding predictions.

    Args:
        model (MultimodalModel): the model used for the demonstration.
        filename: the name of the (audio and video) files for which we get the predictions.

    Returns:
        Tuple[dict, list, list]: tuple containing the model prediction for each task, together with the corresponding
        lists of frames and bounding boxes.
    '''
    x_video, x_audio, frames, bboxes = model.preprocessing(filename)
    pred = model(x_video, x_audio)
    return pred, frames, bboxes


def run(model : MultimodalModel, filename_list : list, emo_list : list, gen_list : list) -> None:
    '''
    This function runs the model of interest over the demo data.

    Args:
        config_file (str): name of the file containing configuration info about the demo.
        filename_list (list): list containing the names of the files to process.
        emo_list (list): list containing the actual emotion for each video clip.
        gen_list (list): list containing the actual gender for each video clip.
    '''
    # Output CSV path
    root = get_root_path()
    output_dir = os.path.join(root, "demo", "output")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "predictions.csv")

    for i in range(len(filename_list)):
        filename = filename_list[i]
        actual_emo = emo_list[i]
        actual_gen = gen_list[i]
        save_pred(filename, actual_emo, actual_gen, model, i, output_path)


if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Command-line parsing
    parser = argparse.ArgumentParser()
    parser.add_argument("--conf", type=str, default=None) # optional argument to specify the configuration file
    args = parser.parse_args() # read the command-line arguments

    config_file : str = args.conf

    # Get the names of the input files
    df = pd.read_csv(os.path.join(get_root_path(), "demo", "data", "data.csv"))
    filename_list = df["Filename"].tolist()
    emo_list = df["Emotion"].tolist()
    gen_list = df["Gender"].tolist()

    model = MultimodalModel(config_file, device)

    # Run the demo
    run(model, filename_list, emo_list, gen_list)