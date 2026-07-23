from utils.misc import get_root_path
import os
import pandas as pd
import subprocess
import time

def show_results(output_path: str) -> None:
    '''
    This function reads the predictions from the corresponding CSV file and, for each sample:
    - plays the corresponding video WITH audio
    - prints predictions after the video ends

    Args:
        output_path (str): path to the CSV file where the predictions are stored.
    '''

    # Load predictions
    df = pd.read_csv(output_path)

    root = get_root_path()

    for _, row in df.iterrows():
        index = row["index"]
        filename = row["filename"]
        actual_gen = row["actual_gender"]
        actual_emo = row["actual_emotion"]
        pred_gen = row["predicted_gender"]
        pred_emo = row["predicted_emotion"]

        video_path = os.path.join(root, "demo", "data", "Video", f"{filename}.mp4")

        print("\n" + "="*30)
        print(f" Playing video: {filename}")
        print("="*30)

        video_title = f"Input{index+1}"

        # ▶️ Play video with audio (blocking call)
        try:
            subprocess.run([
                "ffplay",
                "-window_title", video_title, # Set the window title
                "-loglevel", "quiet",
                "-x", "640",        # Imposta la larghezza a 640 pixel
                "-y", "640",        # Imposta l'altezza a 360 pixel
                "-autoexit",
                video_path
            ])
        except FileNotFoundError:
            print("⚠️ ffplay not found. Trying VLC...")

            subprocess.run([
                "vlc",
                "--play-and-exit",
                video_path
            ])

        # Show predictions AFTER video
        print(f"[Actual values] \n\tGender: {actual_gen} \n\tEmotion: {actual_emo}")

        time.sleep(1)
        print("\nGetting predictions...")
        time.sleep(2)

        print(f"\n[Predicted values] \n\tGender: {pred_gen} \n\tEmotion: {pred_emo}")

        time.sleep(3)


if __name__ == "__main__":
    root = get_root_path()
    output_path = os.path.join(root, "demo", "output", "predictions.csv")
    show_results(output_path)