import json

import cv2
from PIL import Image
from scipy.signal import savgol_filter

from src.pose import pose_annotator, pose_processor
import logging
import numpy as np
from pathlib import Path

dir_name="../video/comparisons"

#initialize logger
logging.basicConfig(level=logging.INFO)

# initializing the pose processor and annotator
processor = pose_processor.PoseProcessor()
annotator = pose_annotator.PoseAnnotator()

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

for file in Path(dir_name).glob("*.mp4"):
    filename = file.name.rstrip(".mp4")

    # Input video
    video_path = f"../video/comparisons/{filename}.mp4"
    captured_video = cv2.VideoCapture(video_path)

    # Output video, getting parameters of original video
    output_path = f"../out/video/annotated_{filename}.mp4"
    fps = captured_video.get(cv2.CAP_PROP_FPS)

    ret, frame = captured_video.read()
    if not ret:
        logging.error("Couldn't read first frame!")
        exit(1)

    frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE) #beacuse of recording on phone, there is a rotation flag of 90 degrees
    height, width = frame.shape[:2]
    captured_video.set(cv2.CAP_PROP_POS_FRAMES, 0)

    # opening the writing to the output
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    logging.info(f"Reading from video {video_path} Outputting to {output_path}, at {fps} fps, {width} width, {height} height")

    if not captured_video.isOpened():
        logging.error("Error when trying to open file")

    frame_count = int(captured_video.get(cv2.CAP_PROP_FRAME_COUNT))

    data = []

    logging.info(f"Processing {filename} with {frame_count} frames")

    #visual
    process_bar = 0
    s = " "*88
    logging.info(f"|{s}|")

    # main loop, reading, processing, annotating and writing each frame, one by one.
    for frame_index in range(frame_count):

        # reading frame
        ret, frame = captured_video.read()
        if not ret:
            break

        frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)


        # converting frame
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


        # processing frame
        pose_result = processor.process_frame(image)

        if pose_result != -1:
            bbox = pose_result[0]["bbox"].cpu().tolist()
            keypoints = pose_result[0]["keypoints"].cpu().tolist()
            labels = pose_result[0]["labels"].cpu().tolist()

            pose_data = {"bbox": bbox, "keypoints": keypoints, "labels": labels}
            data.append(pose_data)
        else:
            data.append([])

        #smoothing
        # Filter out empty frames
        valid_frames = [frame for frame in data if frame and "keypoints" in frame]

        num_frames = len(valid_frames)
        if num_frames == 0:
            raise ValueError("No valid frames found.")

        num_keypoints = len(valid_frames[0]["keypoints"])

        # Convert keypoints to NumPy array: shape (num_frames, num_keypoints, 2)
        keypoints_array = np.array([frame["keypoints"] for frame in valid_frames], dtype=float)

        # Smooth each keypoint over time (axis=0)
        # window_length must be odd and <= num_frames
        window_length = min(9, num_frames if num_frames % 2 == 1 else num_frames - 1)
        polyorder = 2

        smoothed_keypoints = savgol_filter(keypoints_array, window_length=window_length, polyorder=polyorder, axis=0)

        # Write back to frames
        for i, frame in enumerate(valid_frames):
            frame["keypoints"] = smoothed_keypoints[i].tolist()
        #smoothing end

        # annotating frame
        annotated_bgr = annotator.annotate_pose(image, pose_result)


        # writing frame
        rgb_array = np.array(image)  # shape (H, W, 3), dtype=uint8, RGB
        bgr_array = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)

        out.write(annotated_bgr)

        if int(frame_index / frame_count * 100) > process_bar:
            process_bar = int(frame_index / frame_count * 100)
            print("#", end='')

    print("\n")
    # Clean up
    captured_video.release()
    out.release()
    logging.info(f"Annotated video saved to {output_path}")


    # Save to JSON
    with open(f"../jsons/{filename}_pose_smoothed.json", "w") as f:
        json.dump(data, f, indent=2)
