
import cv2
import numpy as np
from pathlib import Path


class ImagePreprocessor:

    def __init__(self, width=512, height=288):

        self.width = width
        self.height = height

    def preprocess_frame(self, frame):

        if frame is None:
            raise ValueError("Invalid input frame")

        # Resize image
        frame = cv2.resize(
            frame, (self.width, self.height)
        )

        # Convert BGR to RGB
        frame = cv2.cvtColor(
            frame, cv2.COLOR_BGR2RGB
        )

        # Normalise pixel values
        frame = frame.astype(np.float32) / 255.0

        # Convert HWC to CHW format
        frame = np.transpose(frame, (2, 0, 1))

        return frame

    def stack_frames(self, frames):

        if len(frames) != 3:
            raise ValueError("Exactly 3 frames required")

        processed_frames = [
            self.preprocess_frame(frame)
            for frame in frames
        ]

        stacked = np.concatenate(
            processed_frames, axis=0
        )

        return stacked


if __name__ == "__main__":

    project_root = Path(__file__).resolve().parents[2]

    frames_dir = project_root / "data/processed/frames"

    frame_paths = sorted(frames_dir.glob("*.jpg"))[:3]

    if len(frame_paths) != 3:
        raise ValueError("Not enough extracted frames")

    frames = [
        cv2.imread(str(path))
        for path in frame_paths
    ]

    preprocessor = ImagePreprocessor()

    processed = preprocessor.preprocess_frame(frames[0])

    stacked = preprocessor.stack_frames(frames)

    batch = np.expand_dims(stacked, axis=0)

    print("ShuttleVision AI - Image Preprocessing")
    print("-" * 40)

    print("Original frame:", frames[0].shape)
    print("Processed frame:", processed.shape)
    print("Stacked frames:", stacked.shape)
    print("Batch shape:", batch.shape)
    print("Minimum pixel value:", batch.min())
    print("Maximum pixel value:", batch.max())
    print("Data type:", batch.dtype)
