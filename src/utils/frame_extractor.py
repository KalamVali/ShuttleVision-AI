
import cv2
from pathlib import Path
from tqdm import tqdm


class FrameExtractor:

    def __init__(self, video_path, output_dir):

        self.video_path = Path(video_path)
        self.output_dir = Path(output_dir)

        self.output_dir.mkdir(parents=True, exist_ok=True)

    def extract_frames(self):

        cap = cv2.VideoCapture(str(self.video_path))

        if not cap.isOpened():
            cap.release()
            raise ValueError("Unable to open video")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_count = 0

        try:
            with tqdm(total=total_frames,
                      desc="Extracting frames") as progress:

                while True:

                    success, frame = cap.read()

                    if not success:
                        break

                    filename = self.output_dir / (
                        f"frame_{frame_count:06d}.jpg"
                    )

                    if not cv2.imwrite(str(filename), frame):
                        raise IOError(f"Failed to save {filename}")

                    frame_count += 1
                    progress.update(1)

        finally:
            cap.release()

        print(f"\nSuccessfully extracted {frame_count} frames")
        print(f"Frames saved to: {self.output_dir}")


if __name__ == "__main__":

    project_root = Path(__file__).resolve().parents[2]

    video_path = project_root / "data/raw/sample_match.mp4"

    output_dir = project_root / "data/processed/frames"

    extractor = FrameExtractor(video_path, output_dir)

    extractor.extract_frames()
