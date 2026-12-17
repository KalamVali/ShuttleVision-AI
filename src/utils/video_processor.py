
import cv2
from pathlib import Path


class VideoProcessor:

    def __init__(self, video_path):
        self.video_path = Path(video_path)

        if not self.video_path.exists():
            raise FileNotFoundError(self.video_path)

        self.cap = cv2.VideoCapture(str(self.video_path))

        if not self.cap.isOpened():
            self.cap.release()
            raise ValueError("Unable to open video")

    def get_video_info(self):

        fps = self.cap.get(cv2.CAP_PROP_FPS)
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

        return {
            "FPS": fps,
            "Width": width,
            "Height": height,
            "Total Frames": frames,
            "Duration": round(frames / fps, 2) if fps > 0 else 0
        }

    def display_video(self):

        fps = self.cap.get(cv2.CAP_PROP_FPS)
        delay = max(1, round(1000 / fps)) if fps > 0 else 33

        try:
            while self.cap.isOpened():

                success, frame = self.cap.read()

                if not success:
                    break

                cv2.imshow("ShuttleVision AI", frame)

                if cv2.waitKey(delay) & 0xFF == ord("q"):
                    break

        finally:
            self.cap.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":

    project_root = Path(__file__).resolve().parents[2]
    video_path = project_root / "data/raw/sample_match.mp4"

    processor = VideoProcessor(video_path)

    print("\nShuttleVision AI - Video Analysis")
    print("-" * 40)

    for key, value in processor.get_video_info().items():
        print(f"{key}: {value}")

    processor.display_video()
