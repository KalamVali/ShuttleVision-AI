
import torch
import cv2
from pathlib import Path
from preprocessor import ImagePreprocessor


def get_device():

    return torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )


if __name__ == "__main__":

    device = get_device()

    project_root = Path(__file__).resolve().parents[2]

    frames_dir = project_root / "data/processed/frames"

    frame_paths = sorted(frames_dir.glob("*.jpg"))[:3]

    frames = [
        cv2.imread(str(path))
        for path in frame_paths
    ]

    preprocessor = ImagePreprocessor()

    stacked = preprocessor.stack_frames(frames)

    # Convert NumPy array into PyTorch tensor
    tensor = torch.from_numpy(stacked)

    # Add batch dimension
    tensor = tensor.unsqueeze(0)

    # Move tensor to selected device
    tensor = tensor.to(device)

    print("ShuttleVision AI - PyTorch Setup")
    print("-" * 40)

    print("PyTorch version:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    print("Device:", device)
    print("Tensor shape:", tensor.shape)
    print("Tensor data type:", tensor.dtype)
    print("Minimum value:", tensor.min().item())
    print("Maximum value:", tensor.max().item())
    print("Tensor device:", tensor.device)
