from pathlib import Path
import shutil
from huggingface_hub import hf_hub_download

def main():
    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)

    downloaded_path = hf_hub_download(
        repo_id="ogkalu/comic-speech-bubble-detector-yolov8m",
        filename="comic-speech-bubble-detector.pt",
    )

    target_path = models_dir / "bubble_detector.pt"
    shutil.copyfile(downloaded_path, target_path)
    print("Saved weights to:", target_path)
    print("Size (MB):", round(target_path.stat().st_size / 1024 / 1024, 2))

if __name__ == "__main__":
    main()
