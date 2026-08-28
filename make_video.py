import cv2
import os
import glob
import argparse


def _frame_index(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    try:
        return int(stem.split("_")[-1])
    except ValueError:
        return stem


def main():
    parser = argparse.ArgumentParser(description="Create a video from a directory of PNG frames")
    parser.add_argument("--image_folder", required=True, help="Directory containing frame images")
    parser.add_argument("--output_video", required=True, help="Output video path")
    parser.add_argument("--pattern", default="*.png", help="Glob pattern for frame files")
    parser.add_argument("--fps", type=float, default=10.0, help="Output FPS")
    args = parser.parse_args()

    images = glob.glob(os.path.join(args.image_folder, args.pattern))
    images.sort(key=_frame_index)

    if not images:
        raise FileNotFoundError(f"No images matching {args.pattern} found in {args.image_folder}")

    frame = cv2.imread(images[0])
    if frame is None:
        raise ValueError(f"Failed to read first frame: {images[0]}")
    height, width = frame.shape[:2]

    os.makedirs(os.path.dirname(args.output_video) or ".", exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video = cv2.VideoWriter(args.output_video, fourcc, args.fps, (width, height))

    print(f"Creating video {args.output_video} from {len(images)} frames...")
    for image in images:
        frame = cv2.imread(image)
        if frame is None:
            raise ValueError(f"Failed to read frame: {image}")
        video.write(frame)

    video.release()
    print("Video saved successfully!")


if __name__ == "__main__":
    main()
