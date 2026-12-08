import argparse
import io
import os
from pathlib import Path

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

from PIL import Image
from safetensors import SafetensorError

from .model import DEFAULT_WEIGHTS, enhance, load_solver, torch

SUPPORTED_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def image_jobs(source: Path, destination: Path):
    if source.is_file():
        if destination.suffix.lower() != ".png":
            raise ValueError("Single-image output must use a .png filename.")
        return [(source, destination)]
    if not source.is_dir():
        raise ValueError("The input image or directory was not found.")
    if source.resolve() == destination.resolve():
        raise ValueError("Choose a separate directory for batch output.")
    images = sorted(path for path in source.iterdir() if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES)
    if not images:
        raise ValueError("The input directory contains no supported images.")
    return [(path, destination / f"{index:06d}.png") for index, path in enumerate(images, 1)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Enhance an image or a directory locally.")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--backend-dir", type=Path, default=os.getenv("DARKIR_ROOT"), help="Directory containing archs/DarkIR.py")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.backend_dir is None:
        parser.error("Set --backend-dir or DARKIR_ROOT to a compatible backend directory.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this Python environment.")
    try:
        jobs = image_jobs(args.input, args.output)
    except ValueError as error:
        parser.error(str(error))
    except OSError:
        parser.error("Could not enumerate input images.")
    if any(path.exists() or path.is_symlink() for _, path in jobs):
        parser.error("At least one output already exists. Use a new destination.")

    torch.set_num_threads(1)
    device = torch.device(args.device)
    try:
        network = load_solver(args.backend_dir, args.weights, device)
    except (OSError, RuntimeError, ValueError, ImportError, SafetensorError):
        parser.exit(1, "Could not load the compatible DarkIR backend and weights.\n")
    for index, (source, destination) in enumerate(jobs, 1):
        try:
            with Image.open(source) as image:
                result = enhance(network, image, device)
            output = io.BytesIO()
            result.save(output, format="PNG")
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("xb") as file:
                file.write(output.getbuffer())
        except (Image.DecompressionBombError, OSError, RuntimeError, ValueError):
            parser.exit(1, f"Could not process item {index} of {len(jobs)}.\n")
    print(f"Enhanced {len(jobs)} image(s).")


if __name__ == "__main__":
    main()
