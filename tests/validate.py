"""Check the inference CLI and run the paper's paired and unpaired protocols."""

import argparse
import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, PngImagePlugin

ROOT = Path(__file__).resolve().parents[1]
IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
UNPAIRED_COUNTS = {"DICM": 44, "LIME": 10, "MEF": 79, "NPE": 75, "VV": 24}
PAIRED_FIELDS = [f"{kind}_{metric}" for kind in ("input", "output") for metric in ("psnr_db", "ssim", "lpips")]
PAIRED_PREVIEWS = {"LOL-v1": (2, 4, 10), "LOL-v2-real": (12, 41, 73), "LSRW-Huawei": (1,), "LSRW-Nikon": (1,)}


def run_cli(backend, source, output, *options, device="cpu"):
    env = {**os.environ, "MKL_THREADING_LAYER": "SEQUENTIAL", "OMP_NUM_THREADS": "1"}
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    return subprocess.run(
        [sys.executable, "-B", "-m", "inference", str(source), str(output),
         "--backend-dir", str(backend), "--device", device, *map(str, options)],
        cwd=ROOT, env=env, text=True, capture_output=True, timeout=1800,
    )


def require_success(result):
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or "Inference failed.")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="ascii")


def compare_sheet(rows, destination, tile=(280, 174)):
    width, height = tile
    headers = ["Input", "Enhanced", "Reference"][:len(rows[0][1])]
    canvas = Image.new("RGB", (width * len(headers), 32 + len(rows) * (height + 26)), "white")
    draw = ImageDraw.Draw(canvas)
    for column, header in enumerate(headers):
        draw.text((column * width + 10, 10), header, fill="#162e43")
    for row, (label, images) in enumerate(rows):
        top = 32 + row * (height + 26)
        draw.text((10, top + 4), label, fill="#162e43")
        for column, source in enumerate(images):
            image = source.copy().convert("RGB")
            image.thumbnail((width - 10, height), Image.Resampling.LANCZOS)
            canvas.paste(image, (column * width + (width - image.width) // 2, top + 21))
    canvas.save(destination, optimize=True)


def create_fixtures(folder):
    folder.mkdir()
    grid_y, grid_x = np.mgrid[:197, :293]
    grad = (0.4 + 0.6 * grid_x / grid_x.max()) * (0.65 + 0.35 * grid_y / grid_y.max())
    gradient = Image.fromarray((grad[..., None] * np.array([41, 66, 92])).astype(np.uint8))
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("QA marker", "Synthetic fixture metadata")
    gradient.save(folder / "01-gradient.png", pnginfo=metadata)

    scene = Image.new("RGB", (321, 217), (18, 24, 35))
    draw = ImageDraw.Draw(scene)
    draw.rectangle((18, 31, 303, 186), fill=(30, 27, 33), outline=(45, 48, 62), width=3)
    draw.ellipse((42, 55, 142, 155), fill=(25, 39, 67))
    draw.rounded_rectangle((121, 87, 209, 158), 14, fill=(49, 30, 24))
    draw.polygon(((184, 47), (279, 98), (240, 176)), fill=(63, 60, 32))
    scene.save(folder / "02-color-shapes.png")

    rng = np.random.default_rng(56)
    noisy_pixels = np.asarray(scene).astype(np.int16) + rng.integers(-9, 10, (217, 321, 3))
    Image.fromarray(noisy_pixels.clip(0, 255).astype(np.uint8)).save(folder / "03-shadow-noise.png")
    Image.new("RGB", (31, 19), (0, 0, 0)).save(folder / "04-black.png")
    Image.new("RGB", (2, 3), (12, 17, 23)).save(folder / "05-tiny.png")
    exif = Image.Exif()
    exif[274] = 6
    scene.save(folder / "06-rotated.jpg", exif=exif)
    Image.fromarray((grad * 72).astype(np.uint8)).save(folder / "07-grayscale.tiff")
    Image.new("RGBA", (85, 67), (39, 8, 25, 100)).save(folder / "08-alpha.png")


def synthetic(args):
    args.output.mkdir()
    inputs = args.output / "inputs"
    outputs = args.output / "outputs"
    create_fixtures(inputs)
    cases = []

    def check(name, condition):
        if not condition:
            raise AssertionError(name)
        cases.append({"case": name, "status": "pass"})

    run = run_cli(args.backend, inputs, outputs)
    require_success(run)
    sources = sorted(inputs.iterdir())
    results = sorted(outputs.iterdir())
    check("batch numbering and count", [p.name for p in results] == [f"{i:06d}.png" for i in range(1, 9)])
    rows = []
    examples = []
    for index, (src, dst) in enumerate(zip(sources, results, strict=True), 1):
        with Image.open(src) as raw, Image.open(dst) as result:
            expected = raw.convert("RGB")
            same_size = result.size == expected.size
            clean = not result.info and not result.getexif()
            check(f"fixture {index:02d}: RGB, decoded size and clean metadata", same_size and clean and result.mode == "RGB")
            rows.append({"input": src.name, "output": dst.name, "width": result.width, "height": result.height,
                         "input_sha256": digest(src), "output_sha256": digest(dst)})
            if index in (1, 2, 3):
                examples.append((src.stem[3:].replace("-", " ").title(), (expected.copy(), result.copy())))
    check("directory batch output summary", "Enhanced 8 image(s)." in run.stdout)
    with tempfile.TemporaryDirectory(dir=args.output) as folder:
        scratch = Path(folder)
        single = scratch / "single.png"
        require_success(run_cli(args.backend, sources[0], single))
        check("single and batch are byte-identical", single.read_bytes() == results[0].read_bytes())
        rerun = run_cli(args.backend, sources[0], single)
        check("existing file protected", rerun.returncode != 0 and single.read_bytes() == results[0].read_bytes())
        empty = scratch / "empty"
        empty.mkdir()
        corrupt = scratch / "invalid.png"
        corrupt.write_bytes(b"invalid image fixture")
        requested = scratch / "rejected.png"
        check("empty folder rejected", run_cli(args.backend, empty, scratch / "empty-output").returncode != 0)
        check("wrong output extension rejected", run_cli(args.backend, sources[0], scratch / "invalid.jpg").returncode != 0)
        check("invalid image rejected", run_cli(args.backend, corrupt, requested).returncode != 0 and not requested.exists())
        check("missing weights rejected", run_cli(args.backend, sources[0], requested, "--weights", scratch / "missing.safetensors").returncode != 0 and not requested.exists())
        check("missing backend rejected", run_cli(scratch / "missing-backend", sources[0], requested).returncode != 0 and not requested.exists())
        check("same input and output directory rejected", run_cli(args.backend, inputs, inputs).returncode != 0)
    compare_sheet(examples, args.output / "examples.png")
    save_json(args.output / "report.json", {"device": "cpu", "checks": cases, "fixtures": rows})
    print(f"{len(cases)} checks passed across {len(rows)} fixtures.")


def image_paths(folder):
    return sorted(path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)


def pairs(inputs, references, expected, *, split):
    input_files = image_paths(inputs)
    reference_files = image_paths(references)
    source_ids = [path.stem.removeprefix("low") for path in input_files]
    targets = {path.stem.removeprefix("normal"): path for path in reference_files}
    if len(input_files) != expected or len(reference_files) != expected or len(targets) != expected or set(source_ids) != targets.keys():
        raise ValueError(f"{split}: expected {expected} one-to-one image pairs with matching IDs.")
    return [(path, targets[sample]) for path, sample in zip(input_files, source_ids, strict=True)]


def paired_groups(args):
    collections = {}
    if args.lolv1 and args.lolv2:
        collections["LOL combined"] = [
            ("LOL-v1", args.lolv1 / "Input", args.lolv1 / "GT", 15),
            ("LOL-v2-real", args.lolv2 / "Input", args.lolv2 / "GT", 100),
        ]
    if args.lsrw:
        collections["LSRW combined"] = [
            ("LSRW-Huawei", args.lsrw / "Huawei/low", args.lsrw / "Huawei/high", 30),
            ("LSRW-Nikon", args.lsrw / "Nikon/low", args.lsrw / "Nikon/high", 20),
        ]
    return collections


def benchmark(args):
    import lpips
    import torch
    from torch.nn import functional as F

    groups = paired_groups(args)
    matched_sets = {
        split: pairs(inputs, targets, count, split=split)
        for group in groups.values() for split, inputs, targets, count in group
    }
    if not (args.torch_hub / "checkpoints" / "alexnet-owt-7be5be79.pth").is_file():
        raise ValueError("The local AlexNet weight file is required.")
    torch.set_num_threads(1)
    torch.hub.set_dir(str(args.torch_hub))
    network = load_evaluation_solver(args)
    perceptual = lpips.LPIPS(net="alex", verbose=False).to(args.device).eval()
    coordinates = torch.arange(11, dtype=torch.float32, device=args.device) - 5
    gaussian = torch.exp(-0.5 * (coordinates / 1.5).square())
    gaussian /= gaussian.sum()
    kernel = (gaussian[:, None] * gaussian[None, :]).expand(3, 1, 11, 11).contiguous()

    def filter_image(image):
        return F.conv2d(image, kernel, padding=5, groups=3)

    @torch.inference_mode()
    def metrics(image, reference):
        mse = (image - reference).square().mean().clamp_min(1e-8)
        mu_x, mu_y = filter_image(image), filter_image(reference)
        var_x = filter_image(image.square()) - mu_x.square()
        var_y = filter_image(reference.square()) - mu_y.square()
        cov = filter_image(image * reference) - mu_x * mu_y
        numerator = (2 * mu_x * mu_y + 0.0001) * (2 * cov + 0.0009)
        denominator = (mu_x.square() + mu_y.square() + 0.0001) * (var_x + var_y + 0.0009)
        return {"psnr_db": float(-10 * mse.log10()), "ssim": float((numerator / denominator.clamp_min(1e-8)).mean()),
                "lpips": float(perceptual(linear_to_srgb(srgb_to_linear(image)) * 2 - 1,
                                          reference * 2 - 1).reshape(-1)[0])}

    args.output.mkdir()
    rows, summaries, previews = [], {}, []
    with torch.inference_mode():
        for split, _, _, count in (spec for collection in groups.values() for spec in collection):
            matched = matched_sets[split]
            start = time.perf_counter()
            split_results = []
            for index, (input_file, reference_file) in enumerate(matched, 1):
                with Image.open(input_file) as low, Image.open(reference_file) as reference:
                    if low.size != reference.size:
                        raise ValueError(f"Mismatched dimensions in {split} item {index}.")
                    source = srgb_to_linear(image_tensor(low, args.device))
                    target = linear_to_srgb(srgb_to_linear(image_tensor(reference, args.device)))
                    prediction = paper_prediction(network, source)
                    separate = {
                        f"{kind}_{key}": val
                        for kind, image in (("input", linear_to_srgb(source)), ("output", prediction))
                        for key, val in metrics(image, target).items()
                    }
                    pixels = prediction[0].permute(1, 2, 0).cpu().numpy()
                    row = {"split": split, "sample": input_file.stem.removeprefix("low"), "width": low.width, "height": low.height,
                           "input_sha256": digest(input_file), "reference_sha256": digest(reference_file),
                           "output_sha256": hashlib.sha256(pixels.astype("<f4", copy=False).tobytes()).hexdigest(), **separate}
                    split_results.append(row)
                    if args.preview and index in PAIRED_PREVIEWS[split]:
                        preview = Image.fromarray(np.rint(pixels * 255).astype(np.uint8))
                        previews.append((f"{split} / {row['sample']}", (low.copy(), preview, reference.copy())))
            elapsed = time.perf_counter() - start
            print(f"{split}: {count} float predictions scored in {elapsed:.1f} s.", flush=True)
            rows.extend(split_results)
            summaries[split] = summarize(split_results, elapsed, PAIRED_FIELDS)
    for collection, specs in groups.items():
        names = {spec[0] for spec in specs}
        seconds = sum(summaries[name]["evaluation_seconds"] for name in names)
        summaries[collection] = summarize([row for row in rows if row["split"] in names], seconds, PAIRED_FIELDS)
    if args.preview and previews:
        compare_sheet(previews, args.preview)
    write_benchmark(args, rows, summaries, domain="Unaligned float32 sRGB before rounding", lpips_backbone="alex")


def load_evaluation_solver(args):
    sys.path.insert(0, str(ROOT))
    try:
        from inference.model import DEFAULT_WEIGHTS, load_solver
    finally:
        sys.path.pop(0)
    return load_solver(args.backend, DEFAULT_WEIGHTS, args.device)


def image_tensor(image, device):
    import torch

    return (torch.from_numpy(np.array(image.convert("RGB"), dtype=np.uint8))
            .permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32) / 255)


def srgb_to_linear(image):
    import torch

    image = image.clamp(0, 1)
    return torch.where(image <= 0.04045, image / 12.92, ((image + 0.055) / 1.055).pow(2.4))


def linear_to_srgb(image):
    import torch

    image = image.clamp(0, 1)
    return torch.where(image <= 0.0031308, 12.92 * image, 1.055 * image.pow(1 / 2.4) - 0.055)


def paper_prediction(network, linear, *, pad_before_scaling=False):
    from torch.nn import functional as F

    height, width = linear.shape[-2:]
    if pad_before_scaling:
        pad_h, pad_w = (-height) % 8, (-width) % 8
        if pad_h or pad_w:
            linear = F.pad(linear, (0, pad_w, 0, pad_h))
    image = linear_to_srgb(linear).clamp(0, 1)
    mean = image.mean().clamp_min(1e-8)
    scaled = (image * ((30 / 255) / mean).clamp_min(1.0)).clamp(0, 1)
    restored = network(scaled).clamp(0, 1)
    return linear_to_srgb(srgb_to_linear(restored)[:, :, :height, :width]).clamp(0, 1)


def encode_for_unpaired(prediction, suffix):
    """Reopen the encoded output used by the paper's no-reference metrics."""
    pixels = prediction[0].permute(1, 2, 0).cpu().numpy()
    image = Image.fromarray(np.rint(pixels * 255).astype(np.uint8))
    format_name = Image.registered_extensions()[suffix.lower()]
    options = {"quality": 95} if format_name == "JPEG" else {}
    output = io.BytesIO()
    image.save(output, format=format_name, **options)
    checksum = hashlib.sha256(output.getbuffer()).hexdigest()
    output.seek(0)
    with Image.open(output) as decoded:
        return decoded.convert("RGB"), checksum


def noise_level(image):
    """Chen patch-covariance noise estimate, reported on the 0-255 scale."""
    pixels = np.asarray(image.convert("RGB"), dtype=np.float64) / 255.0
    windows = np.lib.stride_tricks.sliding_window_view(pixels, (8, 8), axis=(0, 1))[::3, ::3]
    patches = np.ascontiguousarray(windows.transpose(2, 3, 4, 0, 1)).reshape(3 * 8 * 8, -1)
    patches -= patches.mean(axis=1, keepdims=True)
    eigenvalues = np.linalg.eigvalsh(patches @ patches.T / patches.shape[1])
    for stop in range(len(eigenvalues) - 1, 0, -1):
        lower = eigenvalues[:stop]
        mean = lower.mean()
        if np.count_nonzero(lower > mean) == np.count_nonzero(lower < mean):
            return float(np.sqrt(max(0.0, mean)) * 255.0)
    raise ValueError("Noise level could not be estimated.")


def unpaired_benchmark(args):
    import pyiqa
    import torch

    datasets = {name: image_paths(args.unpaired_root / name) for name in UNPAIRED_COUNTS}
    for name, expected in UNPAIRED_COUNTS.items():
        if len(datasets[name]) != expected:
            raise ValueError(f"{name}: expected {expected} images, found {len(datasets[name])}.")
    files = {"ilniqe": "ILNIQE_templateModel.mat", "brisque": "brisque_svm_weights.pth"}
    if any(not (args.iqa_models / filename).is_file() for filename in files.values()):
        raise ValueError("The local ILNIQE and BRISQUE model files are required.")
    torch.set_num_threads(1)
    network = load_evaluation_solver(args)
    metrics = {
        name: pyiqa.create_metric(name, device=args.device, pretrained_model_path=str(args.iqa_models / filename))
        for name, filename in files.items()
    }
    fields = ("ilniqe", "brisque", "nl")
    args.output.mkdir()
    rows, summaries = [], {}
    with torch.inference_mode():
        for split, inputs in datasets.items():
            start = time.perf_counter()
            split_rows = []
            for index, source in enumerate(inputs, 1):
                with Image.open(source) as low:
                    prediction = paper_prediction(network, srgb_to_linear(image_tensor(low, args.device)), pad_before_scaling=True)
                image, checksum = encode_for_unpaired(prediction, source.suffix)
                value = image_tensor(image, args.device)
                scores = {name: float(metric(value).item()) for name, metric in metrics.items()}
                scores["nl"] = noise_level(image)
                if not all(np.isfinite(score) for score in scores.values()):
                    raise ValueError(f"{split}: non-finite metric for item {index}.")
                split_rows.append({"split": split, "sample": f"{index:06d}", "width": image.width, "height": image.height,
                                   "input_sha256": digest(source), "output_sha256": checksum, **scores})
                if index % 20 == 0:
                    print(f"{split}: {index}/{len(inputs)} scored.", flush=True)
            elapsed = time.perf_counter() - start
            print(f"{split}: {len(inputs)} encoded predictions scored in {elapsed:.1f} s.", flush=True)
            rows.extend(split_rows)
            summaries[split] = summarize(split_rows, elapsed, fields)
    summaries["Unpaired combined"] = summarize(rows, sum(entry["evaluation_seconds"] for entry in summaries.values()), fields)
    write_benchmark(args, rows, summaries, domain="8-bit sRGB, original file format (JPEG quality 95)",
                    iqa="PyIQA", nl="Chen, 8x8 patches, stride 3, 0-255 scale")


def write_benchmark(args, rows, summaries, **settings):
    with (args.output / "per_image.csv").open("w", encoding="ascii", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save_json(args.output / "summary.json", {"device": args.device, **settings, "splits": summaries})
    print(json.dumps(summaries, indent=2, allow_nan=False))


def summarize(rows, seconds, keys):
    return {"images": len(rows), "evaluation_seconds": seconds, **{key: sum(row[key] for row in rows) / len(rows) for key in keys}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    fixture = sub.add_parser("synthetic")
    real = sub.add_parser("benchmark")
    unpaired = sub.add_parser("unpaired")
    for mode in (fixture, real, unpaired):
        mode.add_argument("--backend", type=Path, required=True)
        mode.add_argument("--output", type=Path, required=True)
    for mode in (real, unpaired):
        mode.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    fixture.set_defaults(run=synthetic)
    real.add_argument("--lolv1", type=Path)
    real.add_argument("--lolv2", type=Path)
    real.add_argument("--lsrw", type=Path, help="LSRW Eval directory containing Huawei and Nikon")
    real.add_argument("--torch-hub", type=Path, required=True)
    real.add_argument("--preview", type=Path)
    real.set_defaults(run=benchmark)
    unpaired.add_argument("--unpaired-root", type=Path, required=True)
    unpaired.add_argument("--iqa-models", type=Path, required=True)
    unpaired.set_defaults(run=unpaired_benchmark)
    args = parser.parse_args()
    if args.run is benchmark and ((args.lolv1 is None) != (args.lolv2 is None) or not (args.lolv1 or args.lsrw)):
        parser.error("benchmark requires both --lolv1 and --lolv2, --lsrw, or all three.")
    args.run(args)


if __name__ == "__main__":
    main()
