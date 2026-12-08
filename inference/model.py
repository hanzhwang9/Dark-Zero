import importlib
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file
from torch.nn import functional as F

DEFAULT_WEIGHTS = Path(__file__).parent / "weights" / "solver.safetensors"
INTENSITY_FLOOR = 30.0 / 255.0


def load_solver(backend_dir: Path, weights: Path, device: torch.device):
    arch_dir = backend_dir.resolve() / "archs"
    source = arch_dir / "DarkIR.py"
    if not source.is_file():
        raise ValueError("The backend directory must contain archs/DarkIR.py.")
    previous_bytecode_setting = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(arch_dir))
    try:
        module = importlib.import_module("DarkIR")
        if Path(module.__file__).resolve() != source.resolve():
            raise ValueError("The imported backend does not match the chosen directory.")
    finally:
        sys.path.remove(str(arch_dir))
        sys.dont_write_bytecode = previous_bytecode_setting

    network = module.DarkIR(
        img_channel=3,
        width=32,
        middle_blk_num_enc=2,
        middle_blk_num_dec=2,
        enc_blk_nums=[1, 2, 3],
        dec_blk_nums=[3, 1, 1],
        dilations=[1, 4, 9],
        extra_depth_wise=True,
    )
    network.load_state_dict(load_file(weights, device="cpu"), strict=True)
    return network.to(device).eval()


@torch.inference_mode()
def enhance(network: torch.nn.Module, image: Image.Image, device: torch.device) -> Image.Image:
    pixels = np.array(image.convert("RGB"), dtype=np.uint8)
    signal = torch.from_numpy(pixels).permute(2, 0, 1).contiguous().unsqueeze(0)
    signal = signal.to(device=device, dtype=torch.float32).div(255)
    mean = signal.mean().clamp_min(1e-8)
    signal = (signal * (INTENSITY_FLOOR / mean).clamp_min(1.0)).clamp(0, 1)

    height, width = signal.shape[-2:]
    pad_h, pad_w = (-height) % 8, (-width) % 8
    if pad_h or pad_w:
        mode = "reflect" if pad_h < height and pad_w < width else "replicate"
        signal = F.pad(signal, (0, pad_w, 0, pad_h), mode=mode)
    restored = network(signal)[0, :, :height, :width].clamp(0, 1)
    output = restored.permute(1, 2, 0).mul(255).to(torch.uint8).cpu().numpy()
    return Image.fromarray(output)
