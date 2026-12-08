# Dark-Zero

Dark-Zero studies how a restoration model can learn from normally exposed images and then enhance real low-light images it has never seen. Its central idea is to let synthetic low-light examples evolve as the restoration model improves. At inference, the DarkIR Solver enhances each low-light RGB image in a single forward pass and returns an image at the original resolution.

[Paper overview](#paper-overview) | [Results](#results) | [Installation](#installation) | [Quick start](#quick-start) | [Validation](#validation) | [Training](#training)

## Paper overview

A fixed degradation distribution continues to produce the same types of examples as the restoration model improves. Severe degradation can erase recoverable information, while easy examples offer little room for improvement. Dark-Zero uses restoration progress to guide the generation of synthetic examples.

- **Challenger** generates low-light examples from normally exposed images using exposure changes, noise, gamma adjustment, and color cast.
- **Solver** restores each synthetic low-light image toward its normally exposed reference. The Solver's relative PSNR gain provides feedback to the Challenger.
- **Zero-shot inference** uses a fixed Solver on real low-light images. The main configuration uses DarkIR and performs one forward pass per input.

![Dark-Zero framework showing Challenger-Solver feedback, PSNR versus FLOPs, and single-pass inference](assets/method-overview.png)

*Framework overview from the paper. The right panels show the quality-compute comparison and Solver-only inference.*

## Results

The paired benchmarks measure PSNR, SSIM, and AlexNet LPIPS against the corresponding references. PSNR is averaged in dB, and Dark-Zero evaluates without ground-truth mean alignment. LOL combines 15 LOL-v1 and 100 LOL-v2-real test pairs. LSRW combines 30 Huawei and 20 Nikon test pairs. The 232-image Unpaired collection covers DICM, LIME, MEF, NPE, and VV and reports ILNIQE, BRISQUE, and estimated noise level (NL). Appendix D of the paper defines the evaluation protocol.

Dark-Zero weights each test image equally within its collection, then averages the three run-level results with equal weight. The MR. Illuminate column uses the values quoted in Table 2 of the paper. Higher PSNR and SSIM are better. Lower LPIPS, ILNIQE, BRISQUE, and NL are better.

| Benchmark | Metric | Dark-Zero (DarkIR) | MR. Illuminate |
| --- | --- | ---: | ---: |
| LOL | PSNR | 22.8392 dB | 21.7393 dB |
| LOL | SSIM | 0.8312 | 0.8152 |
| LOL | LPIPS | 0.1602 | 0.1771 |
| LSRW | PSNR | 17.9566 dB | 17.6634 dB |
| LSRW | SSIM | 0.5515 | 0.5185 |
| LSRW | LPIPS | 0.3073 | 0.2829 |
| Unpaired | ILNIQE | 23.5568 | 25.4181 |
| Unpaired | BRISQUE | 15.7642 | 16.1843 |
| Unpaired | NL | 0.6824 | 0.3794 |

The ablations examine Challenger adaptation, the relative PSNR reward, and the Solver loss. The paper also compares DarkIR, CIDNet, Restormer, LLFormer, and SNR-Aware as Solvers. DarkIR has the highest mean LOL PSNR and SSIM and the lowest reported inference FLOPs among those Solvers. Restormer has the lowest mean LOL LPIPS.

For a `400 x 600` RGB input, the paper estimates `5.31 x 10^10` FLOPs for DarkIR, approximately `1/1,100` of the FLOPs reported for MR. Illuminate.

### Qualitative comparison

![Paired restoration examples comparing Dark-Zero and other methods with low-light inputs and ground-truth references](assets/paired-comparison.png)

*Paired examples from the paper on LOL and LSRW. The left column shows the low-light inputs and the right column shows the reference images.*

## Installation

Install the dependencies from the project root.

```bash
python -m pip install -r requirements.txt
```

Provide a compatible DarkIR architecture directory containing `archs/DarkIR.py`. Set its location with `--backend-dir` or the `DARKIR_ROOT` environment variable. For GPU inference, use a PyTorch build compatible with your CUDA driver.

## Model weights

The included inference weights are in `inference/weights/solver.safetensors`. Run the `inference` module from the project root.

## Quick start

**Single image**

```bash
python -B -m inference input.jpg output.png --backend-dir /path/to/DarkIR
```

**Batch enhancement**

```bash
python -B -m inference inputs/ outputs/ --backend-dir /path/to/DarkIR
```

Inference uses the CPU by default. Add `--device cuda` to use a GPU. Batch mode reads image files from the top level of the input directory, sorts them by filename, and writes sequentially numbered PNGs starting with `000001.png`. The command requires new output filenames. Supported inputs are PNG, JPEG, BMP, TIFF, and WebP.

## Validation

The [evaluation guide](tests/results/README.md) lists the paper's benchmark results and explains how to evaluate the bundled Solver.

See [dataset downloads and preparation](tests/results/README.md#download-and-prepare-evaluation-datasets) for the evaluation splits, folder layout, and metric files. The [reproduction commands](tests/results/README.md#reproduce) use those paths directly.

## Training

Training code coming soon.
