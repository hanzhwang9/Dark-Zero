# Evaluation

Appendix D of the paper defines the reference protocol. Paired PSNR, SSIM, and AlexNet LPIPS are measured against corresponding references without ground-truth mean alignment. Unpaired uses ILNIQE, BRISQUE, and estimated noise level (NL). Collection scores weight each image equally within a run. The paper averages three run-level scores with equal weight.

## Paper results

Table 18 of the paper reports the DarkIR results as means and sample standard deviations across three runs.

| Paired collection | Pairs | PSNR mean +/- SD (dB) | SSIM mean +/- SD | LPIPS mean +/- SD |
| --- | ---: | ---: | ---: | ---: |
| LOL | 115 | 22.8392 +/- 0.0448 | 0.8312 +/- 0.0039 | 0.1602 +/- 0.0048 |
| LSRW | 50 | 17.9566 +/- 0.2179 | 0.5515 +/- 0.0032 | 0.3073 +/- 0.0018 |

| Unpaired collection | Images | ILNIQE mean +/- SD | BRISQUE mean +/- SD | NL mean +/- SD |
| --- | ---: | ---: | ---: | ---: |
| Unpaired | 232 | 23.5568 +/- 0.2196 | 15.7642 +/- 0.3661 | 0.6824 +/- 0.0245 |

## Download and prepare evaluation datasets

Run the preparation commands from the repository root in Bash. The examples put datasets under the ignored `inputs/` directory. Existing local copies can be used by passing their paths to the evaluator.

### Paired datasets

Download only the evaluation folders from the [pinned data4LLIE snapshot](https://huggingface.co/datasets/apeanut/data4LLIE/commit/73482cc0cd72f391b265e25e7334fd4acfc69405).

```bash
python -m pip install huggingface_hub
python -B - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="apeanut/data4LLIE",
    repo_type="dataset",
    revision="73482cc0cd72f391b265e25e7334fd4acfc69405",
    allow_patterns=["LOLdataset/eval15/**", "lol-v2-real/Test/**", "data1/Eval/**"],
    local_dir="inputs/data4LLIE",
)
PY

mkdir -p inputs/LOLv1/Test/{Input,GT} inputs/LOLv2_real/Test/{Input,GT}
cp -a inputs/data4LLIE/LOLdataset/eval15/low/. inputs/LOLv1/Test/Input/
cp -a inputs/data4LLIE/LOLdataset/eval15/high/. inputs/LOLv1/Test/GT/
cp -a inputs/data4LLIE/lol-v2-real/Test/Low/. inputs/LOLv2_real/Test/Input/
cp -a inputs/data4LLIE/lol-v2-real/Test/Normal/. inputs/LOLv2_real/Test/GT/
```

If you already have LOL data, use the mapping below. Keep the original image bytes, filenames, and dimensions. The runner pairs images by filename stem, allowing a leading `low` on inputs and `normal` on references.

| Split | Pairs | Path to pass | Required folders under that path |
| --- | ---: | --- | --- |
| LOL-v1 | 15 | `--lolv1 inputs/LOLv1/Test` | `Input/` from `eval15/low/`, `GT/` from `eval15/high/` |
| LOL-v2-real | 100 | `--lolv2 inputs/LOLv2_real/Test` | `Input/` from `Test/Low/`, `GT/` from `Test/Normal/` |
| LSRW Huawei | 30 | `--lsrw inputs/data4LLIE/data1/Eval` | `Huawei/low/`, `Huawei/high/` |
| LSRW Nikon | 20 | Same LSRW path | `Nikon/low/`, `Nikon/high/` |

### Unpaired datasets

Download the **Testing Images** archive, `Test.zip`, from the [RetinexNet dataset page](https://daooshee.github.io/BMVC2018website/). Save it under `inputs/`. The source page provides [Google Drive](https://drive.google.com/file/d/1OvHuzPBZRBMDWV5AKI-TtIxPCYY8EW70/view?usp=drive_open) and [Baidu Pan](https://pan.baidu.com/s/1G2qg3oS12MmP8_dFlVRRug).

```bash
printf '%s  %s\n' \
  '0033eb74d4c964755f02d4b46e6db3eb457637c116415571fa2d0212577b3f29' \
  'inputs/Test.zip' | sha256sum -c - &&
unzip -n inputs/Test.zip 'Test/DICM/*' 'Test/LIME/*' 'Test/MEF/*' \
  'Test/NPE/*' 'Test/VV/*' -d inputs/unpaired
```

Pass `--unpaired-root inputs/unpaired/Test`. The five folders directly under this path contain DICM (44), LIME (10), MEF (79), NPE (75), and VV (24). Preserve the original extensions and image bytes during extraction and transfer. The evaluator uses each input format when encoding the enhanced image, so converting the dataset to PNG changes the evaluation.

### Metric files

Download these files before running the benchmarks. If you already have them in a local cache, pass the corresponding cache directories.

| Metric | Download | Local path used below |
| --- | --- | --- |
| LPIPS | [TorchVision AlexNet weights](https://download.pytorch.org/models/alexnet-owt-7be5be79.pth) | `inputs/metrics/torch-hub/checkpoints/alexnet-owt-7be5be79.pth` |
| ILNIQE | [PyIQA ILNIQE template](https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/main/ILNIQE_templateModel.mat) | `inputs/metrics/pyiqa/ILNIQE_templateModel.mat` |
| BRISQUE | [PyIQA BRISQUE weights](https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/main/brisque_svm_weights.pth) | `inputs/metrics/pyiqa/brisque_svm_weights.pth` |

For offline evaluation, transfer the prepared dataset folders and metric files with their directory structure intact. The runner reads these files locally.

## Reproduce

Run these commands from the project root with fresh output directories. Install the optional benchmark dependencies with `python -m pip install -r tests/requirements.txt`. Set `--backend` to the DarkIR architecture directory described in the [project README](../../README.md#installation).

```bash
mkdir -p outputs

python -B tests/validate.py benchmark \
  --backend /path/to/DarkIR \
  --lolv1 inputs/LOLv1/Test \
  --lolv2 inputs/LOLv2_real/Test \
  --lsrw inputs/data4LLIE/data1/Eval \
  --torch-hub inputs/metrics/torch-hub \
  --output outputs/paper-paired-validation

python -B tests/validate.py unpaired \
  --backend /path/to/DarkIR \
  --unpaired-root inputs/unpaired/Test \
  --iqa-models inputs/metrics/pyiqa \
  --output outputs/paper-unpaired-validation
```

The combined paired command reports separate means for LOL and LSRW. To run only one of those collections, pass both LOL paths or just the LSRW path. Add `--device cuda` to either benchmark command to run inference and image quality metrics on CUDA. Noise estimation runs on CPU.

Each command evaluates the bundled Solver and writes per-image scores to `per_image.csv` and aggregate scores to `summary.json` in its `--output` directory.
