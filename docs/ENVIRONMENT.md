# Development environment

## Reference configuration

Use 64-bit CPython 3.11.x and the direct dependency pins in [requirements.txt](../requirements.txt). These are the common reference versions for TextCNN, BiLSTM and DistilBERT, not a complete transitive lockfile. Platform-specific PyTorch builds may differ. Do not independently upgrade the shared requirements; discuss and review any change.

The standard-library data preparation and validation commands do not require the ML environment. The optional EDA environment is documented separately. The website uses separate Streamlit dependencies in [webapp/requirements.txt](../webapp/requirements.txt); install them only for inference/demo work. See the [web guide](../webapp/README.md).

## 1. Create an isolated environment

From the repository root, after cloning or pulling main:

Windows PowerShell (Python launcher; a separately installed Python 3.11 is required):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
python -m pip install --upgrade pip
```

If using Conda instead (including Anaconda Prompt or PowerShell with Conda initialized):

```bash
conda create -n reviewsense python=3.11 pip -y
conda activate reviewsense
python --version
python -m pip install --upgrade pip
```

macOS/Linux:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python --version
python -m pip install --upgrade pip
```

Choose one environment method; do not install into Conda base or nest environments. In VS Code, select that environment using Python: Select Interpreter. If PowerShell blocks activation, use the Conda route or the virtual environment's Python executable directly; no security policy changes are required.

## 2. Choose one PyTorch installation

Windows/Linux CPU (default when hardware is unknown):

```bash
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
```

Windows/Linux with compatible NVIDIA GPU and driver (example CUDA 12.8):

```bash
nvidia-smi
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
```

Use the CUDA build appropriate for your hardware and driver, not simply the highest CUDA version. The official 2.9.1 release also provides cu126 and cu130. See [official PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/#v291). The GPU driver must support the selected build. If uncertain, use CPU first. For an existing environment with the wrong torch build, create a fresh environment rather than mixing installations.

macOS on Apple Silicon:

```bash
python -m pip install torch==2.9.1
```

MPS availability depends on hardware and macOS. Intel Macs and other unsupported platforms may lack compatible wheels; use a supported Linux/Windows environment or a suitable hosted GPU runtime rather than silently changing project pins. Colab runtime Python and CUDA versions vary; check them and use a compatible environment. No torchvision or torchaudio is required for this text-only project.

## 3. Install shared packages and verify

```bash
python -m pip install -r requirements.txt
python -m pip check
python -m src.common.check_environment
python -m unittest discover -s tests -p test_data_pipeline.py -v
python -m unittest discover -s tests -p test_common_framework.py -v
```

The environment check verifies Python and all direct dependency versions (accepting PyTorch CPU/CUDA local version suffixes), imports core packages, checks a tiny CPU tensor operation and a synthetic DistilBERT forward pass without downloading weights or reading review data. It also reports detected CUDA and MPS capabilities. Use `--device cuda` or `--device mps` to explicitly smoke-test that accelerator; CPU is the default. A failure means fix the environment before training. No actual model training is performed.

TextCNN V1–V3 recorded Python 3.11.18 and PyTorch 2.9.1+cpu with four CPU threads on the training VM. This is observed training metadata, not a guarantee of identical results on other machines.

## 4. Record experiment environment

Record Python, PyTorch build, device, accelerator driver where applicable, and installed dependencies with the experiment. To capture the full resolved dependency set, run `python -m pip freeze` and save the output in the experiment's own results folder when that folder exists. Exact reproducibility across different hardware is not guaranteed. Compare inference latency on the same hardware and batch size.

Optional EDA: `python -m pip install -r requirements-eda.txt` and follow [notebook instructions](../notebooks/README.md). The pinned pandas and matplotlib versions match the core environment.

## References

- [PyTorch previous versions](https://pytorch.org/get-started/previous-versions/)
- [Transformers 4.57.6](https://pypi.org/project/transformers/4.57.6/)
- [Accelerate 1.12.0](https://pypi.org/project/accelerate/1.12.0/)

The reference configuration is selected using published package and platform information. Each member must verify installation and smoke tests locally; availability of a compatible GPU is not assumed.
