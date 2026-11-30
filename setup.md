# Setup

Requirements: Python 3.10 or newer. Tested on Windows 11 with Python 3.14, torch 2.15.0 (CPU) and mujoco 4.0.1.

## 1. Create a virtual environment

From the repo root, in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

If PowerShell says that running scripts is disabled, run this once and then activate again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

## 2. Install dependencies

```powershell
pip install -r requirements.txt
```

Training always runs on the CPU, so you don't need the CUDA build of torch. To skip the much larger CUDA download, install the CPU build first and then the rest:

```powershell
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## 3. Check the install

```powershell
python -c "import torch, mujoco; print(torch.__version__, mujoco.__version__)"
python train.py --iters 1
```

The second command runs one training iteration and creates a folder under `weights/`. Delete that folder afterwards if you like.

## Notes

- Add `.venv/` to `.gitignore` so the environment is never committed.
- `--view_train` and `--view_result` open the MuJoCo viewer, which needs a desktop session (it won't open over plain SSH). On macOS, run viewer scripts with `mjpython` instead of `python`.
