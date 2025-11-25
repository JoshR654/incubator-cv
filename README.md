# Torticollis Detection

Live pose-based torticollis detection using YOLO-pose and Streamlit.

## Run locally (recommended)

- Create a virtual environment and activate it:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

- Install dependencies:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

- Run the app:

```bash
streamlit run torticollis_detection.py
```

Open `http://localhost:8501` in your browser.

## Deploy to Streamlit Community Cloud

1. Push this repository to GitHub (already done).
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **New app**, choose this repo, branch `main` and the file `torticollis_detection.py`.
4. Click **Deploy** — Streamlit Cloud will install `requirements.txt` and run the app.

Notes about large/OS-specific packages
- This project includes `torch` and other packages that can be large and platform-specific.
- Streamlit Cloud will attempt to install the correct wheels for its build environment, but if the build fails due to binary packages, consider one of the following:
  - Remove `torch` from `requirements.txt` and deploy; add PyTorch installation instructions to the README and install manually on any machine you run locally.
  - Use a Docker-based deployment on a provider that supports custom images.

## PyTorch guidance (if needed)
- For a local CPU-only install on macOS, an example command is:

```bash
# CPU-only (example)
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
```

For GPU or other platform builds, follow the official selector: https://pytorch.org/get-started/locally/

## Notes
- Do NOT commit virtual environments (`venv/` or `.venv/`) to git. `.venv/` is ignored in `.gitignore`.
- The `YOLO_POSE_MODEL.pt` file is included in the repo; if it's large you may prefer to host it externally and download at runtime.

If you want, I can trigger a Streamlit Cloud deployment guide or help reduce `requirements.txt` to avoid heavy binary installs.
