# Anomaly Detection using a Transformer (Aviation)

This repo contains a single notebook, `Anomaly_Transformer.ipynb`, that explores anomaly detection on an aviation time‑series dataset using an “Anomaly Transformer”-style approach and related baselines.

## Contents

- `Anomaly_Transformer.ipynb` — end-to-end workflow (data loading → preprocessing → model/baselines → evaluation/plots).

## Quickstart (recommended: Colab)

The notebook includes Colab/Drive-specific paths (for example `/content/drive/...`) and shell commands (`!pip ...`, `!git clone ...`). The easiest way to run it is:

1. Upload `Anomaly_Transformer.ipynb` to Google Colab
2. Mount Drive when prompted
3. Update the dataset paths in the notebook to point to your Drive folders
4. Run cells top-to-bottom

## Local setup (optional)

If you want to run locally in Jupyter:

1. Create and activate a virtual environment
2. Install dependencies used in the notebook (TensorFlow/Keras, PyTorch, NumPy/Pandas, scikit-learn, matplotlib, scipy, tqdm, h5py)
3. Remove/replace Colab-only pieces:
   - `from google.colab import drive`
   - `/content/drive/...` paths
   - `!pip ...` / `!git ...` shell lines (replace with terminal commands or a `requirements.txt`)

Note: the notebook references the `madi` package (cloned/installed in early cells). If you skip those cells, any `madi.*` imports will fail.

## Data expectations

The notebook expects “test cases” on disk under a directory like:

```
<test_dir>/
  <aircraftId>_<flightId>/
    diagnosis.csv
    timeseries.csv
```

Where:
- `diagnosis.csv` is read as a single labeled value (loaded with `index_col=0`, `names=['data']`)
- `timeseries.csv` contains a `timestamp` column and a `class_label` column (asserted in the notebook)

## Outputs

Depending on which sections you run, the notebook produces:
- Plots/figures for training curves and evaluation metrics
- Serialized weights/checkpoints

### Important: model save path

One cell saves to an absolute path: `model_save_path = \"/model.pth\"`. On most systems this will fail due to permissions. Change it to a relative path (for example `model.pth`) or a writable folder (for example `./models/model.pth`).

## Troubleshooting

- **“invalid syntax” when running as Python**: cells with `!pip` are notebook/Colab shell commands; they aren’t valid in `python file.py`.
- **Missing CSV errors**: ensure your dataset matches the directory structure above and that the notebook paths point to it.
- **Drive paths don’t exist locally**: replace `/content/drive/...` with local filesystem paths.
