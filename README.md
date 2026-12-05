# CerebroVision

**A research-only brain MRI tumor-classification prototype by JAI SURYA P.**

CerebroVision is a ResNet50 image-classification project with scripts for
preparing data and training a model, a command-line prediction tool, and a
Flask web interface.

> **Research use only.** This software is not a medical device and does not
> provide a diagnosis. The model was trained on tumor cases from three
> categories only; it has no normal-scan class and will always return a best
> match among those tumor categories. Do not use its output to make medical
> or treatment decisions.

## What is included

- Local scripts to extract and prepare the source dataset.
- Patient-grouped train, validation, and test splits.
- CPU-oriented training with epoch checkpoints and automatic resume.
- A command-line inference tool and a Flask upload interface.
- An optional JSON prediction API.

Dataset files, sample MRI scans, and trained model weights are not stored in
this repository. You will need to download the dataset and train a model before
running predictions.

## Dataset

The project uses the [brain tumor dataset by Jun Cheng on Figshare](https://figshare.com/articles/brain_tumor_dataset/1512427).
It contains 3,064 T1-weighted contrast-enhanced MRI slices from 233 patients:

| Class | Slices |
| --- | ---: |
| Meningioma | 708 |
| Glioma | 1,426 |
| Pituitary tumor | 930 |

These are image slices, not independent patients. The dataset contains tumor
cases only, so the classifier cannot distinguish a tumor scan from a normal
scan. Follow the dataset source's terms when downloading or using the data.

## Set up

Use Python 3 and install the project dependencies:

```powershell
python -m pip install -r requirements.txt
```

## Prepare data and train

1. Download the dataset archive from [Figshare](https://figshare.com/articles/brain_tumor_dataset/1512427).
2. Extract its nested `.mat` files into `raw_mat_data`:

   ```powershell
   python extract_dataset.py --zip "C:\path\to\1512427.zip" --out raw_mat_data
   ```

3. Convert the files to resized images and patient-grouped training data:

   ```powershell
   python prepare_dataset.py --mat-dir raw_mat_data --img-size 224
   ```

   This creates `dataset/bt_images/` and the training data pickle used by
   `train.py`.

4. Train the model:

   ```powershell
   python train.py --epochs 30 --batch-size 8
   ```

Training runs on the CPU. The model uses a ResNet50 initialized with
ImageNet-pretrained weights, which may be downloaded by TorchVision if they
are not already cached. Training creates:

- `models/checkpoint.pth.tar` — resumable training state saved after each
  completed epoch.
- `models/cerebrovision_resnet50_model.pt` — the best model selected by
  validation loss.
- Training plots and evaluation output under `results/`.

Training resumes automatically when a compatible checkpoint exists. For
shorter sessions, set a time limit and repeat the same command later:

```powershell
python train.py --minutes 20
```

The training script separates patients between training, validation, and test
sets to reduce patient-level data leakage. Results from this dataset are
experimental and are not independent clinical validation.

## Run predictions

The trained model must exist at
`models/cerebrovision_resnet50_model.pt`.

### Command line

```powershell
python test.py "C:\path\to\brain_mri.jpg"
```

PNG and JPEG images are supported.

### Web interface

```powershell
python deploy.py
```

By default, the interface listens on `127.0.0.1:3000`. It accepts PNG or JPEG
uploads up to 8 MB and limits uploads to five per IP per minute. Uploaded image
bytes are processed for the request and are not written to disk by this app.

For production deployment, use a properly configured HTTPS reverse proxy and
set `APP_ENV=production` with a shared Redis URL in
`RATELIMIT_STORAGE_URI`. Configure `TRUSTED_PROXY_HOPS` to match the proxy
topology. Do not expose a development server directly to the internet.

### Optional JSON API

Run the local API with:

```powershell
python app.py
```

It listens on `127.0.0.1:5000`. Send a multipart `POST` request to `/predict`
with the image in a field named `file`. The API also provides `/healthz` and
`/readyz` endpoints. `app.py` uses Flask's development server and is intended
for local use, not direct production exposure.

## Repository contents

- `extract_dataset.py` — unpack the downloaded Figshare archive.
- `prepare_dataset.py` — convert `.mat` files to images and training data.
- `train.py` — train, evaluate, and checkpoint the classifier.
- `inference.py` — shared image validation and prediction logic.
- `test.py` — command-line prediction interface.
- `deploy.py` — Waitress-hosted web interface.
- `app.py` — optional local JSON API.
- `tests/` — automated tests.
- `results/` — project screenshots and historical evaluation plots; these are
  not evidence of clinical performance.

## Credits

Project author and maintainer: **JAI SURYA P**.

The dataset is attributed to Jun Cheng and is hosted on Figshare. The 3D brain
mesh used by the web interface is by Nevit Dilmen and is licensed under
[CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).

## License

This project is distributed under the Apache License, Version 2.0. See
[LICENSE](LICENSE) for details.
