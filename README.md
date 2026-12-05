# CerebroVision

## Product status

CerebroVision is an experimental research demonstration, not a medical device or
diagnostic tool. The included dataset contains 3,064 MRI slices from 233 patients
across three tumor categories; it does not contain normal scans. The web app
therefore reports only a best match among those three categories and cannot
determine whether a tumor is present or absent.

The previously stated 99.3% accuracy is not a validated product claim and has
been removed. The bundled model is a legacy artifact; a patient-separated
evaluation and independent clinical validation are still required before
considering any clinical use.

## ResNet50 Neural Network Architecture

![NN image](https://www.researchgate.net/publication/331364877/figure/fig3/AS:741856270901252@1553883726825/Left-ResNet50-architecture-Blocks-with-dotted-line-represents-modules-that-might-be.png)

## Dataset

We have used [brain tumor dataset](https://figshare.com/articles/brain_tumor_dataset/1512427) posted by **Jun Cheng** on [figshare.com](figshare.com).

The dataset contains 3,064 T1-weighted contrast-enhanced images from 233
patients, with meningioma (708 slices), glioma (1,426 slices), and pituitary
tumor (930 slices). These are slices, not independent patients.

Raw and prepared dataset files, sample MRI images, and trained model weights
are excluded from this repository. Follow the training steps below to recreate
the dataset and model locally.

## Modules

* [brain_tumor_dataset_preparation.ipynb](brain_tumor_dataset_preparation.ipynb) - An IPython notebook that contains preparation and preprocessing of dataset for training, validation and testing.

* [torch_brain_tumor_classifier.ipynb](torch_brain_tumor_classifier.ipynb) - An IPython notebook that contains all the steps, processes and results of training, validating and testing our brain tumor classifier.

* [inference.py](inference.py) - Shared image validation, model loading, and experimental classification logic.
* [test.py](test.py) - A command-line interface for the same inference path used by the web app.
* [deploy.py](deploy.py) - A python script integrated with Flask server, that starts the Web Interface on local server where user can upload MRI image of brain and get classification results.
* [app.py](app.py) - An optional local JSON API; the main web app does not require a separate API process.

## Training on your own machine (CPU)

The original notebooks (`brain_tumor_dataset_preparation.ipynb` and
`torch_brain_tumor_classifier.ipynb`) only run inside Google Colab with a
mounted Google Drive and a GPU. If you're training locally on a CPU, use the
two new scripts instead — they do the same job without Colab, and they never
lose training progress:

1. **Extract the dataset.** The figshare download (e.g. `1512427.zip`) is a
   zip *of zips* — the top-level file contains 4 more zip files, each full of
   numbered `.mat` files. `extract_dataset.py` unpacks all of that nesting
   and collects every `.mat` file into one flat folder automatically:

   ```bash
   python extract_dataset.py --zip "C:\Users\JAISURIYA\Downloads\1512427.zip" --out raw_mat_data
   ```

   (Use whatever path matches where you actually downloaded the zip — on
   Windows, keep it in quotes since the path contains spaces/backslashes.)

2. **Prepare the dataset** — convert the raw `.mat` files into images + a pickle file:

   ```bash
   python prepare_dataset.py --mat-dir raw_mat_data --img-size 224
   ```

   This writes `dataset/bt_images/`, `dataset/labels.pickle` and
   `dataset/patient_grouped_training_data.pickle`, including patient identifiers
   from each source `.mat` file. `--img-size 224` is a CPU-friendly default
   (the original notebook used 512, which is much slower to train on CPU for
   very little accuracy gain — raise it later if you want to experiment).

3. **Train**:

   ```bash
   python train.py --epochs 30 --batch-size 8
   ```

   - Saves a checkpoint to `models/checkpoint.pth.tar` after **every single
     epoch** (model weights, optimizer state, loss/accuracy history).
   - Training, validation, and test sets are separated by patient ID so slices
     from one patient cannot leak across splits. Validation/test transforms
     are deterministic; augmentation is only applied to training data.
   - If training is interrupted for any reason — you stop it with Ctrl+C,
     the machine sleeps, the process crashes — rerun the command to resume.
     Checkpoints made with the old image-level split are rejected; move the
     legacy `models/checkpoint.pth.tar` aside before beginning this new split.
   - The best model (by validation loss) is saved separately and permanently
     to `models/cerebrovision_resnet50_model.pt` — this is the file
     `inference.py` loads for predictions, and it is only ever
     replaced by a *better* model, never a worse one.
   - Loss/accuracy curves are saved to `results/loss_metrics.png` and
     `results/accuracy_metrics.png` when training finishes. The final held-out
     test run also prints per-class precision/recall/F1 and a confusion matrix.

   CPU training is considerably slower than the GPU setup the original
   project used — expect well over an hour for the full run depending on
   your machine and dataset size. That's exactly why the checkpointing
   above matters: you can safely pause and resume across multiple sessions.

   **Train in short, timed sessions instead of guessing an epoch count:**

   ```bash
   python train.py --minutes 20
   ```

   This trains for about 20 minutes, then stops and checkpoints cleanly —
   same as Ctrl+C, just automatic. Run the exact same command again later
   to pick up right where it left off. Repeat as many times as you like
   until training finishes (or you're happy with the accuracy).

   Other handy flags:
   - `--threads N` — CPU threads to use (defaults to every core on your machine)
   - `--progress-every N` — print a progress line every N training batches
     (default 20) so a long epoch doesn't look stuck; set to `0` to disable

## Running the classifier

The model file must exist at
`models/cerebrovision_resnet50_model.pt`. Model weights are not included;
generate this file by following the training steps above. It has not been
independently validated using patient-separated testing.

Before running the programs, kindly install the requirements as given in Requirements section of this README.

* Install dependencies with `python -m pip install -r requirements.txt`.
* Use the [test.py](test.py) script for a command-line prediction:
  * `python test.py path/to/your_mri.jpg`

* Start the single-process web app with Waitress:
  * `python deploy.py`
  * It listens on `127.0.0.1:3000` by default. `HOST` and `PORT` environment
    variables can change the bind address. For public access, place it behind
    an HTTPS reverse proxy and configure host-level rate limits; do not expose
    the development Flask server directly.
  * Uploads are limited to five per IP per minute. Local runs use in-memory
    rate-limit counters. For a production deployment, set `APP_ENV=production`
    and configure `RATELIMIT_STORAGE_URI` to a shared Redis service; startup
    refuses the in-memory limiter in production mode.
  * `/healthz` reports process health and `/readyz` checks the model and
    configured rate-limit store.
  * For a production launch behind a local HTTPS proxy:
    ```powershell
    $env:APP_ENV = "production"
    $env:RATELIMIT_STORAGE_URI = "redis://localhost:6379/0"
    $env:TRUSTED_PROXY_HOPS = "1"
    python deploy.py
    ```
    For hosted environments use a private TLS-enabled Redis endpoint and
    provide its URL through a secret manager. Set the trusted hop count to
    match your reverse-proxy topology. The proxy must overwrite forwarded
    headers, not append untrusted client values.
* `python app.py` optionally starts the JSON API on `127.0.0.1:5000`; it is not
  required when using the web app.

Uploads are limited to 8 MB, validated as PNG/JPEG, processed in memory, and
not written to the static directory by the web app. Configure production
logging, privacy/retention policies, HTTPS, and monitoring at the deployment
layer.

No model output should be used for diagnosis or treatment. Clinical use would
require suitable normal-scan data, independent patient/site validation,
clinical oversight, and applicable regulatory and quality-system work.

## Screenshots (Results & Web Interface)

The following screenshots and plots are historical project artifacts and are
not evidence of clinical performance.

### Web Interface

#### Home Page

![index](results/web1.png)

#### Classification Results via Web Interface

![class 1](results/web2.png)

![class 2](results/web3.png)

![class 3](results/web4.png)

### Classifier Evaluation

#### Loss Graph

![Loss Metrics](results/loss_metrics.png)

#### Accuracy Graph

![Accuracy Metrics](results/accuracy_metrics.png)

#### Confusion Matrix on Test set

![Confusion Matrix](results/cm.png)

## Requirements

Python 3 is required.

### Computational Specifications

Project done using Google Colab with follwing specifications:

* Ubuntu 18.04 64-bit OS
* 12 GB DDR4 RAM
* 16 GB NVidia Tesla P100 GPU
* 40 GB of Non-Persistent Storage

### Library Requirements

We'll be using the following libraries to complete our classification problem:

* **Numpy** - For linear algebra operations
* **Torch** - Pytorch Deep Learning Framework
* **OS** - To use Operating System methods
* **Random** - To set random seed at specific places where random operations take place just so it happens the same way everytime it is executed
* **Pandas** - To create DataFrame, CSV files, etc
* **Time** - To perform date time operations
* **Seaborn** - For sophisticated visualization
* **Pickle** - To save and load binary files of our training data
* **Scikit-Learn** - Machine learning framework for patient-grouped splitting and evaluation
* **Matplotlib** - To visualize images, losses and accuracy
* **Google Colab Drive** - To mount Google Drive so we can perform storage and loading operations using it (Only available on Google Colab)

The above mentioned libraries comes pre-installed and pre-configured with Google Colab.

Install the required libraries on your computer using the [pip](https://pip.pypa.io/en/stable/) package manager.

For pip version 19.1 or above:

~~~bash
pip install -r requirements.txt --user
~~~

or

~~~bash
pip3 install -r requirements.txt --user
~~~

#### Pytorch

Follow the steps for installation given in the official website of [Pytorch](https://pytorch.org).

## About

This project was originally created by Akshay Kumaar M. This "CerebroVision"
fork is Jai Surya P's modified version; see [prepare_dataset.py](prepare_dataset.py),
[train.py](train.py), and [inference.py](inference.py) for the current pipeline.

## References

Thanks to [Vinoth Arjun](https://github.com/vinotharjun) for giving ideas for custom dataset class with different real-time augmentations.

The landing-page 3D brain mesh is based on MRI data by [Nevit Dilmen](https://commons.wikimedia.org/wiki/File:3DPX-003765_3DModel_of_Brain_Nevit_Dilmen.stl) and is licensed under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).

## License

Copyright 2020 Akshay Kumaar M

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

### Research Papers

* [Multi-grade brain tumor classification using deep CNN with extensive data augmentation](https://www.sciencedirect.com/science/article/abs/pii/S1877750318307385)

* [A Deep Learning-Based Framework for Automatic Brain Tumors Classification Using Transfer Learning](https://link.springer.com/article/10.1007/s00034-019-01246-3)

* [Deep Residual Learning for Image Recognition (ResNet)](https://arxiv.org/pdf/1512.03385.pdf)

### Documentations

* [Pytorch](https://pytorch.org/docs/stable/index.html)

## Future Scopes

* Brain Tumor segmentation using GANs.
* Brain Tumor detection using Object Detection for localization of tumor in a given MRI image of the brain.
* Improve existing classification model and web interface
