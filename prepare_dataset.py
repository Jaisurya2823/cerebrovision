"""
CerebroVision - Dataset Preparation (local, non-Colab version)

Converts the raw Jun Cheng brain tumor .mat files (numbered 1.mat, 2.mat, ...)
into a local image folder plus a patient-aware pickle ready for
train.py. This replaces brain_tumor_dataset_preparation.ipynb, which only
worked inside Google Colab with Google Drive mounted.

Each .mat file (HDF5 / v7.3 format) contains, under the 'cjdata' group:
    - image  : the brain MRI slice
    - label  : 1 = meningioma, 2 = glioma, 3 = pituitary
    - PID    : patient identifier used to keep each patient's slices in one split

Usage:
    python prepare_dataset.py --mat-dir raw_mat_data --out-dir dataset --img-size 224
"""

import argparse
import os

import h5py
import numpy as np
from PIL import Image
import pickle


def load_mat_file(path):
    """Read one dataset file and return its image, label, and patient ID."""
    try:
        with h5py.File(path, "r") as f:
            data = f["cjdata"]
            img = np.array(data["image"], dtype=np.float32)
            label = int(data["label"][0][0])
            patient_id = "".join(
                chr(int(value)) for value in np.asarray(data["PID"]).reshape(-1) if value
            )
        if not patient_id:
            raise ValueError("missing patient identifier")
        return img, label, patient_id
    except (OSError, KeyError, ValueError, TypeError, RuntimeError) as exc:
        print(f"  [skip] Could not read {path}: {exc}")
        return None, None, None


def to_rgb_uint8(img_array):
    """Normalize a raw grayscale MRI slice to 0-255 uint8 and stack to 3
    channels so it can feed a pretrained (ImageNet) ResNet backbone."""
    img = img_array - img_array.min()
    max_val = img.max()
    if max_val > 0:
        img = img / max_val
    img = (img * 255).astype(np.uint8)
    return np.stack([img, img, img], axis=-1)  # grayscale -> 3-channel RGB


def main():
    parser = argparse.ArgumentParser(description="Prepare the Jun Cheng brain tumor dataset locally")
    parser.add_argument("--mat-dir", required=True,
                         help="Folder containing the raw 1.mat, 2.mat, ... files")
    parser.add_argument("--out-dir", default="dataset",
                         help="Where to write bt_images/, labels.pickle and patient_grouped_training_data.pickle")
    parser.add_argument("--img-size", type=int, default=224,
                         help="Resize every image to this many pixels square. "
                              "224 is a good CPU-friendly default; the original project used 512, "
                              "which is far slower to train on a CPU for very little accuracy gain.")
    args = parser.parse_args()

    images_dir = os.path.join(args.out_dir, "bt_images")
    os.makedirs(images_dir, exist_ok=True)

    all_candidates = [f for f in os.listdir(args.mat_dir) if f.lower().endswith(".mat")]

    # Filter out macOS "AppleDouble" metadata files (e.g. "._1.mat") that
    # sometimes end up inside zips packaged on a Mac. They aren't real data
    # and their names also break the numeric sort below.
    junk = [f for f in all_candidates if os.path.basename(f).startswith("._") or os.path.basename(f).startswith(".")]
    if junk:
        print(f"Ignoring {len(junk)} non-data file(s) that aren't real .mat data (e.g. {junk[0]})")

    mat_files = [f for f in all_candidates if f not in junk]

    def sort_key(name):
        stem = os.path.splitext(name)[0]
        # Tuple keys so every entry compares the same way regardless of
        # whether the stem is numeric or not — mixing bare int and str keys
        # in one sorted() call raises a TypeError in Python 3.
        return (0, int(stem)) if stem.isdigit() else (1, stem)

    mat_files = sorted(mat_files, key=sort_key)

    if not mat_files:
        print(f"No .mat files found in {args.mat_dir}. Nothing to do.")
        return

    print(f"Found {len(mat_files)} .mat files. Processing...")

    labels = []
    training_data = []
    patient_ids = set()
    processed = 0

    for i, filename in enumerate(mat_files, start=1):
        path = os.path.join(args.mat_dir, filename)
        img_array, label, patient_id = load_mat_file(path)

        if img_array is None:
            continue

        rgb = to_rgb_uint8(img_array)
        pil_img = Image.fromarray(rgb).resize((args.img_size, args.img_size), Image.BILINEAR)

        out_name = os.path.splitext(filename)[0] + ".jpg"
        pil_img.save(os.path.join(images_dir, out_name), quality=95)

        labels.append(label)
        training_data.append([np.array(pil_img), label, patient_id])
        patient_ids.add(patient_id)
        processed += 1

        if i % 200 == 0 or i == len(mat_files):
            print(f"  Processed {i}/{len(mat_files)} files...")

    labels_array = np.array(labels, dtype=np.int64)

    with open(os.path.join(args.out_dir, "labels.pickle"), "wb") as f:
        pickle.dump(labels_array, f)

    with open(os.path.join(args.out_dir, "patient_grouped_training_data.pickle"), "wb") as f:
        pickle.dump(training_data, f)

    print(f"\nDone. {processed} images processed successfully.")
    print(f"  Unique patients:         {len(patient_ids)}")
    print(f"  Images saved to:        {images_dir}")
    print(f"  Labels pickle:          {os.path.join(args.out_dir, 'labels.pickle')}")
    print(f"  Training data pickle:   {os.path.join(args.out_dir, 'patient_grouped_training_data.pickle')}")
    print("\nNext step: python train.py")


if __name__ == "__main__":
    main()
