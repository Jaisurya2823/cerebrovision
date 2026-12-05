"""
CerebroVision - Dataset Extraction Helper

The Jun Cheng brain tumor dataset, as downloaded from figshare
(https://figshare.com/articles/brain_tumor_dataset/1512427), is a zip file
that itself contains 4 more zip files, each full of numbered .mat files
(1.mat, 2.mat, ...). This script extracts all of that nesting automatically
and collects every .mat file into one flat folder, ready for
prepare_dataset.py.

Usage (Windows example):
    python extract_dataset.py --zip "C:\\Users\\JAISURIYA\\Downloads\\1512427.zip" --out raw_mat_data

Usage (Mac/Linux example):
    python extract_dataset.py --zip ~/Downloads/1512427.zip --out raw_mat_data
"""

import argparse
import os
import shutil
import tempfile
import zipfile


def extract_zip(zip_path, dest_dir):
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest_dir)


def find_files(root_dir, extension):
    matches = []
    for dirpath, _dirnames, filenames in os.walk(root_dir):
        for name in filenames:
            if name.lower().endswith(extension):
                matches.append(os.path.join(dirpath, name))
    return matches


def main():
    parser = argparse.ArgumentParser(description="Extract the Jun Cheng dataset zip-of-zips into one flat folder of .mat files")
    parser.add_argument("--zip", required=True, help="Path to the downloaded 1512427.zip (or similarly named) file")
    parser.add_argument("--out", default="raw_mat_data", help="Output folder that will contain every .mat file, flat")
    args = parser.parse_args()

    zip_path = os.path.abspath(args.zip)
    if not os.path.exists(zip_path):
        raise FileNotFoundError(f"Could not find {zip_path}. Double-check the path you passed to --zip.")

    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)

    with tempfile.TemporaryDirectory() as staging_dir:
        print(f"Extracting {zip_path} ...")
        extract_zip(zip_path, staging_dir)

        # The top-level zip contains more .zip files (one per batch of images).
        # Extract every zip file found, one level deep, into its own subfolder.
        nested_zips = find_files(staging_dir, ".zip")
        if nested_zips:
            print(f"Found {len(nested_zips)} nested zip file(s) — extracting each...")
            for i, nested_zip_path in enumerate(nested_zips):
                sub_out = os.path.join(staging_dir, f"_nested_{i}")
                os.makedirs(sub_out, exist_ok=True)
                try:
                    extract_zip(nested_zip_path, sub_out)
                    print(f"  Extracted: {os.path.basename(nested_zip_path)}")
                except zipfile.BadZipFile:
                    print(f"  [skip] Not a valid zip: {os.path.basename(nested_zip_path)}")

        # Now collect every .mat file found anywhere in the staging area,
        # skipping macOS "AppleDouble" metadata files (e.g. "._1.mat") that
        # sometimes end up inside zips packaged on a Mac — they aren't real
        # data and their odd names can confuse later processing steps.
        mat_files = [p for p in find_files(staging_dir, ".mat") if not os.path.basename(p).startswith("._")]

        if not mat_files:
            print("\nNo .mat files were found. The archive's structure may differ from what "
                  "this script expects — check the extracted contents manually.")
            return

        print(f"\nFound {len(mat_files)} .mat files. Copying into {out_dir} ...")
        copied = 0
        skipped = 0
        for path in mat_files:
            dest = os.path.join(out_dir, os.path.basename(path))
            if os.path.exists(dest):
                skipped += 1
                continue
            shutil.copy2(path, dest)
            copied += 1

        print(f"\nDone. {copied} files copied to {out_dir}" +
              (f" ({skipped} already existed and were left alone)." if skipped else "."))
        print(f"\nNext step:\n  python prepare_dataset.py --mat-dir {args.out} --img-size 224")


if __name__ == "__main__":
    main()
