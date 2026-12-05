import os
import tempfile
import unittest

import h5py
import numpy as np
import torch

from prepare_dataset import load_mat_file
from train import (
    BrainTumorDataset,
    dataset_fingerprint,
    load_checkpoint,
    split_patient_indices,
)


class TrainingDataTests(unittest.TestCase):
    def test_grouped_split_never_shares_patients_and_is_repeatable(self):
        patient_ids = []
        labels = []
        for label in (1, 2, 3):
            for patient_number in range(50):
                patient_id = f"{label}-{patient_number}"
                for _ in range(3):
                    patient_ids.append(patient_id)
                    labels.append(label)

        split_a = split_patient_indices(patient_ids, labels, seed=42)
        split_b = split_patient_indices(patient_ids, labels, seed=42)

        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(split_a, split_b)))
        groups = [set(np.asarray(patient_ids)[indices]) for indices in split_a]
        self.assertFalse(groups[0] & groups[1])
        self.assertFalse(groups[0] & groups[2])
        self.assertFalse(groups[1] & groups[2])

    def test_evaluation_dataset_transforms_are_deterministic(self):
        image = np.arange(12 * 12 * 3, dtype=np.uint8).reshape((12, 12, 3))
        dataset = BrainTumorDataset([image], [1], augment=False)

        _, first = dataset[0]
        _, second = dataset[0]

        self.assertTrue(torch.equal(first, second))

    def test_dataset_preparation_retains_patient_id(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "sample.mat")
            with h5py.File(path, "w") as data_file:
                data = data_file.create_group("cjdata")
                data.create_dataset("image", data=np.zeros((4, 4), dtype=np.int16))
                data.create_dataset("label", data=np.array([[2]], dtype=np.int64))
                data.create_dataset(
                    "PID",
                    data=np.array([[ord("P")], [ord("1")]], dtype=np.uint16),
                )

            image, label, patient_id = load_mat_file(path)

        self.assertEqual(image.shape, (4, 4))
        self.assertEqual(label, 2)
        self.assertEqual(patient_id, "P1")

    def test_checkpoint_rejects_a_different_dataset(self):
        fingerprint = dataset_fingerprint(["patient-a"], [1])
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as checkpoint:
            checkpoint_path = checkpoint.name
        try:
            torch.save({
                "split_strategy": "patient-group-v1",
                "dataset_fingerprint": "different",
            }, checkpoint_path)
            with self.assertRaisesRegex(RuntimeError, "different dataset"):
                load_checkpoint(checkpoint_path, None, None, "cpu", fingerprint)
        finally:
            os.remove(checkpoint_path)


if __name__ == "__main__":
    unittest.main()
