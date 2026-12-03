from typing import Dict, List

import torch
from torch.utils.data import Dataset


class PatientDataset(Dataset):
    def __init__(self, patients: List[dict], num_layers_v: int):
        self.patients = [p for p in patients if len(p["layers"]) == num_layers_v]
        self.V = num_layers_v

    def __len__(self):
        return len(self.patients)

    def __getitem__(self, i):
        p = self.patients[i]
        return p["patient_id"], [x.float() for x in p["layers"]], p["labels"]


def collate_one(batch):
    assert len(batch) == 1
    pid, layers, labels = batch[0]
    return pid, [x.unsqueeze(0) for x in layers], {k: torch.tensor([v]) for k, v in labels.items()}


def load_patients(path: str) -> List[dict]:
    return torch.load(path, map_location="cpu", weights_only=False)


def labels_of(patients: List[dict], key: str):
    return [p["labels"].get(key, -1) for p in patients]


def to_device(labels: Dict[str, torch.Tensor], device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device) for k, v in labels.items()}
