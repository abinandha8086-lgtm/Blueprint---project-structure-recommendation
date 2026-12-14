"""Generated Blueprint starter scaffold. Replace the TODO data/label/model sections."""
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


TASK = 'image-classification'
LOSS_NAME = 'cross_entropy'
OPTIMIZER_NAME = 'adamw'
METRICS = ['accuracy']
FRAMEWORK = 'PyTorch + torchvision'


class ProjectDataset(Dataset):
    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)
        # TODO: load your images/text/tabular records and labels.
        self.samples = []

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        raise NotImplementedError("Load one (features, label) sample here.")


def build_model():
    # TODO: replace with the architecture appropriate for TASK.
    return nn.Linear(1, 1)


def main():
    model = build_model()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    print({"task": TASK, "loss": LOSS_NAME, "optimizer": OPTIMIZER_NAME,
            "metrics": METRICS, "framework": FRAMEWORK})
    print("Generated scaffold is ready; implement ProjectDataset and build_model with your data.")


if __name__ == "__main__":
    main()
