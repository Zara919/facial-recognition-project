
import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class IdentityBatchDataset(Dataset):
    """
    Creates identity-balanced batches for metric learning.
    Each item contains K images of one randomly selected identity.
    """

    def __init__(
        self,
        root_dir,
        split_file,
        split="train",
        identities_per_batch=16,
        images_per_identity=4,
        image_size=112,
        batches_per_epoch=50,
        seed=42,
    ):
        self.root_dir = Path(root_dir)
        self.identities_per_batch = identities_per_batch
        self.images_per_identity = images_per_identity
        self.batches_per_epoch = batches_per_epoch
        self.seed = seed

        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.5, 0.5, 0.5],
                std=[0.5, 0.5, 0.5]
            ),
        ])

        import json

        with open(split_file, "r", encoding="utf-8") as file:
            splits = json.load(file)

        if split not in splits:
            raise ValueError(f"Split '{split}' not found in split file.")

        self.identity_images = {}

        for identity in splits[split]:
            identity_dir = self.root_dir / identity

            if not identity_dir.exists():
                continue

            images = list(identity_dir.glob("*.jpg"))
            images += list(identity_dir.glob("*.jpeg"))
            images += list(identity_dir.glob("*.png"))

            if len(images) >= 2:
                self.identity_images[identity] = images

        if len(self.identity_images) < identities_per_batch:
            raise ValueError(
                f"Need at least {identities_per_batch} identities "
                f"with 2 or more images; found {len(self.identity_images)}."
            )

        self.identities = list(self.identity_images.keys())

    def __len__(self):
        return self.batches_per_epoch

    def __getitem__(self, index):
        rng = random.Random(self.seed + index)

        selected = rng.sample(
            self.identities,
            self.identities_per_batch
        )

        images = []
        labels = []

        for label, identity in enumerate(selected):
            available = self.identity_images[identity]

            chosen = rng.choices(
                available,
                k=self.images_per_identity
            )

            for image_path in chosen:
                with Image.open(image_path) as image:
                    image = image.convert("RGB")
                    images.append(self.transform(image))

                labels.append(label)

        return torch.stack(images), torch.tensor(labels, dtype=torch.long)
