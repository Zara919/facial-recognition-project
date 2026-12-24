import os
import json
import random
from PIL import Image

import torch
from torch.utils.data import Dataset
from torchvision import transforms
import os
import json
import random
from PIL import Image

import torch
from torch.utils.data import Dataset
from torchvision import transforms


class TripletDataset(Dataset):

    def __init__(self, root_dir, split_file, split="train", image_size=112):

        self.root_dir = root_dir

        with open(split_file, "r") as f:
            splits = json.load(f)

        self.identities = splits[split]

        self.image_paths = {}

        for identity in self.identities:
            folder = os.path.join(root_dir, identity)

            images = [
                os.path.join(folder, img)
                for img in os.listdir(folder)
                if img.lower().endswith((".jpg", ".jpeg", ".png"))
            ]

            if len(images) >= 3:
                self.image_paths[identity] = images

        self.identities = list(self.image_paths.keys())

        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.5, 0.5, 0.5],
                std=[0.5, 0.5, 0.5]
            )
        ])

    def __len__(self):
        return sum(len(images) for images in self.image_paths.values())

    def __getitem__(self, index):

        anchor_identity = random.choice(self.identities)

        anchor_path, positive_path = random.sample(
            self.image_paths[anchor_identity], 2
        )

        negative_identity = random.choice([
            identity for identity in self.identities
            if identity != anchor_identity
        ])

        negative_path = random.choice(
            self.image_paths[negative_identity]
        )

        anchor = Image.open(anchor_path).convert("RGB")
        positive = Image.open(positive_path).convert("RGB")
        negative = Image.open(negative_path).convert("RGB")

        anchor = self.transform(anchor)
        positive = self.transform(positive)
        negative = self.transform(negative)

        return anchor, positive, negative