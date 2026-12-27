
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.face_model import FaceEmbeddingNet

DATASET_DIR = PROJECT_ROOT / "dataset" / "lfw"
CHECKPOINT = PROJECT_ROOT / "outputs" / "weights" / "face_model_semihard_v2.pth"

DEVICE = torch.device("cpu")

transform = transforms.Compose([
    transforms.Resize((112, 112)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])


def load_model():
    model = FaceEmbeddingNet(embedding_size=128).to(DEVICE)

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=False
    )

    if "model_state_dict" in checkpoint:
        state = checkpoint["model_state_dict"]
    elif "model_state" in checkpoint:
        state = checkpoint["model_state"]
    else:
        state = checkpoint

    model.load_state_dict(state)
    model.eval()
    return model


def get_embedding(model, image_path):
    with Image.open(image_path) as image:
        image = image.convert("RGB")
        tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        embedding = model(tensor).cpu().numpy()[0]

    return embedding


def main():
    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT}")

    model = load_model()

    # Select two identities with at least two images each.
    identities = []

    for folder in sorted(DATASET_DIR.iterdir()):
        if not folder.is_dir():
            continue

        images = list(folder.glob("*.jpg"))
        if len(images) >= 2:
            identities.append((folder.name, images))

        if len(identities) == 2:
            break

    if len(identities) < 2:
        raise RuntimeError("Could not find two identities with two images each.")

    embeddings = {}

    for identity, images in identities:
        embeddings[identity] = [
            get_embedding(model, images[0]),
            get_embedding(model, images[1])
        ]

    first, second = identities[0][0], identities[1][0]

    same_distance = np.linalg.norm(
        embeddings[first][0] - embeddings[first][1]
    )

    different_distance = np.linalg.norm(
        embeddings[first][0] - embeddings[second][0]
    )

    all_embeddings = np.array([
        embeddings[name][i]
        for name in embeddings
        for i in range(2)
    ])

    norms = np.linalg.norm(all_embeddings, axis=1)

    print("Embedding check completed.")
    print(f"Embedding shape: {all_embeddings.shape}")
    print(f"Average embedding norm: {norms.mean():.4f}")
    print(f"Same-identity distance: {same_distance:.4f}")
    print(f"Different-identity distance: {different_distance:.4f}")


if __name__ == "__main__":
    main()
