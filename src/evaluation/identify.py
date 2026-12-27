
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.face_model import FaceEmbeddingNet
from torchvision import transforms


DATASET_DIR = PROJECT_ROOT / "dataset" / "lfw"
SPLIT_FILE = PROJECT_ROOT / "dataset" / "metadata" / "identity_splits.json"
CHECKPOINT = PROJECT_ROOT / "outputs" / "weights" / "face_model_semihard_v2.pth"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "reports"

DEVICE = torch.device("cpu")
THRESHOLD = 0.6

transform = transforms.Compose([
    transforms.Resize((112, 112)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])


def load_model():
    model = FaceEmbeddingNet(embedding_size=128).to(DEVICE)
    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=False
    )

    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif "model_state" in checkpoint:
        state_dict = checkpoint["model_state"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)
    model.eval()
    return model


def get_embedding(model, image_path):
    with Image.open(image_path) as image:
        image = image.convert("RGB")
        tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        embedding = model(tensor).cpu().numpy()[0]

    return embedding / (np.linalg.norm(embedding) + 1e-10)


def build_gallery(model, identities):
    gallery = {}

    for identity in identities:
        folder = DATASET_DIR / identity

        if not folder.exists():
            continue

        image_paths = list(folder.glob("*.jpg"))
        if not image_paths:
            continue

        embeddings = [
            get_embedding(model, path)
            for path in image_paths[:5]
        ]

        average = np.mean(embeddings, axis=0)
        gallery[identity] = average / (
            np.linalg.norm(average) + 1e-10
        )

    return gallery


def identify(embedding, gallery, threshold=THRESHOLD):
    best_identity = "Unknown"
    best_distance = float("inf")

    for identity, gallery_embedding in gallery.items():
        distance = float(
            np.linalg.norm(embedding - gallery_embedding)
        )

        if distance < best_distance:
            best_distance = distance
            best_identity = identity

    if best_distance > threshold:
        best_identity = "Unknown"

    return best_identity, best_distance


def main():
    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT}")

    with open(SPLIT_FILE, "r", encoding="utf-8") as file:
        splits = json.load(file)

    train_ids = set(splits["train"])
    validation_ids = set(splits["validation"])
    test_ids = set(splits["test"])

    # Enrol identities from training data only.
    enrolled_ids = [
        identity for identity in train_ids
        if len(list((DATASET_DIR / identity).glob("*.jpg"))) >= 2
    ]

    # Test identities are not enrolled.
    known_test_ids = [
        identity for identity in test_ids
        if identity in enrolled_ids
    ]

    unknown_test_ids = [
        identity for identity in test_ids
        if identity not in enrolled_ids
    ]

    model = load_model()
    gallery = build_gallery(model, enrolled_ids)

    correct = 0
    total = 0
    known_correct = 0
    known_total = 0
    unknown_rejected = 0

    results = []

    for identity in known_test_ids:
        folder = DATASET_DIR / identity

        for image_path in sorted(folder.glob("*.jpg"))[:3]:
            embedding = get_embedding(model, image_path)
            predicted, distance = identify(embedding, gallery)

            is_correct = predicted == identity
            correct += int(is_correct)
            total += 1
            known_correct += int(is_correct)
            known_total += 1

            results.append({
                "true_identity": identity,
                "predicted_identity": predicted,
                "distance": distance,
                "correct": is_correct
            })

    for identity in unknown_test_ids:
        folder = DATASET_DIR / identity

        for image_path in sorted(folder.glob("*.jpg"))[:3]:
            embedding = get_embedding(model, image_path)
            predicted, distance = identify(embedding, gallery)

            rejected = predicted == "Unknown"
            correct += int(rejected)
            total += 1
            unknown_rejected += int(rejected)

            results.append({
                "true_identity": "Unknown",
                "predicted_identity": predicted,
                "distance": distance,
                "correct": rejected
            })

    output = {
        "threshold": THRESHOLD,
        "enrolled_identities": len(gallery),
        "known_test_images": known_total,
        "known_identification_accuracy": (
            known_correct / known_total if known_total else 0
        ),
        "unknown_rejection_rate": (
            unknown_rejected / (
                sum(
                    len(list((DATASET_DIR / identity).glob("*.jpg"))[:3])
                    for identity in unknown_test_ids
                )
            ) if unknown_test_ids else 0
        ),
        "overall_accuracy": correct / total if total else 0,
        "results": results
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "identification_results.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=2)

    print("Identification evaluation completed.")
    print(f"Enrolled identities: {len(gallery)}")
    print(f"Test images: {total}")
    print(f"Overall accuracy: {output['overall_accuracy']:.4f}")
    print(f"Results saved to: {output_path}")


if __name__ == "__main__":
    main()
