import os
import json
import random
import torch
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_curve, auc, accuracy_score,
    confusion_matrix, classification_report
)
from PIL import Image
from torchvision import transforms

from src.models.face_model import FaceEmbeddingNet

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ROOT = "dataset/lfw"

transform = transforms.Compose([
    transforms.Resize((112, 112)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])


def load_model():
    model = FaceEmbeddingNet(128).to(DEVICE)
    model.load_state_dict(
        torch.load("outputs/weights/face_model.pth", map_location=DEVICE)
    )
    model.eval()
    return model


def get_embedding(model, image_path):
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        embedding = model(image)

    return embedding.squeeze(0).cpu().numpy()


def main():
    model = load_model()

    with open("dataset/metadata/identity_splits.json") as f:
        splits = json.load(f)

    identities = splits["test"]

    pairs = []
    labels = []

    random.seed(42)

    for identity in identities:
        folder = os.path.join(ROOT, identity)

        images = [
            os.path.join(folder, name)
            for name in os.listdir(folder)
            if name.lower().endswith((".jpg", ".jpeg", ".png"))
        ]

        if len(images) >= 2:
            first, second = random.sample(images, 2)
            pairs.append((first, second))
            labels.append(1)

    for _ in range(len(pairs)):
        id1, id2 = random.sample(identities, 2)

        folder1 = os.path.join(ROOT, id1)
        folder2 = os.path.join(ROOT, id2)

        images1 = [x for x in os.listdir(folder1) if x.lower().endswith(".jpg")]
        images2 = [x for x in os.listdir(folder2) if x.lower().endswith(".jpg")]

        if images1 and images2:
            pairs.append((
                os.path.join(folder1, random.choice(images1)),
                os.path.join(folder2, random.choice(images2))
            ))
            labels.append(0)

    distances = []

    for path1, path2 in pairs:
        emb1 = get_embedding(model, path1)
        emb2 = get_embedding(model, path2)

        distances.append(np.linalg.norm(emb1 - emb2))

    distances = np.array(distances)
    labels = np.array(labels)

    fpr, tpr, thresholds = roc_curve(labels, -distances)
    roc_auc = auc(fpr, tpr)

    accuracies = [
        accuracy_score(labels, distances < threshold)
        for threshold in np.linspace(0, 2, 201)
    ]

    best_index = np.argmax(accuracies)
    best_threshold = np.linspace(0, 2, 201)[best_index]

    predictions = (distances < best_threshold).astype(int)

    print("Verification Accuracy:", accuracies[best_index])
    print("ROC AUC:", roc_auc)
    print("Best Threshold:", best_threshold)
    print("Confusion Matrix:\n", confusion_matrix(labels, predictions))
    print(classification_report(labels, predictions))

    os.makedirs("outputs/plots", exist_ok=True)

    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    plt.plot([0, 1], [0, 1], "--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Face Verification ROC Curve")
    plt.legend()
    plt.savefig("outputs/plots/roc_curve.png")
    plt.show()


if __name__ == "__main__":
    main()