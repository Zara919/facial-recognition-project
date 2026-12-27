
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.face_model import FaceEmbeddingNet

CUSTOM_DIR = PROJECT_ROOT / "dataset" / "custom_faces"
CHECKPOINT = PROJECT_ROOT / "outputs" / "weights" / "face_model_semihard_v2.pth"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "reports"

THRESHOLD = 0.6
DEVICE = torch.device("cpu")

transform = transforms.Compose([
    transforms.Resize((112, 112)),
    transforms.ToTensor(),
    transforms.Normalize([0.5] * 3, [0.5] * 3)
])


def load_model():
    model = FaceEmbeddingNet(embedding_size=128).to(DEVICE)
    checkpoint = torch.load(
        CHECKPOINT, map_location=DEVICE, weights_only=False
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


def detect_face(image_path):
    image = cv2.imread(str(image_path))
    if image is None:
        return None

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    faces = cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
    )

    if len(faces) == 0:
        return None

    x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
    face = image[y:y + h, x:x + w]
    return Image.fromarray(cv2.cvtColor(face, cv2.COLOR_BGR2RGB))


def get_embedding(model, image):
    tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        embedding = model(tensor).cpu().numpy()[0]

    return embedding / (np.linalg.norm(embedding) + 1e-10)


def main():
    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"Checkpoint missing: {CHECKPOINT}")

    model = load_model()
    gallery = {}

    # Build a separate temporary gallery from enrollment images.
    for person_dir in sorted(CUSTOM_DIR.iterdir()):
        if not person_dir.is_dir():
            continue

        enroll_dir = person_dir / "enroll"
        if not enroll_dir.exists():
            continue

        embeddings = []

        for path in sorted(enroll_dir.iterdir()):
            if path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue

            face = detect_face(path)
            if face is not None:
                embeddings.append(get_embedding(model, face))

        if embeddings:
            average = np.mean(embeddings, axis=0)
            gallery[person_dir.name] = average / (
                np.linalg.norm(average) + 1e-10
            )

    results = []
    total = 0
    correct = 0
    detected = 0

    for person_dir in sorted(CUSTOM_DIR.iterdir()):
        if not person_dir.is_dir():
            continue

        test_dir = person_dir / "test"
        if not test_dir.exists():
            continue

        for path in sorted(test_dir.iterdir()):
            if path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue

            total += 1
            face = detect_face(path)

            if face is None:
                results.append({
                    "true_identity": person_dir.name,
                    "prediction": "No face detected",
                    "correct": False
                })
                continue

            detected += 1
            embedding = get_embedding(model, face)

            distances = {
                name: float(np.linalg.norm(embedding - vector))
                for name, vector in gallery.items()
            }

            if distances:
                prediction = min(distances, key=distances.get)
                distance = distances[prediction]

                if distance > THRESHOLD:
                    prediction = "Unknown"
            else:
                prediction = "Unknown"
                distance = None

            is_correct = prediction == person_dir.name
            correct += int(is_correct)

            results.append({
                "true_identity": person_dir.name,
                "prediction": prediction,
                "distance": distance,
                "correct": is_correct
            })

    report = {
        "threshold": THRESHOLD,
        "total_test_images": total,
        "faces_detected": detected,
        "correct_predictions": correct,
        "overall_accuracy": correct / total if total else 0,
        "accuracy_on_detected_faces": correct / detected if detected else 0,
        "results": results
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "custom_dataset_results.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    print("Custom dataset evaluation completed.")
    print(f"Test images: {total}")
    print(f"Faces detected: {detected}")
    print(f"Correct predictions: {correct}")
    print(f"Overall accuracy: {report['overall_accuracy']:.2%}")
    print(f"Report saved to: {output_path}")


if __name__ == "__main__":
    main()
