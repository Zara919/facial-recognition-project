
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from src.models.face_model import FaceEmbeddingNet


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "outputs" / "weights" / "face_model_semihard_v2.pth"
GALLERY_PATH = PROJECT_ROOT / "backend" / "gallery" / "gallery.json"


class RecognitionService:

    def __init__(self, threshold=0.6):
        self.device = torch.device("cpu")
        self.threshold = threshold

        self.model = FaceEmbeddingNet(embedding_size=128).to(self.device)

        checkpoint = torch.load(
            MODEL_PATH,
            map_location=self.device,
            weights_only=False
        )

        if isinstance(checkpoint, dict):
            if "model_state_dict" in checkpoint:
                state_dict = checkpoint["model_state_dict"]
            elif "model_state" in checkpoint:
                state_dict = checkpoint["model_state"]
            else:
                state_dict = checkpoint
        else:
            state_dict = checkpoint

        self.model.load_state_dict(state_dict)
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize((112, 112)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.5, 0.5, 0.5],
                std=[0.5, 0.5, 0.5]
            )
        ])

        cascade_dir = cv2.data.haarcascades

        frontal_path = (
            cascade_dir + "haarcascade_frontalface_default.xml"
        )

        profile_path = (
            cascade_dir + "haarcascade_profileface.xml"
        )

        self.frontal_detector = cv2.CascadeClassifier(frontal_path)
        self.profile_detector = cv2.CascadeClassifier(profile_path)

        if self.frontal_detector.empty():
            raise RuntimeError("Could not load frontal face detector.")

        if self.profile_detector.empty():
            raise RuntimeError("Could not load profile face detector.")

        GALLERY_PATH.parent.mkdir(parents=True, exist_ok=True)

        if not GALLERY_PATH.exists():
            GALLERY_PATH.write_text("{}", encoding="utf-8")

        self.gallery = self.load_gallery()

    def load_gallery(self):
        with open(GALLERY_PATH, "r", encoding="utf-8") as file:
            gallery = json.load(file)

        return gallery if isinstance(gallery, dict) else {}

    def save_gallery(self):
        with open(GALLERY_PATH, "w", encoding="utf-8") as file:
            json.dump(self.gallery, file)

    def get_embedding(self, face_rgb):
        image = Image.fromarray(face_rgb).convert("RGB")
        tensor = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            embedding = self.model(tensor)

        return embedding.squeeze(0).cpu().numpy()

    def detect_faces(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        all_faces = []

        # Detect frontal faces
        frontal_faces = self.frontal_detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=7,
            minSize=(70, 70)
        )

        all_faces.extend(list(frontal_faces))

        # Detect side profiles facing one direction
        profile_faces = self.profile_detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(70, 70)
        )

        all_faces.extend(list(profile_faces))

        # Flip image to detect profiles facing the opposite direction
        flipped_gray = cv2.flip(gray, 1)

        flipped_faces = self.profile_detector.detectMultiScale(
            flipped_gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(70, 70)
        )

        image_width = gray.shape[1]

        for (x, y, w, h) in flipped_faces:
            original_x = image_width - (x + w)
            all_faces.append((original_x, y, w, h))

        if not all_faces:
            return []

        # Remove duplicate overlapping detections
        all_faces = sorted(
            all_faces,
            key=lambda box: box[2] * box[3],
            reverse=True
        )

        filtered_faces = []

        for face in all_faces:
            x1, y1, w1, h1 = face
            keep = True

            for existing in filtered_faces:
                x2, y2, w2, h2 = existing

                left = max(x1, x2)
                top = max(y1, y2)
                right = min(x1 + w1, x2 + w2)
                bottom = min(y1 + h1, y2 + h2)

                intersection = max(0, right - left) * max(0, bottom - top)

                area1 = w1 * h1
                area2 = w2 * h2

                union = area1 + area2 - intersection

                iou = intersection / union if union > 0 else 0

                if iou > 0.40:
                    keep = False
                    break

            if keep:
                filtered_faces.append(face)

        return filtered_faces

    def recognize_frame(self, frame):
        results = []

        faces = self.detect_faces(frame)

        for (x, y, w, h) in faces:
            face = frame[y:y + h, x:x + w]

            if face.size == 0:
                continue

            face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            embedding = self.get_embedding(face_rgb)

            best_name = "Unknown"
            best_distance = float("inf")

            for name, stored_embedding in self.gallery.items():
                stored = np.asarray(
                    stored_embedding,
                    dtype=np.float32
                )

                if stored.shape != embedding.shape:
                    continue

                distance = float(
                    np.linalg.norm(embedding - stored)
                )

                if distance < best_distance:
                    best_distance = distance
                    best_name = name

            if best_distance > self.threshold:
                best_name = "Unknown"

            results.append({
                "name": best_name,
                "distance": round(best_distance, 4)
                if np.isfinite(best_distance) else None,
                "box": {
                    "x": int(x),
                    "y": int(y),
                    "width": int(w),
                    "height": int(h)
                }
            })

        return results

    def enroll_person(self, name, images):
        embeddings = []

        for image in images:
            if image is None or image.size == 0:
                continue

            if len(image.shape) == 2:
                face_rgb = cv2.cvtColor(
                    image,
                    cv2.COLOR_GRAY2RGB
                )
            else:
                face_rgb = cv2.cvtColor(
                    image,
                    cv2.COLOR_BGR2RGB
                )

            faces = self.detect_faces(image)

            if len(faces) > 0:
                x, y, w, h = max(
                    faces,
                    key=lambda box: box[2] * box[3]
                )

                face_rgb = face_rgb[y:y + h, x:x + w]

            if face_rgb.size == 0:
                continue

            embeddings.append(self.get_embedding(face_rgb))

        if not embeddings:
            raise ValueError(
                "No usable face images were provided."
            )

        average = np.mean(embeddings, axis=0)
        average = average / (
            np.linalg.norm(average) + 1e-10
        )

        self.gallery[name] = average.tolist()
        self.save_gallery()

        return {
            "name": name,
            "images_used": len(embeddings),
            "message": "Person enrolled successfully."
        }

    def get_gallery(self):
        return [
            {"name": name}
            for name in self.gallery.keys()
        ]
