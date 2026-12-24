import os
import sys
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

sys.path.append(os.path.abspath("."))

from src.data.triplet_dataset import TripletDataset
from src.models.face_model import FaceEmbeddingNet
from src.training.triplet_loss import TripletLoss


def main():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    train_dataset = TripletDataset(
        "dataset/lfw",
        "dataset/metadata/identity_splits.json",
        split="train"
    )

    val_dataset = TripletDataset(
        "dataset/lfw",
        "dataset/metadata/identity_splits.json",
        split="validation"
    )

    train_loader = DataLoader(
        train_dataset, batch_size=16, shuffle=True, num_workers=0
    )

    val_loader = DataLoader(
        val_dataset, batch_size=16, shuffle=False, num_workers=0
    )

    model = FaceEmbeddingNet(embedding_size=128).to(device)

    criterion = TripletLoss(margin=0.5)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    epochs = 5
    train_losses = []
    val_losses = []
    best_val_loss = float("inf")

    for epoch in range(epochs):

        model.train()
        running_loss = 0.0

        for anchor, positive, negative in train_loader:

            anchor = anchor.to(device)
            positive = positive.to(device)
            negative = negative.to(device)

            optimizer.zero_grad()

            anchor_out = model(anchor)
            positive_out = model(positive)
            negative_out = model(negative)

            loss = criterion(
                anchor_out, positive_out, negative_out
            )

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        train_loss = running_loss / len(train_loader)
        train_losses.append(train_loss)

        model.eval()
        val_running_loss = 0.0

        with torch.no_grad():
            for anchor, positive, negative in val_loader:

                anchor = anchor.to(device)
                positive = positive.to(device)
                negative = negative.to(device)

                loss = criterion(
                    model(anchor),
                    model(positive),
                    model(negative)
                )

                val_running_loss += loss.item()

        val_loss = val_running_loss / len(val_loader)
        val_losses.append(val_loss)

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Validation Loss: {val_loss:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss

            os.makedirs("outputs/weights", exist_ok=True)

            torch.save(
                model.state_dict(),
                "outputs/weights/face_model.pth"
            )

    os.makedirs("outputs/plots", exist_ok=True)

    plt.plot(train_losses, label="Training Loss")
    plt.plot(val_losses, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Triplet Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.savefig("outputs/plots/loss_curve.png")
    plt.show()


if __name__ == "__main__":
    main()