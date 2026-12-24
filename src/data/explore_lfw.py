import json
import os
from collections import Counter

from PIL import Image
import matplotlib.pyplot as plt

# Dataset location
DATASET_PATH = "dataset/lfw"

# Collect identity folders
identities = [
    folder for folder in os.listdir(DATASET_PATH)
    if os.path.isdir(os.path.join(DATASET_PATH, folder))
]

# Count images for each identity
image_counts = {}

for identity in identities:
    identity_path = os.path.join(DATASET_PATH, identity)

    images = [
        file for file in os.listdir(identity_path)
        if file.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    image_counts[identity] = len(images)

# Dataset statistics
total_images = sum(image_counts.values())

print("Total identities:", len(identities))
print("Total images:", total_images)
print("Average images per identity:", total_images / len(identities))
print("Minimum images per identity:", min(image_counts.values()))
print("Maximum images per identity:", max(image_counts.values()))

# Display top 10 identities
top_identities = Counter(image_counts).most_common(10)

print("\nTop 10 identities:")
for name, count in top_identities:
    print(name, ":", count)

# Plot image distribution
plt.figure(figsize=(12, 6))
plt.hist(image_counts.values(), bins=30)
plt.xlabel("Number of images per identity")
plt.ylabel("Number of identities")
plt.title("LFW Identity Image Distribution")
plt.savefig("outputs/plots/identity_distribution.png")
plt.show()
# Count training identities eligible for triplet training
with open("dataset/metadata/identity_splits.json", "r") as file:
    splits = json.load(file)

train_identities = splits["train"]

at_least_2 = sum(
    1 for identity in train_identities
    if image_counts[identity] >= 2
)

at_least_3 = sum(
    1 for identity in train_identities
    if image_counts[identity] >= 3
)

print("\nTriplet training eligibility:")
print("Identities with at least 2 images:", at_least_2)
print("Identities with at least 3 images:", at_least_3)