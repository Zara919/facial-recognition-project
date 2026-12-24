import os
import json
from sklearn.model_selection import train_test_split

DATASET_PATH = "dataset/lfw"
OUTPUT_PATH = "dataset/metadata"

# Get all identity names
identities = sorted([
    name for name in os.listdir(DATASET_PATH)
    if os.path.isdir(os.path.join(DATASET_PATH, name))
])

# First split: 70% training, 30% remaining
train_ids, remaining_ids = train_test_split(
    identities,
    test_size=0.30,
    random_state=42
)

# Second split: 15% validation, 15% testing
val_ids, test_ids = train_test_split(
    remaining_ids,
    test_size=0.50,
    random_state=42
)

# Store the splits
splits = {
    "train": train_ids,
    "validation": val_ids,
    "test": test_ids
}

os.makedirs(OUTPUT_PATH, exist_ok=True)

output_file = os.path.join(OUTPUT_PATH, "identity_splits.json")

with open(output_file, "w") as file:
    json.dump(splits, file, indent=4)

print("Training identities:", len(train_ids))
print("Validation identities:", len(val_ids))
print("Testing identities:", len(test_ids))

print("\nIdentity overlap checks:")
print("Train/Validation:", len(set(train_ids) & set(val_ids)))
print("Train/Test:", len(set(train_ids) & set(test_ids)))
print("Validation/Test:", len(set(val_ids) & set(test_ids)))

print("\nSplits saved to:", output_file)