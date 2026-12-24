from triplet_dataset import TripletDataset

dataset = TripletDataset(
    root_dir="dataset/lfw",
    split_file="dataset/metadata/identity_splits.json",
    split="train"
)

print("Total triplets:", len(dataset))

anchor, positive, negative = dataset[0]

print("Anchor shape:", anchor.shape)
print("Positive shape:", positive.shape)
print("Negative shape:", negative.shape)