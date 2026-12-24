import torch
from face_model import FaceEmbeddingNet

model = FaceEmbeddingNet()

dummy_input = torch.randn(4, 3, 112, 112)

output = model(dummy_input)

print("Output shape:", output.shape)
print("Embedding norms:", torch.norm(output, p=2, dim=1))
print("Parameters:", sum(p.numel() for p in model.parameters()))