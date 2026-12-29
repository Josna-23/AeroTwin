import torch
from scientific_ml.models.pinn_model import PINNModel
from scientific_ml.training.losses import total_loss

torch.manual_seed(42)
model = PINNModel()

interior = torch.rand(1000, 4)

initial = torch.rand(100, 4)
initial[:, 3] = 0

boundary = torch.rand(100, 4)
boundary[:50, 0] = 0
boundary[50:, 0] = 1

loss, parts = total_loss(
    model, interior, initial, boundary
)

for name, value in parts.items():
    print(f"{name} loss: {value.item():.6f}")

print(f"Total loss: {loss.item():.6f}")

loss.backward()
print("Backward pass successful")