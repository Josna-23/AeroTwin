import torch
from scientific_ml.models.pinn_model import PINNModel
from scientific_ml.training.losses import total_loss
from scientific_ml.physics.conditions import initial_temperature


def train():
    torch.manual_seed(42)
    model = PINNModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    interior = torch.rand(500, 4)
    initial = torch.rand(200, 4)
    initial[:, 3] = 0

    boundary = torch.rand(300, 4)
    for i in range(6):
        boundary[i*50:(i+1)*50, i//2] = i % 2

    for epoch in range(501):
        optimizer.zero_grad()

        loss, parts = total_loss(
            model, interior, initial, boundary
        )

        loss.backward()
        optimizer.step()

        if epoch % 100 == 0:
            print(f"Epoch {epoch}: Loss = {loss.item():.6f}")

    torch.save(model.state_dict(), "temperature_model.pth")
    print("Model saved successfully")


if __name__ == "__main__":
    train()