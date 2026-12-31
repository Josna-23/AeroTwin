import torch
from scientific_ml.models.pinn_model import PINNModel

def predict_temperature(x, y, z, t):
    model = PINNModel()
    model.load_state_dict(torch.load(
        "temperature_model.pth",
        map_location="cpu",
        weights_only=True
    ))
    model.eval()

    point = torch.tensor(
        [[x, y, z, t]], dtype=torch.float32
    )

    with torch.no_grad():
        temperature = model(point)

    return temperature.item()

if __name__ == "__main__":
    x = float(input("Enter x: "))
    y = float(input("Enter y: "))
    z = float(input("Enter z: "))
    t = float(input("Enter time: "))

    temperature = predict_temperature(x, y, z, t)

    print(f"Predicted Temperature: {temperature:.6f}")