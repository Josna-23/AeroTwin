import torch
from scientific_ml.prediction.predict_temperature import predict_temperature
from scientific_ml.visualization.compare_heatmaps import exact_temperature

def analyze_prediction(x, y, z, t):
    predicted = predict_temperature(x, y, z, t)

    x_tensor = torch.tensor(x, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.float32)
    z_tensor = torch.tensor(z, dtype=torch.float32)
    t_tensor = torch.tensor(t, dtype=torch.float32)

    actual = exact_temperature(
        x_tensor, y_tensor, z_tensor, t_tensor
    ).item()

    absolute_error = abs(actual - predicted)

    print("\nTemperature Analysis")
    print("------------------------")
    print(f"Predicted Temperature: {predicted:.6f}")
    print(f"Exact Temperature: {actual:.6f}")
    print(f"Absolute Error: {absolute_error:.6f}")

    if abs(actual) > 1e-8:
        percentage_error = (absolute_error / abs(actual)) * 100
        print(f"Percentage Error: {percentage_error:.2f}%")
    else:
        print("Percentage Error: N/A (exact value near zero)")

if __name__ == "__main__":
    x = float(input("Enter x: "))
    y = float(input("Enter y: "))
    z = float(input("Enter z: "))
    t = float(input("Enter time: "))

    analyze_prediction(x, y, z, t)