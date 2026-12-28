import torch


def generate_coordinates(num_points=1000):

    # Generate random spatial coordinates
    x = torch.rand(num_points, 1)
    y = torch.rand(num_points, 1)
    z = torch.rand(num_points, 1)

    # Generate random time values
    t = torch.rand(num_points, 1)

    # Combine all coordinates
    coordinates = torch.cat(
        [x, y, z, t], dim=1
    )

    return coordinates


if __name__ == "__main__":

    torch.manual_seed(42)

    coordinates = generate_coordinates(1000)

    print("Coordinate Shape:", coordinates.shape)

    print("\nFirst 5 Coordinates:")
    print(coordinates[:5])