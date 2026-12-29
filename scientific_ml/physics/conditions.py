import torch
import math


def initial_temperature(coordinates):
    x = coordinates[:, 0:1]
    y = coordinates[:, 1:2]
    z = coordinates[:, 2:3]

    return (
        torch.sin(math.pi * x)
        * torch.sin(math.pi * y)
        * torch.sin(math.pi * z)
    )


def boundary_temperature(coordinates):
    return torch.zeros_like(coordinates[:, 0:1])


if __name__ == "__main__":
    initial_points = torch.tensor([
        [0.5, 0.5, 0.5, 0.0],
        [0.0, 0.5, 0.5, 0.0]
    ])

    boundary_points = torch.tensor([
        [0.0, 0.5, 0.5, 0.5],
        [1.0, 0.5, 0.5, 0.5]
    ])

    print("Initial temperatures:")
    print(initial_temperature(initial_points))

    print("Boundary temperatures:")
    print(boundary_temperature(boundary_points))