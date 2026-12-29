import os

os.environ["DDE_BACKEND"] = "pytorch"

import deepxde as dde
import numpy as np


def generate_collocation_points(num_points=5000):
    geometry = dde.geometry.Cuboid(
        [0, 0, 0], [1, 1, 1]
    )

    time = dde.geometry.TimeDomain(0, 1)

    space_time = dde.geometry.GeometryXTime(
        geometry, time
    )

    return space_time.random_points(num_points)


if __name__ == "__main__":
    points = generate_collocation_points(5000)

    print("Collocation Points Shape:", points.shape)
    print("First 5 Points:\n", points[:5])
    print("Minimum Values:", np.min(points, axis=0))
    print("Maximum Values:", np.max(points, axis=0))