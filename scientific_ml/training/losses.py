import torch
from scientific_ml.physics.conditions import (
    initial_temperature,
    boundary_temperature
)


def total_loss(model, interior, initial, boundary):
    physics_loss = model.physics_loss(interior)

    initial_prediction = model(initial)
    initial_target = initial_temperature(initial)
    initial_loss = torch.mean(
        (initial_prediction - initial_target) ** 2
    )

    boundary_prediction = model(boundary)
    boundary_target = boundary_temperature(boundary)
    boundary_loss = torch.mean(
        (boundary_prediction - boundary_target) ** 2
    )

    total = physics_loss + initial_loss + boundary_loss

    return total, {
        "physics": physics_loss,
        "initial": initial_loss,
        "boundary": boundary_loss
    }