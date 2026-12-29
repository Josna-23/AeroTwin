import torch
from scientific_ml.models.temperature_network import TemperatureNetwork


class PINNModel(TemperatureNetwork):

    def __init__(self):
        super().__init__()

    def physics_residual(self, coordinates, alpha=0.01):

        coordinates = coordinates.detach().clone()
        coordinates.requires_grad_(True)

        temperature = self(coordinates)

        gradients = torch.autograd.grad(
            temperature,
            coordinates,
            grad_outputs=torch.ones_like(temperature),
            create_graph=True
        )[0]

        T_x = gradients[:, 0:1]
        T_y = gradients[:, 1:2]
        T_z = gradients[:, 2:3]
        T_t = gradients[:, 3:4]

        T_xx = torch.autograd.grad(
            T_x, coordinates,
            grad_outputs=torch.ones_like(T_x),
            create_graph=True
        )[0][:, 0:1]

        T_yy = torch.autograd.grad(
            T_y, coordinates,
            grad_outputs=torch.ones_like(T_y),
            create_graph=True
        )[0][:, 1:2]

        T_zz = torch.autograd.grad(
            T_z, coordinates,
            grad_outputs=torch.ones_like(T_z),
            create_graph=True
        )[0][:, 2:3]

        residual = T_t - alpha * (T_xx + T_yy + T_zz)

        return residual

    def physics_loss(self, coordinates):

        residual = self.physics_residual(coordinates)

        return torch.mean(residual ** 2)


if __name__ == "__main__":

    model = PINNModel()

    coordinates = torch.rand(1000, 4)

    loss = model.physics_loss(coordinates)

    print("Physics Loss:", loss.item())