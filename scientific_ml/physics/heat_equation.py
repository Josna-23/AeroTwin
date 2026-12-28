import torch


def heat_equation_2d(T_xx, T_yy, T_t, alpha):
    """
    Calculate the 2D heat equation residual.
    """
    return T_t - alpha * (T_xx + T_yy)


def heat_equation_3d(T_xx, T_yy, T_zz, T_t, alpha):
    """
    Calculate the 3D heat equation residual.
    """
    return T_t - alpha * (T_xx + T_yy + T_zz)


if __name__ == "__main__":
    alpha = 0.01

    T_xx = torch.tensor(2.0)
    T_yy = torch.tensor(2.0)
    T_zz = torch.tensor(2.0)
    T_t = torch.tensor(0.06)

    residual = heat_equation_3d(
        T_xx, T_yy, T_zz, T_t, alpha
    )

    print("3D Heat Equation Residual:", residual.item())