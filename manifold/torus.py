import torch
import numpy as np

class Torus:
    """
    A class representing the torus manifold
    """
    name = 'Torus'

    @classmethod
    def exp(cls, x, v):
        """
        Exponential map on the torus.
        
        Args:
            x (torch.Tensor): Base point.
            v (torch.Tensor): Tangent vector.
        
        Returns:
            torch.Tensor: The result of moving from x in the direction of v, wrapped within [0, 2π].
        """
        return (x + v).remainder(2 * np.pi)

    @classmethod
    def log(cls, x, y):
        """
        Logarithm map on the torus.
        
        Args:
            x (torch.Tensor): Base point.
            y (torch.Tensor): Target point.
        
        Returns:
            torch.Tensor: The shortest tangent vector from x to y.
        """
        v = (y - x).remainder(2 * np.pi)
        v[v > np.pi] -= 2 * np.pi
        return v

    @classmethod
    def expt(cls, x, v, t):
        """
        Scaled exponential map for geodesic interpolation.
        
        Args:
            x (torch.Tensor): Base point.
            v (torch.Tensor): Tangent vector.
            t (torch.Tensor): Scaling factor.
        
        Returns:
            tuple: Updated points and unchanged tangent vector.
        """
        return cls.exp(x, t[:, None] * v), v

    @classmethod
    def projx(cls, x):
        """
        Projects a point onto the torus, ensuring it remains within [0, 2π].
        
        Args:
            x (torch.Tensor): Input point.
        
        Returns:
            torch.Tensor: Wrapped coordinate in [0, 2π].
        """
        return x.remainder(2 * np.pi)

    @classmethod
    def proju(cls, x, v):
        """
        Projects a tangent vector onto the tangent space of the torus.
        
        Args:
            x (torch.Tensor): Base point.
            v (torch.Tensor): Tangent vector.
        
        Returns:
            torch.Tensor: The unchanged tangent vector.
        """
        return v 

    @classmethod
    def phi(cls, x):
        """
        The map phi that maps points onto the torus by taking their remainder with 2π.
        
        Args:
            x (torch.Tensor): Input points.
        
        Returns:
            torch.Tensor: Wrapped points in [0, 2π].
        """
        return torch.remainder(x, 2 * torch.pi)

    @classmethod
    def psi(cls, x):
        """
        The map psi
        
        Args:
            x (torch.Tensor): Input tensor.
        
        Returns:
            torch.Tensor: Same as input.
        """
        return x

    @classmethod
    def grad_phi(cls, x):
        """
        Computes the Jacobian of the phi function.
        
        Args:
            x (torch.Tensor): Input tensor.
        
        Returns:
            torch.Tensor: Identity matrix of appropriate shape.
        """
        out = torch.eye(x.size(-1), device=x.device, dtype=x.dtype)
        out = out.reshape((1, x.size(-1), x.size(-1)))
        return out.repeat(x.size(0), 1, 1)

    @classmethod
    def tr_hess_phi(cls, x):
        """
        Computes the trace of the Hessian of phi, which is zero.
        
        Args:
            x (torch.Tensor): Input tensor.
        
        Returns:
            int: Zero, as the Hessian is zero everywhere.
        """
        return 0

    @classmethod
    def loss(cls, x, model_drift, model_diff=None, beta_scheduler=None, sample_phase=False, x_t_eig=None):
        """
        Computes the loss function for drift modeling based on time evolution of points on the torus.
        
        Args:
            x (torch.Tensor): Input points.
            model_drift (callable): Function modeling the drift term.
            model_diff (callable, optional): There should not be a diffusion model for the torus.
            beta_scheduler (None): Scheduler for beta parameters.
            sample_phase (bool, optional): Whether to return sampled values instead of computing loss.
            x_t_eig (None): This is only for SO(n) and U(n)
        
        Returns:
            torch.Tensor or tuple: Loss value or sampled drift target and points.
        """
        t = torch.rand((x.shape[0], 1), dtype=x.dtype, device=x.device).clamp(1e-8, 1 - 1e-8)
        if beta_scheduler:
            int_beta_r = beta_scheduler.integrate(1 - t)
        else:
            int_beta_r = 1 - t
        
        xe = cls.psi(x)
        mu_t = xe * torch.exp(-0.5 * (int_beta_r))
        var_t = -torch.expm1(-(int_beta_r))
        
        xe_t = torch.randn_like(xe) * var_t ** 0.5 + mu_t
        x_t = cls.phi(xe_t)
        
        beta_t = beta_scheduler.step(1 - t)
        drift_target = -(xe_t - mu_t) / var_t.clamp_min(1e-10)
        drift_target = 0.5 * beta_t * xe_t + 2 * beta_t * drift_target
        
        if sample_phase:
            return drift_target, x_t
        else:
            f_x_t = model_drift(x_t, t)
        
        drift_loss = torch.mean(var_t * ((drift_target - f_x_t) ** 2))
        return drift_loss, None
