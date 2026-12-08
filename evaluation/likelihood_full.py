import numpy as np
import torch
import likelihood as lk


class likelihood_fullAAT(lk.likelihood):
    """Drop-in replacement for likelihood.likelihood.

    Changes from the original:
    - uses the full sigma(t)^2 * A A^T in the likelihood covariance instead of its diagonal;
    - y_sum is the stamp's own y-band flux, not batch_size times it.
    score() is inherited unchanged.
    """

    def __init__(self, rubin_im, rubin_var, x_shape, sde, device='cuda'):
        B, C, H, W = x_shape
        self.device, self.sde = device, sde
        y = torch.from_numpy(np.ascontiguousarray(rubin_im[-1][None, None]).astype(np.float32))  # (1,1,35,35)
        var = rubin_var[-1].astype(np.float64).ravel()                                          # (M,)
        bad = ~np.isfinite(var) | (var <= 0)
        if bad.any():                                   # masked pixels: effectively ignore them
            var[bad] = 1e6 * var[~bad].max()
        self.y_in = y.repeat(B, 1, 1, 1)
        params = dict(lk.A_params)                      # copy: do not mutate the module-level dict
        params['y_sum'] = y.sum()
        self.A = lk.make_forward_model(**params)
        with torch.no_grad():
            J = torch.func.jacrev(lambda a: self.A(a[None]).squeeze(0))(
                torch.ones(C, H, W, device=device))
        J = J.reshape(-1, C * H * W).double().cpu().numpy()                 # dense A, (M, D)
        Bw = J / np.sqrt(var)[:, None]                                       # C^{-1/2} A
        kappa, Wm = np.linalg.eigh(Bw @ Bw.T)                                # on CPU (avoids cuSOLVER)
        self.isq = torch.tensor(1 / np.sqrt(var), dtype=torch.float32, device=device)
        self.Wm = torch.tensor(Wm, dtype=torch.float32, device=device)
        self.kappa = torch.tensor(np.clip(kappa, 0, None), dtype=torch.float32, device=device)

    def LL(self, x, t):
        sig2 = self.sde.sigma(t[0]) ** 2
        r = (self.y_in.to(self.device) - self.A(x)).flatten(1) * self.isq   # C^{-1/2}(y - Ax)
        u = r @ self.Wm
        return -0.5 * (u ** 2 / (1 + sig2 * self.kappa)).sum(1)             # -1/2 r^T (C + s^2 AA^T)^{-1} r