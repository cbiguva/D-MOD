"""D-MOD and the baselines (our implementations), batched.

Every function takes a Ctx and its hyperparameters and returns (B, 1, H, W) complex.
Each batch element owns its noise stream, so a result does not depend on the batch size.
"""
from dataclasses import dataclass

import numpy as np
import torch

from .core import Denoiser, Sense, edm_sigmas, randn, to_complex, to_realimag


@dataclass
class Ctx:
    op: Sense
    atb: torch.Tensor
    kus: torch.Tensor
    den: Denoiser
    gens: list
    H: int
    W: int
    device: torch.device

    @property
    def B(self):
        return self.atb.shape[0]

    def noise(self, shape, dtype):
        return randn(self.gens, shape, dtype, self.device)

    def latents(self, sigma):
        return self.noise((2, self.H, self.W), torch.float32).to(torch.float64) * sigma


def dmod(ctx, T=30, S=5, K=1, L=10, sigma_max=5.0, sigma_min=0.005, rho=7, eta=0.01, sigma_th=0.1, cg_init="denoised",
         trace=None, alpha=1.0, init="zero", trace_den=None, stop_level=None):
    """sigma_th: S=1 above this level, S below it. None keeps S at every level.

    init="atb" starts from A^H y renoised at sigma_max (as SNORE-P starts from A^H y), for sigma_max below 5.
    alpha < 1 damps the prior target to x_k + alpha (D - x_k), as SNORE-P's alpha does (diagnostic only).

    cg_init: "denoised" starts CG at the averaged denoiser output (default); "xk" at the current iterate.
    trace(k, x_k, x_k+1, target, sigma) is called after every solve; trace_den(k, D, sigma) with the S denoiser
    outputs (B, S, 2, H, W) before averaging. stop_level returns the iterate entering that level (warm starts).
    """
    t = edm_sigmas(T, sigma_max, sigma_min, rho, ctx.device)
    n = torch.ones_like(t, dtype=torch.long) * S if sigma_th is None else torch.where(t <= sigma_th, S, 1)

    def renoise(x, sigma, m):
        x = x.unsqueeze(1).expand(-1, m, -1, -1, -1)
        x = torch.cat((x.real, x.imag), dim=2)
        return x + sigma * ctx.noise((m, 2, ctx.H, ctx.W), x.dtype)

    if init == "atb":
        x_clean = ctx.atb
        x_next = renoise(x_clean, t[0], int(n[0]))
    else:
        x_clean = torch.zeros_like(ctx.atb)  # x^(0) = 0, as in Algorithm 1
        x_next = ctx.noise((int(n[0]), 2, ctx.H, ctx.W), torch.float32).to(torch.float64) * t[0]
    for k in range(T):
        if k == stop_level:
            return x_clean
        for c in range(K):
            m = int(n[k])
            den = ctx.den(x_next.flatten(0, 1), t[k]).view(ctx.B, m, 2, ctx.H, ctx.W)
            if trace_den is not None:
                trace_den(k, den, t[k])
            den = den.mean(1)
            den_c = to_complex(den)
            if alpha != 1.0:
                den_c = x_clean + alpha * (den_c - x_clean)
            rhs = ctx.atb / eta**2 + den_c / t[k] ** 2
            x_new = ctx.op.solve(rhs, den_c if cg_init == "denoised" else x_clean, eta**2, t[k] ** 2, L)
            if trace is not None:
                trace(k, x_clean, x_new, den_c, t[k])
            x_clean = x_new
            if c < K - 1:
                x_next = renoise(x_clean, t[k], m)
        if k < T - 1:
            x_next = renoise(x_clean, t[k + 1], int(n[k + 1]))
    return x_clean


def diffpir(ctx, T=60, L=10, sigma_max=5.0, sigma_min=0.02, rho=7, eta=0.01, lam=1.0, zeta=0.9):
    """DiffPIR, Algorithm 1 of Zhu et al.: x_{t-1} = x0_hat + sigma_{t-1} (sqrt(1 - zeta) eps_hat + sqrt(zeta) eps), with
    eps_hat from x_t and the data-consistent x0_hat (the prox step solved by L CG iterations from the denoiser output)."""
    t = edm_sigmas(T, sigma_max, sigma_min, rho, ctx.device)
    x = ctx.latents(t[0])
    for k in range(T):
        den_c = to_complex(ctx.den(x, t[k]))
        rhs = ctx.atb / eta**2 + lam * den_c / t[k] ** 2
        x0 = to_realimag(ctx.op.solve(rhs, den_c, eta**2, t[k] ** 2 / lam, L))
        eps_hat = (x - x0) / t[k]
        eps = ctx.noise((2, ctx.H, ctx.W), x.dtype)
        x = x0 + t[k + 1] * ((1 - zeta) ** 0.5 * eps_hat + zeta**0.5 * eps)
    return to_complex(x)


def dds(ctx, T=150, L=5, sigma_max=1.0, sigma_min=0.1, rho=7, eta=0.05, zeta=0.5, final="dc"):
    """DDS (Chung et al.): DDIM step with the data-consistent estimate; final="dc" returns the last data-consistent iterate."""
    t = edm_sigmas(T, sigma_max, sigma_min, rho, ctx.device)
    x = ctx.latents(t[0])
    last_den = None
    for k in range(T):
        ctx.noise((2, ctx.H, ctx.W), x.dtype)  # unused draw (zero churn), kept so that seeds reproduce the paper's runs
        den = ctx.den(x, t[k])
        eps = (x - den) / t[k]
        last_den = to_complex(den)
        rhs = ctx.atb / eta**2 + last_den / t[k] ** 2
        dc = to_realimag(ctx.op.solve(rhs, last_den, eta**2, t[k] ** 2, L))
        x = dc + t[k + 1] * (1 - zeta**2) ** 0.5 * eps
        x = x + t[k + 1] * zeta * ctx.noise((2, ctx.H, ctx.W), x.dtype)
    return last_den if final == "denoised" else to_complex(x)


def snore_prox(ctx, levels=16, iters=200, L=10, sigma_max=0.25, sigma_min=0.001, beta=0.01, alpha=1.0, delta=None,
               cg_start="input", init="atb", schedule="linear", damp=None, final_iters=0, trace=None):
    """Annealed SNORE-Prox: z = x - (alpha delta / sigma^2)(x - D(x + sigma e)), then prox of delta F.

    F = ||Ax - y||^2 / (2 beta^2). delta=None sets delta = sigma^2 at each level and alpha=None sets
    alpha = sigma^2. alpha=1, delta=None is the S = 1 D-MOD update. The prox is exact in the paper; cg_start="input" starts CG at z (the
    prox input), "zero" at 0 as deepinv's prox_l2 does, "denoised" at the denoiser output (as D-MOD); this matters
    only when L truncates the solve.
    init="atb" starts from A^H y as in the paper (x_0 = y); init="zero" from x = 0, like the samplers.
    schedule="edm" uses the samplers' EDM levels (rho 7) instead of the paper's linear interpolation; "log" SGPnP's
    log-uniform spacing.
    damp sets the step delta = damp sigma^2 / alpha, so the prior step size alpha delta / sigma^2 stays damp while
    alpha (the prior weight; the fixed point depends on alpha beta^2) changes.
    alpha=[alpha_0, alpha_{m-1}] interpolates alpha linearly over the levels (paper's annealed alpha_i).
    final_iters adds iterations at the last level, as the paper's deblurring runs do (300 after 1200 over 16 levels).
    trace(k, j, x) is called after iteration j of level k.
    """
    if schedule == "edm":
        t = edm_sigmas(levels, sigma_max, sigma_min, 7, ctx.device)[:levels]
    elif schedule == "log":  # SGPnP's log-uniform spacing
        t = torch.logspace(np.log10(sigma_max), np.log10(sigma_min), levels, dtype=torch.float64, device=ctx.device)
    else:
        t = sigma_max + torch.arange(levels, dtype=torch.float64, device=ctx.device) / (levels - 1) * (sigma_min - sigma_max)
    x = to_realimag(ctx.atb if init == "atb" else 0 * ctx.atb)
    for k in range(levels):
        s2 = t[k] ** 2
        a = s2 if alpha is None else alpha
        if isinstance(alpha, (list, tuple)):  # [alpha_0, alpha_{m-1}], linearly interpolated as in the paper's Alg. 5
            a = alpha[0] + k / (levels - 1) * (alpha[1] - alpha[0])
        d = s2 if delta is None else delta
        if damp is not None:
            d = damp * s2 / a
        g = a * d / s2
        w = d / beta**2
        for j in range(iters // levels + (final_iters if k == levels - 1 else 0)):
            x_hat = x + t[k] * ctx.noise((2, ctx.H, ctx.W), x.dtype)
            den = ctx.den(x_hat, t[k])
            z = to_complex(x - g * (x - den))
            start = {"input": z, "zero": 0 * z, "denoised": to_complex(den)}[cg_start]
            x = to_realimag(ctx.op.solve(w * ctx.atb + z, start, 1 / w, 1, L))
            if trace is not None:
                trace(k, j, x)
    return to_complex(x)


def sgpnp(ctx, K=200, L=10, sigma_cond=(1.0, 0.02), sigma_inject=(0.01, 0.001), lam=1.7, tau=0.75, order="prox_first",
          cg_start="input", init="atb", schedule="log", gamma_schedule="sigma2"):
    """SGPnP-PGM (Park et al. 2026; uw-cig/SGPnP), ported to the EDM denoiser.

    z = prox_{gamma_k g}(x_k) with g = ||Ax - y||^2 / 2 and gamma_k = lam (sigma_cond_k / sigma_cond_K)^2,
    then x_{k+1} = z - tau (x_k - D(x_k + sigma_inject_k n; sigma_cond_k)). Both noise levels decay
    log-uniformly. sigma_inject=None injects at sigma_cond (the matched setting). The EDM denoiser takes
    sigma directly, so the repository's sqrt(alpha) scaling and timestep matching are not needed.
    order="prior_first" takes the prior step and then the prox, as SNORE-P does (diagnostic only).
    cg_start="zero" starts CG at 0, as the repository's deepinv prox_l2 does (max_iter 50, tol 1e-3); "input" at
    the prox input; "denoised" at the denoiser output (as D-MOD). schedule="edm" takes sigma_cond from the samplers'
    EDM levels (rho 7) instead of the repository's log-uniform spacing. gamma_schedule="const" keeps gamma_k = lam
    (one fixed step, as SNORE's paper does) instead of the paper's gamma (sigma_k / sigma_K)^2 (diagnostic). init="atb" starts from A^H y (Algorithm 2); init="zero" from x = 0, like the samplers.
    """
    if schedule == "edm":
        sc = edm_sigmas(K, sigma_cond[0], sigma_cond[1], 7, ctx.device)[:K]
    else:
        sc = torch.logspace(np.log10(sigma_cond[0]), np.log10(sigma_cond[1]), K, dtype=torch.float64, device=ctx.device)
    si = sc if sigma_inject is None else torch.logspace(np.log10(sigma_inject[0]), np.log10(sigma_inject[1]), K,
                                                        dtype=torch.float64, device=ctx.device)
    gam = lam * (sc / sc[-1]) ** 2 if gamma_schedule == "sigma2" else lam * torch.ones_like(sc)
    x = to_realimag(ctx.atb if init == "atb" else 0 * ctx.atb)  # x_0 = A^H y in Algorithm 2
    for k in range(K):
        if order == "prior_first":
            den = ctx.den(x + si[k] * ctx.noise((2, ctx.H, ctx.W), x.dtype), sc[k])
            v = to_complex(x - tau * (x - den))
            x = to_realimag(ctx.op.solve(gam[k] * ctx.atb + v, v if cg_start == "input" else 0 * v, 1 / gam[k], 1, L))
            continue
        xc = to_complex(x)
        if cg_start == "denoised":  # the denoiser runs first so the prox can start at its output
            den = ctx.den(x + si[k] * ctx.noise((2, ctx.H, ctx.W), x.dtype), sc[k])
            z = ctx.op.solve(gam[k] * ctx.atb + xc, to_complex(den), 1 / gam[k], 1, L)
        else:
            z = ctx.op.solve(gam[k] * ctx.atb + xc, xc if cg_start == "input" else 0 * xc, 1 / gam[k], 1, L)
            den = ctx.den(x + si[k] * ctx.noise((2, ctx.H, ctx.W), x.dtype), sc[k])
        x = to_realimag(z) - tau * (x - den)
    return to_complex(x)


def _edm_ode(ctx, x, steps, sigma_max, sigma_min, rho=7):
    s = edm_sigmas(steps, float(sigma_max), float(sigma_min), rho, ctx.device)
    for i in range(steps):
        x = x + (s[i + 1] - s[i]) * (x - ctx.den(x, s[i])) / s[i]
    return x


def daps(ctx, T=30, ode_steps=4, L_steps=20, sigma_max=5.0, sigma_min=0.01, rho=7, eta=0.01, gamma_0=1e-4,
         gamma_decay=1e-2):
    """DAPS (Zhang et al., Eq. 7; github.com/zhangbingliang2019/DAPS cores/mcmc.py): Langevin noise sqrt(2 gamma) N(0, 1) per
    real coordinate, the step size constant within each Langevin chain and decaying linearly over the annealing levels from
    gamma_0 to gamma_decay * gamma_0 (the code's get_lr, ratio = level / T)."""
    t = edm_sigmas(T, sigma_max, sigma_min, rho, ctx.device)
    x = ctx.latents(t[0])
    out = None
    for k in range(T):
        den = _edm_ode(ctx, x, ode_steps, t[k], t[-2]) if ode_steps > 1 else ctx.den(x, t[k])
        den_c = to_complex(den)
        v = den_c
        g = gamma_0 * (1 + (k / T) * (gamma_decay - 1))
        for _ in range(L_steps):
            grad = ctx.op.adjoint(ctx.op.forward(v) - ctx.kus) / eta**2 + (v - den_c) / t[k] ** 2
            v = v - g * grad
            v = v + float(np.sqrt(4 * g)) * ctx.noise((1, ctx.H, ctx.W), v.dtype)  # complex randn: variance 1/2 per part
        out = v
        x = to_realimag(v)
        x = x + t[k + 1] * ctx.noise((2, ctx.H, ctx.W), x.dtype)
    return out


def dps(ctx, T=60, sigma_max=5.0, sigma_min=0.02, rho=7, step=10.0, sampler="ddpm", guidance="vp"):
    """DPS (Chung et al., Algorithm 1) on the EDM schedule. sampler "ddpm": the paper's ancestral sampling, i.e. the DDPM
    posterior q(x_{k+1} | x_k, x0_hat) in VE form, mean x0 + (s'/s)^2 (x - x0), variance s'^2 (1 - (s'/s)^2); "ddim":
    deterministic DDIM (eta 0). The guidance step is zeta grad_x ||y - A x0_hat||^2 / ||y - A x0_hat|| (the paper's
    zeta_i = zeta' / ||y - A x0_hat||), up to a constant factor in zeta. guidance "vp": a constant zeta' in the paper's VP variable x / sqrt(1 + s^2),
    i.e. step * sqrt((1 + s^2)(1 + s'^2)) in the EDM variable; "const": a constant step in the EDM variable."""
    t = edm_sigmas(T, sigma_max, sigma_min, rho, ctx.device)
    x = ctx.latents(t[0])
    for k in range(T):
        with torch.enable_grad():
            x_hat = x.detach().requires_grad_()
            den = ctx.den(x_hat, t[k])
            res = torch.view_as_real(ctx.kus - ctx.op.forward(to_complex(den)))
            sse = 0.5 * (res**2).flatten(1).sum(1)
            grad = torch.autograd.grad(sse.sum(), x_hat)[0]
        grad = grad / torch.sqrt(sse).view(-1, 1, 1, 1)
        zeta = step * torch.sqrt((1 + t[k] ** 2) * (1 + t[k + 1] ** 2)) if guidance == "vp" else step
        if sampler == "ddpm":
            r = (t[k + 1] / t[k]) ** 2
            x = den + r * (x_hat - den) + t[k + 1] * torch.sqrt(1 - r) * ctx.latents(1.0)
        else:
            x = den + t[k + 1] * (x_hat - den) / t[k]
        x = (x - zeta * grad).detach()
    return to_complex(x)


def sense(ctx, rt=25, L=10):
    """Regularized SENSE baseline: CG on (A^H A + I / rt) x = A^H y."""
    return ctx.op.solve(ctx.atb, 0 * ctx.atb, 1, rt, L)


METHODS = {
    "dmod": dmod,
    "diffpir": diffpir,
    "dds": dds,
    "snore": snore_prox,
    "daps": daps,
    "dps": dps,
    "sgpnp": sgpnp,
    "sense": sense,
}
