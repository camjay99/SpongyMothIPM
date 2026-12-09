import math

import torch

# Automatic differentiaion of the log normal cdf is not numerically stable.
# Here we provide our own backward step that simplifies computations
# to ensure the gradient can be computed.
class LogNormalCDF(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, mu, sigma):
        """Compute the log-normal cdf based on x and a tensor of mu/sigma"""
        ctx.save_for_backward(input, mu, sigma)
        result = torch.where(
            input > 0,
            (0.5
            * (1
                + torch.erf(
                    (torch.log(input)
                    - torch.log(mu)) 
                    / (sigma
                    * math.sqrt(2.0))))),
            0)
        return result

    @staticmethod
    def backward(ctx, grad_output):
        x, mu, sigma = ctx.saved_tensors
        dx = torch.where(
            x > 0,
            (1
            / (x
                * sigma
                * (math.sqrt(2.0*math.pi)))
                * torch.exp(
                    - ((torch.log(x)-torch.log(mu))**2)
                    / (2*(sigma**2)))),
            0)
        grad_x = grad_output * dx
        grad_mu = torch.where(
            (x > 0) & (mu > 0),
            (1 / (mu*sigma*math.sqrt(2*math.pi))
             * torch.exp(
                 - (((torch.log(x) - torch.log(mu))
                    / (math.sqrt(2)*sigma))**2))),
            0)
        grad_mu = grad_mu * grad_output
        grad_sigma = torch.where(
            (x > 0) & (mu > 0),
            (1 / math.sqrt(2*math.pi)
             * torch.exp(
                 - (((torch.log(x) - torch.log(mu))
                    / (math.sqrt(2)*sigma))**2))
             * ((torch.log(mu) - torch.log(x))
                / (sigma**2))),
            0)
        grad_sigma = grad_sigma * grad_output
        if torch.any(torch.isinf(grad_sigma)) or torch.any(torch.isnan(grad_sigma)):
            print(grad_sigma)
            print(x)
            print(mu)
            print(sigma)
            raise Exception()
        return grad_x, grad_mu, grad_sigma

def LnormCDF(x, mu, sigma):
    result = LogNormalCDF.apply(x, mu, sigma)
    return result

@torch.jit.script
def _betacf(x: torch.Tensor, a: torch.Tensor, b: torch.Tensor, max_iter: int = 50, eps: float = 1e-8) -> torch.Tensor:
    """Evaluates the continued fraction for the incomplete beta function.

    Based on the continued fraction algorithm in Numerical Recipes. Callers
    should restrict `x` to only the entries that actually need evaluating
    (e.g. via `_incomplete_beta_masked`): since convergence is checked via a
    single tensor-wide max, a handful of slow-converging (or already-known,
    boundary) entries would otherwise force every element through all
    `max_iter` iterations. Scripted (rather than left eager) since this loop
    is otherwise dominated by per-iteration Python/dispatch overhead rather
    than the tensor math itself, especially for the smaller (masked) tensors
    this is typically called on.
    """
    qab = a + b
    qap = a + 1
    qam = a - 1
    c = torch.ones_like(x)
    d = 1 - qab*x/qap
    d = torch.where(torch.abs(d) < eps, torch.full_like(d, eps), d)
    d = 1/d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2*m
        aa = m*(b - m)*x / ((qam + m2)*(a + m2))
        d = 1 + aa*d
        d = torch.where(torch.abs(d) < eps, torch.full_like(d, eps), d)
        c = 1 + aa/c
        c = torch.where(torch.abs(c) < eps, torch.full_like(c, eps), c)
        d = 1/d
        h = h*d*c
        aa = -(a + m)*(qab + m)*x / ((a + m2)*(qap + m2))
        d = 1 + aa*d
        d = torch.where(torch.abs(d) < eps, torch.full_like(d, eps), d)
        c = 1 + aa/c
        c = torch.where(torch.abs(c) < eps, torch.full_like(c, eps), c)
        d = 1/d
        delta = d*c
        h = h*delta
        if torch.max(torch.abs(delta - 1)) < eps:
            break
    return h

def _incomplete_beta(x, a, b):
    """Computes the regularized incomplete beta function I_x(a, b).

    `x` must already be restricted to (0, 1) (see `_incomplete_beta_masked`).
    """
    log_bt = (
        a*torch.log(x)
        + b*torch.log(1 - x)
        - (torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a + b)))
    bt = torch.exp(log_bt)
    use_direct = x < (a + 1)/(a + b + 2)
    direct = bt*_betacf(x, a, b)/a
    symmetric = 1 - bt*_betacf(1 - x, b, a)/b
    return torch.where(use_direct, direct, symmetric)

def _incomplete_beta_masked(x, a, b, active):
    """Evaluates I_x(a, b) only where `active`, elsewhere filling in 0.

    `active` should already exclude any x outside (0, 1); those bins'
    correct value (0 or 1) is known without evaluating the (iterative,
    comparatively expensive) incomplete beta function at all, and most bins
    in a kernel are typically far enough from the mean to fall outside that
    range.
    """
    result = torch.zeros_like(x)
    if torch.any(active):
        clamped = torch.clamp(x[active], min=1e-10, max=1 - 1e-10)
        result = result.masked_scatter(active, _incomplete_beta(clamped, a, b))
    return result

# As with LogNormalCDF, automatic differentiation through the incomplete
# beta function is not reliable, and torch has no native implementation of
# it to begin with. Here we evaluate the regularized incomplete beta
# function directly in forward, and supply an analytic gradient (based on
# the Beta PDF) in backward instead.
class BetaDistributionCDF(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, mu, alpha, beta):
        """Compute the (rescaled) beta cdf based on x and mu/alpha/beta.

        The input is rescaled by alpha/(alpha+beta)/mu, i.e. so that `mu`
        maps onto the mean of the underlying standard Beta(alpha, beta)
        distribution, before the regularized incomplete beta function is
        evaluated.
        """
        # Unlike LnormCDF (which only ever subtracts log(mu)), we divide by
        # mu directly, so a mu of exactly 0 (calc_mu_D can produce one via
        # its own max(0, ...) clamp) must be guarded against. mu<=0 means no
        # growth is expected, so the correct limiting CDF is a step function
        # at 0; that is applied explicitly below rather than relying on the
        # (otherwise unsafe) division.
        mean = alpha/(alpha + beta)
        mu_safe = torch.where(mu > 0, mu, torch.ones_like(mu))
        scaled_x = input*mean/mu_safe
        ctx.save_for_backward(input, scaled_x, mu, alpha, beta)
        active = (scaled_x > 0) & (scaled_x < 1) & (mu > 0)
        result = _incomplete_beta_masked(scaled_x, alpha, beta, active)
        result = torch.where(scaled_x >= 1, torch.ones_like(result), result)
        result = torch.where((mu <= 0) & (scaled_x > 0), torch.ones_like(result), result)
        return result

    @staticmethod
    def backward(ctx, grad_output):
        input, scaled_x, mu, alpha, beta = ctx.saved_tensors
        mean = alpha/(alpha + beta)
        mu_safe = torch.where(mu > 0, mu, torch.ones_like(mu))
        active = (scaled_x > 0) & (scaled_x < 1) & (mu > 0)

        pdf = torch.zeros_like(scaled_x)
        grad_alpha = None
        grad_beta = None
        if torch.any(active):
            clamped = torch.clamp(scaled_x[active], min=1e-10, max=1 - 1e-10)
            log_pdf = (
                (alpha - 1)*torch.log(clamped)
                + (beta - 1)*torch.log(1 - clamped)
                - (torch.lgamma(alpha) + torch.lgamma(beta) - torch.lgamma(alpha + beta)))
            pdf = pdf.masked_scatter(active, torch.exp(log_pdf))

            if ctx.needs_input_grad[2] or ctx.needs_input_grad[3]:
                # I_x(a, b) depends on a, b in two ways: directly (through
                # the incomplete beta function's own shape parameters), and
                # indirectly through x = input*mean(a, b)/mu, since
                # mean = a/(a+b). The indirect term is just the chain rule
                # through x, reusing the pdf already computed above (the
                # same dI_x/dx used for grad_input/grad_mu). The direct term
                # has no simple closed form, so it's obtained via autograd
                # through the same masked, jit-scripted continued fraction
                # forward already evaluated (restricted to the same active
                # (0, 1) subset, for the same reason as there: most bins
                # fall outside it and need no iterative evaluation at all).
                with torch.enable_grad():
                    alpha_g = alpha.detach().requires_grad_(True)
                    beta_g = beta.detach().requires_grad_(True)
                    active_cdf = _incomplete_beta(clamped, alpha_g, beta_g)
                grad_alpha_direct, grad_beta_direct = torch.autograd.grad(
                    active_cdf, (alpha_g, beta_g),
                    grad_outputs=grad_output[active],
                    allow_unused=True)

                denom = (alpha + beta)**2
                dscaled_dalpha = input*beta/(mu_safe*denom)
                dscaled_dbeta = -input*alpha/(mu_safe*denom)
                weighted = grad_output*pdf
                grad_alpha = weighted.mul(dscaled_dalpha).sum() + grad_alpha_direct
                grad_beta = weighted.mul(dscaled_dbeta).sum() + grad_beta_direct

        grad_input = grad_output*pdf*mean/mu_safe
        grad_mu = grad_output*pdf*(-scaled_x/mu_safe)
        return grad_input, grad_mu, grad_alpha, grad_beta

def BetaCDF(x, mu, alpha=torch.tensor(2.0), beta=torch.tensor(5.0)):
    result = BetaDistributionCDF.apply(x, mu, alpha, beta)
    return result

def LnormPDF(x, mu, sigma):
    result = torch.where(
        x > 0,
        (1
        / (x
            * torch.log(sigma)
            * (math.sqrt(2.0*math.pi)))
            * torch.exp(
                -((torch.log(x)-torch.log(mu))**2)
                / (2*torch.log(sigma)**2))),
        torch.tensor(0))
    return result
    

def validate(tensor):
    return torch.where(tensor.sum(dim=0, keepdim=True) == torch.tensor(0), torch.eye(tensor.shape[0]), tensor)


def validate(tensor, mu):
    return torch.where(
        torch.isclose(mu, 
                      torch.tensor(0.0)),
        torch.eye(tensor.shape[0]),
        tensor)

def Logan_TM1(temp, psi, rho, t_max, crit_temp_width, tbase=0):
    tau = (t_max - temp + tbase) / crit_temp_width
    return torch.maximum(torch.tensor(0),
                         (psi
                          * (torch.exp(rho*(temp - tbase)) 
                             - torch.exp(rho*t_max - tau))))

def Logan_TM2(temp, alpha, kappa, rho, t_max, crit_temp_width, tbase=0):
    tau = (t_max - temp + tbase) / crit_temp_width
    return torch.maximum(torch.tensor(0),
                         (alpha
                          * ((1 + kappa
                              * torch.exp(
                                -rho * (temp-tbase)))**-1
                                - torch.exp(-tau))))