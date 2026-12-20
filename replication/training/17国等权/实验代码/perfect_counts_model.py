"""Count-and-exposure implementation of Rusyda, Shi and Shang (2026), sections 3 and 4.3.3-4."""
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.signal import lfilter
from scipy.special import log_ndtr


def fit_lc(rates, shares, exposures, unit_period=False):
    total, observed = rates[0], rates[1:]
    _, years, ages = observed.shape
    log_total = np.log(total)
    log_weight = np.full_like(shares, -np.inf)
    np.log(shares, where=shares > 0, out=log_weight)
    fit_weight = exposures / exposures.sum()
    # Rescale the scalar loss to keep gradient tolerances independent of rate units.
    fit_weight /= total.mean()

    def components(x):
        base, loading = x[:4 * ages].reshape(2, 2, ages)
        period = x[4 * ages:].reshape(2, years)
        period = period - period.mean(axis=1, keepdims=True)
        if unit_period:
            period = period / np.sqrt(np.mean(period ** 2, axis=1, keepdims=True))
        else:
            loading = loading - loading.mean(axis=1, keepdims=True) + 1
        eta = base[:, None, :] + loading[:, None, :] * period[:, :, None]
        log_mixture = np.logaddexp(*(eta + log_weight))
        adjustment = (log_total - log_mixture).mean(axis=0)
        return base + adjustment, loading, period, eta + adjustment, log_mixture, eta

    def objective(x):
        _, loading, period, adjusted, log_mixture, eta = components(x)
        fit = np.exp(adjusted)
        loss = np.sum(fit_weight * (fit - observed * adjusted))
        residual = fit_weight * (fit - observed)
        proportions = np.exp(eta + log_weight - log_mixture)
        gradient_eta = residual - proportions * (residual.sum(axis=(0, 1)) / years)
        gradient_base = gradient_eta.sum(axis=1)
        gradient_loading = np.einsum("gta,gt->ga", gradient_eta, period)
        gradient_period = np.einsum("gta,ga->gt", gradient_eta, loading)
        if unit_period:
            raw = x[4 * ages:].reshape(2, years)
            normalizer = raw.std(axis=1, keepdims=True)
            gradient_period -= period * (gradient_period * period).mean(axis=1, keepdims=True)
            gradient_period /= normalizer
        else:
            gradient_loading -= gradient_loading.mean(axis=1, keepdims=True)
        gradient_period -= gradient_period.mean(axis=1, keepdims=True)
        return loss, np.r_[gradient_base.ravel(), gradient_loading.ravel(), gradient_period.ravel()]

    # Fill zero rates with the paired total only for initialization.
    log_initial = np.log(np.where(observed > 0, observed, total))
    base = log_initial.mean(axis=1)
    u, singular, v = np.linalg.svd(log_initial - base[:, None, :], full_matrices=False)
    scale = v[:, 0, :].mean(axis=1)
    loading = v[:, 0, :] / scale[:, None]
    period = u[:, :, 0] * (singular[:, 0] * scale)[:, None]
    if unit_period:
        period = u[:, :, 0] * np.sqrt(years)
        loading = v[:, 0, :] * (singular[:, 0] / np.sqrt(years))[:, None]
    x0 = np.r_[base.ravel(), loading.ravel(), period.ravel()]
    fit = minimize(objective, x0, jac=True, method="L-BFGS-B",
                   options={"maxiter": 12000 if unit_period else 3500, "maxfun": 25000,
                            "ftol": 1e-13 if unit_period else 5e-15, "gtol": 1e-9, "maxcor": 25})
    if not fit.success and unit_period:
        raise RuntimeError(f"Unit-period constrained LC: {fit.message}; max gradient {max(abs(fit.jac))}")
    if not fit.success:
        candidates = []
        # Restart with additional iterations and a training-only chronological initialization.
        time = np.linspace(-1, 1, years)
        trend_loading = np.einsum("gta,t->ga", log_initial - base[:, None, :], time)
        mean_loading = trend_loading.mean(axis=1)
        chronological = np.r_[base.ravel(), (trend_loading / mean_loading[:, None]).ravel(),
                               (mean_loading[:, None] * time / (time @ time)).ravel()]
        for initial in (fit.x, chronological):
            candidate = minimize(objective, initial, jac=True, method="L-BFGS-B",
                                 options={"maxiter": 12000, "ftol": 1e-13, "gtol": 2e-8, "maxcor": 40})
            if candidate.success:
                candidates.append(candidate)
        if not candidates:
            return fit_lc(rates, shares, exposures, unit_period=True)
        fit = min(candidates, key=lambda candidate: candidate.fun)
    base, loading, period, adjusted, _, _ = components(fit.x)
    constraint = np.max(np.abs((log_total - np.logaddexp(*(adjusted + log_weight))).mean(axis=0)))
    if constraint > 1e-11:
        raise RuntimeError(f"Age reconciliation error {constraint}")
    if unit_period:
        mean_loading = loading.mean(axis=1)
        if np.any(mean_loading == 0):
            raise RuntimeError("Zero mean Lee-Carter loadings")
        loading = loading / mean_loading[:, None]
        period = period * mean_loading[:, None]
    return base, loading, period, {
        "unit_period_optimization": unit_period,
        "iterations": int(fit.nit), "max_gradient": float(max(abs(fit.jac))),
        "max_age_mean_log_reconciliation_error": float(constraint)}


def fit_garch_margin(period):
    changes = np.diff(period)
    scale = changes.std()
    if not np.isfinite(scale) or scale <= 0:
        raise RuntimeError("Degenerate period increments")
    standardized = changes / scale

    def filter_residuals(x):
        drift, variance, alpha, beta_share = x
        beta = beta_share * (1 - alpha)
        omega = variance * (1 - alpha - beta)
        errors = standardized - drift
        conditional, _ = lfilter([1.0], [1.0, -beta],
                                 np.r_[omega, omega + alpha * errors[:-1] ** 2],
                                 zi=[variance - omega])
        return conditional, errors / np.sqrt(conditional)

    def likelihood(x):
        conditional, innovation = filter_residuals(x)
        return 0.5 * np.mean(np.log(conditional) + innovation ** 2)

    bounds = [(None, None), (1e-6, None), (0, 0.999), (0, 0.999)]
    options = {"ftol": 1e-13, "gtol": 1e-7, "maxiter": 1000}
    starts = [(0, 0), (0.08, 0.85), (0.3, 0.4), (0.02, 0.99)]
    fits = [minimize(likelihood, [standardized.mean(), 1, a, b], method="L-BFGS-B",
                     bounds=bounds, options=options) for a, b in starts]
    converged = [fit for fit in fits if fit.success and np.isfinite(fit.fun)]
    if not converged:
        raise RuntimeError("No independent GARCH marginal fit converged")
    fit = min(converged, key=lambda f: f.fun)
    drift, variance, alpha, beta_share = fit.x
    beta = beta_share * (1 - alpha)
    omega = (1 - alpha - beta) * variance * scale ** 2
    _, normalized = filter_residuals(fit.x)
    return drift * scale, normalized, {
        "drift": float(drift * scale), "omega": float(omega), "alpha": float(alpha),
        "beta": float(beta), "initial_variance": float(variance * scale ** 2),
        "objective": float(fit.fun), "iterations": int(fit.nit)}


def gumbel_theta(innovations):
    log_u = log_ndtr(np.clip(innovations, -36, 8))
    log_neg_log_u = np.log(-log_u)

    def objective(theta):
        log_sum = np.logaddexp(*(theta * log_neg_log_u))
        log_root = log_sum / theta
        log_density = (-np.exp(log_root) - log_u.sum(axis=0)
                       + (theta - 1) * log_neg_log_u.sum(axis=0)
                       + (2 / theta - 2) * log_sum
                       + np.logaddexp(0, np.log(max(theta - 1, np.finfo(float).tiny)) - log_root))
        return -float(log_density.mean())

    fit = minimize_scalar(objective, bounds=(1, 100), method="bounded")
    if not fit.success or not np.isfinite(fit.fun) or fit.x >= 99.99:
        raise RuntimeError("Copula fit requires investigation")
    return 1.0 if objective(1.0) <= fit.fun else float(fit.x)


def predict(deaths, exposure, horizon, *, by_sex=False):
    shares = exposure[1:] / exposure[0]
    base, loading, period, lc = fit_lc(deaths / exposure, shares, exposure[1:], unit_period=True)
    margins = [fit_garch_margin(index) for index in period]
    drift, innovations, diagnostics = zip(*margins, strict=True)
    theta = gumbel_theta(np.stack(innovations))
    future_period = period[:, -1, None] + np.asarray(drift)[:, None] * np.arange(1, horizon + 1)
    sex_rates = np.exp(base[:, None, :] + loading[:, None, :] * future_period[:, :, None])
    fitted = (sex_rates * shares[:, -1:, :]).sum(axis=0)
    assert np.all(np.isfinite(fitted) & (fitted > 0))
    return (sex_rates if by_sex else fitted), {"lc": lc, "female_garch": diagnostics[0], "male_garch": diagnostics[1],
                    "gumbel_theta_fixed_marginals": theta}
