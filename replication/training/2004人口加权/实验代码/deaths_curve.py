"""Börger, Genz and Ruß (2026), sections 2-4, for truncated HMD inputs."""
from functools import lru_cache

import numpy as np
from scipy.interpolate import BSpline, PchipInterpolator
from scipy.linalg import solve
from scipy.optimize import brentq, isotonic_regression, minimize
from scipy.special import expit, logit
from scipy.stats import t


@lru_cache(maxsize=2)
def spline_basis(age0):
    ages = np.arange(age0, 101, dtype=float)
    knots = np.r_[[age0] * 4, np.arange(age0 + 3, 100, 3), [100] * 4]
    basis = BSpline.design_matrix(ages, knots, 3).toarray()
    difference = np.diff(np.eye(basis.shape[1]), 2, axis=0)
    return basis, 10 * (difference.T @ difference)


def smooth(rate, deaths, exposure, age0):
    basis, penalty = spline_basis(age0)
    beta = np.linalg.lstsq(basis, np.log(rate), rcond=None)[0]
    for _ in range(30):
        mu = exposure * np.exp(basis @ beta)
        gradient = basis.T @ (deaths - mu) - penalty @ beta
        hessian = (basis.T * mu) @ basis + penalty
        step = solve(hessian, gradient, assume_a="pos")
        beta += step
        if np.max(np.abs(step)) < 1e-9:
            return np.exp(basis @ beta)
    raise ArithmeticError("P-spline Poisson fit failed to converge")


def inequality(deaths, age0, upper):
    size = len(deaths)
    flat = 1 / (upper - age0 + 1)
    return size / (2 * (size - 1)) * np.abs(deaths - flat).sum()


def historical_curve(rate, deaths, exposure, age0):
    central = smooth(rate, deaths, exposure, age0)
    ceiling = max(1.0, 1.10 * np.max(central[-12:]))
    tail_logits = logit(central[-12:] / ceiling)
    slope = max(0.0, np.polyfit(np.arange(12), tail_logits, 1)[0])
    # Kannisto anchored at the smoothed age-100 hazard.
    tail = ceiling * expit(tail_logits[-1] + slope * np.arange(1, 21))
    hazards = np.r_[central, tail]
    survival = np.exp(-np.r_[0.0, np.cumsum(hazards)])
    density = survival[:-1] - survival[1:]
    density[-1] += survival[-1]
    ages = np.arange(age0, 121)
    adult_start = max(0, 65 - age0)
    peak = adult_start + int(density[adult_start:].argmax())
    mode = float(ages[peak])
    if 0 < peak < len(ages) - 1:
        left = density[peak] - density[peak - 1]
        right = density[peak] - density[peak + 1]
        mode += left / (left + right)
    percentile = np.interp(.99, 1 - survival, np.r_[ages, 121])
    tail_start = np.floor(percentile)
    remaining = np.maximum(ages + 0.5 - percentile, 0)
    conditional_mass = density * np.clip(ages + 1 - percentile, 0, 1)
    remaining = np.where(ages == tail_start, (tail_start + 1 - percentile) / 2, remaining)
    upper = percentile + conditional_mass @ remaining / conditional_mass.sum()
    doi = inequality(density[ages <= upper], age0, upper)
    return density, np.array([mode, upper, doi, density[peak], density[0]])


def trend(years, values):
    """Screen local outliers, then select continuous changes and jumps by BIC."""
    time = years - years[-1]
    kept = np.ones(len(time), dtype=bool)
    for index in range(len(time)):
        neighbors = np.argsort(np.abs(time - time[index]), kind="stable")[1:11]
        x = time[neighbors] - time[index]
        design = np.c_[np.ones(len(x)), x]
        coefficients = np.linalg.lstsq(design, values[neighbors], rcond=None)[0]
        variance = np.sum((values[neighbors] - design @ coefficients) ** 2) / (len(x) - 2)
        leverage = 1 / len(x) + x.mean() ** 2 / np.sum((x - x.mean()) ** 2)
        bound = t.ppf(.995, len(x) - 2) * np.sqrt(variance * (1 + leverage))
        kept[index] = abs(values[index] - coefficients[0]) <= bound + 1e-14
    x, y = time[kept], values[kept]
    columns = [np.ones(len(x)), x]

    def fit(design, breaks):
        beta = np.linalg.lstsq(np.column_stack(design), y, rcond=None)[0]
        errors = y - np.column_stack(design) @ beta
        score = len(x) * np.log(max(np.mean(errors ** 2), 1e-30))
        return score + (len(design) + breaks) * np.log(len(x)), beta

    knots = []
    best = fit(columns, 0)
    while True:
        candidate = None
        for knot in x[12:-11]:
            if any(abs(knot - present) < 12 for present in knots):
                continue
            hinge = np.maximum(0, x - knot)
            for added in ([hinge], [hinge, x >= knot]):
                result = fit([*columns, *added], len(knots) + 1)
                if result[0] < best[0] and (candidate is None or result[0] < candidate[0][0]):
                    candidate = (result, knot, added)
        if candidate is None:
            break
        best, knot, added = candidate
        knots.append(knot)
        columns.extend(added)
    beta = best[1]
    level = np.array([column[-1] if x[-1] == 0 else
                      (1 if index == 0 else 0 if index == 1 else
                       (1 if column.dtype == bool else column[-1] - x[-1]))
                      for index, column in enumerate(columns)]) @ beta
    slope = beta[1] + sum(value for column, value in zip(columns[2:], beta[2:])
                         if column.dtype != bool)
    return level, slope, [int(years[-1] + knot) for knot in sorted(knots)]


def initial_spline(density, parameters, age0):
    mode, upper, _, peak, _ = parameters
    knots = np.r_[np.arange(age0, upper), mode, upper]
    knots = np.unique(knots)
    heights = PchipInterpolator(np.arange(age0, 121), density)(knots)
    mode_index = np.searchsorted(knots, mode)
    heights[mode_index] = peak
    heights[:mode_index] = np.minimum(isotonic_regression(heights[:mode_index]).x, peak)
    heights[mode_index + 1:] = np.minimum(isotonic_regression(
        heights[mode_index + 1:], increasing=False).x, peak)
    heights[-1] = 0
    return knots, heights, mode_index


def update_curve(curve, target):
    """Apply the four spline adjustments, solving DoI and mass together."""
    knots, heights, mid = curve
    mode, upper, doi, peak, base = target
    lower = knots[0]
    if not (lower < mode < upper and upper > 97 and 0 < base < peak and 0 < doi < 1):
        raise ValueError(f"Infeasible demographic extrapolation: {target}")
    new_knots = np.interp(knots, [lower, knots[mid], knots[-1]], [lower, mode, upper])
    new_heights = heights * np.interp(new_knots, [lower, mode, upper],
                                      [base / heights[0], peak / heights[mid], 1])
    # Shape-preserving interpolation avoids extra modes between the knots.
    new_heights[:mid] = np.minimum(isotonic_regression(new_heights[:mid]).x, peak)
    new_heights[mid+1:] = np.minimum(isotonic_regression(new_heights[mid+1:], increasing=False).x, peak)
    new_heights[0], new_heights[mid], new_heights[-1] = base, peak, 0
    new_heights[1:mid] = np.maximum(new_heights[1:mid], base)
    integers = np.arange(lower, np.floor(upper) + 1)
    boundaries = np.array([lower, mode, upper])
    distance_i = np.min(np.abs(integers[:, None] - boundaries), axis=1)
    distance_k = np.min(np.abs(new_knots[:, None] - boundaries), axis=1)
    left = new_knots <= mode
    midpoint = np.where(left, (lower + mode) / 2, (mode + upper) / 2)
    halfwidth = np.where(left, (mode - lower) / 2, (upper - mode) / 2)
    displacement = (midpoint - new_knots) * (distance_k / halfwidth) ** 2

    def evaluate(amount, keep=False):
        shifted = new_knots + amount * displacement
        if np.any(np.diff(shifted) <= 0):
            return np.nan
        samples = PchipInterpolator(shifted, new_heights)(integers)
        mass_scale = (1 - samples.sum()) / (samples @ distance_i)
        samples *= 1 + mass_scale * distance_i
        if keep:
            adjusted_heights = new_heights * (1 + mass_scale * distance_k)
            if np.any(samples[:-1] <= 0) or np.any(adjusted_heights[1:-1] <= 0):
                raise ValueError("Nonpositive modeled deaths")
            return shifted, adjusted_heights, samples
        return inequality(samples, lower, upper) - doi

    # Choose the closest bracket so a=0 remains preferred when possible.
    grid = [-.99, -.75, -.5, -.25, 0., .5, 1., 2., 3., 3.8]
    error = [evaluate(amount) for amount in grid]
    brackets = [(a, b) for a, b, fa, fb in zip(grid, grid[1:], error, error[1:])
                if np.isfinite(fa) and np.isfinite(fb) and fa * fb <= 0]
    if brackets:
        a, b = min(brackets, key=lambda pair: abs(sum(pair)))
        amount = brentq(evaluate, a, b, xtol=1e-12)
        try:
            _, _, samples = evaluate(amount, keep=True)
            # Carry the same fitted integer masses into the recursive curve.
            regular = np.unique(np.r_[integers, mode, upper])
            mode_idx = np.searchsorted(regular, mode)
            values = np.zeros(len(regular))
            values[np.searchsorted(regular, integers)] = samples
            values[mode_idx] = peak
            if matches(samples, values, mode_idx, target, lower):
                return (regular, values, mode_idx), samples, "spline"
        except ValueError:
            pass
    return constrained_curve(integers, new_knots, new_heights, target)


def matches(samples, values, mode_index, target, lower):
    _, upper, doi, _, _ = target
    return (
        np.isclose(samples.sum(), 1, rtol=0, atol=2e-9)
        and np.isclose(inequality(samples, lower, upper), doi, rtol=1e-5)
        and np.all(np.diff(values[:mode_index+1]) >= -1e-10)
        and np.all(np.diff(values[mode_index:]) <= 1e-10)
    )


def constrained_curve(integers, knots, heights, target):
    """Minimum-distance discrete completion when a common warp is insufficient.

    Enumerate the plausible contiguous region above the flat reference. Within
    a region the paper's absolute-deviation constraint is a linear equality.
    """
    from scipy.optimize import Bounds, LinearConstraint

    mode, upper, doi, peak, base = target
    age0 = integers[0]
    grid = np.unique(np.r_[integers, mode, upper])
    old = PchipInterpolator(knots, heights)(grid)
    integer_idx = np.searchsorted(grid, integers)
    mid = np.searchsorted(grid, mode)
    scale = peak
    reference = 1 / (upper - age0 + 1) / scale
    size = len(integers)
    difference = np.diff(np.eye(len(grid)), axis=0)
    difference[mid:] *= -1
    mass = np.zeros(len(grid))
    mass[integer_idx] = 1
    constraint = LinearConstraint(difference, 0, np.inf)
    high = np.flatnonzero(old[integer_idx] / scale >= reference)
    if not len(high):
        raise ValueError("No mass above flat reference")
    candidates = []
    for left in range(max(0, high[0]-5), min(int(mode-age0), high[0]+5)+1):
        for right in range(max(left, int(mode-age0), high[-1]-5), min(size-2, high[-1]+5)+1):
            candidates.append((abs(left-high[0])+abs(right-high[-1]), left, right))
    old = old / scale
    for _, left, right in sorted(candidates):
        signs = np.full(size, -1.)
        signs[left:right+1] = 1.
        contrast = np.zeros(len(grid))
        contrast[integer_idx] = signs
        rhs = 2 * (size-1) / size * doi / scale + signs.sum() * reference
        lb = np.full(len(grid), 1e-13)
        ub = np.ones(len(grid))
        lb[integer_idx[left:right+1]] = reference
        ub[integer_idx[:left]] = reference
        ub[integer_idx[right+1:]] = reference
        lb[[0, mid, -1]] = ub[[0, mid, -1]] = [base/scale, 1., 0.]
        equalities = LinearConstraint(np.stack([mass, contrast]), [1/scale, rhs], [1/scale, rhs])
        result = minimize(lambda z: ((z-old) @ (z-old))/2, np.clip(old, lb, ub),
                          jac=lambda z: z-old, method="SLSQP", bounds=Bounds(lb, ub),
                          constraints=[constraint, equalities], options={"ftol":1e-11, "maxiter":100})
        if result.success:
            values = result.x * scale
            samples = values[integer_idx]
            if matches(samples, values, mid, target, age0):
                return (grid, values, mid), samples, "constrained"
    raise ValueError(f"Could not reconcile DoI and mass: {target}")


def forecast(years, rate, deaths, exposure, age0, horizon):
    histories = [historical_curve(*data, age0) for data in zip(rate, deaths, exposure)]
    statistics = np.stack([row[1] for row in histories])
    training = statistics.copy()
    training[:, -1] = np.log(training[:, -1])
    fitted = [trend(years, column) for column in training.T]
    print_trends = [row[2] for row in fitted]
    levels = np.array([row[0] for row in fitted])
    slopes = np.array([row[1] for row in fitted])
    curve = initial_spline(*histories[-1], age0)
    forecasts, diagnostics = [], []
    for step in range(horizon+1):
        target = levels + step * slopes
        target[-1] = np.exp(target[-1])
        curve, samples, method = update_curve(curve, target)
        np.testing.assert_allclose(samples.sum(), 1, atol=2e-9, rtol=0)
        np.testing.assert_allclose(inequality(samples, age0, target[1]), target[2], rtol=1e-5)
        assert np.isfinite(samples).all() and (samples[:-1] > 0).all()
        assert np.isclose(curve[0][curve[2]], target[0]) and np.isclose(curve[0][-1], target[1])
        np.testing.assert_allclose(curve[1][[curve[2],0]], target[[3,4]], rtol=1e-10)
        # Period survival is the reverse sum of standardised future deaths.
        survivors = np.cumsum(samples[::-1])[::-1]
        num_ages = 97 - age0
        prediction = np.log(survivors[:num_ages]) - np.log(survivors[1:num_ages+1])
        assert (prediction > 0).all() and np.isfinite(prediction).all()
        peak_index = samples.argmax()
        rises = np.diff(samples[:peak_index+1])
        falls = np.diff(samples[peak_index:])
        nonmonotone = int(np.count_nonzero(rises < -1e-8) + np.count_nonzero(falls > 1e-8))
        assert nonmonotone == 0
        curvature = np.diff(samples, n=2)
        signs = np.sign(curvature[np.abs(curvature) > samples.max() * 1e-4])
        curvature_changes = int(np.count_nonzero(np.diff(signs)))
        diagnostics.append([int(years[-1]+step), *target.tolist(), curvature_changes, method, nonmonotone])
        if step:
            # Retain original ages through 96. Extend all forecasts with the same
            # anchored Kannisto rule as historical_curve, without altering UB.
            ceiling = max(1., 1.10 * np.max(prediction[-12:]))
            logits = logit(prediction[-12:] / ceiling)
            slope = max(0., np.polyfit(np.arange(12), logits, 1)[0])
            tail = ceiling * expit(logits[-1] + slope*np.arange(1, 5))
            forecasts.append(np.r_[prediction,tail])
    return np.stack(forecasts), {
        "statistics": ["M", "UB", "DoI", "d(M)", "log(d(x0))"],
        "knots": print_trends,
        "year_fields": ["year", "M", "UB", "DoI", "d(M)", "d(x0)",
                        "discrete_curvature_changes", "solver", "nonmonotone_intervals"],
        "years": diagnostics,
    }







