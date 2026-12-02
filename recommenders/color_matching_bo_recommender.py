"""Shared-model Bayesian optimization for the color_matching_bo workflow.

One model maps a well's composition (uL of each dye; water fills the rest) to its
blank-subtracted absorbance at each read wavelength. Every measured well trains it,
whichever target it was aimed at. To aim at one target, the model ranks every
composition on the dispense grid by a lower confidence bound on the Euclidean
distance between its predicted absorbance vector and the target's:

    LCB = || mu(x) - target || - beta * || sigma(x) ||

and the batch is built greedily: each pick is added to the model at its predicted
value (kriging believer) before the next is chosen, so a batch spreads out.

Model: one Gaussian process per wavelength (sklearn), inputs as fractions of the well
volume, kernel = constant * linear + constant * RBF (one length scale per dye) + noise.
The linear part carries Beer-Lambert behaviour; the RBF part absorbs deviations from
it (for example reader saturation or dye interactions).
"""
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, DotProduct, WhiteKernel


def grid_levels(step_ul, well_ul):
    """Number of dispense steps that fit in one well (well_ul / step_ul, rounded down)."""
    if step_ul <= 0 or well_ul <= 0:
        raise ValueError(f"step ({step_ul}) and well volume ({well_ul}) must be > 0")
    return int(np.floor(well_ul / step_ul + 1e-9))


def composition_grid(n_dyes, step_ul, well_ul):
    """Every dye-volume vector (uL) on the grid: multiples of step_ul with sum <= well_ul.

    Returns an (n, n_dyes) float array. With 3 dyes, 5 uL steps and 250 uL wells this is
    23,426 compositions.
    """
    if n_dyes < 1:
        raise ValueError("Need at least one dye")
    levels = grid_levels(step_ul, well_ul)
    rows = []

    def build(prefix, remaining, left):
        if left == 0:
            rows.append(prefix)
            return
        for k in range(remaining + 1):
            build(prefix + [k], remaining - k, left - 1)

    build([], levels, n_dyes)
    return np.asarray(rows, dtype=float) * step_ul


def _simplex_coords(x_ul, well_ul):
    """Dye fractions plus the water fraction, so distances treat water like any component."""
    frac = np.atleast_2d(x_ul) / well_ul
    return np.hstack([frac, 1.0 - frac.sum(axis=1, keepdims=True)])


def initial_design(n_points, n_dyes, step_ul, well_ul):
    """Space-filling start on the grid (deterministic farthest-point sampling).

    The first point is the grid composition closest to equal parts of every dye and
    water; each next point is the grid composition farthest from all chosen so far.
    """
    if n_points < 1:
        raise ValueError("Need at least one initial point")
    grid = composition_grid(n_dyes, step_ul, well_ul)
    if n_points > len(grid):
        raise ValueError(f"{n_points} initial points requested; the grid has only {len(grid)}")
    coords = _simplex_coords(grid, well_ul)
    centre = np.full(n_dyes + 1, 1.0 / (n_dyes + 1))
    chosen = [int(np.argmin(np.linalg.norm(coords - centre, axis=1)))]
    nearest = np.linalg.norm(coords - coords[chosen[0]], axis=1)
    while len(chosen) < n_points:
        pick = int(np.argmax(nearest))
        chosen.append(pick)
        nearest = np.minimum(nearest, np.linalg.norm(coords - coords[pick], axis=1))
    return grid[chosen]


def _kernel(n_dyes):
    return (ConstantKernel(1.0, (1e-3, 1e3)) * DotProduct(sigma_0=1e-3, sigma_0_bounds="fixed")
            + ConstantKernel(0.1, (1e-4, 1e2)) * RBF(length_scale=np.full(n_dyes, 0.5),
                                                     length_scale_bounds=(1e-2, 1e2))
            + WhiteKernel(1e-4, (1e-8, 1e-1)))


class SharedAbsorbanceModel:
    """One GP per wavelength: composition (uL) -> blank-subtracted absorbance (AU)."""

    def __init__(self, well_ul, random_state=0):
        self.well_ul = float(well_ul)
        self.random_state = random_state
        self.models = []

    def fit(self, x_ul, y_abs):
        x = np.atleast_2d(np.asarray(x_ul, dtype=float)) / self.well_ul
        y = np.asarray(y_abs, dtype=float)
        if y.ndim != 2 or len(y) != len(x):
            raise ValueError("y_abs must be (n_wells, n_wavelengths) and match x_ul")
        if not np.isfinite(y).all():
            raise ValueError("Absorbance training data contains missing or non-finite values")
        if len(x) < 2:
            raise ValueError("Need at least two measured wells to fit the model")
        self.models = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            for j in range(y.shape[1]):
                gp = GaussianProcessRegressor(kernel=_kernel(x.shape[1]), normalize_y=True,
                                              n_restarts_optimizer=2, random_state=self.random_state)
                gp.fit(x, y[:, j])
                self.models.append(gp)
        return self

    def refit_fixed(self, x_ul, y_abs):
        """Refit with the already-optimized kernels (no hyperparameter search)."""
        x = np.atleast_2d(np.asarray(x_ul, dtype=float)) / self.well_ul
        y = np.asarray(y_abs, dtype=float)
        new = []
        for j, gp in enumerate(self.models):
            fixed = GaussianProcessRegressor(kernel=gp.kernel_, normalize_y=True, optimizer=None)
            fixed.fit(x, y[:, j])
            new.append(fixed)
        self.models = new
        return self

    def predict(self, x_ul):
        if not self.models:
            raise RuntimeError("Model is not fitted")
        x = np.atleast_2d(np.asarray(x_ul, dtype=float)) / self.well_ul
        means, stds = [], []
        for gp in self.models:
            m, s = gp.predict(x, return_std=True)
            means.append(m)
            stds.append(s)
        return np.column_stack(means), np.column_stack(stds)


def lcb_distance(mu, sigma, target, beta):
    """Lower confidence bound on the Euclidean distance to target, per candidate row."""
    distance = np.linalg.norm(mu - np.asarray(target, dtype=float), axis=1)
    return distance - beta * np.linalg.norm(sigma, axis=1)


def propose_batch(x_measured_ul, y_measured, target_abs, n_points, step_ul, well_ul, beta,
                  random_state=0):
    """Propose n_points new grid compositions aimed at target_abs.

    x_measured_ul: (n, n_dyes) uL of each dye in every measured well (all targets' data)
    y_measured:    (n, n_wavelengths) blank-subtracted absorbance of those wells
    Returns (compositions (n_points, n_dyes) uL, predicted distances, LCB values).
    Compositions already measured, or already in the batch, are never proposed.
    """
    if n_points < 1:
        raise ValueError("n_points must be >= 1")
    x_measured = np.atleast_2d(np.asarray(x_measured_ul, dtype=float))
    y_measured = np.asarray(y_measured, dtype=float)
    grid = composition_grid(x_measured.shape[1], step_ul, well_ul)
    measured_keys = {tuple(np.round(row, 6)) for row in x_measured}
    available = np.array([tuple(np.round(row, 6)) not in measured_keys for row in grid])
    model = SharedAbsorbanceModel(well_ul, random_state=random_state).fit(x_measured, y_measured)
    x_train, y_train = x_measured.copy(), y_measured.copy()
    picks, distances, scores = [], [], []
    for i in range(n_points):
        if not available.any():
            break
        mu, sigma = model.predict(grid)
        score = lcb_distance(mu, sigma, target_abs, beta)
        score[~available] = np.inf
        best = int(np.argmin(score))
        picks.append(grid[best])
        distances.append(float(np.linalg.norm(mu[best] - np.asarray(target_abs, dtype=float))))
        scores.append(float(score[best]))
        available[best] = False
        if i + 1 < n_points:
            x_train = np.vstack([x_train, grid[best]])
            y_train = np.vstack([y_train, mu[best]])
            model.refit_fixed(x_train, y_train)
    if not picks:
        raise RuntimeError("No unmeasured compositions left on the grid")
    return np.asarray(picks), np.asarray(distances), np.asarray(scores)
