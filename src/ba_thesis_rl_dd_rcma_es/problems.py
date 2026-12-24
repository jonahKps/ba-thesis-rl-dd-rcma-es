# Based on diagonal decoding adaptation by Akimoto and Hansen (2026)
# https://github.com/akimotolab/RCMA
# Original: code/problem.py
# Modified, Jonah Kapski (2026).

from functools import partial
import math
import numpy as np


PROBLEM_NAMES = {
    0: "sphere",
    1: "cigar",
    2: "ellipsoid",
    3: "discus",
    4: "two_axes",
    5: "cigar_discus",
    6: "rotated_cigar",
    7: "rotated_two_axes",
    8: "rotated_discus",
    9: "rotated_cigar_discus",
    10: "ellipsoid_cigar",
    11: "ellipsoid_discus",
    12: "ellipsoid_cigar_discus",
    13: "subspace_rotated_ellipsoid",
    14: "fourblock_rotated_ellipsoid",
    15: "rotated_ellipsoid",
    16: "rosenbrock",
    17: "rotated_rosenbrock",
    18: "bent_cigar",
    19: "attractive_sector",
    20: "skew_sphere",
    21: "low_rank_quartic",
}

PROBLEM_IDS = {name: id_func for id_func, name in PROBLEM_NAMES.items()}

# Diagnostic function coefficient, not a global condition number.
LOW_RANK_QUARTIC_ALPHA = 1e4


def resolve_problem_parameters(id_func, dim, k_f=None, condition_number=None):
    """Resolve rank and spectral contrast, preserving legacy objective defaults.

    For ellipsoid_cigar_discus, condition_number refers to the rotated
    quadratic form before fixed diagonal coordinate scaling (not the
    condition number of the full Hessian).
    """
    if isinstance(id_func, str):
        id_func = PROBLEM_IDS.get(id_func)
    if id_func == 21:
        if condition_number is not None:
            raise ValueError("low_rank_quartic has position-dependent conditioning; omit condition_number.")
        if k_f is None:
            k_f = int(math.log(dim))
        if isinstance(k_f, (bool, np.bool_)) or not isinstance(k_f, (int, np.integer)) or not 0 <= k_f < dim:
            raise ValueError("low_rank_quartic requires an integer 0 <= k_f < dimension.")
        return int(k_f), None
    if id_func not in (6, 8, 9, 12):
        if k_f is not None or condition_number is not None:
            raise ValueError("Unsupported k_f or condition_number for this problem.")
        return None, None

    if k_f is None:
        k_f = int(math.log(dim))
    limit = dim // 2 if id_func in (9, 12) else dim - 1
    if isinstance(k_f, (bool, np.bool_)) or not isinstance(k_f, (int, np.integer)) or not 0 <= k_f <= limit:
        raise ValueError(f"k_f must be an integer between 0 and {limit}.")
    if condition_number is None:
        condition_number = {6: 1e6, 8: 1e6, 9: 1e8, 12: 1e4}[id_func] if k_f else 1.0
    if isinstance(condition_number, (bool, np.bool_)) or not math.isfinite(condition_number) or condition_number < 1:
        raise ValueError("condition_number must be finite and at least 1.")
    if k_f == 0 and condition_number != 1:
        raise ValueError("A nontrivial condition number requires at least one special direction.")
    return int(k_f), float(condition_number)


def structural_complexity_target(function, k_f, condition_number, k_max):
    """Training-only structural rank targets for the quadratic families.

    For ellipsoid_cigar_discus, the target describes the residual
    correlation structure after ideal diagonal decoding, not necessarily
    the most efficient rank at every stage of adaptation.
    """
    if function not in ("rotated_cigar", "rotated_discus", "rotated_cigar_discus",
                        "ellipsoid_cigar_discus"):
        raise ValueError(f"No structural complexity target defined for {function!r}.")
    if k_f is None or condition_number is None:
        raise ValueError("Complexity supervision requires resolved problem parameters.")
    # No special correlation directions at unit contrast. Respect the lower bound.
    rank = max(1, int(k_f)) if condition_number > 1 else 1
    target = {
        "rotated_cigar": (rank, 1),
        "rotated_discus": (1, rank),
        "rotated_cigar_discus": (rank, rank),
        "ellipsoid_cigar_discus": (rank, rank),
    }[function]
    if sum(target) > k_max:
        raise ValueError(f"Structural target {target} exceeds k_max={k_max}.")
    return target


def random_axes(dim, n_axes, rng=None):
    if rng is None:
        rng = np.random

    R = rng.normal(0, 1, (n_axes, dim))
    for i in range(n_axes):
        for j in range(i):
            R[i] = R[i] - np.dot(R[i], R[j]) * R[j]
        R[i] = R[i] / np.linalg.norm(R[i])
    return R


def asymmetric_transformation_generator(dim, beta):
    exp = beta * np.arange(dim) / (dim - 1)

    def transform(x):
        return x ** (1 + exp * np.sqrt(np.fmax(x, 0)))

    return transform


class Problem:

    def __init__(self, id_func, dim, seed=None, *, k_f=None, condition_number=None):
        if isinstance(id_func, str):
            if id_func not in PROBLEM_IDS:
                raise ValueError(f"Unknown problem: {id_func}")
            id_func = PROBLEM_IDS[id_func]

        if id_func not in PROBLEM_NAMES:
            raise ValueError(f"Unknown problem ID: {id_func}")

        if dim < 2:
            raise ValueError("Dimension must be at least 2.")

        if id_func == 14 and dim < 4:
            raise ValueError("Four-block rotation requires dimension >= 4.")

        self.k_f, self.condition_number = resolve_problem_parameters(id_func, dim, k_f, condition_number)
        self.id_func = id_func
        self.name = PROBLEM_NAMES[id_func]
        self.dim = dim
        self.rng = np.random.default_rng(seed)
        self.x_opt = np.zeros(dim)
        self.f_opt = 0.0

        if id_func == 0:
            # sphere
            self.func = self.sphere
            self.x0 = 3.0 * self.rng.standard_normal(dim)
            self.sigma0 = 1.0 * np.ones(dim)

        elif id_func == 1:
            # cigar
            k = int(math.log(dim))
            R = np.eye(k, dim)
            self.func = partial(self.ellcigtab, axes=R, axis_scales=np.array([1e-3]*k), coordinate_scales=1e0)
            self.x0 = 3.0 * self.rng.standard_normal(dim)
            self.sigma0 = 1.0 * np.ones(dim)

        elif id_func == 2:
            # ellipsoid
            self.func = self.ellipsoid
            self.x0 = 3.0 * self.rng.standard_normal(dim)
            self.sigma0 = 1.0 * np.ones(dim)

        elif id_func == 3:
            # discus
            k = int(math.log(dim))
            R = np.eye(k, dim)
            self.func = partial(self.ellcigtab, axes=R, axis_scales=np.array([1e3]*k), coordinate_scales=1e0)
            self.x0 = 3.0 * self.rng.standard_normal(dim)
            self.sigma0 = 1.0 * np.ones(dim)

        elif id_func == 4:
            # two axes
            self.func = self.twoaxes
            self.x0 = 3.0 * self.rng.standard_normal(dim)
            self.sigma0 = 1.0 * np.ones(dim)

        # elif id_func == 5:
        #     # cigar discus
        #     k = int(math.log(dim))
        #     R = np.eye(k * 2, dim)
        #     self.func = partial(self.ellcigtab, axes=R, axis_scales=np.array([10**(-1.5)]*k + [10**(1.5)]*k), coordinate_scales=1.0)
        #     self.x0 = 3.0 * self.rng.standard_normal(dim)
        #     self.sigma0 = 1.0 * np.ones(dim
        
        elif id_func == 5:
            # cigar discus
            k = int(math.log(dim))
            alpha = 1e8

            weights = np.full(dim, math.sqrt(alpha))
            weights[:k] = 1.0
            if k > 0:
                weights[-k:] = alpha

            self.func = lambda x: np.dot(x ** 2, weights)
            self.x0 = 3.0 * self.rng.standard_normal(dim)
            self.sigma0 = 1.0 * np.ones(dim)

        elif id_func == 6:
            # rotated cigar
            k = self.k_f
            R = random_axes(dim, k, self.rng)
            self.func = partial(self.ellcigtab, axes=R, axis_scales=np.array([self.condition_number ** -0.5]*k), coordinate_scales=1e0)
            self.x0 = 3.0 * self.rng.standard_normal(dim)
            self.sigma0 = 1.0 * np.ones(dim)

        elif id_func == 7:
            # rotated two axes
            self.func = self.random_rotation(self.twoaxes, dim)
            self.x0 = 3.0 * self.rng.standard_normal(dim)
            self.sigma0 = 1.0 * np.ones(dim)

        elif id_func == 8:
            # rotated discus
            k = self.k_f
            R = random_axes(dim, k, self.rng)
            self.func = partial(self.ellcigtab, axes=R, axis_scales=np.array([self.condition_number ** 0.5]*k), coordinate_scales=1e0)
            self.x0 = 3.0 * self.rng.standard_normal(dim)
            self.sigma0 = 1.0 * np.ones(dim)

        elif id_func == 9:
            # rotated cigar discus
            k = self.k_f
            R = random_axes(dim, k * 2, self.rng)
            scale = self.condition_number ** 0.25
            self.func = partial(self.ellcigtab, axes=R, axis_scales=np.array([1.0 / scale]*k + [scale]*k), coordinate_scales=1.0)
            self.x0 = 3.0 * self.rng.standard_normal(dim)
            self.sigma0 = 1.0 * np.ones(dim)

        elif id_func == 10:
            # ellipsoid cigar
            k = int(math.log(dim))
            R = random_axes(dim, k, self.rng)
            self.func = partial(self.ellcigtab, axes=R, axis_scales=np.array([10**(-2)]*k), coordinate_scales=np.logspace(0, 1, dim, base=1e2))
            self.x0 = 3.0 * self.rng.standard_normal(dim)
            self.sigma0 = 1.0 * np.ones(dim)

        elif id_func == 11:
            # ellipsoid discus
            k = int(math.log(dim))
            R = random_axes(dim, k, self.rng)
            self.func = partial(self.ellcigtab, axes=R, axis_scales=np.array([10**(2)]*k), coordinate_scales=np.logspace(0, 1, dim, base=1e2))
            self.x0 = 3.0 * self.rng.standard_normal(dim)
            self.sigma0 = 1.0 * np.ones(dim)

        elif id_func == 12:
            # Ellipsoid Cigar-Discus: rotated low-rank structure in the
            # diagonally scaled coordinates. Preserve the original diagonal
            # scaling and default special-axis factors (0.1 and 10).
            k = self.k_f
            R = random_axes(dim, k * 2, self.rng)
            scale = self.condition_number ** 0.25
            self.func = partial(self.ellcigtab, axes=R,
                                axis_scales=np.array([1.0 / scale]*k + [scale]*k),
                                coordinate_scales=np.logspace(0, 1, dim, base=1e2))
            self.x0 = 3.0 * self.rng.standard_normal(dim)
            self.sigma0 = 1.0 * np.ones(dim)

        elif id_func == 13:
            # subspace rotated ellipsoid
            k = int(2 * math.log(dim))
            self.func = self.subspace_random_rotation(self.ellipsoid, dim, k)
            self.x0 = 3.0 * self.rng.standard_normal(dim)
            self.sigma0 = 1.0 * np.ones(dim)

        elif id_func == 14:
            # 4-blocks rotated ellipsoid
            self.func = self.fourblock_random_rotation(self.ellipsoid, dim)
            self.x0 = 3.0 * self.rng.standard_normal(dim)
            self.sigma0 = 1.0 * np.ones(dim)

        elif id_func == 15:
            # rotated ellipsoid
            self.func = self.random_rotation(self.ellipsoid, dim)
            self.x0 = 3.0 * self.rng.standard_normal(dim)
            self.sigma0 = 1.0 * np.ones(dim)

        elif id_func == 16:
            # rosenbrock
            self.func = self.rosenbrock
            self.x_opt = np.ones(dim)
            self.x0 = 0.1 * self.rng.standard_normal(dim)
            self.sigma0 = 0.1 * np.ones(dim)

        elif id_func == 17:
            # rotated rosenbrock
            R = random_axes(dim, dim, self.rng)

            def rotatedfunc(x):
                return self.rosenbrock(np.dot(x, R.T))

            self.func = rotatedfunc
            self.x_opt = np.dot(np.ones(dim), R)
            self.x0 = 0.1 * self.rng.standard_normal(dim)
            self.sigma0 = 0.1 * np.ones(dim)

        elif id_func == 18:
            # bent cigar
            self.func = self.generate_bent_cigar(dim)
            self.x0 = 3.0 * self.rng.standard_normal(dim)
            self.sigma0 = 1.0 * np.ones(dim)

        elif id_func == 19:
            # attractive sector
            self.x_opt = self.rng.standard_normal(dim)
            self.func = self.generate_attractive_sector(dim, self.x_opt)
            self.x0 = 3.0 * self.rng.standard_normal(dim)
            self.sigma0 = 1.0 * np.ones(dim)

        elif id_func == 20:
            # skew sphere
            self.func = self.skewsphere
            self.x0 = 3.0 * self.rng.standard_normal(dim)
            self.sigma0 = 1.0 * np.ones(dim)

        elif id_func == 21:
            # Static, strictly convex diagnostic with vanishing low-rank anisotropy.
            R = random_axes(dim, self.k_f, self.rng)
            self.func = partial(self.low_rank_quartic, axes=R)
            self.x0 = 3.0 * self.rng.standard_normal(dim)
            self.sigma0 = 1.0 * np.ones(dim)

    def __call__(self, x):
        return self.func(x)

    def get_initial_distribution(self):
        return self.x0.copy(), self.sigma0.copy()

    def sample_initial_distribution(self):
        scale = 0.1 if self.id_func in (16, 17) else 3.0
        sigma = 0.1 if self.id_func in (16, 17) else 1.0
        return scale * self.rng.standard_normal(self.dim), sigma * np.ones(self.dim)

    def get_initial_fvalue(self):
        return self(self.x0.reshape((1, -1)))[0]

    def random_rotation(self, func, dim):
        R = random_axes(dim, dim, self.rng)

        def rotatedfunc(x):
            return func(np.dot(x, R.T))

        return rotatedfunc

    def subspace_random_rotation(self, func, dim, subdim):
        R = random_axes(dim, subdim, self.rng)

        def rotatedfunc(x):
            return func(np.dot(x, R.T))

        return rotatedfunc

    def fourblock_random_rotation(self, func, dim):
        dim1 = dim // 4
        dim2 = dim - dim1 * 3
        R1 = random_axes(dim1, dim1, self.rng)
        R2 = random_axes(dim1, dim1, self.rng)
        R3 = random_axes(dim1, dim1, self.rng)
        R4 = random_axes(dim2, dim2, self.rng)

        def rotatedfunc(x):
            y = np.zeros(x.shape)
            y[:, :dim1] = np.dot(x[:, :dim1], R1.T)
            y[:, dim1:2*dim1] = np.dot(x[:, dim1:2*dim1], R2.T)
            y[:, 2*dim1:3*dim1] = np.dot(x[:, 2*dim1:3*dim1], R3.T)
            y[:, -dim2:] = np.dot(x[:, -dim2:], R4.T)
            return func(y)

        return rotatedfunc

    def sphere(self, x):
        return np.sum(x ** 2, axis=1)

    def low_rank_quartic(self, x, axes):
        z = x @ axes.T
        return np.sum(x ** 2, axis=1) + LOW_RANK_QUARTIC_ALPHA * np.sum(z ** 4, axis=1)

    def ellipsoid(self, x):
        a = 1e3
        dim = x.shape[1]
        diaghess = a**(2.0 * np.arange(dim) / float(dim - 1))
        return np.dot(x ** 2, diaghess)

    def twoaxes(self, x):
        a = 1e3
        dim = x.shape[1]
        diaghess = np.array([1e6] * (dim//2) + [1.0] * (dim - dim//2))
        return np.dot(x ** 2, diaghess)

    def ellcigtab(self, x, axes, axis_scales, coordinate_scales):
        y = x * coordinate_scales
        fx = np.sum(y ** 2, axis=1)
        fx += np.dot(np.dot(y, axes.T) ** 2, axis_scales**2 - 1.)
        return fx

    def rosenbrock(self, x):
        a = 1e2
        return a * np.sum(
            (x[:, :-1]**2 - x[:, 1:])**2, axis=1) + np.sum(
                (x[:, :-1] - 1.0)**2, axis=1)

    def skewsphere(self, x):
        s = np.ones(x.shape)
        s[x > 0] = 1e4
        return np.sum(s * x ** 2, axis=1)

    def rastrigin(self, x):
        dim = x.shape[1]
        return 10.0 * dim + np.sum(x**2 - 10.0 * np.cos(2.0 * np.pi * x), axis=1)

    def generate_bent_cigar(self, dim, xopt=None):
        R = random_axes(dim, dim, self.rng)
        T = asymmetric_transformation_generator(dim, beta=0.5)
        D = np.array([1.0] + [1e6] * (dim - 1))

        if xopt is None:
            xopt = np.zeros(dim)

        def bentcigar(x):
            z = np.dot(T(np.dot(x - xopt, R.T)), R.T)
            return np.dot(z ** 2, D)

        return bentcigar

    def generate_attractive_sector(self, dim, xopt=None):
        R = random_axes(dim, dim, self.rng)
        Q = random_axes(dim, dim, self.rng)
        L = 10 ** (np.arange(dim) / (2 * (dim - 1)))

        if xopt is None:
            xopt = self.rng.standard_normal(dim)

        def attractivesector(x):
            z = np.dot(np.dot(x - xopt, R.T) * L, Q.T)
            s = np.ones(x.shape)
            s[z * xopt > 0] = 1e2
            w = np.sum((s * z)**2, axis=1)
            c1 = 10
            c2 = 7.9
            hatw = np.log(np.maximum(w, np.finfo(float).tiny))
            osz = np.exp(hatw + 0.049 * (np.sin(c1 * hatw) + np.sin(c2 * hatw)))
            return np.where(w == 0, 0.0, osz ** 0.9)

        return attractivesector
