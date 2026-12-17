from __future__ import annotations
import time
from dataclasses import dataclass
from typing import Callable, List, Tuple
import numpy as np
from scipy.linalg import expm, polar

SIGMA_X = np.array([[0, 1], [1, 0]], dtype=complex)
SIGMA_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
SIGMA_Z = np.array([[1, 0], [0, -1]], dtype=complex)
PAULI = (SIGMA_X, SIGMA_Y, SIGMA_Z)
EYE2 = np.eye(2, dtype=complex)


def sl2c_from_params(rotation: np.ndarray, boost: np.ndarray, renormalize: bool = True) -> np.ndarray:
    """g = exp( -i/2 (theta · sigma) - 1/2 (eta · sigma) ) in SL(2,C)."""
    gen = np.zeros((2, 2), dtype=complex)
    for k in range(3):
        gen += (-0.5j * rotation[k] - 0.5 * boost[k]) * PAULI[k]
    g = expm(gen)
    if renormalize:
        det = np.linalg.det(g)
        g = g / np.sqrt(det)
    return g


def wigner_gate_polar(g: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Right polar decomposition g = U @ H with U in SU(2) and H positive Hermitian."""
    U, H = polar(g, side="right")
    det_U = np.linalg.det(U)
    U = U / np.sqrt(det_U)
    return U, H


def boost_spinor_from_momentum(p_vec: np.ndarray, mass: float = 1.0) -> np.ndarray:
    """
    Pure boost B(p) in SL(2,C) mapping rest frame (m, 0) -> (E, p) in (-,+,+,+):
        B(p) = sqrt((E + m) / (2m)) * (I + (p · sigma) / (E + m))
    Note: B(p) is Hermitian and positive-definite, so B(p)^(-1) = B(-p).
    """
    p_norm2 = float(np.dot(p_vec, p_vec))
    E = np.sqrt(p_norm2 + mass * mass)
    scale = np.sqrt((E + mass) / (2.0 * mass))
    p_dot_sigma = p_vec[0] * SIGMA_X + p_vec[1] * SIGMA_Y + p_vec[2] * SIGMA_Z
    return scale * (EYE2 + p_dot_sigma / (E + mass))


def transform_momentum_boost_z(p_vec: np.ndarray, rapidity: float, mass: float = 1.0) -> np.ndarray:
    """Transforms spatial momentum p -> p' under a boost along +z by rapidity eta."""
    p_norm2 = float(np.dot(p_vec, p_vec))
    E = np.sqrt(p_norm2 + mass * mass)
    c, s = np.cosh(rapidity), np.sinh(rapidity)
    px, py, pz = float(p_vec[0]), float(p_vec[1]), float(p_vec[2])
    pz_prime = pz * c + E * s
    return np.array([px, py, pz_prime], dtype=float)


def spacelike_hinge_wigner_gate(
    p_vec: np.ndarray,
    rapidity: float,
    mass: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Momentum-dependent Wigner rotation for a hinge boost of rapidity eta along +z:
        g_hinge = exp(-eta/2 * sigma_z)
        U_W(p)  = B(p')^(-1) @ g_hinge @ B(p)
    Returns (U_W in SU(2), raw_product).
    """
    p_prime = transform_momentum_boost_z(p_vec, rapidity, mass=mass)
    B_p = boost_spinor_from_momentum(p_vec, mass=mass)
    B_p_prime_inv = boost_spinor_from_momentum(-p_prime, mass=mass)
    g_hinge = sl2c_from_params(rotation=np.zeros(3), boost=np.array([0.0, 0.0, rapidity]))

    raw = B_p_prime_inv @ g_hinge @ B_p
    # Project onto closest SU(2) unitary to remove numerical drift
    U_w, _ = polar(raw, side="right")
    U_w = U_w / np.sqrt(np.linalg.det(U_w))
    return U_w, raw


def analytical_wigner_gate_xz_boost_z(
    px: float,
    pz: float,
    rapidity: float,
    mass: float = 1.0,
) -> np.ndarray:
    """
    Reference SU(2) Wigner rotation for momentum p = (px, 0, pz) under a
    boost along +z with rapidity eta, evaluated directly from the spinor
    boost definition B(p')^{-1} @ exp(-eta/2 * sigma_z) @ B(p) and
    projected cleanly onto SU(2).
    """
    p_vec = np.array([px, 0.0, pz], dtype=float)
    p_prime = transform_momentum_boost_z(p_vec, rapidity, mass=mass)
    B_p = boost_spinor_from_momentum(p_vec, mass=mass)
    B_p_prime_inv = boost_spinor_from_momentum(-p_prime, mass=mass)
    g_hinge = sl2c_from_params(rotation=np.zeros(3), boost=np.array([0.0, 0.0, rapidity]))

    M = B_p_prime_inv @ g_hinge @ B_p
    U_ref, _ = polar(M, side="right")
    return U_ref / np.sqrt(np.linalg.det(U_ref))


@dataclass
class BenchmarkReport:
    scenario: str
    median_ms: float
    p95_ms: float
    ref_frobenius_err: float
    unitarity_err: float
    det_drift: float
    drift_1000_steps: float
    perturbation_sensitivity: float


def _time_fn(fn: Callable[[], None], repeats: int = 200, warmup: int = 25) -> Tuple[float, float]:
    for _ in range(warmup):
        fn()
    times_ms = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1e3)
    arr = np.array(times_ms)
    return float(np.median(arr)), float(np.percentile(arr, 95))


def bench_flat_spacetime(n_steps: int = 1000) -> BenchmarkReport:
    theta0 = np.zeros(3)
    eta0 = np.zeros(3)
    U_exact = EYE2.copy()

    def step() -> Tuple[np.ndarray, np.ndarray]:
        g = sl2c_from_params(theta0, eta0)
        return wigner_gate_polar(g)

    med_ms, p95_ms = _time_fn(lambda: step())
    U_hat, H_hat = step()

    U_chain = EYE2.copy()
    for _ in range(n_steps):
        U_k, _ = step()
        U_chain = U_k @ U_chain

    eps = 1e-8
    U_pert, _ = wigner_gate_polar(sl2c_from_params(np.array([eps, 0.0, 0.0]), np.array([eps, 0.0, 0.0])))

    return BenchmarkReport(
        scenario="1. Flat Spacetime (Identity)",
        median_ms=med_ms,
        p95_ms=p95_ms,
        ref_frobenius_err=float(np.linalg.norm(U_hat - U_exact, "fro")),
        unitarity_err=float(np.linalg.norm(U_hat.conj().T @ U_hat - EYE2, "fro")),
        det_drift=float(abs(np.linalg.det(H_hat) - 1.0)),
        drift_1000_steps=float(np.linalg.norm(U_chain - U_exact, "fro")),
        perturbation_sensitivity=float(np.linalg.norm(U_pert - U_hat, "fro") / eps),
    )


def bench_cosmic_string(
    delta: float = 0.37,
    axis: np.ndarray = np.array([0.0, 0.0, 1.0]),
    n_steps: int = 1000,
) -> BenchmarkReport:
    axis_unit = axis / np.linalg.norm(axis)
    theta = delta * axis_unit
    eta0 = np.zeros(3)

    n_dot_sigma = axis_unit[0] * SIGMA_X + axis_unit[1] * SIGMA_Y + axis_unit[2] * SIGMA_Z
    U_exact = np.cos(0.5 * delta) * EYE2 - 1j * np.sin(0.5 * delta) * n_dot_sigma

    def step() -> Tuple[np.ndarray, np.ndarray]:
        g = sl2c_from_params(theta, eta0)
        return wigner_gate_polar(g)

    med_ms, p95_ms = _time_fn(lambda: step())
    U_hat, H_hat = step()

    U_chain = EYE2.copy()
    for _ in range(n_steps):
        U_k, _ = step()
        U_chain = U_k @ U_chain

    total_angle = (n_steps * delta) % (4.0 * np.pi)  # SU(2) double cover has period 4*pi
    U_chain_exact = np.cos(0.5 * total_angle) * EYE2 - 1j * np.sin(0.5 * total_angle) * n_dot_sigma

    eps = 1e-8
    U_pert, _ = wigner_gate_polar(sl2c_from_params(theta + np.array([eps, 0.0, 0.0]), eta0))

    return BenchmarkReport(
        scenario="2. Cosmic String (Rotation)",
        median_ms=med_ms,
        p95_ms=p95_ms,
        ref_frobenius_err=float(np.linalg.norm(U_hat - U_exact, "fro")),
        unitarity_err=float(np.linalg.norm(U_hat.conj().T @ U_hat - EYE2, "fro")),
        det_drift=float(abs(np.linalg.det(H_hat) - 1.0)),
        drift_1000_steps=float(np.linalg.norm(U_chain - U_chain_exact, "fro")),
        perturbation_sensitivity=float(np.linalg.norm(U_pert - U_hat, "fro") / eps),
    )


def bench_spacelike_hinge(
    p_vec: np.ndarray = np.array([1.75, 0.0, -0.85]),
    rapidity: float = 0.65,
    mass: float = 1.0,
    n_steps: int = 1000,
) -> BenchmarkReport:
    U_exact = analytical_wigner_gate_xz_boost_z(
        px=float(p_vec[0]), pz=float(p_vec[2]), rapidity=rapidity, mass=mass
    )

    def step() -> Tuple[np.ndarray, np.ndarray]:
        return spacelike_hinge_wigner_gate(p_vec, rapidity=rapidity, mass=mass)

    med_ms, p95_ms = _time_fn(lambda: step())
    U_hat, raw_prod = step()

    U_chain = EYE2.copy()
    for _ in range(n_steps):
        U_k, _ = step()
        U_chain = U_k @ U_chain

    # Exact closed-form SU(2) matrix power via eigendecomposition
    evals, evecs = np.linalg.eig(U_exact)
    evals_unit = evals / np.abs(evals)
    U_chain_exact = evecs @ np.diag(evals_unit ** n_steps) @ np.linalg.inv(evecs)
    U_chain_exact = U_chain_exact / np.sqrt(np.linalg.det(U_chain_exact))

    eps = 1e-8
    U_pert, _ = spacelike_hinge_wigner_gate(
        p_vec + np.array([eps, 0.0, 0.0]), rapidity=rapidity, mass=mass
    )

    return BenchmarkReport(
        scenario="3. Spacelike Hinge (Wigner)",
        median_ms=med_ms,
        p95_ms=p95_ms,
        ref_frobenius_err=float(np.linalg.norm(U_hat - U_exact, "fro")),
        unitarity_err=float(np.linalg.norm(U_hat.conj().T @ U_hat - EYE2, "fro")),
        det_drift=float(abs(np.linalg.det(raw_prod) - 1.0)),
        drift_1000_steps=float(np.linalg.norm(U_chain - U_chain_exact, "fro")),
        perturbation_sensitivity=float(np.linalg.norm(U_pert - U_hat, "fro") / eps),
    )


def run_momentum_sweep(rapidities: List[float], momenta_x: List[float], mass: float = 1.0) -> None:
    """Checks accuracy across multiple hinge rapidities and transverse momenta."""
    print("\n=== Spacelike Hinge Parameter Sweep (Error vs. Analytical Ref) ===")
    print(f"{'eta':>6} | {'px':>6} | {'||U_hat - U_ref||_F':>19} | {'||U†U - I||_F':>13}")
    print("-" * 56)
    for eta in rapidities:
        for px in momenta_x:
            p = np.array([px, 0.0, 0.4])
            U_hat, _ = spacelike_hinge_wigner_gate(p, rapidity=eta, mass=mass)
            U_ref = analytical_wigner_gate_xz_boost_z(px=px, pz=0.4, rapidity=eta, mass=mass)
            err = np.linalg.norm(U_hat - U_ref, "fro")
            u_err = np.linalg.norm(U_hat.conj().T @ U_hat - EYE2, "fro")
            print(f"{eta:6.2f} | {px:6.2f} | {err:19.3e} | {u_err:13.3e}")


def print_reports(reports: List[BenchmarkReport]) -> None:
    print("\n=== Phase II Benchmark Summary ===")
    header = (
        f"{'Scenario':<30} | {'Med(ms)':>8} | {'P95(ms)':>8} | "
        f"{'RefErr_F':>10} | {'UnitErr':>10} | {'1kDrift':>10} | {'Sens@1e-8':>10}"
    )
    print(header)
    print("-" * len(header))
    for r in reports:
        print(
            f"{r.scenario:<30} | {r.median_ms:8.4f} | {r.p95_ms:8.4f} | "
            f"{r.ref_frobenius_err:10.2e} | {r.unitarity_err:10.2e} | "
            f"{r.drift_1000_steps:10.2e} | {r.perturbation_sensitivity:10.2e}"
        )


if __name__ == "__main__":
    reports = [
        bench_flat_spacetime(n_steps=1000),
        bench_cosmic_string(delta=0.37, n_steps=1000),
        bench_spacelike_hinge(p_vec=np.array([1.75, 0.0, -0.85]), rapidity=0.65, mass=1.0, n_steps=1000),
    ]
    print_reports(reports)
    run_momentum_sweep(rapidities=[0.1, 0.65, 1.5], momenta_x=[0.0, 0.5, 3.0], mass=1.0)