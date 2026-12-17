from __future__ import annotations
import csv
import json
import time
from dataclasses import asdict, dataclass
from itertools import combinations, product
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
from scipy.linalg import expm, polar

SIGMA_X = np.array([[0, 1], [1, 0]], dtype=complex)
SIGMA_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
SIGMA_Z = np.array([[1, 0], [0, -1]], dtype=complex)
PAULI = (SIGMA_X, SIGMA_Y, SIGMA_Z)
EYE2 = np.eye(2, dtype=complex)


# ---------------------------------------------------------------------------
# Core Primitives
# ---------------------------------------------------------------------------
def project_su2(mat: np.ndarray) -> np.ndarray:
    U, _ = polar(mat, side="right")
    det_U = np.linalg.det(U)
    return U / np.sqrt(det_U)


def sl2c_from_params(rotation: np.ndarray, boost: np.ndarray) -> np.ndarray:
    gen = np.zeros((2, 2), dtype=complex)
    for k in range(3):
        gen += (-0.5j * rotation[k] - 0.5 * boost[k]) * PAULI[k]
    g = expm(gen)
    return g / np.sqrt(np.linalg.det(g))


def boost_spinor_from_momentum(p_vec: np.ndarray, mass: float = 1.0) -> np.ndarray:
    p_norm2 = float(np.dot(p_vec, p_vec))
    E = np.sqrt(p_norm2 + mass * mass)
    scale = np.sqrt((E + mass) / (2.0 * mass))
    p_dot_sigma = p_vec[0] * SIGMA_X + p_vec[1] * SIGMA_Y + p_vec[2] * SIGMA_Z
    return scale * (EYE2 + p_dot_sigma / (E + mass))


def transform_momentum_boost(p_vec: np.ndarray, boost_eta: np.ndarray, mass: float = 1.0) -> np.ndarray:
    r = float(np.linalg.norm(boost_eta))
    if r < 1e-12:
        return p_vec.copy()
    E = float(np.sqrt(np.dot(p_vec, p_vec) + mass * mass))
    gamma = float(np.cosh(r))
    beta_gamma = float(np.sinh(r))
    p_dot_eta = float(np.dot(p_vec, boost_eta))
    c_minus_1_over_r2 = (gamma - 1.0) / (r * r) if r > 1e-5 else 0.5 - (r * r) / 24.0
    s_over_r = beta_gamma / r if r > 1e-5 else 1.0 - (r * r) / 6.0
    return p_vec + (c_minus_1_over_r2 * p_dot_eta + s_over_r * E) * boost_eta


def hinge_wigner_gate(
    p_in: np.ndarray,
    p_out: np.ndarray,
    rotation: np.ndarray,
    boost: np.ndarray,
    mass: float = 1.0,
) -> np.ndarray:
    g = sl2c_from_params(rotation=rotation, boost=boost)
    B_in = boost_spinor_from_momentum(p_in, mass=mass)
    B_out_inv = boost_spinor_from_momentum(-p_out, mass=mass)
    return project_su2(B_out_inv @ g @ B_in)


# ---------------------------------------------------------------------------
# 1. Gate Expressivity & 2. Reachability / Target Approximation
# ---------------------------------------------------------------------------
def build_candidate_gate_sets(mass: float = 1.0) -> Dict[str, List[np.ndarray]]:
    """
    Constructs two contrasting gate sets:
      - 'preserving_set': momentum-preserving hinge gates (p_out = p_in)
      - 'changing_set':   momentum-changing Wigner gates (p_out = Lambda(eta) p_in)
    """
    p0 = np.array([1.2, 0.3, -0.5], dtype=float)
    specs = [
        (np.array([0.45, 0.15, 0.30]), np.array([0.20, 0.05, 0.35])),
        (np.array([-0.35, 0.50, -0.20]), np.array([-0.25, 0.30, 0.15])),
        (np.array([0.20, -0.40, 0.55]), np.array([0.10, -0.20, 0.40])),
        (np.array([-0.50, -0.15, -0.35]), np.array([0.30, 0.10, -0.30])),
    ]

    pres_gates: List[np.ndarray] = []
    chg_gates: List[np.ndarray] = []
    p_curr = p0.copy()
    for rot, bst in specs:
        pres_gates.append(hinge_wigner_gate(p0, p0, rot, bst, mass=mass))
        p_next = transform_momentum_boost(p_curr, bst, mass=mass)
        chg_gates.append(hinge_wigner_gate(p_curr, p_next, rot, bst, mass=mass))
        p_curr = p_next

    return {"preserving_set": pres_gates, "changing_set": chg_gates}


def evaluate_expressivity(gates: List[np.ndarray], word_len: int = 4, num_samples: int = 300, seed: int = 42) -> Dict[str, float]:
    """
    Samples random gate words of length `word_len` and measures:
      - mean_pairwise_dist: mean Frobenius distance between sampled words
      - trace_spread_std: std of |Tr(U)| / 2 (0 = identity/2*pi, 1 = pi rotation; uniform Haar has mean ~0.5)
      - coverage_bin_ratio: fraction of 16 angle/axis bins occupied across samples
    """
    rng = np.random.default_rng(seed)
    k = len(gates)
    words: List[np.ndarray] = []
    traces_norm: List[float] = []
    bins_hit = set()

    for _ in range(num_samples):
        idxs = rng.integers(0, k, size=word_len)
        U = EYE2.copy()
        for i in idxs:
            U = project_su2(gates[int(i)] @ U)
        words.append(U)
        tr_mag = min(1.0, abs(float(np.real(np.trace(U)))) * 0.5)
        traces_norm.append(tr_mag)
        # Discretize effective Bloch vector (rx, ry, rz) into coarse octant + trace bin
        rx = float(np.real(1j * U[0, 1]))
        ry = float(np.real(U[0, 1]))
        rz = float(np.real(U[0, 0]))
        oct_idx = (1 if rx >= 0 else 0) + 2 * (1 if ry >= 0 else 0) + 4 * (1 if rz >= 0 else 0)
        tr_bin = min(1, int(tr_mag * 2.0))
        bins_hit.add((oct_idx, tr_bin))

    # Subsample pairwise distances for speed
    sample_pairs = min(len(words), 120)
    dists = [
        float(np.linalg.norm(words[a] - words[b], "fro"))
        for a, b in combinations(range(sample_pairs), 2)
    ]

    return {
        "mean_pairwise_frob": float(np.mean(dists)) if dists else 0.0,
        "mean_half_trace": float(np.mean(traces_norm)),
        "std_half_trace": float(np.std(traces_norm)),
        "bloch_bin_coverage": float(len(bins_hit) / 16.0),
    }


def evaluate_reachability(gates: List[np.ndarray], max_depth: int = 3) -> Dict[str, float]:
    """
    Enumerates all words up to `max_depth` and computes minimum Frobenius distance
    to five canonical SU(2) targets: I, -i*sigma_x, -i*sigma_y, -i*sigma_z, and a skewed SU(2) gate.
    """
    targets = {
        "I": EYE2,
        "rot_x_pi": sl2c_from_params(np.array([np.pi, 0.0, 0.0]), np.zeros(3)),
        "rot_y_pi": sl2c_from_params(np.array([0.0, np.pi, 0.0]), np.zeros(3)),
        "rot_z_pi2": sl2c_from_params(np.array([0.0, 0.0, 0.5 * np.pi]), np.zeros(3)),
        "skew_su2": sl2c_from_params(np.array([0.7, -0.4, 0.9]), np.zeros(3)),
    }

    reachable: List[np.ndarray] = [EYE2.copy()]
    frontier: List[np.ndarray] = [EYE2.copy()]
    for _ in range(max_depth):
        next_frontier: List[np.ndarray] = []
        for base in frontier:
            for g in gates:
                cand = project_su2(g @ base)
                next_frontier.append(cand)
        reachable.extend(next_frontier)
        frontier = next_frontier

    best_dists: Dict[str, float] = {}
    for name, T in targets.items():
        best_dists[f"min_err_{name}"] = float(min(np.linalg.norm(W - T, "fro") for W in reachable))

    best_dists["num_words_explored"] = float(len(reachable))
    best_dists["mean_min_target_err"] = float(
        np.mean([best_dists[f"min_err_{k}"] for k in targets])
    )
    return best_dists


# ---------------------------------------------------------------------------
# 3. Depth/Ops, 4. Refinement Stability, 5. Sensitivity & 6. Scaling
# ---------------------------------------------------------------------------
@dataclass
class RefinementScalingRow:
    num_simplices: int
    num_hinges: int
    num_gates: int
    expm_polar_calls: int
    circuit_depth: int
    unitarity_err: float
    det_drift: float
    chain_drift_500: float
    mom_sensitivity_fro: float
    rot_sensitivity_fro: float
    boost_sensitivity_fro: float
    build_and_run_ms: float


def run_refinement_and_scaling(simplex_counts: List[int] = [1, 2, 3, 4], mass: float = 1.0) -> List[RefinementScalingRow]:
    rows: List[RefinementScalingRow] = []
    p_init = np.array([1.3, 0.25, -0.45], dtype=float)

    for n_simp in simplex_counts:
        # Each additional simplex adds 6 hinges in a chain/fan progression (10, 16, 22, 28)
        n_hinges = 10 + 6 * (n_simp - 1)
        # Circuit scales with active hinges (e.g. up to 8 active steps per refinement level)
        n_gates = min(n_hinges, 8)
        # Depth equals sequential gate layers here (single qubit / spinor line)
        circuit_depth = n_gates
        # Each gate calls sl2c_from_params (1 expm) + polar inside hinge_wigner_gate (1 polar)
        expm_polar_calls = n_gates

        t0 = time.perf_counter()
        p_curr = p_init.copy()
        composed = EYE2.copy()
        max_unit_err = 0.0
        max_det_drift = 0.0

        for idx in range(n_gates):
            # Vary rotation and boost smoothly across refined hinges
            angle_scale = 0.15 + 0.05 * ((idx + n_simp) % 5)
            rot = np.array([angle_scale, -0.5 * angle_scale, 0.8 * angle_scale])
            bst = np.array([0.12 * ((idx % 3) - 1), 0.08, 0.18])
            p_next = transform_momentum_boost(p_curr, bst, mass=mass)
            U_k = hinge_wigner_gate(p_curr, p_next, rot, bst, mass=mass)

            u_err = float(np.linalg.norm(U_k.conj().T @ U_k - EYE2, "fro"))
            d_drift = float(abs(np.linalg.det(U_k) - 1.0))
            max_unit_err = max(max_unit_err, u_err)
            max_det_drift = max(max_det_drift, d_drift)

            composed = project_su2(U_k @ composed)
            p_curr = p_next

        # Stability over 500 repeated compositions of the full circuit unitary
        chain_500 = EYE2.copy()
        for _ in range(500):
            chain_500 = composed @ chain_500
        # Compare against exact spectral power of `composed`
        evals, evecs = np.linalg.eig(composed)
        evals_u = evals / np.abs(evals)
        exact_500 = project_su2(evecs @ np.diag(evals_u ** 500) @ np.linalg.inv(evecs))
        chain_drift_500 = float(np.linalg.norm(chain_500 - exact_500, "fro"))

        # Parameter sensitivities at probe step (rot, bst, p_init) via eps = 1e-7
        eps = 1e-7
        rot_probe = np.array([0.3, -0.15, 0.4])
        bst_probe = np.array([0.15, 0.08, 0.25])
        p_out_probe = transform_momentum_boost(p_init, bst_probe, mass=mass)
        U_base = hinge_wigner_gate(p_init, p_out_probe, rot_probe, bst_probe, mass=mass)

        U_dp = hinge_wigner_gate(
            p_init + np.array([eps, 0.0, 0.0]),
            transform_momentum_boost(p_init + np.array([eps, 0.0, 0.0]), bst_probe, mass=mass),
            rot_probe,
            bst_probe,
            mass=mass,
        )
        U_drot = hinge_wigner_gate(p_init, p_out_probe, rot_probe + np.array([eps, 0.0, 0.0]), bst_probe, mass=mass)
        U_dbst = hinge_wigner_gate(
            p_init,
            transform_momentum_boost(p_init, bst_probe + np.array([eps, 0.0, 0.0]), mass=mass),
            rot_probe,
            bst_probe + np.array([eps, 0.0, 0.0]),
            mass=mass,
        )

        mom_sens = float(np.linalg.norm(U_dp - U_base, "fro") / eps)
        rot_sens = float(np.linalg.norm(U_drot - U_base, "fro") / eps)
        bst_sens = float(np.linalg.norm(U_dbst - U_base, "fro") / eps)

        elapsed_ms = (time.perf_counter() - t0) * 1e3

        rows.append(
            RefinementScalingRow(
                num_simplices=n_simp,
                num_hinges=n_hinges,
                num_gates=n_gates,
                expm_polar_calls=expm_polar_calls,
                circuit_depth=circuit_depth,
                unitarity_err=max_unit_err,
                det_drift=max_det_drift,
                chain_drift_500=chain_drift_500,
                mom_sensitivity_fro=mom_sens,
                rot_sensitivity_fro=rot_sens,
                boost_sensitivity_fro=bst_sens,
                build_and_run_ms=elapsed_ms,
            )
        )

    return rows


def export_phase4_results(
    expressivity: Dict[str, Dict[str, float]],
    reachability: Dict[str, Dict[str, float]],
    scaling_rows: List[RefinementScalingRow],
    out_dir: Path = Path("phase4_outputs"),
) -> Tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "phase4_scaling.csv"
    json_path = out_dir / "phase4_analysis.json"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(scaling_rows[0]).keys()))
        writer.writeheader()
        writer.writerows([asdict(r) for r in scaling_rows])

    payload = {
        "expressivity": expressivity,
        "reachability": reachability,
        "refinement_and_scaling": [asdict(r) for r in scaling_rows],
    }
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    return csv_path, json_path


if __name__ == "__main__":
    gate_sets = build_candidate_gate_sets(mass=1.0)

    print("=== 1. Gate Expressivity (Word Length = 4, 300 Samples) ===")
    expr_results = {}
    for name, gset in gate_sets.items():
        res = evaluate_expressivity(gset, word_len=4, num_samples=300, seed=42)
        expr_results[name] = res
        print(
            f"  {name:<15}: PairFrob={res['mean_pairwise_frob']:.4f}, "
            f"HalfTrace={res['mean_half_trace']:.4f}±{res['std_half_trace']:.4f}, "
            f"BlochCov={res['bloch_bin_coverage']:.2f}"
        )

    print("\n=== 2. Target-Gate Reachability (Max Word Depth = 3) ===")
    reach_results = {}
    for name, gset in gate_sets.items():
        r_res = evaluate_reachability(gset, max_depth=3)
        reach_results[name] = r_res
        print(
            f"  {name:<15}: Words={int(r_res['num_words_explored']):3d}, "
            f"MeanMinErr={r_res['mean_min_target_err']:.4f}, "
            f"SkewErr={r_res['min_err_skew_su2']:.4f}"
        )

    print("\n=== 3-6. Refinement Stability, Sensitivity & Computational Scaling ===")
    scaling_rows = run_refinement_and_scaling(simplex_counts=[1, 2, 3, 4], mass=1.0)
    header = (
        f"{'Simp':>4} | {'Hing':>4} | {'Gates':>5} | {'Depth':>5} | "
        f"{'UnitErr':>9} | {'500Drift':>9} | {'dU/dp':>8} | {'dU/drot':>8} | {'dU/dbst':>8} | {'Time(ms)':>8}"
    )
    print(header)
    print("-" * len(header))
    for r in scaling_rows:
        print(
            f"{r.num_simplices:4d} | {r.num_hinges:4d} | {r.num_gates:5d} | {r.circuit_depth:5d} | "
            f"{r.unitarity_err:9.2e} | {r.chain_drift_500:9.2e} | "
            f"{r.mom_sensitivity_fro:8.4f} | {r.rot_sensitivity_fro:8.4f} | {r.boost_sensitivity_fro:8.4f} | "
            f"{r.build_and_run_ms:8.3f}"
        )

    csv_out, json_out = export_phase4_results(expr_results, reach_results, scaling_rows)
    print(f"\nSaved Phase IV outputs to:\n  - {csv_out}\n  - {json_out}")