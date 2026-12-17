from __future__ import annotations
import csv
import json
from dataclasses import asdict, dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.linalg import expm, polar

SIGMA_X = np.array([[0, 1], [1, 0]], dtype=complex)
SIGMA_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
SIGMA_Z = np.array([[1, 0], [0, -1]], dtype=complex)
PAULI = (SIGMA_X, SIGMA_Y, SIGMA_Z)
EYE2 = np.eye(2, dtype=complex)


# ---------------------------------------------------------------------------
# Core Lorentzian Simplex, Dual Graph & Spinor / Wigner Primitives
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SignedEdge:
    u: int
    v: int
    sq_length: float

    def __post_init__(self):
        if self.u == self.v:
            raise ValueError("Self-loop edges are forbidden.")
        if self.u > self.v:
            object.__setattr__(self, "u", self.v)
            object.__setattr__(self, "v", self.u)


@dataclass(frozen=True, order=True)
class Hinge:
    """A 2-simplex (triangle) where curvature/holonomy concentrates."""
    vertices: Tuple[int, int, int]


@dataclass(frozen=True)
class DualNode:
    simplex_id: int
    vertices: Tuple[int, int, int, int]

    @property
    def global_id(self) -> Tuple[int, Tuple[int, int, int, int]]:
        return (self.simplex_id, self.vertices)


@dataclass(frozen=True)
class DualEdge:
    source: DualNode
    target: DualNode
    hinge: Hinge


class Lorentzian4Simplex:
    def __init__(self, simplex_id: int, vertices: List[int], edge_sq_lengths: Dict[Tuple[int, int], float]):
        if len(vertices) != 5:
            raise ValueError("A 4-simplex must have exactly 5 vertices.")
        self.simplex_id = simplex_id
        self.vertices = sorted(vertices)
        self.edges: Dict[Tuple[int, int], SignedEdge] = {}
        for u, v in combinations(self.vertices, 2):
            key = (u, v)
            val = edge_sq_lengths.get(key, edge_sq_lengths.get((v, u)))
            if val is None:
                raise KeyError(f"Missing squared length for edge {key}.")
            self.edges[key] = SignedEdge(u, v, float(val))


class TriangulatedDualGraph:
    """
    Supports single or multiple glued Lorentzian 4-simplices.
    Intra-simplex dual edges connect tetrahedra sharing a triangle inside a simplex;
    inter-simplex dual edges connect matching boundary tetrahedra across glued simplices.
    """

    def __init__(self, simplices: List[Lorentzian4Simplex]):
        self.simplices = simplices
        self.nodes: List[DualNode] = []
        self.hinges: List[Hinge] = []
        self.edges: List[DualEdge] = []
        self._build_graph()

    def _build_graph(self):
        hinge_set = set()
        for s in self.simplices:
            for t in combinations(s.vertices, 4):
                self.nodes.append(DualNode(s.simplex_id, tuple(t)))
            for h in combinations(s.vertices, 3):
                hinge_set.add(tuple(h))
        self.hinges = sorted(Hinge(h) for h in hinge_set)

        # Intra-simplex dual edges (tetrahedra sharing 3 vertices in the same 4-simplex)
        for a, b in combinations(self.nodes, 2):
            if a.simplex_id == b.simplex_id:
                shared = tuple(sorted(set(a.vertices).intersection(b.vertices)))
                if len(shared) == 3:
                    self.edges.append(DualEdge(a, b, Hinge(shared)))

        # Inter-simplex gluing edges (identical 4-vertex tetrahedra across different simplices)
        by_tet: Dict[Tuple[int, int, int, int], List[DualNode]] = {}
        for n in self.nodes:
            by_tet.setdefault(n.vertices, []).append(n)
        for tet_verts, matching_nodes in by_tet.items():
            if len(matching_nodes) > 1:
                for a, b in combinations(matching_nodes, 2):
                    # Connect via a representative hinge inside the shared tetrahedron
                    rep_hinge = Hinge(tuple(combinations(tet_verts, 3))[0])
                    self.edges.append(DualEdge(a, b, rep_hinge))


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
    """
    Exact Lorentz boost of 3-momentum p -> p' for boost rapidity vector eta:
        p' = p + gamma * eta * E + ((gamma - 1) * (p · eta_hat) / |eta|) * eta_hat
    where rapidity magnitude r = ||eta||, gamma = cosh(r), and for small r uses
    series expansion to prevent 0/0 cancellation.
    """
    r = float(np.linalg.norm(boost_eta))
    if r < 1e-12:
        return p_vec.copy()
    eta_hat = boost_eta / r
    E = float(np.sqrt(np.dot(p_vec, p_vec) + mass * mass))
    gamma = float(np.cosh(r))
    beta_gamma = float(np.sinh(r))
    p_dot_n = float(np.dot(p_vec, eta_hat))
    # (cosh(r) - 1) / r^2 * (p · eta) * eta + sinh(r)/r * E * eta + p
    c_minus_1_over_r2 = (gamma - 1.0) / (r * r) if r > 1e-5 else 0.5 - (r * r) / 24.0
    s_over_r = beta_gamma / r if r > 1e-5 else 1.0 - (r * r) / 6.0
    return p_vec + (c_minus_1_over_r2 * p_dot_n + s_over_r * E) * boost_eta


def hinge_wigner_gate(
    p_in: np.ndarray,
    p_out: np.ndarray,
    rotation: np.ndarray,
    boost: np.ndarray,
    mass: float = 1.0,
) -> np.ndarray:
    """
    Computes Wigner SU(2) gate along a hinge transition taking p_in -> p_out
    with SL(2,C) generator parameters (rotation, boost):
        g = exp(-i/2 theta·sigma - 1/2 eta·sigma)
        U_W = project_su2( B(p_out)^{-1} @ g @ B(p_in) )
    """
    g = sl2c_from_params(rotation=rotation, boost=boost)
    B_in = boost_spinor_from_momentum(p_in, mass=mass)
    B_out_inv = boost_spinor_from_momentum(-p_out, mass=mass)
    return project_su2(B_out_inv @ g @ B_in)


# ---------------------------------------------------------------------------
# Executable Regge Circuit & Gate-Set Structure Metrics
# ---------------------------------------------------------------------------
@dataclass
class CircuitStep:
    step_idx: int
    simplex_id: int
    hinge: Tuple[int, int, int]
    is_loop_closure: bool
    momentum_mode: str  # "preserving" | "changing"
    p_in: List[float]
    p_out: List[float]
    gate_su2: np.ndarray


@dataclass
class ReggeCircuit:
    circuit_id: str
    triangulation_name: str
    configuration_name: str
    momentum_mode: str
    is_closed_loop: bool
    steps: List[CircuitStep] = field(default_factory=list)

    def unitary(self) -> np.ndarray:
        U_tot = EYE2.copy()
        for st in self.steps:
            U_tot = project_su2(st.gate_su2 @ U_tot)
        return U_tot

    def run(self, psi_in: np.ndarray) -> np.ndarray:
        normed = psi_in / np.linalg.norm(psi_in)
        return self.unitary() @ normed

    def gates(self) -> List[np.ndarray]:
        return [st.gate_su2 for st in self.steps]


@dataclass
class GateSetMetrics:
    circuit_id: str
    triangulation_name: str
    configuration_name: str
    momentum_mode: str
    is_closed_loop: bool
    num_gates: int
    unique_gates_1e4: int
    mean_pairwise_frob_dist: float
    mean_commutator_norm: float
    max_commutator_norm: float
    loop_holonomy_deviation_from_I: float
    final_prob_0: float
    final_prob_1: float
    total_momentum_shift: float


def su2_axis_angle(U: np.ndarray) -> Tuple[np.ndarray, float]:
    """Extracts rotation axis and angle in [0, 4*pi) for U in SU(2)."""
    tr_half = float(np.clip(np.real(np.trace(U)) * 0.5, -1.0, 1.0))
    angle = 2.0 * np.arccos(tr_half)
    # Extract vector part via -i/2 Tr(U sigma_k)
    vec = np.array(
        [
            -0.5 * np.real(1j * np.trace(U @ SIGMA_X)),
            -0.5 * np.real(1j * np.trace(U @ SIGMA_Y)),
            -0.5 * np.real(1j * np.trace(U @ SIGMA_Z)),
        ],
        dtype=float,
    )
    norm = float(np.linalg.norm(vec))
    axis = vec / norm if norm > 1e-12 else np.array([0.0, 0.0, 1.0])
    return axis, float(angle)


def analyze_gate_set(circuit: ReggeCircuit, psi_in: np.ndarray = np.array([1.0, 0.0], dtype=complex)) -> GateSetMetrics:
    gates = circuit.gates()
    n = len(gates)

    # Unique gates up to Frobenius tolerance 1e-4
    unique: List[np.ndarray] = []
    for g in gates:
        if not any(np.linalg.norm(g - u, "fro") < 1e-4 for u in unique):
            unique.append(g)

    pair_dists: List[float] = []
    comm_norms: List[float] = []
    for a, b in combinations(gates, 2):
        pair_dists.append(float(np.linalg.norm(a - b, "fro")))
        comm = a @ b - b @ a
        comm_norms.append(float(np.linalg.norm(comm, "fro")))

    U_tot = circuit.unitary()
    psi_out = circuit.run(psi_in)
    probs = np.abs(psi_out) ** 2

    p_start = np.array(circuit.steps[0].p_in) if circuit.steps else np.zeros(3)
    p_end = np.array(circuit.steps[-1].p_out) if circuit.steps else np.zeros(3)

    return GateSetMetrics(
        circuit_id=circuit.circuit_id,
        triangulation_name=circuit.triangulation_name,
        configuration_name=circuit.configuration_name,
        momentum_mode=circuit.momentum_mode,
        is_closed_loop=circuit.is_closed_loop,
        num_gates=n,
        unique_gates_1e4=len(unique),
        mean_pairwise_frob_dist=float(np.mean(pair_dists)) if pair_dists else 0.0,
        mean_commutator_norm=float(np.mean(comm_norms)) if comm_norms else 0.0,
        max_commutator_norm=float(np.max(comm_norms)) if comm_norms else 0.0,
        loop_holonomy_deviation_from_I=float(np.linalg.norm(U_tot - EYE2, "fro")),
        final_prob_0=float(probs[0]),
        final_prob_1=float(probs[1]),
        total_momentum_shift=float(np.linalg.norm(p_end - p_start)),
    )


# ---------------------------------------------------------------------------
# Triangulation Generators & Circuit Builders
# ---------------------------------------------------------------------------
def _coords_to_sq_lengths(coords: Dict[int, np.ndarray]) -> Dict[Tuple[int, int], float]:
    eta = np.diag([-1.0, 1.0, 1.0, 1.0])
    out: Dict[Tuple[int, int], float] = {}
    for i, j in combinations(sorted(coords.keys()), 2):
        d = coords[j] - coords[i]
        out[(i, j)] = float(d @ eta @ d)
    return out


def build_triangulations() -> Dict[str, TriangulatedDualGraph]:
    """
    Constructs three distinct Lorentzian triangulations:
      1. single_4simplex: 1 simplex (vertices 0..4), 5 tetrahedra, 10 hinges.
      2. two_simplex_chain: 2 simplices (0..4 and 1..5) sharing tetrahedron (1,2,3,4).
      3. three_simplex_fan: 3 simplices sharing central hinge (0,1,2) with distinct timelike/spacelike steps.
    """
    c0 = {
        0: np.array([0.0, 0.0, 0.0, 0.0]),
        1: np.array([1.2, 0.2, 0.0, 0.0]),
        2: np.array([0.1, 1.0, 0.0, 0.0]),
        3: np.array([0.1, 0.0, 1.0, 0.0]),
        4: np.array([0.1, 0.0, 0.0, 1.0]),
    }
    s0 = Lorentzian4Simplex(0, [0, 1, 2, 3, 4], _coords_to_sq_lengths(c0))

    c1 = dict(c0)
    c1[5] = np.array([2.3, 0.4, 0.3, 0.2])
    s1_verts = [1, 2, 3, 4, 5]
    s1_edges = {k: v for k, v in _coords_to_sq_lengths(c1).items() if k[0] in s1_verts and k[1] in s1_verts}
    s1 = Lorentzian4Simplex(1, s1_verts, s1_edges)

    c2 = dict(c0)
    c2[6] = np.array([1.8, -0.3, 0.5, 0.1])
    s2_verts = [0, 1, 2, 4, 6]
    s2_edges = {k: v for k, v in _coords_to_sq_lengths(c2).items() if k[0] in s2_verts and k[1] in s2_verts}
    s2 = Lorentzian4Simplex(2, s2_verts, s2_edges)

    return {
        "single_4simplex": TriangulatedDualGraph([s0]),
        "two_simplex_chain": TriangulatedDualGraph([s0, s1]),
        "three_simplex_fan": TriangulatedDualGraph([s0, s1, s2]),
    }


def generate_experiment_circuits(
    triangulations: Dict[str, TriangulatedDualGraph],
    mass: float = 1.0,
) -> List[ReggeCircuit]:
    """
    Generates a suite of executable Regge circuits across triangulations,
    hinge configurations (sparse vs. dense), loop vs. open paths, and
    momentum-preserving vs. momentum-changing modes.
    """
    circuits: List[ReggeCircuit] = []
    p_init = np.array([1.4, 0.35, -0.6], dtype=float)

    # Preset hinge parameters (rotation vector, boost rapidity vector)
    hinge_presets = [
        (np.array([0.25, 0.10, 0.40]), np.array([0.15, 0.0, 0.35])),
        (np.array([-0.30, 0.45, 0.15]), np.array([-0.20, 0.25, 0.10])),
        (np.array([0.10, -0.25, -0.35]), np.array([0.05, -0.15, 0.45])),
        (np.array([0.50, 0.00, -0.20]), np.array([0.30, 0.10, -0.25])),
    ]

    for tri_name, graph in triangulations.items():
        # Select a subset of hinges: sparse (2 hinges) vs. dense (4 hinges)
        active_hinges_sparse = graph.hinges[:2]
        active_hinges_dense = graph.hinges[: min(4, len(graph.hinges))]

        configs = [
            ("sparse_loop", active_hinges_sparse, True),
            ("dense_loop", active_hinges_dense, True),
            ("dense_open_chain", active_hinges_dense, False),
        ]

        for cfg_name, hinges_sub, close_loop in configs:
            for mode in ("preserving", "changing"):
                steps: List[CircuitStep] = []
                p_curr = p_init.copy()

                sequence_hinges = list(hinges_sub)
                if close_loop and len(sequence_hinges) > 0:
                    # Append closing transition returning along the first hinge with inverse-style parameter
                    sequence_hinges.append(sequence_hinges[0])

                for idx, h in enumerate(sequence_hinges):
                    rot, bst = hinge_presets[idx % len(hinge_presets)]
                    is_closure = close_loop and (idx == len(sequence_hinges) - 1)
                    if is_closure:
                        rot = -0.5 * rot
                        bst = -0.5 * bst

                    if mode == "preserving":
                        p_next = p_curr.copy()
                    else:
                        p_next = transform_momentum_boost(p_curr, bst, mass=mass)

                    gate = hinge_wigner_gate(
                        p_in=p_curr,
                        p_out=p_next,
                        rotation=rot,
                        boost=bst,
                        mass=mass,
                    )
                    sid = graph.simplices[idx % len(graph.simplices)].simplex_id
                    steps.append(
                        CircuitStep(
                            step_idx=idx,
                            simplex_id=sid,
                            hinge=h.vertices,
                            is_loop_closure=is_closure,
                            momentum_mode=mode,
                            p_in=np.round(p_curr, 6).tolist(),
                            p_out=np.round(p_next, 6).tolist(),
                            gate_su2=gate,
                        )
                    )
                    p_curr = p_next

                circuits.append(
                    ReggeCircuit(
                        circuit_id=f"{tri_name}__{cfg_name}__{mode}",
                        triangulation_name=tri_name,
                        configuration_name=cfg_name,
                        momentum_mode=mode,
                        is_closed_loop=close_loop,
                        steps=steps,
                    )
                )

    return circuits


def export_experimental_dataset(
    metrics_list: List[GateSetMetrics],
    circuits: List[ReggeCircuit],
    out_dir: Path = Path("phase3_outputs"),
) -> Tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "gate_set_metrics.csv"
    json_path = out_dir / "regge_circuits_dataset.json"

    rows = [asdict(m) for m in metrics_list]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    serialized_circuits = []
    for c, m in zip(circuits, metrics_list):
        U_tot = c.unitary()
        serialized_circuits.append(
            {
                "circuit_id": c.circuit_id,
                "triangulation_name": c.triangulation_name,
                "configuration_name": c.configuration_name,
                "momentum_mode": c.momentum_mode,
                "is_closed_loop": c.is_closed_loop,
                "metrics": asdict(m),
                "total_unitary_real": np.real(U_tot).tolist(),
                "total_unitary_imag": np.imag(U_tot).tolist(),
                "steps": [
                    {
                        "step_idx": st.step_idx,
                        "simplex_id": st.simplex_id,
                        "hinge": list(st.hinge),
                        "is_loop_closure": st.is_loop_closure,
                        "momentum_mode": st.momentum_mode,
                        "p_in": st.p_in,
                        "p_out": st.p_out,
                        "gate_su2_real": np.real(st.gate_su2).tolist(),
                        "gate_su2_imag": np.imag(st.gate_su2).tolist(),
                    }
                    for st in c.steps
                ],
            }
        )

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(serialized_circuits, f, indent=2)

    return csv_path, json_path


def print_experiment_summary(metrics_list: List[GateSetMetrics]) -> None:
    print("\n=== Phase III Gate-Set Structure Summary ===")
    header = (
        f"{'Circuit ID':<42} | {'Mode':<10} | {'#G':>2} | {'#U':>2} | "
        f"{'PairDist':>8} | {'CommMean':>8} | {'LoopDevI':>8} | {'P(0)':>6}"
    )
    print(header)
    print("-" * len(header))
    for m in metrics_list:
        print(
            f"{m.circuit_id:<42} | {m.momentum_mode:<10} | {m.num_gates:2d} | {m.unique_gates_1e4:2d} | "
            f"{m.mean_pairwise_frob_dist:8.4f} | {m.mean_commutator_norm:8.4f} | "
            f"{m.loop_holonomy_deviation_from_I:8.4f} | {m.final_prob_0:6.4f}"
        )


if __name__ == "__main__":
    triangulations = build_triangulations()
    print("=== Triangulation Dual-Graph Counts ===")
    for name, g in triangulations.items():
        print(
            f"  {name:<20}: simplices={len(g.simplices)}, "
            f"dual_nodes={len(g.nodes)}, hinges={len(g.hinges)}, dual_edges={len(g.edges)}"
        )

    circuits = generate_experiment_circuits(triangulations, mass=1.0)
    metrics = [analyze_gate_set(c) for c in circuits]
    print_experiment_summary(metrics)

    csv_file, json_file = export_experimental_dataset(metrics, circuits)
    print(f"\nExported {len(circuits)} executable circuits to:\n  - {csv_file}\n  - {json_file}")