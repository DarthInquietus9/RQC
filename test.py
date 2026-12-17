from __future__ import annotations
from dataclasses import dataclass, field
from itertools import combinations
from typing import Dict, List, Tuple
import numpy as np
from scipy.linalg import expm, polar


# ---------------------------------------------------------------------------
# 1. Signed edge-length data structures (signature: -, +, +, +)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SignedEdge:
    u: int
    v: int
    sq_length: float  # s_uv: > 0 spacelike, < 0 timelike, == 0 null

    def __post_init__(self):
        if self.u == self.v:
            raise ValueError("Self-loop edges are not allowed in a simplex.")
        if self.u > self.v:
            object.__setattr__(self, "u", self.v)
            object.__setattr__(self, "v", self.u)

    @property
    def causal_type(self) -> str:
        if np.isclose(self.sq_length, 0.0, atol=1e-12):
            return "null"
        return "spacelike" if self.sq_length > 0 else "timelike"


# ---------------------------------------------------------------------------
# 2. Lorentzian 4-simplex representation
# ---------------------------------------------------------------------------
class Lorentzian4Simplex:
    """
    A 4-simplex with 5 vertices (0..4) and 10 signed squared edge lengths.
    Uses the (-, +, +, +) Minkowski signature.
    """

    def __init__(self, vertices: List[int], edge_sq_lengths: Dict[Tuple[int, int], float]):
        if len(vertices) != 5:
            raise ValueError("A 4-simplex must have exactly 5 vertices.")
        self.vertices = sorted(vertices)
        self.edges: Dict[Tuple[int, int], SignedEdge] = {}

        for u, v in combinations(self.vertices, 2):
            key = (u, v)
            val = edge_sq_lengths.get(key, edge_sq_lengths.get((v, u)))
            if val is None:
                raise KeyError(f"Missing squared edge length for pair {key}.")
            self.edges[key] = SignedEdge(u, v, float(val))

    def gram_matrix(self, base_idx: int = 0) -> np.ndarray:
        """4x4 Gram matrix anchored at vertices[base_idx]."""
        v0 = self.vertices[base_idx]
        others = [v for v in self.vertices if v != v0]
        G = np.zeros((4, 4), dtype=float)
        for i, vi in enumerate(others):
            s0i = self.edges[(min(v0, vi), max(v0, vi))].sq_length
            for j, vj in enumerate(others):
                s0j = self.edges[(min(v0, vj), max(v0, vj))].sq_length
                sij = 0.0 if vi == vj else self.edges[(min(vi, vj), max(vi, vj))].sq_length
                G[i, j] = 0.5 * (s0i + s0j - sij)
        return G

    def signature(self) -> Tuple[int, int, int]:
        """Returns (neg, zero, pos) eigenvalue counts of the Gram matrix."""
        evals = np.linalg.eigvalsh(self.gram_matrix())
        neg = int(np.sum(evals < -1e-9))
        zero = int(np.sum(np.abs(evals) <= 1e-9))
        pos = int(np.sum(evals > 1e-9))
        return (neg, zero, pos)

    def is_lorentzian(self) -> bool:
        return self.signature() == (1, 0, 3)

    def volume_squared(self) -> float:
        """Signed squared 4-volume: V^2 = det(G) / (4!)^2."""
        return float(np.linalg.det(self.gram_matrix()) / (24.0 ** 2))


# ---------------------------------------------------------------------------
# 3. Hinge (triangle) and dual-graph representation
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Hinge:
    """A 2-simplex (triangle) where curvature/holonomy concentrates."""
    vertices: Tuple[int, int, int]


@dataclass(frozen=True)
class DualNode:
    """A 3-simplex (tetrahedron) inside the 4-simplex."""
    vertices: Tuple[int, int, int, int]


@dataclass(frozen=True)
class DualEdge:
    """Shared triangle (hinge) connecting two adjacent tetrahedra."""
    source: DualNode
    target: DualNode
    hinge: Hinge


class DualGraph:
    def __init__(self, simplex: Lorentzian4Simplex):
        self.simplex = simplex
        self.nodes: List[DualNode] = [
            DualNode(tuple(t)) for t in combinations(simplex.vertices, 4)
        ]
        self.hinges: List[Hinge] = [
            Hinge(tuple(h)) for h in combinations(simplex.vertices, 3)
        ]
        self.edges: List[DualEdge] = []
        self._build_dual_edges()

    def _build_dual_edges(self):
        for a, b in combinations(self.nodes, 2):
            shared = tuple(sorted(set(a.vertices).intersection(b.vertices)))
            if len(shared) == 3:
                self.edges.append(DualEdge(a, b, Hinge(shared)))


# ---------------------------------------------------------------------------
# 4. SL(2,C) transition and holonomy operations
# ---------------------------------------------------------------------------
SIGMA_X = np.array([[0, 1], [1, 0]], dtype=complex)
SIGMA_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
SIGMA_Z = np.array([[1, 0], [0, -1]], dtype=complex)
PAULI = (SIGMA_X, SIGMA_Y, SIGMA_Z)


def sl2c_element(rotation: np.ndarray, boost: np.ndarray) -> np.ndarray:
    """
    Constructs g = exp( -i/2 (theta · sigma) - 1/2 (eta · sigma) ) in SL(2,C).
    rotation: 3-vector theta (SU(2) rotation angles)
    boost:    3-vector eta (Lorentz boost rapidities)
    """
    generator = np.zeros((2, 2), dtype=complex)
    for k in range(3):
        generator += (-0.5j * rotation[k] - 0.5 * boost[k]) * PAULI[k]
    g = expm(generator)
    # Re-normalize to det(g) = 1 against tiny floating-point drift
    return g / np.sqrt(np.linalg.det(g))


def compute_holonomy(transitions: List[np.ndarray]) -> np.ndarray:
    """Ordered matrix product along a dual-graph path/loop: g_n ... g_2 g_1."""
    H = np.eye(2, dtype=complex)
    for g in transitions:
        H = g @ H
    return H / np.sqrt(np.linalg.det(H))


# ---------------------------------------------------------------------------
# 5. Wigner gate computation (polar decomposition of SL(2,C) -> SU(2))
# ---------------------------------------------------------------------------
def wigner_gate(sl2c_mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extracts the unitary Wigner rotation gate U in SU(2) and the
    positive-definite Hermitian boost H from an SL(2,C) element:
        g = U @ H   (right polar decomposition)
    """
    U, H = polar(sl2c_mat, side="right")
    # Ensure strict SU(2) determinant = +1
    U = U / np.sqrt(np.linalg.det(U))
    return U, H


# ---------------------------------------------------------------------------
# 6. Basic circuit composition
# ---------------------------------------------------------------------------
@dataclass
class WignerCircuit:
    gates: List[Tuple[str, np.ndarray]] = field(default_factory=list)

    def add_gate(self, label: str, sl2c_mat: np.ndarray) -> "WignerCircuit":
        U, _ = wigner_gate(sl2c_mat)
        self.gates.append((label, U))
        return self

    def unitary(self) -> np.ndarray:
        """Composes all gates in sequence: U_total = U_n ... U_2 U_1."""
        U_total = np.eye(2, dtype=complex)
        for _, U in self.gates:
            U_total = U @ U_total
        return U_total

    def run(self, state: np.ndarray) -> np.ndarray:
        state = state / np.linalg.norm(state)
        return self.unitary() @ state


# ---------------------------------------------------------------------------
# Demo run (the minimum proof-of-life)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Standard Lorentzian 4-simplex from explicit Minkowski coordinates (-, +, +, +)
    coords = {
        0: np.array([0.0, 0.0, 0.0, 0.0]),
        1: np.array([1.2, 0.2, 0.0, 0.0]),  # timelike from origin
        2: np.array([0.1, 1.0, 0.0, 0.0]),  # spacelike
        3: np.array([0.1, 0.0, 1.0, 0.0]),  # spacelike
        4: np.array([0.1, 0.0, 0.0, 1.0]),  # spacelike
    }
    eta = np.diag([-1.0, 1.0, 1.0, 1.0])
    edge_sq = {}
    for i, j in combinations(coords.keys(), 2):
        d = coords[j] - coords[i]
        edge_sq[(i, j)] = float(d @ eta @ d)

    simplex = Lorentzian4Simplex([0, 1, 2, 3, 4], edge_sq)
    dual = DualGraph(simplex)

    print("=== 4-Simplex Geometry ===")
    print(f"Signature (neg, zero, pos): {simplex.signature()}")
    print(f"Is Lorentzian: {simplex.is_lorentzian()}")
    print(f"Signed 4-volume^2: {simplex.volume_squared():.6f}")
    print(f"Dual nodes (tetrahedra): {len(dual.nodes)} | Hinges (triangles): {len(dual.hinges)} | Dual edges: {len(dual.edges)}")

    # Build two SL(2,C) transitions along adjacent dual edges and compute holonomy
    g1 = sl2c_element(rotation=np.array([0.4, 0.0, 0.2]), boost=np.array([0.3, -0.1, 0.0]))
    g2 = sl2c_element(rotation=np.array([0.0, 0.6, -0.3]), boost=np.array([-0.2, 0.25, 0.1]))
    H_loop = compute_holonomy([g1, g2])

    print("\n=== SL(2,C) Holonomy ===")
    print(f"det(H_loop) = {np.linalg.det(H_loop):.6f}")

    # Compose a minimal Wigner gate circuit
    circuit = WignerCircuit()
    circuit.add_gate("e_01", g1).add_gate("e_12", g2)
    U_circ = circuit.unitary()
    psi_in = np.array([1.0, 0.0], dtype=complex)  # |0>
    psi_out = circuit.run(psi_in)
    probs = np.abs(psi_out) ** 2

    print("\n=== Wigner Gate Circuit ===")
    print(f"Unitarity error ||U†U - I||: {np.linalg.norm(U_circ.conj().T @ U_circ - np.eye(2)):.2e}")
    print(f"Input |0> -> Output state: {np.round(psi_out, 4)}")
    print(f"Probabilities [P(0), P(1)]: {np.round(probs, 4)}")