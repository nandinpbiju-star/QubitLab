"""Multipartite-entanglement engine for QubitLab (3-6 qubits, full density matrix).

No GUI code lives here, so it can be tested without Tk (see selftest_multipartite.py).

UNIT SYSTEM (reference platform: electron-spin qubits, g = 2, in a quantum-dot array)
  time ................ us        (1 model time unit = 1 us, step DT = 0.02 us)
  magnetic field ...... uT        Omega [rad/us] = GAMMA_E * B[uT]
  electric field ...... MV/m      Omega [rad/us] = KAPPA_E * E[MV/m]   (assumed EDSR coefficient)
  coupling J .......... MHz       H term = 1/2 * (2*pi*J) * Z_i Z_j
  rates ............... 1/us      (= MHz);  T = 1/rate in us
  temperature ......... mK ;  qubit frequency f0 ... GHz (enters only the Boltzmann factor)
  field gradient ...... uT/nm ;  qubit spacing ... nm
  entanglement ........ ebit (log-negativity, entropy in bits); the rest are dimensionless.
Basis order: qubit 1 is the most significant bit (|q1 q2 ... qN>), |0> = +z pole, as in the pair mode.
"""
from functools import lru_cache
import itertools
import numpy as np

TIME_UNIT = "us"
GAMMA_E = 0.17608596      # rad/us per uT   (electron: 1.76085963e11 rad s^-1 T^-1)
KAPPA_E = 0.5             # rad/us per MV/m (ASSUMED electric-dipole (EDSR) coefficient - device dependent)
BOLTZ_X = 23.996215       # h*f/(2*kB*T) = BOLTZ_X * f0[GHz] / T[mK]
TWO_PI = 2 * np.pi
MIN_N, MAX_N = 3, 6
DT = 0.02                 # us

I2 = np.eye(2, dtype=complex)
SX = np.array([[0, 1], [1, 0]], complex)
SY = np.array([[0, -1j], [1j, 0]], complex)
SZ = np.array([[1, 0], [0, -1]], complex)
SM = np.array([[0, 0], [1, 0]], complex)    # |1><0|  (relaxes toward -z, same as the pair mode)
SP = SM.conj().T
_P = {"X": SX, "Y": SY, "Z": SZ}

# ---------------------------------------------------------------------
#  parameter table: key, label, unit, lo, hi, default, resolution
# ---------------------------------------------------------------------
PARAMS = [
    ("Bx", "Magnetic Bx (rotating frame)", "uT", -30, 30, 0.0, 0.1),
    ("By", "Magnetic By (rotating frame)", "uT", -30, 30, 0.0, 0.1),
    ("Bz", "Magnetic Bz (detuning field)", "uT", -30, 30, 0.0, 0.1),
    ("Ex", "Electric Ex", "MV/m", -10, 10, 0.0, 0.1),
    ("Ey", "Electric Ey", "MV/m", -10, 10, 0.0, 0.1),
    ("Ez", "Electric Ez", "MV/m", -10, 10, 0.0, 0.1),
    ("f0", "Qubit frequency f0 (Boltzmann factor only)", "GHz", 1, 30, 10.0, 0.5),
    ("T", "Temperature T (acts only via relaxation)", "mK", 5, 500, 20.0, 1),
    ("grad", "Field gradient dBz/dx along the array", "uT/nm", 0, 0.1, 0.0, 0.005),
    ("spacing", "Qubit spacing", "nm", 20, 200, 100.0, 5),
    ("J", "Coupling J (ZZ, neighbours per topology)", "MHz", -0.5, 0.5, 0.0, 0.01),
    ("G1", "Relaxation rate 1/T1", "1/us", 0, 2, 0.0, 0.01),
    ("Gphi", "Pure dephasing rate 1/Tphi (each qubit)", "1/us", 0, 2, 0.0, 0.01),
    ("Gdep", "Depolarizing rate (each qubit)", "1/us", 0, 2, 0.0, 0.01),
    ("Gcoll", "Collective dephasing rate (shared bath)", "1/us", 0, 2, 0.0, 0.01),
    ("sigma", "Stochastic field noise (angle random walk)", "rad/sqrt(us)", 0, 3, 0.0, 0.01),
    ("sp_idx", "Special qubit index (0 = none)", "qubit #", 0, 6, 0, 1),
    ("sp_T", "Special qubit temperature", "mK", 5, 500, 200.0, 1),
    ("sp_noise", "Special qubit noise multiplier", "x", 0, 3, 1.0, 0.1),
]
DEFAULTS = {k: d for k, _l, _u, _lo, _hi, d, _r in PARAMS}
UNITS = {k: u for k, _l, u, _lo, _hi, _d, _r in PARAMS}

TOPOLOGIES = ["chain", "ring", "all-to-all", "star"]
STATE_NAMES = ["GHZ", "GHZ-minus", "Generalised GHZ (angle a)", "W", "Dicke (N/2 excitations)",
               "Linear cluster", "Ring cluster", "Star graph", "Bell pairs (control, biseparable)",
               "Product |+>^N", "Product |0>^N"]


def edges(topology, N):
    if topology == "chain":
        return [(i, i + 1) for i in range(N - 1)]
    if topology == "ring":
        return [(i, i + 1) for i in range(N - 1)] + ([(N - 1, 0)] if N > 2 else [])
    if topology == "all-to-all":
        return list(itertools.combinations(range(N), 2))
    if topology == "star":
        return [(0, i) for i in range(1, N)]
    raise ValueError(topology)


# ---------------------------------------------------------------------
#  initial states
# ---------------------------------------------------------------------
def _bits(x, N):
    return [(x >> (N - 1 - i)) & 1 for i in range(N)]


def _graph_state(N, E):
    d = 1 << N
    psi = np.zeros(d, complex)
    for x in range(d):
        b = _bits(x, N)
        psi[x] = (-1) ** sum(b[i] * b[j] for i, j in E)
    return psi / np.linalg.norm(psi)


def build_state(name, N, alpha_deg=30.0):
    d = 1 << N
    psi = np.zeros(d, complex)
    if name in ("GHZ", "GHZ-minus"):
        psi[0], psi[-1] = 1, (1 if name == "GHZ" else -1)
    elif name.startswith("Generalised GHZ"):
        a = np.radians(alpha_deg)
        psi[0], psi[-1] = np.cos(a), np.sin(a)
    elif name == "W":
        for i in range(N):
            psi[1 << (N - 1 - i)] = 1
    elif name.startswith("Dicke"):
        for x in range(d):
            if sum(_bits(x, N)) == N // 2:
                psi[x] = 1
    elif name == "Linear cluster":
        return _graph_state(N, edges("chain", N))
    elif name == "Ring cluster":
        return _graph_state(N, edges("ring", N))
    elif name == "Star graph":
        return _graph_state(N, edges("star", N))
    elif name.startswith("Bell pairs"):
        phi = np.array([1, 0, 0, 1], complex) / np.sqrt(2)
        plus = np.array([1, 1], complex) / np.sqrt(2)
        parts = [phi] * (N // 2) + ([plus] if N % 2 else [])
        psi = parts[0]
        for p in parts[1:]:
            psi = np.kron(psi, p)
    elif name == "Product |+>^N":
        psi[:] = 1
    elif name == "Product |0>^N":
        psi[0] = 1
    else:
        raise ValueError(name)
    return psi / np.linalg.norm(psi)


# ---------------------------------------------------------------------
#  linear algebra helpers (all N-qubit, qubit 0 = most significant)
# ---------------------------------------------------------------------
@lru_cache(maxsize=None)
def _op1(name, k, N):
    return np.kron(np.kron(np.eye(1 << k), _P[name]), np.eye(1 << (N - 1 - k)))


@lru_cache(maxsize=None)
def _zz(i, j, N):
    return _op1("Z", i, N) @ _op1("Z", j, N)


@lru_cache(maxsize=None)
def _zsum(N):
    return sum(_op1("Z", k, N) for k in range(N))


@lru_cache(maxsize=None)
def mermin_operator(N):
    """M_N = Re prod_k (X_k + i Y_k): sum over even numbers of Y with sign (-1)^(#Y/2).
    GHZ gives 2^(N-1); local-realistic bound is 2^floor(N/2)."""
    d = 1 << N
    M = np.zeros((d, d), complex)
    for m in range(0, N + 1, 2):
        for S in itertools.combinations(range(N), m):
            term = np.array([[1]], complex)
            for k in range(N):
                term = np.kron(term, SY if k in S else SX)
            M += (-1) ** (m // 2) * term
    return M


def mermin_bound(N):
    return 2 ** (N // 2)


@lru_cache(maxsize=None)
def bipartitions(N):
    """All 2^(N-1)-1 cuts: (tuple S containing qubit 0, label)."""
    out = []
    for mask in range(0, (1 << (N - 1)) - 1):
        S = (0,) + tuple(i for i in range(1, N) if (mask >> (i - 1)) & 1)
        rest = tuple(i for i in range(N) if i not in S)
        out.append((S, "".join(str(i + 1) for i in S) + "|" + "".join(str(i + 1) for i in rest)))
    return out


def ptrace(rho, keep, N):
    keep = set(keep)
    t = rho.reshape([2] * (2 * N))
    n = N
    for k in reversed(range(N)):
        if k in keep:
            continue
        t = np.trace(t, axis1=k, axis2=k + n)
        n -= 1
    dd = 1 << len(keep)
    return t.reshape(dd, dd)


def partial_transpose(rho, S, N):
    perm = list(range(2 * N))
    for k in S:
        perm[k], perm[N + k] = N + k, k
    return rho.reshape([2] * (2 * N)).transpose(perm).reshape(1 << N, 1 << N)


def cut_negativity(rho, S, N):
    ev = np.linalg.eigvalsh(partial_transpose(rho, S, N))
    return float(abs(np.sum(ev[ev < 0])))


def log_negativity(neg):
    return float(np.log2(1.0 + 2.0 * neg))


_YY = np.kron(SY, SY)


def concurrence(rho):
    rt = _YY @ rho.conj() @ _YY
    ev = np.real(np.linalg.eigvals(rho @ rt))
    lam = np.sqrt(np.clip(np.sort(ev)[::-1], 0.0, None))
    return float(max(0.0, lam[0] - lam[1] - lam[2] - lam[3]))


def binary_entropy(n):
    p = np.clip((1 + n) / 2, 1e-12, 1 - 1e-12)
    return float(-p * np.log2(p) - (1 - p) * np.log2(1 - p))


def biseparable_bound(psi, N):
    """Max overlap of |psi> with ANY biseparable state = max over cuts of the largest Schmidt
    coefficient squared.  Fidelity F > bound  =>  genuine multipartite entanglement (GME)."""
    rho = np.outer(psi, psi.conj())
    best = 0.0
    for S, _ in bipartitions(N):
        best = max(best, float(np.linalg.eigvalsh(ptrace(rho, S, N))[-1]))
    return best


# --- local operator application on the density matrix (fast: no 2^N x 2^N kron) ---
def _left(rho, A, k, N):
    d, a, b = 1 << N, 1 << k, 1 << (N - 1 - k)
    return np.einsum("ij,ajbc->aibc", A, rho.reshape(a, 2, b, d)).reshape(d, d)


def _right(rho, B, k, N):
    """rho @ embed(B)"""
    d, a, b = 1 << N, 1 << k, 1 << (N - 1 - k)
    return np.einsum("rajb,ji->raib", rho.reshape(d, a, 2, b), B).reshape(d, d)


def random_unitary(w):
    a = np.linalg.norm(w)
    if a < 1e-12:
        return I2
    k = w / a
    return np.cos(a / 2) * I2 - 1j * np.sin(a / 2) * (k[0] * SX + k[1] * SY + k[2] * SZ)


# ---------------------------------------------------------------------
#  the system
# ---------------------------------------------------------------------
class MultiSystem:
    def __init__(self, N=3, state="GHZ", alpha=30.0, topology="chain"):
        self.rng = np.random.RandomState()      # private generator: never touches the global NumPy seed
        self.configure(N, state, alpha, topology)

    def configure(self, N, state, alpha=30.0, topology="chain"):
        if not (MIN_N <= N <= MAX_N):
            raise ValueError(f"N must be {MIN_N}..{MAX_N}")
        if topology not in TOPOLOGIES:
            raise ValueError(f"unknown topology: {topology}")
        psi = build_state(state, N, alpha)       # may raise: do it BEFORE changing any attribute
        self.N, self.state_name, self.alpha, self.topology = N, state, alpha, topology
        self.psi = psi
        self.rho0 = np.outer(self.psi, self.psi.conj())
        self.fbi = biseparable_bound(self.psi, N)
        self.reset()

    def reset(self):
        self.rho = self.rho0.copy()
        self.hist = []
        self.trails = [[] for _ in range(self.N)]
        self.record(0.0)

    # ---------------- dynamics ----------------
    def build(self, g):
        N = self.N
        d = 1 << N
        Om = GAMMA_E * np.array([g["Bx"], g["By"], g["Bz"]]) + KAPPA_E * np.array([g["Ex"], g["Ey"], g["Ez"]])
        H = np.zeros((d, d), complex)
        for k in range(N):
            off = GAMMA_E * g["grad"] * (k - (N - 1) / 2) * g["spacing"]      # rad/us
            H += 0.5 * (Om[0] * _op1("X", k, N) + Om[1] * _op1("Y", k, N) + (Om[2] + off) * _op1("Z", k, N))
        J = TWO_PI * g["J"]
        if J != 0:
            for i, j in edges(self.topology, N):
                H += 0.5 * J * _zz(i, j, N)
        terms = []      # (rate, L, LdL, qubit, is_unitary)
        sp = int(round(g["sp_idx"]))
        G1, Gp, Gd = g["G1"], g["Gphi"], g["Gdep"]
        for k in range(N):
            special = (sp == k + 1)
            sc = g["sp_noise"] if special else 1.0
            T = g["sp_T"] if special else g["T"]
            zeq = -np.tanh(BOLTZ_X * g["f0"] / max(T, 1e-3))
            for c, L, LdL, uni in (
                    (sc * G1 * (1 - zeq) / 2, SM, SM.conj().T @ SM, False),
                    (sc * G1 * (1 + zeq) / 2, SP, SP.conj().T @ SP, False),
                    (sc * (Gp / 2 + Gd / 4), SZ, I2, True),
                    (sc * Gd / 4, SX, I2, True),
                    (sc * Gd / 4, SY, I2, True)):
                if c > 1e-12:
                    terms.append((c, L, LdL, k, uni))
        coll = g["Gcoll"]
        return H, terms, (coll if coll > 1e-12 else 0.0)

    def _rhs(self, rho, H, terms, coll):
        N = self.N
        out = np.zeros_like(rho) if H is None else -1j * (H @ rho - rho @ H)
        for c, L, LdL, k, uni in terms:
            t = _right(_left(rho, L, k, N), L.conj().T, k, N)
            if uni:
                t = t - rho
            else:
                t = t - 0.5 * (_left(rho, LdL, k, N) + _right(rho, LdL, k, N))
            out = out + c * t
        if coll:
            Z = _zsum(N)
            Z2 = Z @ Z
            out = out + coll * (Z @ rho @ Z - 0.5 * (Z2 @ rho + rho @ Z2))
        return out

    @staticmethod
    def n_substeps(spread, rate):
        """More sub-steps only when strong fields AND strong noise act together (splitting error ~ spread*rate*dt^2)."""
        return int(min(8, max(1, np.ceil(np.sqrt(spread * rate / 8.0)))))

    def step(self, g, dt=DT):
        """One step = Strang splitting, repeated on n sub-steps when needed:
             exact unitary half-step exp(-iH dt/2)  ->  noise terms (RK4)  ->  exact unitary half-step.
        The collective-dephasing term L = sum Z_k is diagonal, so it is applied EXACTLY as an element-wise factor
        (its rate 2 N^2 c reaches 144 /us at N = 6, which would make RK4 unstable).
        Plain RK4 on the full Liouvillian leaks purity at strong fields; this does not."""
        N = self.N
        H, terms, coll = self.build(g)
        w, V = np.linalg.eigh(H)
        rate = 2.0 * max([0.0] + [sum(2.0 * c for c, _L, _l, kk, _u in terms if kk == k) for k in range(N)])
        n = self.n_substeps(float(w[-1] - w[0]), rate)
        h = dt / n
        U = (V * np.exp(-0.5j * w * h)) @ V.conj().T
        Ud = U.conj().T
        if coll:
            zd = np.real(np.diag(_zsum(N)))
            F = np.exp(-0.25 * coll * h * (zd[:, None] - zd[None, :]) ** 2)    # half-step of exp(-c h (dz)^2 / 2)
        r = self.rho
        for _ in range(n):
            r = U @ r @ Ud
            if coll:
                r = r * F
            if terms:
                k1 = self._rhs(r, None, terms, 0.0)
                k2 = self._rhs(r + h / 2 * k1, None, terms, 0.0)
                k3 = self._rhs(r + h / 2 * k2, None, terms, 0.0)
                k4 = self._rhs(r + h * k3, None, terms, 0.0)
                r = r + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            if coll:
                r = r * F
            r = U @ r @ Ud
        r = (r + r.conj().T) / 2
        r = r / np.real(np.trace(r))
        sig = g["sigma"]
        if sig > 0:
            sp = int(round(g["sp_idx"]))
            for k in range(N):
                sc = g["sp_noise"] if sp == k + 1 else 1.0
                if sc > 0:
                    U = random_unitary(sc * sig * np.sqrt(dt) * self.rng.randn(3))
                    r = _right(_left(r, U, k, N), U.conj().T, k, N)
        self.rho = r

    # ---------------- measures ----------------
    def measures(self):
        N, rho = self.N, self.rho
        rs, ents = [], []
        for k in range(N):
            rk = ptrace(rho, [k], N)
            r = np.array([np.real(rk[0, 1] + rk[1, 0]), np.real(1j * (rk[0, 1] - rk[1, 0])), np.real(rk[0, 0] - rk[1, 1])])
            rs.append(r)
            ents.append(binary_entropy(float(np.linalg.norm(r))))
        rs = np.array(rs)
        cuts = []
        for S, label in bipartitions(N):
            neg = cut_negativity(rho, S, N)
            cuts.append((label, neg, log_negativity(neg)))
        EN = np.array([c[2] for c in cuts])
        imin = int(np.argmin(EN))
        C = np.zeros((N, N))
        for i, j in itertools.combinations(range(N), 2):
            C[i, j] = C[j, i] = concurrence(ptrace(rho, [i, j], N))
        pc = C[np.triu_indices(N, 1)]
        M = float(np.real(np.sum(rho * mermin_operator(N).T)))
        purity = float(np.real(np.sum(rho * rho.T)))
        fid = float(np.real(np.sum(self.rho0 * rho.T)))
        m = {"purity": purity, "fidelity": fid, "fbi": self.fbi, "witness": self.fbi - fid,
             "r": rs, "mean_r": float(np.mean(np.linalg.norm(rs, axis=1))), "mean_S": float(np.mean(ents)),
             "cuts": cuts, "minE": float(EN[imin]), "minE_cut": cuts[imin][0], "meanE": float(EN.mean()),
             "C": C, "mean_C": float(pc.mean()), "mermin": M, "mermin_bound": float(mermin_bound(N))}
        if purity > 0.999:
            m["status"] = ("PURE state: genuinely multipartite entangled" if m["minE"] > 1e-4
                           else "PURE state: NOT genuinely multipartite entangled (a cut has E_N = 0)")
        elif fid > self.fbi + 1e-9:
            m["status"] = "GME CERTIFIED by fidelity witness (F > F_bi)"
        elif m["minE"] > 1e-4:
            m["status"] = "entangled across EVERY cut (necessary for GME, not a proof)"
        else:
            m["status"] = "no GME evidence (a cut has E_N = 0)"
        return m

    def record(self, t):
        m = self.measures()
        self.hist.append((t, m))
        for k in range(self.N):
            self.trails[k].append(m["r"][k])
            if len(self.trails[k]) > 400:
                self.trails[k].pop(0)

    @property
    def m(self):
        return self.hist[-1][1]


# ---------------------------------------------------------------------
#  CSV helpers (units in the header names)
# ---------------------------------------------------------------------
def csv_header(N):
    h = ["t_us", "purity", "fidelity_to_initial", "F_biseparable_bound", "witness_Fbi_minus_F",
         "min_cut_log_negativity_ebit", "min_cut", "mean_cut_log_negativity_ebit", "mean_pair_concurrence",
         "mermin_M", "mermin_local_realistic_bound", "mean_bloch_length", "mean_qubit_entropy_bits"]
    h += [f"{a}{k + 1}" for k in range(N) for a in ("x", "y", "z")]
    h += [f"EN_{lab}_ebit" for _s, lab in bipartitions(N)]
    return h


def csv_row(t, m):
    row = [f"{t:.4f}", f"{m['purity']:.5f}", f"{m['fidelity']:.5f}", f"{m['fbi']:.5f}", f"{m['witness']:.5f}",
           f"{m['minE']:.5f}", m["minE_cut"], f"{m['meanE']:.5f}", f"{m['mean_C']:.5f}", f"{m['mermin']:.5f}",
           f"{m['mermin_bound']:.0f}", f"{m['mean_r']:.5f}", f"{m['mean_S']:.5f}"]
    row += [f"{v:.5f}" for v in m["r"].flatten()]
    row += [f"{c[2]:.5f}" for c in m["cuts"]]
    return row


# ---------------------------------------------------------------------
#  headless runner (used by the selftest and by "Run all tests")
# ---------------------------------------------------------------------
def run_case(case, dt=DT, sample_every=5, seed=12345):
    g = dict(DEFAULTS)
    g.update(case.get("params", {}))
    s = MultiSystem(case["N"], case["state"], case.get("alpha", 30.0), case.get("topology", "chain"))
    s.rng = np.random.RandomState(seed)      # same numbers as the old global seed, global state untouched
    nsteps = int(round(case["t_stop"] / dt))
    for i in range(1, nsteps + 1):
        s.step(g, dt)
        if i % sample_every == 0 or i == nsteps:
            s.record(i * dt)
    return s


# ---------------------------------------------------------------------
#  display helpers + the TEST TABLE (values to run, all with units)
# ---------------------------------------------------------------------
_DISP = {"uT": "µT", "1/us": "µs⁻¹", "rad/sqrt(us)": "rad/√µs", "uT/nm": "µT/nm", "us": "µs"}


def disp_unit(u):
    return _DISP.get(u, u)


def conditions_text(case):
    """Human-readable list of the non-default values of a test case, each with its unit."""
    short = {"Bx": "Bx", "By": "By", "Bz": "Bz", "Ex": "Ex", "Ey": "Ey", "Ez": "Ez", "f0": "f0", "T": "T",
             "grad": "gradient", "spacing": "spacing", "J": "J", "G1": "1/T1", "Gphi": "1/Tφ", "Gdep": "depolarizing",
             "Gcoll": "collective dephasing", "sigma": "field-noise σ", "sp_idx": "special qubit #",
             "sp_T": "special-qubit T", "sp_noise": "special-qubit noise ×"}
    parts = [f"{short[k]} = {v:g}" + ("" if UNITS[k] in ("qubit #", "x") else " " + disp_unit(UNITS[k]))
             for k, v in case.get("params", {}).items()]
    if case.get("state", "").startswith("Generalised"):
        parts.insert(0, f"angle a = {case.get('alpha', 30.0):g} °")
    return "; ".join(parts) if parts else "all fields, couplings and noise = 0"


# 'expect' numbers were produced by this engine (seed 12345 for the stochastic case) and checked
# against closed-form results where one exists (noted in the text).
TEST_CASES = [
    dict(id="T01", name="Ideal GHZ, 3 qubits (sanity check)", N=3, state="GHZ", topology="chain", t_stop=5.0, params={},
         purpose="Baseline: nothing should change.",
         expect="purity 1.000, F 1.000, min-cut E_N 1.000 ebit, Mermin M = 4 (bound 2), F_bi = 0.500."),
    dict(id="T02", name="GHZ-3 under local dephasing", N=3, state="GHZ", topology="chain", t_stop=6.0,
         params=dict(Gphi=0.25),
         purpose="GHZ coherence decays N times faster than one qubit.",
         expect="M/4 = e^(-N·Γφ·t) = e^(-0.75 t) (exact): Mermin drops below its bound 2 at t = ln2/0.75 = 0.92 µs. "
                "Min-cut E_N = 0.558 (1 µs), 0.291 (2 µs), 0.070 (4 µs), 0.016 (6 µs); F stays just above F_bi = 0.5."),
    dict(id="T03", name="GHZ-5 under local dephasing (size scaling)", N=5, state="GHZ", topology="chain", t_stop=6.0,
         params=dict(Gphi=0.25),
         purpose="Same noise as T02 but 5 qubits: decays 5/3 faster.",
         expect="M/16 = e^(-1.25 t) (exact); Mermin bound 4 crossed at t = ln4/1.25 = 1.11 µs; min-cut E_N < 0.01 from t ≈ 4.0 µs; F -> 0.500."),
    dict(id="T04", name="GHZ-3 under collective dephasing", N=3, state="GHZ", topology="chain", t_stop=3.0,
         params=dict(Gcoll=0.1),
         purpose="Shared-bath noise is the worst case for GHZ (super-decoherence).",
         expect="M/4 = e^(-2N²c·t) = e^(-1.8 t) (exact): Mermin bound crossed at 0.39 µs; min-cut E_N < 0.01 from t ≈ 2.8 µs; purity -> 0.500."),
    dict(id="T05", name="W-3 under the same collective dephasing", N=3, state="W", topology="chain", t_stop=3.0,
         params=dict(Gcoll=0.1),
         purpose="W lives in a decoherence-free subspace of collective Z noise.",
         expect="Nothing decays: purity 1.000, F 1.000, min-cut E_N 0.958 ebit for the whole run (compare T04)."),
    dict(id="T06", name="W-4 under local dephasing", N=4, state="W", topology="chain", t_stop=6.0,
         params=dict(Gphi=0.25),
         purpose="Witness versus negativity: the fidelity witness is lost early, negativity lingers.",
         expect="F falls below F_bi = 0.750 at t = 0.82 µs (witness no longer certifies GME) but min-cut E_N is still 0.609 (1 µs), 0.399 (2 µs), 0.061 (6 µs): "
                "entangled across every cut (necessary for GME, not a proof)."),
    dict(id="T07", name="GHZ-4 phase super-sensitivity (Larmor rotation)", N=4, state="GHZ", topology="chain", t_stop=5.0,
         params=dict(Bz=2.0),
         purpose="N-qubit GHZ phase runs N times faster; entanglement itself is unchanged by a local rotation.",
         expect="Ω = γ·B = 0.352 rad/µs; F = cos²(NΩt/2) (exact): F = 0 at t = π/(NΩ) = 2.23 µs, F ≈ 1 again at 4.46 µs; Mermin = 8·cos(NΩt); min-cut E_N stays 1.000."),
    dict(id="T08", name="Cluster-state generation from |+>^4 (ZZ coupling)", N=4, state="Product |+>^N", topology="chain",
         t_stop=1.0, params=dict(J=0.25),
         purpose="Ising ZZ coupling entangles a product state: J·t = π/2 gives a (Z-rotated) linear cluster.",
         expect="2πJ = 1.571 rad/µs. Min-cut E_N = 0.772 (0.5 µs) -> 1.000 at t = 1.000 µs (J·t = π/2 phase), purity 1.000. "
                "Run on and it returns to a product state at t = 2.0 µs. (F is against the product start, so ignore it here.)"),
    dict(id="T09", name="Cluster-4 relaxing at low temperature", N=4, state="Linear cluster", topology="chain", t_stop=6.0,
         params=dict(G1=0.2, T=20.0, f0=10.0),
         purpose="Energy relaxation toward the cold ground state (z_eq = -1.000 at 20 mK, 10 GHz).",
         expect="Min-cut E_N = 0.686 (1 µs), 0.439 (2 µs), 0.154 (4 µs), 0.050 (6 µs). Purity dips to 0.231 at t = 3.5 µs then rises as the state nears the product |1111>."),
    dict(id="T10", name="One hot qubit (local heating)", N=3, state="Product |0>^N", topology="chain", t_stop=10.0,
         params=dict(G1=0.5, T=20.0, f0=10.0, sp_idx=2, sp_T=500.0),
         purpose="Heat ONE qubit: its equilibrium polarisation differs from the others.",
         expect="z_eq = -1.000 for qubits 1 and 3 but -0.446 for qubit 2 (500 mK). At t = 10 µs the exported z values are about -0.987, -0.436, -0.987."),
    dict(id="T11", name="GHZ-3 with stochastic field noise", N=3, state="GHZ", topology="chain", t_stop=10.0,
         params=dict(sigma=0.3),
         purpose="Random LOCAL rotations: entanglement is invariant, fidelity is not.",
         expect="Min-cut E_N = 1.000 and purity = 1.000 for the entire run, while F wanders (0.21 to 1.00 in the seeded run; random each time you run it live)."),
    dict(id="T12", name="Transverse-field Ising quench from |0000>", N=4, state="Product |0>^N", topology="chain", t_stop=3.0,
         params=dict(J=0.3, Bx=10.0),
         purpose="Entanglement generated by coupling + a drive field together.",
         expect="Min-cut E_N = 0.235 (0.5 µs), 0.752 (1 µs), 0.913 (2 µs), 0.990 (3 µs); purity 1.000; mean |r| falls 0.975 -> 0.150."),
    dict(id="T13", name="Control: two Bell pairs (NOT multipartite)", N=4, state="Bell pairs (control, biseparable)", topology="chain",
         t_stop=2.0, params={},
         purpose="Pairwise entanglement is not genuine multipartite entanglement.",
         expect="Mean pair concurrence = 0.333 (2 of 6 pairs equal 1) yet min-cut E_N = 0.000 at cut 12|34 and F_bi = 1.000 -> status 'NOT genuinely multipartite entangled'."),
    dict(id="T14", name="Partially entangled GHZ, a = 20°", N=3, state="Generalised GHZ (angle a)", alpha=20.0, topology="chain",
         t_stop=1.0, params={},
         purpose="Weaker GHZ: checks the closed forms.",
         expect="Min-cut E_N = log2(1 + sin 2a) = 0.716 ebit; F_bi = cos²a = 0.883; Mermin M = 4·sin 2a = 2.571 (> bound 2)."),
    dict(id="T15", name="GHZ-6 under local dephasing (largest size)", N=6, state="GHZ", topology="chain", t_stop=4.0,
         params=dict(Gphi=0.1),
         purpose="Stress test and size scaling at N = 6 (64x64 density matrix; slowest case).",
         expect="M/32 = e^(-0.6 t) (exact); Mermin bound 8 crossed at t = ln4/0.6 = 2.31 µs; at t = 4 µs: Mermin 2.903, F 0.545, min-cut E_N 0.125."),
    dict(id="T16", name="Cluster generation with a field gradient", N=4, state="Product |+>^N", topology="chain", t_stop=1.0,
         params=dict(J=0.25, grad=0.1, spacing=100.0),
         purpose="A Z-gradient is a local rotation commuting with ZZ: it must not change the entanglement.",
         expect="Min-cut E_N identical to T08 (0.772 at 0.5 µs, 1.000 at 1.0 µs). Gradient offset per site = γ·0.1 µT/nm·100 nm = 1.76 rad/µs."),
    dict(id="T17", name="GHZ-4 with one noisy qubit", N=4, state="GHZ", topology="chain", t_stop=3.0,
         params=dict(Gphi=0.1, sp_idx=2, sp_noise=3.0),
         purpose="One bad qubit spoils the whole GHZ state.",
         expect="Decay rate = (N-1+3)·Γφ = 0.6 µs⁻¹ instead of 0.4: M/8 = e^(-0.6 t) = 0.165 at 3 µs (0.301 without the noisy qubit); F = 0.583."),
]


# ---------------------------------------------------------------------
#  parameter sweep (used by the "Parameter sweep" window)
# ---------------------------------------------------------------------
SWEEP_MEASURES = [
    ("final min-cut E_N [ebit]", "final_minE"),
    ("final fidelity F [-]", "final_F"),
    ("final purity [-]", "final_purity"),
    ("final Mermin M / 2^(N-1) [-]", "final_mermin_norm"),
    ("peak min-cut E_N during run [ebit]", "peak_minE"),
    ("time min-cut E_N drops below 0.01 [us]", "t_dead"),
]


def sweep(N, state, topology, alpha, base_params, key, values, t_stop, seed=12345, progress=None):
    """Run one simulation per value of parameter `key` and collect summary numbers."""
    rows = []
    for i, v in enumerate(values):
        p = dict(base_params)
        p[key] = float(v)
        s = run_case(dict(N=N, state=state, topology=topology, alpha=alpha, t_stop=t_stop, params=p), seed=seed)
        T = np.array([h[0] for h in s.hist])
        E = np.array([h[1]["minE"] for h in s.hist])
        ip = int(np.argmax(E))
        after = np.where((T >= T[ip]) & (E < 0.01))[0]
        m = s.m
        rows.append(dict(value=float(v), final_minE=m["minE"], final_F=m["fidelity"], final_purity=m["purity"],
                         final_mermin_norm=m["mermin"] / 2 ** (N - 1), peak_minE=float(E[ip]),
                         t_dead=float(T[after[0]]) if len(after) else float("nan")))
        if progress:
            progress(i + 1, len(values))
    return rows
