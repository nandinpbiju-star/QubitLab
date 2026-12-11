"""QubitLab verifier engine (no GUI code).

Every simulation in QubitLab integrates the equations of motion step by step (dt = 0.02 µs: the field/coupling part exactly per half-step, the noise terms with RK4).  This module
re-solves the SAME physics *exactly*, in an independent way, and compares:

  * single qubit  - Bloch equations as one linear system  dv/dt = A v  ->  v(t) = expm(A t) v(0)
  * pair / multi  - Lindblad equation as a superoperator  d vec(rho)/dt = L vec(rho) -> expm(L t) vec(rho0)
                    (dense Kronecker-product operators, not the app's fast local-operator code)

The exact solver is itself checked first against textbook closed forms (Larmor precession, T1, dephasing,
Bell-state decay, ZZ entangling phase), so a pass means: textbook == exact solver == the app's integrator.

A row is (section, check, got, expected, |got-expected|, tolerance, "PASS"/"FAIL"/"SKIP").
"""
import numpy as np

import multipartite as mp

X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]], complex)
Z = np.array([[1, 0], [0, -1]], complex)
SMn = np.array([[0, 0], [1, 0]], complex)      # |1><0|
SPn = SMn.conj().T                             # |0><1|
PAULIS = (X, Y, Z)

# slider names used by the original tabs (single and pair mode)
BASE_G = {"Magnetic Bx": 0.0, "Magnetic By": 0.0, "Magnetic Bz": 0.0, "Electric Ex": 0.0, "Electric Ey": 0.0,
          "Electric Ez": 0.0, "Temperature T": 1.0, "Qubit freq w0": 1.0, "Relaxation 1/T1": 0.0,
          "Pure dephasing 1/Tphi": 0.0, "Depolarizing rate": 0.0, "Stochastic field noise": 0.0,
          "Coupling J (ZZ)": 0.0, "Extra Bz on qubit B": 0.0, "Collective dephasing (shared bath)": 0.0,
          "Noise scale qubit A": 1.0, "Noise scale qubit B": 1.0, "Temperature multiplier qubit B": 1.0}

TOL_SINGLE = 1e-5
TOL_PAIR = 1e-4
TOL_MULTI = 2e-4


def row(section, name, got, want, tol, status=None):
    d = abs(got - want)
    return (section, name, float(got), float(want), float(d), float(tol), status or ("PASS" if d <= tol else "FAIL"))


def skip(section, name, why):
    return (section, f"{name}  [skipped: {why}]", 0.0, 0.0, 0.0, 0.0, "SKIP")


# ---------------------------------------------------------------- exact solvers
def expm(A):
    """Matrix exponential by scaling-and-squaring + Taylor series (no SciPy needed)."""
    n = np.linalg.norm(A, 1)
    s = int(np.ceil(np.log2(n))) + 1 if n > 0.5 else 0
    B = A / (2.0 ** s)
    R = np.eye(A.shape[0], dtype=A.dtype)
    T = R.copy()
    for k in range(1, 22):
        T = T @ B / k
        R = R + T
    for _ in range(s):
        R = R @ R
    return R


def exact_single(r0, g, t, nscale=1.0, tmult=1.0):
    """Exact Bloch-vector solution of the single-qubit model with constant parameters."""
    Om = np.array([g["Magnetic Bx"] + g["Electric Ex"], g["Magnetic By"] + g["Electric Ey"],
                   g["Magnetic Bz"] + g["Electric Ez"]])
    s = nscale
    xy = s * (g["Pure dephasing 1/Tphi"] + g["Relaxation 1/T1"] / 2 + g["Depolarizing rate"])
    g1, gd = s * g["Relaxation 1/T1"], s * g["Depolarizing rate"]
    zeq = -np.tanh(g["Qubit freq w0"] / (2 * max(g["Temperature T"] * tmult, 1e-3)))
    A = np.zeros((4, 4))
    A[:3, :3] = np.array([[0, -Om[2], Om[1]], [Om[2], 0, -Om[0]], [-Om[1], Om[0], 0]]) - np.diag([xy, xy, g1 + gd])
    A[2, 3] = g1 * zeq
    v = expm(A * t) @ np.append(np.asarray(r0, float), 1.0)
    return v[:3]


def site(op, k, N):
    return np.kron(np.kron(np.eye(1 << k), op), np.eye(1 << (N - 1 - k)))


def lindbladian(N, Om, edges, J, qubits, coll):
    """Dense H and list of (rate, L).  Om: N vectors [rad/us]; J [rad/us] on `edges`;
    qubits: per qubit (G1, zeq, Gphi, Gdep, scale); coll: rate of the collective-dephasing term L = sum Z_k."""
    d = 1 << N
    H = np.zeros((d, d), complex)
    for k in range(N):
        for a in range(3):
            H += 0.5 * Om[k][a] * site(PAULIS[a], k, N)
    for i, j in edges:
        H += 0.5 * J * site(Z, i, N) @ site(Z, j, N)
    terms = []
    for k, (G1, zeq, Gp, Gd, sc) in enumerate(qubits):
        terms += [(sc * G1 * (1 - zeq) / 2, site(SMn, k, N)), (sc * G1 * (1 + zeq) / 2, site(SPn, k, N)),
                  (sc * Gp / 2, site(Z, k, N))]
        terms += [(sc * Gd / 4, site(P, k, N)) for P in PAULIS]
    if coll > 0:
        terms.append((coll, sum(site(Z, k, N) for k in range(N))))
    return H, [(c, L) for c, L in terms if c > 1e-12]


def lindblad_exact(rho0, H, terms, t):
    d = H.shape[0]
    I = np.eye(d)
    Ls = -1j * (np.kron(I, H) - np.kron(H.T, I))                 # column-stacking: vec(AXB) = (B^T kron A) vec X
    for c, L in terms:
        LdL = L.conj().T @ L
        Ls = Ls + c * (np.kron(L.conj(), L) - 0.5 * np.kron(I, LdL) - 0.5 * np.kron(LdL.T, I))
    v = expm(Ls * t) @ rho0.reshape(-1, order="F")
    return v.reshape(d, d, order="F")


def exact_pair(rho0, g, t):
    Om = np.array([g["Magnetic Bx"] + g["Electric Ex"], g["Magnetic By"] + g["Electric Ey"],
                   g["Magnetic Bz"] + g["Electric Ez"]])
    OmB = Om + np.array([0.0, 0.0, g["Extra Bz on qubit B"]])
    qs = []
    for tm, sc in ((1.0, g["Noise scale qubit A"]), (g["Temperature multiplier qubit B"], g["Noise scale qubit B"])):
        zeq = -np.tanh(g["Qubit freq w0"] / (2 * max(g["Temperature T"] * tm, 1e-3)))
        qs.append((g["Relaxation 1/T1"], zeq, g["Pure dephasing 1/Tphi"], g["Depolarizing rate"], sc))
    H, terms = lindbladian(2, [Om, OmB], [(0, 1)], g["Coupling J (ZZ)"], qs, g["Collective dephasing (shared bath)"])
    return lindblad_exact(rho0, H, terms, t)


def exact_multi(N, topology, rho0, p, t):
    """Exact solution of the Multi-tab model (physical units) for constant parameters p."""
    Om = []
    for k in range(N):
        v = mp.GAMMA_E * np.array([p["Bx"], p["By"], p["Bz"]]) + mp.KAPPA_E * np.array([p["Ex"], p["Ey"], p["Ez"]])
        v = v + np.array([0.0, 0.0, mp.GAMMA_E * p["grad"] * (k - (N - 1) / 2) * p["spacing"]])
        Om.append(v)
    sp = int(round(p["sp_idx"]))
    qs = []
    for k in range(N):
        special = sp == k + 1
        T = p["sp_T"] if special else p["T"]
        zeq = -np.tanh(mp.BOLTZ_X * p["f0"] / max(T, 1e-3))
        qs.append((p["G1"], zeq, p["Gphi"], p["Gdep"], p["sp_noise"] if special else 1.0))
    H, terms = lindbladian(N, Om, mp.edges(topology, N), 2 * np.pi * p["J"], qs, p["Gcoll"])
    return lindblad_exact(rho0, H, terms, t)


def maxdiff(a, b):
    return float(np.abs(np.asarray(a) - np.asarray(b)).max())


# ---------------------------------------------------------------- sanity of a density matrix
def rho_rows(section, rho, label=""):
    ev = np.linalg.eigvalsh((rho + rho.conj().T) / 2)
    return [row(section, f"{label}trace(rho) = 1", float(np.real(np.trace(rho))), 1.0, 1e-9),
            row(section, f"{label}rho Hermitian", float(np.abs(rho - rho.conj().T).max()), 0.0, 1e-9),
            row(section, f"{label}rho positive (most negative eigenvalue; RK4 round-off)", max(0.0, -float(ev.min())), 0.0, 1e-4),
            row(section, f"{label}purity <= 1", max(0.0, float(np.real(np.sum(rho * rho.T))) - 1), 0.0, 1e-6)]


# ---------------------------------------------------------------- self-check of the exact solvers
def selfcheck_rows():
    S = "Self-check"
    rows = []
    g = dict(BASE_G)
    # single qubit closed forms
    g1 = dict(g, **{"Magnetic Bz": 1.0})
    r = exact_single([1, 0, 0], g1, 5.0)
    rows += [row(S, "Larmor: x = cos(Omega t)", r[0], np.cos(5.0), 1e-9), row(S, "Larmor: y = sin(Omega t)", r[1], np.sin(5.0), 1e-9)]
    r = exact_single([0, 0, 1], dict(g, **{"Magnetic Bx": 1.0}), 5.0)
    rows += [row(S, "Rabi: z = cos(Omega t)", r[2], np.cos(5.0), 1e-9), row(S, "Rabi: y = -sin(Omega t)", r[1], -np.sin(5.0), 1e-9)]
    zeq = -np.tanh(0.5)
    r = exact_single([0, 0, 1], dict(g, **{"Relaxation 1/T1": 0.3}), 4.0)
    rows.append(row(S, "T1: z = zeq + (1-zeq) exp(-t/T1)", r[2], zeq + (1 - zeq) * np.exp(-0.3 * 4), 1e-9))
    r = exact_single([1, 0, 0], dict(g, **{"Relaxation 1/T1": 0.3}), 4.0)
    rows.append(row(S, "T1: x = exp(-t/(2 T1))", r[0], np.exp(-0.15 * 4), 1e-9))
    r = exact_single([1, 0, 0], dict(g, **{"Pure dephasing 1/Tphi": 0.25}), 4.0)
    rows.append(row(S, "dephasing: x = exp(-t/Tphi)", r[0], np.exp(-0.25 * 4), 1e-9))
    # pair closed forms
    phi = np.array([1, 0, 0, 1]) / np.sqrt(2)
    psi_p = np.array([0, 1, 1, 0]) / np.sqrt(2)
    rho = lambda v: np.outer(v, np.conj(v)).astype(complex)
    C = mp.concurrence
    r2 = exact_pair(rho(phi), dict(g, **{"Pure dephasing 1/Tphi": 0.25}), 2.0)
    rows.append(row(S, "Bell + dephasing: C = exp(-2 t/Tphi)", C(r2), np.exp(-2 * 0.25 * 2), 1e-7))
    r2 = exact_pair(rho(phi), dict(g, **{"Collective dephasing (shared bath)": 0.05}), 2.0)
    rows.append(row(S, "Bell Phi+ + collective: C = exp(-8 c t)", C(r2), np.exp(-8 * 0.05 * 2), 1e-7))
    r2 = exact_pair(rho(psi_p), dict(g, **{"Collective dephasing (shared bath)": 0.05}), 2.0)
    rows.append(row(S, "Bell Psi+ immune to collective dephasing: C = 1", C(r2), 1.0, 1e-7))
    plus = np.array([1, 1]) / np.sqrt(2)
    r2 = exact_pair(rho(np.kron(plus, plus)), dict(g, **{"Coupling J (ZZ)": 1.0}), 2.0)
    rows.append(row(S, "ZZ on |++>: C = |sin(J t)|", C(r2), abs(np.sin(2.0)), 1e-7))
    return rows


# ---------------------------------------------------------------- suites that drive the app's own engines
SINGLE_SCENARIOS = [
    ("Larmor (Bz)", 90, 0, {"Magnetic Bz": 1.0}, 1, 1),
    ("Rabi (Bx)", 0, 0, {"Magnetic Bx": 1.0}, 1, 1),
    ("electric + magnetic add", 0, 0, {"Magnetic Bx": 0.5, "Electric Ex": 0.5}, 1, 1),
    ("all three field axes", 60, 30, {"Magnetic Bx": 0.6, "Magnetic By": -0.4, "Magnetic Bz": 0.8, "Electric Ez": 0.3}, 1, 1),
    ("T1 relaxation", 0, 0, {"Relaxation 1/T1": 0.3}, 1, 1),
    ("T1 relaxation, cold (T = 0.2)", 120, 40, {"Relaxation 1/T1": 0.3, "Temperature T": 0.2}, 1, 1),
    ("pure dephasing", 90, 0, {"Pure dephasing 1/Tphi": 0.25}, 1, 1),
    ("depolarizing", 60, 20, {"Depolarizing rate": 0.2}, 1, 1),
    ("fields + all noise", 70, 25, {"Magnetic Bx": 0.5, "Magnetic Bz": 0.7, "Relaxation 1/T1": 0.2,
                                    "Pure dephasing 1/Tphi": 0.15, "Depolarizing rate": 0.1}, 1, 1),
    ("per-qubit noise x2, temperature x3", 80, 10, {"Magnetic Bz": 0.6, "Relaxation 1/T1": 0.25, "Pure dephasing 1/Tphi": 0.2}, 2.0, 3.0),
]
SINGLE_T = 5.0


def single_suite(run_single):
    """run_single(theta_deg, phi_deg, g, t, nscale, tmult) -> final Bloch vector from the APP's step function."""
    S = "Single qubit"
    rows = []
    for name, th, ph, over, ns, tm in SINGLE_SCENARIOS:
        g = dict(BASE_G, **over)
        r_app = run_single(th, ph, g, SINGLE_T, ns, tm)
        t, p = np.radians(th), np.radians(ph)
        r0 = [np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)]
        rows.append(row(S, f"{name}: app vs exact solution (max |dr|)", maxdiff(r_app, exact_single(r0, g, SINGLE_T, ns, tm)), 0.0, TOL_SINGLE))
    return rows


def _ket(th, ph):
    t, p = np.radians(th), np.radians(ph)
    return np.array([np.cos(t / 2), np.exp(1j * p) * np.sin(t / 2)], complex)


_PHI = np.array([1, 0, 0, 1], complex) / np.sqrt(2)
_PSI = np.array([0, 1, 1, 0], complex) / np.sqrt(2)
_PP = np.kron(_ket(90, 0), _ket(90, 0))
PAIR_SCENARIOS = [
    ("Bell Phi+ ideal", _PHI, {}),
    ("Bell Phi+ + pure dephasing", _PHI, {"Pure dephasing 1/Tphi": 0.25}),
    ("Bell Phi+ + collective dephasing", _PHI, {"Collective dephasing (shared bath)": 0.05}),
    ("Bell Psi+ + collective dephasing", _PSI, {"Collective dephasing (shared bath)": 0.05}),
    ("|++> + ZZ coupling J", _PP, {"Coupling J (ZZ)": 1.0}),
    ("Bell Phi+ in a uniform Bz", _PHI, {"Magnetic Bz": 0.7}),
    ("Bell Phi+ + extra Bz on qubit B", _PHI, {"Extra Bz on qubit B": 1.0}),
    ("|00> relaxing, qubit B hotter (x4)", np.array([1, 0, 0, 0], complex),
     {"Relaxation 1/T1": 0.4, "Temperature multiplier qubit B": 4.0}),
    ("product state, fields + J + all noise", np.kron(_ket(70, 20), _ket(110, 200)),
     {"Magnetic Bx": 0.4, "Magnetic Bz": 0.6, "Electric Ey": 0.2, "Coupling J (ZZ)": 0.8, "Extra Bz on qubit B": 0.3,
      "Relaxation 1/T1": 0.2, "Pure dephasing 1/Tphi": 0.15, "Depolarizing rate": 0.1,
      "Collective dephasing (shared bath)": 0.05, "Noise scale qubit A": 1.5, "Noise scale qubit B": 0.5,
      "Temperature multiplier qubit B": 2.0}),
]
PAIR_T = 3.0


def pair_suite(run_pair):
    """run_pair(psi, g, t) -> final rho from the APP's step_pair."""
    S = "Pair"
    rows = []
    for name, psi, over in PAIR_SCENARIOS:
        g = dict(BASE_G, **over)
        psi = np.asarray(psi, complex) / np.linalg.norm(psi)
        rho_app = run_pair(psi, g, PAIR_T)
        rows.append(row(S, f"{name}: app vs exact solution (max |d rho|)", maxdiff(rho_app, exact_pair(np.outer(psi, psi.conj()), g, PAIR_T)), 0.0, TOL_PAIR))
        rows += rho_rows(S, rho_app, f"{name}: ")[2:3]
    # Bell test: ideal Bell state must give the Tsirelson bound 2*sqrt(2); the app's number must match the exact one
    rows.append(row(S, "CHSH S_max of ideal Bell Phi+ = 2*sqrt(2)", chsh_from_rho(np.outer(_PHI, _PHI.conj())), 2 * np.sqrt(2), 1e-9))
    rows.append(row(S, "CHSH S_max of a product state <= 2 (|++>)", min(chsh_from_rho(np.outer(_PP, _PP.conj())), 2.0), chsh_from_rho(np.outer(_PP, _PP.conj())), 1e-9))
    return rows


# ---------------------------------------------------------------- multipartite: exact vs the engine
def exact_multi_rows(cases, progress=None):
    rows = []
    for c in cases:
        sec = f"Multi {c['id']} exact"
        p = dict(mp.DEFAULTS)
        p.update(c.get("params", {}))
        if p["sigma"] > 0:
            rows.append(skip(sec, f"{c['name']}: exact comparison", "random noise (not deterministic)"))
            continue
        if c["N"] > 4:
            rows.append(skip(sec, f"{c['name']}: exact comparison", f"N = {c['N']} > 4 (superoperator too large)"))
            continue
        if progress:
            progress(f"exact solution of {c['id']} …")
        s = mp.run_case(c)
        rho_ex = exact_multi(c["N"], c.get("topology", "chain"), s.rho0, p, c["t_stop"])
        rows.append(row(sec, f"{c['name']}: engine vs exact solution (max |d rho|)", maxdiff(s.rho, rho_ex), 0.0, TOL_MULTI))
    return rows


def run_everything(run_single, run_pair, progress=None, include_big=True):
    import verify_results as vr
    say = progress or (lambda s: None)
    rows = []
    say("checking the exact solvers against textbook formulas …")
    rows += selfcheck_rows()
    say("single qubit: app engine vs exact …")
    rows += single_suite(run_single)
    say("pair mode: app engine vs exact …")
    rows += pair_suite(run_pair)
    cases = [c for c in mp.TEST_CASES if include_big or c["N"] <= 4]
    for c in cases:
        say(f"multipartite test {c['id']} (N = {c['N']}) …")
        rows += [(f"Multi {r[0]}",) + tuple(r[1:]) for r in vr.verify_case(c)[1]]
    rows += exact_multi_rows(cases, say)
    say("step-size convergence …")
    rows += [("Convergence",) + tuple(r[1:]) for r in vr.convergence_rows()]
    return rows


def summarize(rows):
    p = sum(1 for r in rows if r[-1] == "PASS")
    f = sum(1 for r in rows if r[-1] == "FAIL")
    s = sum(1 for r in rows if r[-1] == "SKIP")
    return p, f, s


def summary_text(rows):
    p, f, s = summarize(rows)
    return f"{p} passed, {f} FAILED, {s} skipped  ({len(rows)} checks)" if f else f"ALL OK: {p} passed, {s} skipped  ({len(rows)} checks)"


# ---------------------------------------------------------------- Bell-test (CHSH) helper
def chsh_from_corr(corr):
    """Horodecki: S_max = 2*sqrt(u1+u2), u = two largest eigenvalues of T^T T, T_ij = <sigma_i x sigma_j>.
    S_max > 2 violates the CHSH (Bell) inequality; the quantum limit is 2*sqrt(2) = 2.828."""
    T = np.asarray(corr, float)
    u = np.sort(np.linalg.eigvalsh(T.T @ T))[::-1]
    return float(2 * np.sqrt(max(u[0] + u[1], 0.0)))


def chsh_from_rho(rho):
    T = np.array([[np.real(np.trace(rho @ np.kron(P, Q))) for Q in PAULIS] for P in PAULIS])
    return chsh_from_corr(T)
