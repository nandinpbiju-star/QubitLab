"""QubitLab - qubit & entangled-pair geometry simulator and recorder.

Two modes
  * Independent qubits : Bloch vector of each qubit under magnetic/electric fields,
                         relaxation (T1 + temperature), pure dephasing, depolarizing
                         and stochastic noise.  Every qubit can have its OWN
                         temperature multiplier and noise scale.
  * Entangled pair     : full 4x4 density matrix of two qubits (Lindblad dynamics),
                         ZZ coupling, collective (shared-bath) dephasing, and the
                         entanglement measures: concurrence, negativity, entanglement
                         entropy, global/reduced purity and all 9 two-qubit
                         correlations <sigma_i x sigma_j>.

  * Multipartite (Multi tab): 3-6 qubits with GHZ / W / Dicke / cluster / graph states, per-cut
                         log-negativity, GME fidelity witness, Mermin parameter, test table.
                         All Multi-tab values carry physical units (uT, MV/m, MHz, mK, GHz, 1/us, nm ...).

Numerics: every step applies the field/coupling part exactly (rotation / matrix exponential, half-step before and after)
and integrates the noise terms with RK4, so strong fields never leak purity.

Conventions: |0> is the +z pole (Bloch vector r = (<X>,<Y>,<Z>)), H = 1/2 * Omega . sigma
so that dr/dt = Omega x r.  Basis order of the pair is |00>,|01>,|10>,|11> (A first).
"""
import csv
import json
import os
import sys
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

import multipartite as mp   # multipartite-entanglement engine (3-6 qubits)
import verifier             # independent exact-solution verifier (all modes)
import verify_results       # closed-form checks for the 17 multipartite tests

APP_NAME = "QubitLab"
COLORS = ["#e63946", "#2a9d8f", "#3a86ff", "#f4a261", "#8338ec", "#06d6a0", "#ff006e", "#6c757d"]
DT = 0.02
DEFAULT_ZOOM = 0.65   # initial (and Reset) zoom of the 3D view; user can zoom in/out from here


def resource_path(name):
    """Resolve a bundled resource, checking the assets/ folder too."""
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    direct = os.path.join(base, name)
    if os.path.exists(direct):
        return direct
    return os.path.join(base, "assets", name)


# =====================================================================
#  Physics: single qubit helpers
# =====================================================================
class Qubit:
    reset_count = 0         # lets the Verify tab notice that a qubit was reset in the middle of a run

    def __init__(self, theta, phi, pos, color, tmult=1.0, nscale=1.0, t0=0.0, track=True):
        self.pos = np.array(pos, float)
        self.color = color
        self.tmult = tmult      # this qubit's temperature = T * tmult
        self.nscale = nscale    # multiplies this qubit's noise rates
        self.track = track      # False for the verifier's scratch qubits (must not disturb the live run)
        self.set_state(theta, phi, t0)

    def set_state(self, theta_deg, phi_deg, t0=0.0):
        self.theta, self.phi = theta_deg, phi_deg
        t, p = np.radians(theta_deg), np.radians(phi_deg)
        self.r0 = np.array([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)])
        self.reset(t0)

    def reset(self, t0=0.0):
        if self.track:
            Qubit.reset_count += 1
        self.r = self.r0.copy()
        self.hist = [(t0, *self.r)]         # history starts at the time the state was (re)set, not at 0
        self.trail = [self.r.copy()]


def rodrigues(v, w):
    ang = np.linalg.norm(w)
    if ang < 1e-12:
        return v
    k = w / ang
    return v * np.cos(ang) + np.cross(k, v) * np.sin(ang) + k * np.dot(k, v) * (1 - np.cos(ang))


# =====================================================================
#  Physics: two-qubit density-matrix tools
# =====================================================================
I2 = np.eye(2, dtype=complex)
SX = np.array([[0, 1], [1, 0]], complex)
SY = np.array([[0, -1j], [1j, 0]], complex)
SZ = np.array([[1, 0], [0, -1]], complex)
SM = np.array([[0, 0], [1, 0]], complex)   # |1><0| : relaxes toward -z
SP = SM.conj().T                           # |0><1| : excites toward +z
PAULI = [SX, SY, SZ]
SA = [np.kron(P, I2) for P in PAULI]       # sigma_i on qubit A
SB = [np.kron(I2, P) for P in PAULI]       # sigma_i on qubit B
PP = [[np.kron(PAULI[i], PAULI[j]) for j in range(3)] for i in range(3)]
YY = np.kron(SY, SY)
OPS = {
    "A": {"sm": np.kron(SM, I2), "sp": np.kron(SP, I2), "x": SA[0], "y": SA[1], "z": SA[2]},
    "B": {"sm": np.kron(I2, SM), "sp": np.kron(I2, SP), "x": SB[0], "y": SB[1], "z": SB[2]},
}


def _ket(*c):
    v = np.array(c, complex)
    return v / np.linalg.norm(v)


def ket_bloch(theta_deg, phi_deg):
    t, p = np.radians(theta_deg), np.radians(phi_deg)
    return np.array([np.cos(t / 2), np.exp(1j * p) * np.sin(t / 2)], complex)


PAIR_PRESETS = {
    "Bell Phi+  (|00>+|11>)": _ket(1, 0, 0, 1),
    "Bell Phi-  (|00>-|11>)": _ket(1, 0, 0, -1),
    "Bell Psi+  (|01>+|10>)": _ket(0, 1, 1, 0),
    "Bell Psi-  (|01>-|10>)": _ket(0, 1, -1, 0),
    "Product  |+>|+>": _ket(1, 1, 1, 1),
    "Product  |00>": _ket(1, 0, 0, 0),
}


def _tr(rho, op):
    return float(np.real(np.sum(rho * op.T)))   # Tr(rho @ op)


def concurrence(rho):
    """Wootters concurrence of a two-qubit density matrix (0 = separable, 1 = maximally entangled)."""
    rt = YY @ rho.conj() @ YY
    ev = np.real(np.linalg.eigvals(rho @ rt))
    lam = np.sqrt(np.clip(np.sort(ev)[::-1], 0.0, None))
    return float(max(0.0, lam[0] - lam[1] - lam[2] - lam[3]))


def partial_transpose_B(rho):
    return rho.reshape(2, 2, 2, 2).transpose(0, 3, 2, 1).reshape(4, 4)


def negativity(rho):
    """Sum of |negative eigenvalues| of the partially transposed state (0 = no NPT entanglement)."""
    ev = np.linalg.eigvalsh(partial_transpose_B(rho))
    return float(abs(np.sum(ev[ev < 0])))


def binary_entropy(n):
    p = np.clip((1 + n) / 2, 1e-12, 1 - 1e-12)
    return float(-p * np.log2(p) - (1 - p) * np.log2(1 - p))


def measures(rho, rho0):
    rA = np.array([_tr(rho, s) for s in SA])
    rB = np.array([_tr(rho, s) for s in SB])
    corr = np.array([[_tr(rho, PP[i][j]) for j in range(3)] for i in range(3)])
    nA, nB = float(np.linalg.norm(rA)), float(np.linalg.norm(rB))
    return {
        "rA": rA, "rB": rB, "corr": corr, "nA": nA, "nB": nB,
        "purity": float(np.real(np.trace(rho @ rho))),
        "purityA": (1 + nA ** 2) / 2, "purityB": (1 + nB ** 2) / 2,
        "concurrence": concurrence(rho),
        "negativity": negativity(rho),
        "entropyA": binary_entropy(nA),
        "fidelity": float(np.real(np.trace(rho0 @ rho))),
    }


def split_lindblad(rho, H, terms, dt):
    """Strang splitting (repeated on sub-steps when strong fields and strong noise act together):
    exact unitary half-step exp(-iH dt/2) -> noise terms (RK4) -> exact half-step.
    Plain RK4 on the whole equation leaks purity when the fields are strong; this does not."""
    w, V = np.linalg.eigh(H)
    rate = 2.0 * sum(2.0 * c for c, _L, _l in terms)
    n = int(min(8, max(1, np.ceil(np.sqrt(float(w[-1] - w[0]) * rate / 8.0)))))
    h = dt / n
    U = (V * np.exp(-0.5j * w * h)) @ V.conj().T
    Ud = U.conj().T

    def f(x):
        d = np.zeros_like(x)
        for c, L, LdL in terms:
            d = d + c * (L @ x @ L.conj().T - 0.5 * (LdL @ x + x @ LdL))
        return d

    r = rho
    for _ in range(n):
        r = U @ r @ Ud
        if terms:
            k1 = f(r); k2 = f(r + h / 2 * k1); k3 = f(r + h / 2 * k2); k4 = f(r + h * k3)
            r = r + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        r = U @ r @ Ud
    r = (r + r.conj().T) / 2
    return r / np.real(np.trace(r))


def random_unitary(w):
    """exp(-i/2 w.sigma): rotates the Bloch vector by angle |w| about w."""
    a = np.linalg.norm(w)
    if a < 1e-12:
        return I2
    k = w / a
    return np.cos(a / 2) * I2 - 1j * np.sin(a / 2) * (k[0] * SX + k[1] * SY + k[2] * SZ)


class Pair:
    """Two entangled-capable qubits described by a 4x4 density matrix."""

    def __init__(self, psi):
        self.set_psi(psi)

    def set_psi(self, psi):
        psi = np.asarray(psi, complex)
        psi = psi / np.linalg.norm(psi)
        self.rho0 = np.outer(psi, psi.conj())
        self.reset()

    def reset(self):
        self.rho = self.rho0.copy()
        self.hist, self.rhos = [], []
        self.trailA, self.trailB = [], []
        self.record(0.0)

    def record(self, t):
        m = measures(self.rho, self.rho0)
        self.hist.append((t, m))
        self.rhos.append(self.rho.copy())
        self.trailA.append(m["rA"])
        self.trailB.append(m["rB"])
        if len(self.trailA) > 400:
            self.trailA.pop(0)
            self.trailB.pop(0)

    @property
    def m(self):
        return self.hist[-1][1]


# =====================================================================
#  GUI
# =====================================================================
FIELD_SLIDERS = [("Magnetic Bx", -5, 5, 0), ("Magnetic By", -5, 5, 0), ("Magnetic Bz", -5, 5, 1),
                 ("Electric Ex", -5, 5, 0), ("Electric Ey", -5, 5, 0), ("Electric Ez", -5, 5, 0),
                 ("Temperature T", 0.01, 5, 1), ("Qubit freq w0", 0.1, 5, 1)]
NOISE_SLIDERS = [("Relaxation 1/T1", 0, 2, 0), ("Pure dephasing 1/Tphi", 0, 2, 0),
                 ("Depolarizing rate", 0, 2, 0), ("Stochastic field noise", 0, 3, 0)]
PAIR_SLIDERS = [("Coupling J (ZZ)", -3, 3, 0), ("Extra Bz on qubit B", -3, 3, 0),
                ("Collective dephasing (shared bath)", 0, 2, 0),
                ("Noise scale qubit A", 0, 3, 1), ("Noise scale qubit B", 0, 3, 1),
                ("Temperature multiplier qubit B", 0.1, 10, 1)]
LABELS = {"Temperature T": "Temperature T  (acts only through Relaxation 1/T1)"}
# Units of the model values (1 model time unit = 1 µs, electron-spin reference platform; see Multi tab > Units reference)
UNIT_OF = {
    "Magnetic Bx": "rad/µs; 1 unit = 5.68 µT", "Magnetic By": "rad/µs; 1 unit = 5.68 µT",
    "Magnetic Bz": "rad/µs; 1 unit = 5.68 µT",
    "Electric Ex": "rad/µs; 1 unit = 2.0 MV/m", "Electric Ey": "rad/µs; 1 unit = 2.0 MV/m",
    "Electric Ez": "rad/µs; 1 unit = 2.0 MV/m",
    "Temperature T": "1 unit = 7.64 µK", "Qubit freq w0": "rad/µs; 1 unit = 0.159 MHz",
    "Relaxation 1/T1": "µs⁻¹", "Pure dephasing 1/Tphi": "µs⁻¹", "Depolarizing rate": "µs⁻¹",
    "Stochastic field noise": "rad/√µs",
    "Coupling J (ZZ)": "rad/µs; 1 unit = 0.159 MHz", "Extra Bz on qubit B": "rad/µs; 1 unit = 5.68 µT",
    "Collective dephasing (shared bath)": "µs⁻¹", "Noise scale qubit A": "× (dimensionless)",
    "Noise scale qubit B": "× (dimensionless)", "Temperature multiplier qubit B": "× (dimensionless)",
    "Speed": "steps per frame; 1 step = 0.02 µs",
}
ENTRY_LABEL = {"temp x": "temp x [×]", "noise x": "noise x [×]"}
POS_A, POS_B = np.array([-1.7, 0, 0]), np.array([1.7, 0, 0])


UNITS_TEXT = """UNITS REFERENCE - Multi tab (reference platform: electron-spin qubits, g = 2, in a quantum-dot array)

The 'rotating frame' fields below are the EFFECTIVE fields in the frame turning at the qubit frequency f0:
Bx, By = microwave/drive amplitude, Bz = detuning (offset from resonance). Model: H = 1/2 * Omega . sigma
(so a field B rotates the Bloch vector at Omega rad/us, exactly like the other tabs).

TIME t ................................ µs
    1 model time unit = 1 µs.  Step dt = 0.02 µs (20 ns).  Typical runs 1 - 10 µs.
    Why: the decoherence and gate times below (0.5 - 10 µs) all fit in a few hundred steps.

MAGNETIC FIELD  Bx, By, Bz ........... µT        range -30 ... +30 µT
    Omega [rad/µs] = gamma_e * B[µT],  gamma_e = 0.17609 rad µs⁻¹ µT⁻¹ (= 1.7609e11 rad s⁻¹ T⁻¹, electron g = 2)
    1 rad/µs = 5.68 µT = 0.159 MHz.  +-30 µT = +-5.28 rad/µs = +-0.84 MHz.
    Why: same +-5 rad/µs span as the original Fields tab. The field/coupling part of the dynamics is applied EXACTLY
    (matrix exponential), so strong fields cause no numerical loss of purity; only the noise terms use RK4.

ELECTRIC FIELD  Ex, Ey, Ez ........... MV/m      range -10 ... +10 MV/m
    Omega [rad/µs] = kappa_E * E[MV/m],  kappa_E = 0.5 rad µs⁻¹ per MV/m  (ASSUMED electric-dipole/EDSR
    coefficient - it is device dependent; edit KAPPA_E at the top of multipartite.py for your device).
    Why: gives +-5 rad/µs like the magnetic range; gate fields in dots are of order MV/m.

QUBIT FREQUENCY  f0 .................. GHz       range 1 ... 30 GHz   (default 10)
TEMPERATURE  T ....................... mK        range 5 ... 500 mK   (default 20)
    Enter only the thermal equilibrium of relaxation:  z_eq = -tanh( h*f0 / (2 kB T) ),
    h*f0/(2 kB T) = 23.996 * f0[GHz] / T[mK].   10 GHz at 20 mK -> |z_eq| = 1.000; at 500 mK -> 0.446.
    Why: dilution-refrigerator base (~10-20 mK) up to a warm stage (500 mK).

FIELD GRADIENT  dBz/dx ............... µT/nm     range 0 ... 0.1
QUBIT SPACING  d ..................... nm        range 20 ... 200   (default 100)
    Extra Z offset on qubit k:  Omega_k = gamma_e * G * (k - (N-1)/2) * d   [rad/µs], k = 0 ... N-1.
    Example: 0.1 µT/nm x 100 nm = 10 µT per site = 1.76 rad/µs.  Max (N=6) = 8.8 rad/µs.
    Why: a Z-gradient is a local rotation; the cap keeps the fastest rotation within the range of the other sliders.
    Spacing is used ONLY here; the 3D picture is schematic (no units on its axes).

COUPLING  J (ZZ) ..................... MHz       range -0.5 ... +0.5
    H_ZZ = 1/2 * (2*pi*J) * Z_i Z_j on the pairs of the chosen topology.  1 MHz = 6.283 rad/µs.
    Entangling phase: J*t = pi/2 gives a cluster state, e.g. J = 0.25 MHz at t = 1.0 µs.

RATES  1/T1, 1/Tphi, depolarizing, collective dephasing ... µs⁻¹ (= MHz)   range 0 ... 2
    T = 1/rate in µs  (rate 0.25 µs⁻¹ <-> T = 4 µs).  Shortest allowed time 0.5 µs = 25 steps.
    Pure dephasing 1/Tphi acts on each qubit separately; GHZ coherence then decays as e^(-N t/Tphi).
    Collective dephasing 'c' acts through L = sum Z_k (shared bath); GHZ coherence decays as e^(-2 N² c t).

STOCHASTIC FIELD NOISE  sigma ........ rad/√µs   range 0 ... 3
    Each step every qubit is rotated by a random angle  sigma*sqrt(dt)*N(0,1) about each axis.
    Equivalent field random walk: sigma / gamma_e = 5.68 µT/√µs per unit sigma.   (Random: runs differ.)

SPECIAL QUBIT  index / T / noise ..... qubit # (0 = none), mK, multiplier (x)
    Lets ONE qubit have its own temperature and noise scale (like 'temp x' / 'noise x' in the Qubits tab).

NUMBER OF QUBITS  N .................. count     3 ... 6
    Density matrix is 2^N x 2^N (64 x 64 at N=6, a few ms per step) and there are 2^(N-1)-1 cuts (31 at N=6).

OUTPUTS
    purity ............. dimensionless, 1 = pure state (minimum 2^-N)
    fidelity F ......... dimensionless, F = Tr(rho0 rho) with the chosen initial state
    F_bi ............... dimensionless, largest overlap of the initial pure state with any biseparable state
                         (= max over cuts of the largest Schmidt coefficient squared); F > F_bi proves GME
    negativity ......... dimensionless, sum of |negative eigenvalues| of the partial transpose across a cut
    log-negativity E_N . ebit, E_N = log2(1 + 2*negativity);  GHZ gives 1 ebit across every cut
    min-cut E_N ........ ebit, the smallest E_N over all cuts (> 0 for a pure state <=> genuine multipartite entanglement)
    pair concurrence ... dimensionless 0 ... 1 (Wootters) of every reduced two-qubit state
    Mermin M ........... dimensionless, M = Re prod_k (X_k + i Y_k); GHZ gives 2^(N-1); local-realistic bound 2^floor(N/2)
    entropy S .......... bits, binary entropy of each qubit's Bloch length

THE ORIGINAL TABS (Qubits / Fields / Noise / Entangle) are in dimensionless model units. With the same
mapping (1 time unit = 1 µs) they mean:
    field / E sliders (Omega) ... 1 unit = 1 rad/µs = 5.68 µT  or  2.0 MV/m  (= 0.159 MHz)
    rate sliders ................ 1 unit = 1 µs⁻¹
    Qubit freq w0 ............... 1 unit = 1 rad/µs = 0.159 MHz        Temperature T ... 1 unit = hbar*(1 rad/µs)/kB = 7.64 µK
    Coupling J (ZZ) ............. 1 unit = 1 rad/µs = 0.159 MHz
    pos x/y/z ................... drawing coordinates only, no physical unit
"""


class ScrollFrame(ttk.Frame):
    """Vertically scrollable container (used by the Multi tab, which has many controls)."""

    def __init__(self, parent, height=430, width=300):
        super().__init__(parent)
        bg = ttk.Style().lookup("TFrame", "background") or "#f0f0f0"
        self.canvas = tk.Canvas(self, highlightthickness=0, height=height, width=width, bg=bg)
        self.vsb = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.vsb.set)
        self.vsb.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.inner = ttk.Frame(self.canvas, padding=6)
        self.win = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.inner.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(self.win, width=e.width))
        self.bind("<Enter>", self._enter)
        self.bind("<Leave>", self._leave)

    def _enter(self, e):
        self.canvas.bind_all("<MouseWheel>", self._wheel)                       # Windows / macOS
        self.canvas.bind_all("<Button-4>", lambda ev: self.canvas.yview_scroll(-1, "units"))   # Linux
        self.canvas.bind_all("<Button-5>", lambda ev: self.canvas.yview_scroll(1, "units"))

    def _wheel(self, e):
        if sys.platform == "darwin":
            step = -int(e.delta)
        else:
            step = int(-e.delta / 120)
        self.canvas.yview_scroll(step or (-1 if e.delta > 0 else 1), "units")

    def _leave(self, e):
        w = self.winfo_containing(*self.winfo_pointerxy())
        while w is not None:
            if w is self:
                return
            w = w.master
        for ev in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.canvas.unbind_all(ev)


class App:
    def __init__(self, root):
        self.root = root
        root.title(f"{APP_NAME} - Qubit & Entanglement Geometry Recorder")
        h = min(900, root.winfo_screenheight() - 90)
        root.geometry(f"1400x{h}")
        try:
            root.iconbitmap(resource_path("qubitlab.ico"))
        except Exception:
            pass
        self.t = 0.0
        self.running = False
        self.qubits = []
        self.P = {}
        self.zoom = DEFAULT_ZOOM   # user zoom of the 3D view
        self.pair = Pair(PAIR_PRESETS["Bell Phi+  (|00>+|11>)"])
        self.pair_mode = tk.BooleanVar(value=False)
        self.multi_mode = tk.BooleanVar(value=False)
        self.MP = {}                                   # Multi-tab slider variables (physical units)
        self.multi = mp.MultiSystem(3, "GHZ", 30.0, "chain")
        self.v_ref, self.v_stable, self.v_resets = None, True, 0     # verifier bookkeeping
        self._busy = False                             # blocks a second long job while one is running (they pump the Tk event loop)
        self.build_ui()
        self.add_qubit(45, 0, (0, 0, 0))
        self.draw()
        self.update_handle()
        self.tick()

    # ---------------- UI ----------------
    def build_ui(self):
        left = ttk.Frame(self.root, padding=6)
        left.pack(side="left", fill="y")
        right = ttk.Frame(self.root)
        right.pack(side="right", fill="both", expand=True)

        # bottom controls are packed first so they never get clipped on small screens
        c = ttk.Frame(left)
        c.pack(side="bottom", fill="x")
        row = ttk.Frame(c)
        row.pack(fill="x", pady=(6, 2))
        self.btn = ttk.Button(row, text="Run", command=self.toggle)
        self.btn.pack(side="left", expand=True, fill="x")
        ttk.Button(row, text="Reset", command=self.reset_all).pack(side="left", expand=True, fill="x")
        self.slider(c, "Speed", 1, 20, 4, res=1)
        srow = ttk.Frame(c)
        srow.pack(fill="x", pady=2)
        self.stop_lbl = ttk.Label(srow, text="Stop at t [µs] (0 = never):")
        self.stop_lbl.pack(side="left")
        self.stop_entry = ttk.Entry(srow, width=7)
        self.stop_entry.insert(0, "0")
        self.stop_entry.pack(side="left", padx=4)
        ttk.Button(srow, text="Run instantly", command=self.run_instant).pack(side="left", expand=True, fill="x")
        zrow = ttk.Frame(c)
        zrow.pack(fill="x", pady=2)
        ttk.Label(zrow, text="3D zoom:").pack(side="left")
        ttk.Button(zrow, text="Zoom out  −", command=lambda: self.zoom_by(1 / 1.2)).pack(side="left", expand=True, fill="x", padx=2)
        ttk.Button(zrow, text="Zoom in  +", command=lambda: self.zoom_by(1.2)).pack(side="left", expand=True, fill="x", padx=2)
        ttk.Button(zrow, text="Reset", command=lambda: self.zoom_by(None)).pack(side="left", expand=True, fill="x", padx=2)
        ttk.Button(c, text="Export recorded data (CSV)", command=self.export_csv).pack(fill="x", pady=1)
        ttk.Button(c, text="Export density matrices (CSV, pair mode)", command=self.export_rho).pack(fill="x", pady=1)
        ttk.Button(c, text="Save 3D snapshot (PNG)", command=self.snapshot).pack(fill="x", pady=1)
        self.tlabel = ttk.Label(c, text="t = 0.00 µs")
        self.tlabel.pack(pady=3)

        nb = ttk.Notebook(left)
        nb.pack(side="top", fill="x")
        tq, tf, tn, te = (ttk.Frame(nb, padding=6) for _ in range(4))
        nb.add(tq, text="Qubits")
        nb.add(tf, text="Fields")
        nb.add(tn, text="Noise")
        nb.add(te, text="Entangle")
        tm = ScrollFrame(nb, height=max(220, min(440, self.root.winfo_screenheight() - 430)))
        nb.add(tm, text="Multi")
        tv = ScrollFrame(nb, height=max(220, min(440, self.root.winfo_screenheight() - 430)))
        nb.add(tv, text="Verify")

        # Qubits tab
        self.lb = tk.Listbox(tq, height=6, exportselection=False)
        self.lb.pack(fill="x")
        self.lb.bind("<<ListboxSelect>>", lambda e: self.draw())
        grid = ttk.Frame(tq)
        grid.pack(fill="x", pady=4)
        self.ent = {}
        fields = [("theta°", "45"), ("phi°", "0"), ("pos x", "0"), ("pos y", "0"), ("pos z", "0"),
                  ("temp x", "1"), ("noise x", "1")]
        for i, (name, default) in enumerate(fields):
            ttk.Label(grid, text=ENTRY_LABEL.get(name, name)).grid(row=i // 2, column=(i % 2) * 2, sticky="e", padx=2, pady=2)
            e = ttk.Entry(grid, width=8)
            e.insert(0, default)
            e.grid(row=i // 2, column=(i % 2) * 2 + 1, pady=2)
            self.ent[name] = e
        ttk.Button(tq, text="Add qubit", command=self.on_add).pack(fill="x", pady=1)
        ttk.Button(tq, text="Update selected", command=self.on_update).pack(fill="x", pady=1)
        ttk.Button(tq, text="Remove selected", command=self.on_remove).pack(fill="x", pady=1)
        ttk.Label(tq, text="temp x / noise x = this qubit's temperature and noise\n"
                           "relative to the global sliders (heat ONE qubit).",
                  foreground="#555", justify="left").pack(fill="x", pady=2)
        self.readout = tk.Label(tq, text="", justify="left", font=("Consolas", 9), anchor="w")
        self.readout.pack(fill="x", pady=4)

        # Fields / Noise tabs
        for n, lo, hi, d in FIELD_SLIDERS:
            self.slider(tf, n, lo, hi, d, label=LABELS.get(n))
        for n, lo, hi, d in NOISE_SLIDERS:
            self.slider(tn, n, lo, hi, d)
        ttk.Button(tn, text="Preset: pure dephasing study (0.25)", command=self.preset_dephasing).pack(fill="x", pady=(6, 1))
        ttk.Button(tn, text="Reset all fields & noise", command=self.reset_params).pack(fill="x", pady=1)

        # Entangle tab
        ttk.Checkbutton(te, text="Entangled-pair mode (2 qubits, density matrix)",
                        variable=self.pair_mode, command=self.on_mode).pack(anchor="w")
        self.preset_box = ttk.Combobox(te, state="readonly", values=list(PAIR_PRESETS), width=34)
        self.preset_box.current(0)
        self.preset_box.pack(fill="x", pady=3)
        ttk.Button(te, text="Apply preset state (resets time)", command=self.on_preset).pack(fill="x")
        cg = ttk.Frame(te)
        cg.pack(fill="x", pady=3)
        self.pent = {}
        for i, (n, d) in enumerate([("θ A°", "90"), ("φ A°", "0"), ("θ B°", "90"), ("φ B°", "0")]):
            ttk.Label(cg, text=n).grid(row=i // 2, column=(i % 2) * 2, sticky="e", padx=2, pady=1)
            e = ttk.Entry(cg, width=7)
            e.insert(0, d)
            e.grid(row=i // 2, column=(i % 2) * 2 + 1, pady=1)
            self.pent[n] = e
        ttk.Button(te, text="Apply custom product state", command=self.on_custom).pack(fill="x")
        for n, lo, hi, d in PAIR_SLIDERS:
            self.slider(te, n, lo, hi, d)

        self.build_multi_tab(tm.inner)
        self.build_verify_tab(tv.inner)

        # Figures
        self.fig = Figure(figsize=(8, 7), dpi=100)
        self.split = 0.6                      # share of the height given to the 3D view
        self._split_pending = False
        self.gs = self.fig.add_gridspec(2, 1, height_ratios=[self.split, 1 - self.split])
        self.ax = self.fig.add_subplot(self.gs[0], projection="3d")
        self.ax2 = self.fig.add_subplot(self.gs[1])
        self.ax.set_zorder(1)
        self.ax2.set_zorder(2)   # time plot stays on top when the 3D view is zoomed in
        self.fig.tight_layout()
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.canvas.mpl_connect("scroll_event", self.on_scroll)   # mouse wheel over the 3D view zooms
        # draggable divider between the 3D view and the time plot (double-click = reset)
        self.handle = tk.Frame(self.canvas.get_tk_widget(), height=7, bg="#9aa5b1", cursor="sb_v_double_arrow")
        self.handle.place(relx=0, rely=self.split, relwidth=1, anchor="w")
        self.handle.bind("<B1-Motion>", self.on_drag)
        self.handle.bind("<ButtonRelease-1>", self.on_release)
        self.handle.bind("<Double-Button-1>", self.on_split_reset)

    # ---------------- zoom of the 3D view ----------------
    def zoom_by(self, factor):
        self.zoom = DEFAULT_ZOOM if factor is None else min(max(self.zoom * factor, 0.4), 2.0)
        self.draw()

    def on_scroll(self, event):
        if event.inaxes is self.ax:
            up = getattr(event, "step", 0) > 0 or event.button == "up"
            self.zoom_by(1.1 if up else 1 / 1.1)

    # ---------------- resizable 3D view ----------------
    def update_handle(self):
        y = 1 - (self.ax2.get_position().y1 + 0.035)
        self.handle.place(relx=0, rely=min(max(y, 0.1), 0.95), relwidth=1, anchor="w")

    def apply_split(self):
        self._split_pending = False
        self.gs.set_height_ratios([self.split, 1 - self.split])
        try:
            self.fig.tight_layout()
        except Exception:
            pass
        self.canvas.draw_idle()

    def on_drag(self, event):
        w = self.canvas.get_tk_widget()
        y = event.y_root - w.winfo_rooty()
        self.split = min(max(y / max(w.winfo_height(), 1), 0.25), 0.85)
        self.handle.place(relx=0, rely=self.split, relwidth=1, anchor="w")
        if not self._split_pending:
            self._split_pending = True
            self.root.after(40, self.apply_split)

    def on_release(self, event):
        self.apply_split()
        self.update_handle()

    def on_split_reset(self, event):
        self.split = 0.6
        self.apply_split()
        self.update_handle()

    def slider(self, parent, name, lo, hi, default, res=0.01, label=None):
        v = tk.DoubleVar(value=default)
        self.P[name] = v
        text = label or name
        if name in UNIT_OF:
            text = f"{text}  [{UNIT_OF[name]}]"
        tk.Scale(parent, from_=lo, to=hi, resolution=res, orient="horizontal", label=text,
                 variable=v, length=270).pack(fill="x")

    def preset_dephasing(self):
        for n, v in [("Magnetic Bx", 0), ("Magnetic By", 0), ("Magnetic Bz", 1), ("Electric Ex", 0),
                     ("Electric Ey", 0), ("Electric Ez", 0), ("Relaxation 1/T1", 0),
                     ("Pure dephasing 1/Tphi", 0.25), ("Depolarizing rate", 0), ("Stochastic field noise", 0)]:
            self.P[n].set(v)

    def reset_params(self):
        for n, lo, hi, d in FIELD_SLIDERS + NOISE_SLIDERS + PAIR_SLIDERS:
            self.P[n].set(d)

    # ---------------- qubit management ----------------
    def read_entries(self):
        try:
            e = self.ent
            return (float(e["theta°"].get()), float(e["phi°"].get()),
                    (float(e["pos x"].get()), float(e["pos y"].get()), float(e["pos z"].get())),
                    float(e["temp x"].get()), float(e["noise x"].get()))
        except ValueError:
            messagebox.showerror("Input", "Enter numeric values.")
            return None

    @staticmethod
    def qlabel(i, th, ph, tm, ns):
        extra = (f"  T x{tm:g}" if tm != 1 else "") + (f"  noise x{ns:g}" if ns != 1 else "")
        return f"Q{i}  theta={th:.0f} phi={ph:.0f}{extra}"

    def add_qubit(self, th, ph, pos, tm=1.0, ns=1.0):
        q = Qubit(th, ph, pos, COLORS[len(self.qubits) % len(COLORS)], tm, ns, t0=self.t)
        self.qubits.append(q)
        self.refresh_list()
        self.lb.selection_clear(0, "end")
        self.lb.selection_set("end")

    def refresh_list(self):
        """Rebuild the listbox so its Q-numbers always match the numbers drawn in the 3D view."""
        keep = self.lb.curselection()
        self.lb.delete(0, "end")
        for i, q in enumerate(self.qubits):
            self.lb.insert("end", self.qlabel(i + 1, q.theta, q.phi, q.tmult, q.nscale))
        if keep and keep[0] < len(self.qubits):
            self.lb.selection_set(keep[0])

    def on_add(self):
        v = self.read_entries()
        if v:
            th, ph, pos, tm, ns = v
            if pos == (0.0, 0.0, 0.0) and self.qubits:
                pos = (2.6 * len(self.qubits), 0, 0)
            self.add_qubit(th, ph, pos, max(tm, 0.01), max(ns, 0.0))
            self.draw()

    def sel(self):
        s = self.lb.curselection()
        return s[0] if s else (len(self.qubits) - 1 if self.qubits else None)

    def on_update(self):
        i, v = self.sel(), self.read_entries()
        if i is not None and v:
            q = self.qubits[i]
            q.pos = np.array(v[2], float)
            q.tmult, q.nscale = max(v[3], 0.01), max(v[4], 0.0)
            q.set_state(v[0], v[1], self.t)
            self.refresh_list()
            self.lb.selection_set(i)
            self.draw()

    def on_remove(self):
        i = self.sel()
        if i is not None:
            self.qubits.pop(i)
            self.refresh_list()
            self.lb.selection_clear(0, "end")
            if self.qubits:
                self.lb.selection_set(min(i, len(self.qubits) - 1))
            else:
                self.readout.config(text="")
            self.draw()

    # ---------------- pair management ----------------
    def on_mode(self):
        self.running = False
        self.btn.config(text="Run")
        if self.pair_mode.get():
            self.multi_mode.set(False)
        self.reset_all()

    def on_preset(self):
        self.pair.set_psi(PAIR_PRESETS[self.preset_box.get()])
        self.pair_mode.set(True)
        self.multi_mode.set(False)
        self.reset_all()

    def on_custom(self):
        try:
            v = [float(self.pent[k].get()) for k in ("θ A°", "φ A°", "θ B°", "φ B°")]
        except ValueError:
            messagebox.showerror("Input", "Enter numeric values.")
            return
        self.pair.set_psi(np.kron(ket_bloch(v[0], v[1]), ket_bloch(v[2], v[3])))
        self.pair_mode.set(True)
        self.multi_mode.set(False)
        self.reset_all()

    # ---------------- run control ----------------
    def reset_all(self):
        self.t = 0.0
        for q in self.qubits:
            q.reset()
        self.pair.reset()
        self.multi.reset()
        self.v_ref, self.v_stable = None, True
        self.draw()

    def toggle(self):
        self.running = not self.running
        self.btn.config(text="Pause" if self.running else "Run")

    def stop_time(self):
        try:
            return max(0.0, float(self.stop_entry.get()))
        except ValueError:
            return 0.0

    def run_instant(self):
        stop = self.stop_time()
        if stop <= self.t:
            messagebox.showinfo("Run instantly", "Set 'Stop at t' larger than the current time first.")
            return
        n = max(1, int(self.P["Speed"].get()))
        self.running = False
        self.btn.config(text="Run")
        while self.t < stop - 1e-9:
            for _ in range(n):
                self.step()
                if self.t >= stop - 1e-9:
                    break
            self.record()
        self.draw()
        self.auto_verify()

    # ---------------- physics ----------------
    def params(self):
        return {k: v.get() for k, v in self.P.items()}

    def step(self):
        g = self.params()
        self.v_track(g)
        if self.multi_mode.get():
            self.multi.step(self.mparams(), DT)
        elif self.pair_mode.get():
            self.step_pair(g)
        elif self.qubits:
            self.step_single(g)
        self.t += DT

    def step_single(self, g):
        Om = np.array([g["Magnetic Bx"] + g["Electric Ex"], g["Magnetic By"] + g["Electric Ey"],
                       g["Magnetic Bz"] + g["Electric Ez"]])
        w0, T = g["Qubit freq w0"], g["Temperature T"]
        G1, Gp, Gd, sig = g["Relaxation 1/T1"], g["Pure dephasing 1/Tphi"], g["Depolarizing rate"], g["Stochastic field noise"]
        for q in self.qubits:
            s = q.nscale
            zeq = -np.tanh(w0 / (2 * max(T * q.tmult, 1e-3)))
            xy, g1, gd = s * (Gp + G1 / 2 + Gd), s * G1, s * Gd

            def f(r):               # dissipation only; the rotation is applied exactly below
                d = np.zeros(3)
                d[0] -= xy * r[0]
                d[1] -= xy * r[1]
                d[2] -= g1 * (r[2] - zeq) + gd * r[2]
                return d

            nsub = int(min(8, max(1, np.ceil(np.sqrt(np.linalg.norm(Om) * (xy + g1 + gd) / 4.0)))))
            h = DT / nsub
            half = Om * (h / 2)
            r = q.r
            for _ in range(nsub):
                r = rodrigues(r, half)
                k1 = f(r); k2 = f(r + h / 2 * k1); k3 = f(r + h / 2 * k2); k4 = f(r + h * k3)
                r = r + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
                r = rodrigues(r, half)
            if sig > 0 and s > 0:
                r = rodrigues(r, s * sig * np.sqrt(DT) * np.random.randn(3))
            q.r = r

    def pair_operators(self, g):
        Om = np.array([g["Magnetic Bx"] + g["Electric Ex"], g["Magnetic By"] + g["Electric Ey"],
                       g["Magnetic Bz"] + g["Electric Ez"]])
        OmB = Om + np.array([0.0, 0.0, g["Extra Bz on qubit B"]])
        H = sum(0.5 * (Om[i] * SA[i] + OmB[i] * SB[i]) for i in range(3))
        H = H + 0.5 * g["Coupling J (ZZ)"] * PP[2][2]
        w0, T = g["Qubit freq w0"], g["Temperature T"]
        G1, Gp, Gd = g["Relaxation 1/T1"], g["Pure dephasing 1/Tphi"], g["Depolarizing rate"]
        terms = []

        def add(c, L):
            if c > 1e-12:
                terms.append((c, L, L.conj().T @ L))

        for name, tm, sc in (("A", 1.0, g["Noise scale qubit A"]),
                             ("B", g["Temperature multiplier qubit B"], g["Noise scale qubit B"])):
            o = OPS[name]
            zeq = -np.tanh(w0 / (2 * max(T * tm, 1e-3)))
            add(sc * G1 * (1 - zeq) / 2, o["sm"])      # down rate
            add(sc * G1 * (1 + zeq) / 2, o["sp"])      # up rate
            add(sc * Gp / 2, o["z"])                   # pure dephasing
            for k in ("x", "y", "z"):
                add(sc * Gd / 4, o[k])                 # depolarizing
        add(g["Collective dephasing (shared bath)"], SA[2] + SB[2])
        return H, terms

    def step_pair(self, g):
        H, terms = self.pair_operators(g)
        rho = split_lindblad(self.pair.rho, H, terms, DT)
        sig = g["Stochastic field noise"]
        if sig > 0:
            sa, sb = g["Noise scale qubit A"], g["Noise scale qubit B"]
            U = np.kron(random_unitary(sa * sig * np.sqrt(DT) * np.random.randn(3)),
                        random_unitary(sb * sig * np.sqrt(DT) * np.random.randn(3)))
            rho = U @ rho @ U.conj().T
        self.pair.rho = rho

    def record(self):
        if self.multi_mode.get():
            self.multi.record(self.t)
        elif self.pair_mode.get():
            self.pair.record(self.t)
        else:
            for q in self.qubits:
                q.hist.append((self.t, *q.r))
                q.trail.append(q.r.copy())
                if len(q.trail) > 400:
                    q.trail.pop(0)

    def tick(self):
        try:
            if self.running:
                stop = self.stop_time()
                hit = False
                if stop and self.t >= stop - 1e-9:      # already at/after the stop time: do not step further
                    self.running = False
                    self.btn.config(text="Run")
                else:
                    for _ in range(max(1, int(self.P["Speed"].get()))):
                        self.step()
                        if stop and self.t >= stop - 1e-9:
                            self.running = False
                            self.btn.config(text="Run")
                            hit = True
                            break
                    self.record()
                    self.draw()
                    if hit:
                        self.auto_verify()
        except Exception as e:                           # one bad frame must never kill the run loop
            self.running = False
            self.btn.config(text="Run")
            messagebox.showerror("Simulation error", f"The run was paused because of an error:\n{e}")
        finally:
            self.root.after(40, self.tick)

    # ---------------- drawing ----------------
    @staticmethod
    def angles(r):
        n = np.linalg.norm(r)
        th = np.degrees(np.arccos(np.clip(r[2] / n, -1, 1))) if n > 1e-9 else 0.0
        ph = np.degrees(np.arctan2(r[1], r[0])) % 360
        return th, ph, n

    @staticmethod
    def draw_sphere(ax, p, lw, label):
        a = np.linspace(0, 2 * np.pi, 60)
        c0, s0, z0 = np.cos(a), np.sin(a), np.zeros_like(a)
        for xs, ys, zs in [(c0, s0, z0), (c0, z0, s0), (z0, c0, s0)]:
            ax.plot(p[0] + xs, p[1] + ys, p[2] + zs, color="gray", alpha=0.4, lw=lw)
        for v, col in [((1, 0, 0), "#e63946"), ((0, 1, 0), "#2a9d8f"), ((0, 0, 1), "#3a86ff")]:
            ax.plot(*[[p[k] - 1.15 * v[k], p[k] + 1.15 * v[k]] for k in range(3)], color=col, alpha=0.3, lw=0.8)
        ax.text(p[0], p[1], p[2] + 1.3, f"{label}|0>", fontsize=8, ha="center")
        ax.text(p[0], p[1], p[2] - 1.35, "|1>", fontsize=8, ha="center")

    @staticmethod
    def draw_vector(ax, p, r, trail, color):
        if len(trail):
            tr = np.array(trail) + p
            ax.plot(tr[:, 0], tr[:, 1], tr[:, 2], color=color, alpha=0.6, lw=1)
        ax.quiver(p[0], p[1], p[2], *r, color=color, linewidth=2.5, arrow_length_ratio=0.15)
        ax.scatter(*(p + r), color=color, s=25)

    def draw(self):
        if self.multi_mode.get():
            self.draw_multi()
        elif self.pair_mode.get():
            self.draw_pair()
        else:
            self.draw_single()
        self.tlabel.config(text=f"t = {self.t:.2f} µs")
        self.canvas.draw_idle()

    def draw_single(self):
        ax = self.ax
        elev, azim = ax.elev, ax.azim
        ax.clear()
        ax.view_init(elev, azim)
        i_sel = self.sel()
        for i, q in enumerate(self.qubits):
            self.draw_sphere(ax, q.pos, 1.4 if i == i_sel else 0.6, f"Q{i+1}")
            self.draw_vector(ax, q.pos, q.r, q.trail, q.color)
        if self.qubits:
            P = np.array([q.pos for q in self.qubits])
            ctr, half = (P.max(0) + P.min(0)) / 2, max((P.max(0) - P.min(0)).max() / 2, 0) + 1.4
        else:
            ctr, half = np.zeros(3), 1.4
        ax.set_xlim(ctr[0] - half, ctr[0] + half)
        ax.set_ylim(ctr[1] - half, ctr[1] + half)
        ax.set_zlim(ctr[2] - half, ctr[2] + half)
        ax.set_box_aspect((1, 1, 1), zoom=1.3 * self.zoom)
        ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")

        ax2 = self.ax2
        ax2.clear()
        if i_sel is not None and self.qubits:
            q = self.qubits[i_sel]
            h = np.array(q.hist[-800:])
            ax2.plot(h[:, 0], h[:, 1], label="x", color="#e63946")
            ax2.plot(h[:, 0], h[:, 2], label="y", color="#2a9d8f")
            ax2.plot(h[:, 0], h[:, 3], label="z", color="#3a86ff")
            ax2.plot(h[:, 0], np.linalg.norm(h[:, 1:], axis=1), label="|r|", color="k", ls="--")
            ax2.set_ylim(-1.1, 1.1)
            ax2.set_xlabel("time [µs]"); ax2.set_ylabel("Bloch components [dimensionless]")
            ax2.set_title(f"Recorded evolution of Q{i_sel+1}", fontsize=9)
            ax2.legend(loc="upper right", fontsize=7, ncol=4)
            ax2.grid(alpha=0.3)
            th, ph, n = self.angles(q.r)
            fid = (1 + np.dot(q.r, q.r0)) / 2
            self.readout.config(text=f"x={q.r[0]:+.3f} y={q.r[1]:+.3f} z={q.r[2]:+.3f}  [Bloch, dimensionless]\n"
                                     f"theta={th:6.2f}°  phi={ph:6.2f}°\n"
                                     f"|r|={n:.3f} [-]  purity={(1+n*n)/2:.3f} [-]\n"
                                     f"fidelity to initial={fid:.3f} [-]")

    def draw_pair(self):
        ax = self.ax
        elev, azim = ax.elev, ax.azim
        ax.clear()
        ax.view_init(elev, azim)
        m = self.pair.m
        self.draw_sphere(ax, POS_A, 1.0, "A")
        self.draw_sphere(ax, POS_B, 1.0, "B")
        self.draw_vector(ax, POS_A, m["rA"], self.pair.trailA, COLORS[0])
        self.draw_vector(ax, POS_B, m["rB"], self.pair.trailB, COLORS[2])
        C = m["concurrence"]
        col = matplotlib.colormaps["plasma"](min(max(C, 0.0), 1.0) * 0.85)
        ax.plot([POS_A[0] + 1, POS_B[0] - 1], [0, 0], [0, 0], color=col, lw=1 + 9 * C, alpha=0.5 + 0.5 * C)
        ax.text(0, 0, 0.35, f"C = {C:.2f}", fontsize=10, ha="center", color="k")
        ax.set_xlim(-3.1, 3.1); ax.set_ylim(-1.4, 1.4); ax.set_zlim(-1.4, 1.4)
        ax.set_box_aspect((6.2, 2.8, 2.8), zoom=1.3 * self.zoom)
        ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")

        ax2 = self.ax2
        ax2.clear()
        H = self.pair.hist[-800:]
        t = [h[0] for h in H]
        series = [("concurrence", lambda m: m["concurrence"], "#8338ec", "-", 2.2),
                  ("global purity", lambda m: m["purity"], "k", "--", 1.3),
                  ("|r_A|", lambda m: m["nA"], COLORS[0], "-", 1),
                  ("|r_B|", lambda m: m["nB"], COLORS[2], "-", 1),
                  ("<ZZ>", lambda m: m["corr"][2][2], "#f4a261", "-", 1),
                  ("<XX>", lambda m: m["corr"][0][0], "#2a9d8f", "-", 1),
                  ("<YY>", lambda m: m["corr"][1][1], "#06d6a0", "-", 1)]
        for name, fn, color, ls, lw in series:
            ax2.plot(t, [fn(h[1]) for h in H], label=name, color=color, ls=ls, lw=lw)
        ax2.set_ylim(-1.1, 1.1)
        ax2.set_xlabel("time [µs]"); ax2.set_ylabel("value [dimensionless]")
        ax2.set_title("Entangled pair: entanglement, purity and correlations", fontsize=9)
        ax2.legend(loc="upper right", fontsize=7, ncol=4)
        ax2.grid(alpha=0.3)
        self.readout.config(text=(f"concurrence   ={m['concurrence']:.3f} [-]\n"
                                  f"negativity    ={m['negativity']:.3f} [-]\n"
                                  f"log-negativity={np.log2(1 + 2 * m['negativity']):.3f} [ebit]\n"
                                  f"global purity ={m['purity']:.3f} [-]\n"
                                  f"S_A           ={m['entropyA']:.3f} [bit] (mixedness of A; = entanglement entropy only if the pair is pure)\n"
                                  f"|r_A|={m['nA']:.3f}  |r_B|={m['nB']:.3f}\n"
                                  f"<XX>={m['corr'][0][0]:+.3f} <YY>={m['corr'][1][1]:+.3f}\n"
                                  f"<ZZ>={m['corr'][2][2]:+.3f}\n"
                                  f"CHSH S_max    ={verifier.chsh_from_corr(m['corr']):.3f} [-]  (>2 violates Bell, max 2.828)\n"
                                  f"fidelity to initial={m['fidelity']:.3f} [-]   (all correlations dimensionless)"))

    # =================================================================
    #  MULTIPARTITE MODULE  (Multi tab)
    # =================================================================
    def build_multi_tab(self, tm):
        ttk.Checkbutton(tm, text="Multipartite mode (3-6 qubits, density matrix)",
                        variable=self.multi_mode, command=self.on_multi_mode).pack(anchor="w")
        r1 = ttk.Frame(tm)
        r1.pack(fill="x", pady=2)
        ttk.Label(r1, text="N qubits [count]").pack(side="left")
        self.m_n = ttk.Spinbox(r1, from_=mp.MIN_N, to=mp.MAX_N, width=4, state="readonly")
        self.m_n.set("3")
        self.m_n.pack(side="left", padx=4)
        ttk.Label(r1, text="angle a [°]").pack(side="left", padx=(8, 0))
        self.m_alpha = ttk.Entry(r1, width=6)
        self.m_alpha.insert(0, "30")
        self.m_alpha.pack(side="left", padx=4)
        ttk.Label(tm, text="Initial state").pack(anchor="w")
        self.m_state = ttk.Combobox(tm, state="readonly", values=mp.STATE_NAMES, width=34)
        self.m_state.current(0)
        self.m_state.pack(fill="x")
        ttk.Label(tm, text="Coupling topology (where J acts)").pack(anchor="w")
        self.m_topo = ttk.Combobox(tm, state="readonly", values=mp.TOPOLOGIES, width=34)
        self.m_topo.current(0)
        self.m_topo.pack(fill="x")
        ttk.Button(tm, text="Apply state / N / topology (resets time)", command=self.on_multi_apply).pack(fill="x", pady=3)

        ttk.Label(tm, text="Test cases (values with units, expected results)", font=("TkDefaultFont", 9, "bold")).pack(anchor="w", pady=(4, 0))
        self.m_case = ttk.Combobox(tm, state="readonly", width=34,
                                   values=[f"{c['id']}  {c['name']}" for c in mp.TEST_CASES])
        self.m_case.current(0)
        self.m_case.pack(fill="x")
        ttk.Button(tm, text="Load selected test case", command=self.on_load_case).pack(fill="x", pady=1)
        ttk.Button(tm, text="Test table (all values + expected)…", command=self.open_test_table).pack(fill="x", pady=1)
        ttk.Button(tm, text="Run ALL tests → CSV files", command=self.run_all_tests).pack(fill="x", pady=1)
        ttk.Button(tm, text="Parameter sweep (scan any value)…", command=self.open_sweep).pack(fill="x", pady=1)
        ttk.Button(tm, text="Units reference…", command=self.open_units).pack(fill="x", pady=1)

        ttk.Label(tm, text="Values (unit in brackets)", font=("TkDefaultFont", 9, "bold")).pack(anchor="w", pady=(6, 0))
        for key, label, unit, lo, hi, d, res in mp.PARAMS:
            v = tk.DoubleVar(value=d)
            self.MP[key] = v
            sc = tk.Scale(tm, from_=lo, to=hi, resolution=res, orient="horizontal", variable=v, length=250,
                          label=f"{label}  [{mp.disp_unit(unit)}]")
            sc.pack(fill="x")
            if key == "sp_idx":
                self.sp_scale = sc
        ttk.Button(tm, text="Reset all Multi values to defaults", command=self.reset_mparams).pack(fill="x", pady=3)
        ttk.Button(tm, text="Save this setup (JSON)…", command=self.save_setup).pack(fill="x", pady=1)
        ttk.Button(tm, text="Load a saved setup (JSON)…", command=self.load_setup).pack(fill="x", pady=1)

        self.m_read = tk.Label(tm, text="", justify="left", font=("Consolas", 8), anchor="w")
        self.m_read.pack(fill="x", pady=4)
        ttk.Label(tm, text="Every bipartition cut (negativity, log-negativity in ebit)").pack(anchor="w")
        fr = ttk.Frame(tm)
        fr.pack(fill="x")
        self.m_tree = ttk.Treeview(fr, columns=("cut", "neg", "en"), show="headings", height=6)
        for c, h, w in (("cut", "cut", 90), ("neg", "negativity", 80), ("en", "E_N [ebit]", 80)):
            self.m_tree.heading(c, text=h)
            self.m_tree.column(c, width=w, anchor="center")
        sb = ttk.Scrollbar(fr, orient="vertical", command=self.m_tree.yview)
        self.m_tree.configure(yscrollcommand=sb.set)
        self.m_tree.pack(side="left", fill="x", expand=True)
        sb.pack(side="right", fill="y")
        self.rebuild_tree()

    def mparams(self):
        return {k: v.get() for k, v in self.MP.items()}

    def reset_mparams(self):
        for k, v in self.MP.items():
            v.set(mp.DEFAULTS[k])

    def save_setup(self):
        path = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON", "*.json")])
        if not path:
            return
        try:
            alpha = float(self.m_alpha.get() or 30)
        except ValueError:
            messagebox.showerror("Save setup", "The angle a must be numeric.")
            return
        data = {"N": int(self.m_n.get()), "state": self.m_state.get(), "topology": self.m_topo.get(),
                "alpha_deg": alpha, "run_to_t_us": self.stop_time(),
                "values": self.mparams(), "units": {k: mp.UNITS[k] for k in self.MP}}
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False)

    def load_setup(self):
        path = filedialog.askopenfilename(filetypes=[("JSON", "*.json")])
        if not path:
            return
        try:
            with open(path, encoding="utf-8") as fh:
                d = json.load(fh)
            case = {"N": int(d["N"]), "state": d["state"], "topology": d["topology"], "alpha": float(d["alpha_deg"]),
                    "t_stop": float(d["run_to_t_us"]), "params": {k: float(v) for k, v in d["values"].items() if k in self.MP}}
            if not (mp.MIN_N <= case["N"] <= mp.MAX_N):
                raise ValueError(f"N must be {mp.MIN_N}-{mp.MAX_N}")
            if case["state"] not in mp.STATE_NAMES:
                raise ValueError(f"unknown state '{case['state']}'")
            if case["topology"] not in mp.TOPOLOGIES:
                raise ValueError(f"unknown topology '{case['topology']}'")
        except (OSError, KeyError, ValueError, TypeError, AttributeError) as e:
            messagebox.showerror("Load setup", f"Not a valid QubitLab setup file: {e}")
            return
        self.load_case(case)

    def rebuild_tree(self):
        self.m_tree.delete(*self.m_tree.get_children())
        for i, (_s, lab) in enumerate(mp.bipartitions(self.multi.N)):
            self.m_tree.insert("", "end", iid=f"cut{i}", values=(lab, "", ""))

    def on_multi_mode(self):
        self.running = False
        self.btn.config(text="Run")
        if self.multi_mode.get():
            self.pair_mode.set(False)
        self.reset_all()

    def on_multi_apply(self):
        try:
            N = int(self.m_n.get())
            alpha = float(self.m_alpha.get())
        except ValueError:
            messagebox.showerror("Input", "N must be 3-6 and the angle a must be numeric.")
            return
        try:
            self.multi.configure(N, self.m_state.get(), alpha, self.m_topo.get())
        except ValueError as e:
            messagebox.showerror("Input", str(e))
            return
        self.sp_scale.config(to=N)                      # the special-qubit index cannot exceed N
        if self.MP["sp_idx"].get() > N:
            self.MP["sp_idx"].set(0)
        self.rebuild_tree()
        self.multi_mode.set(True)
        self.pair_mode.set(False)
        self.running = False
        self.btn.config(text="Run")
        self.reset_all()

    def on_load_case(self):
        i = self.m_case.current()
        self.load_case(mp.TEST_CASES[max(i, 0)])

    def load_case(self, c):
        self.m_n.set(str(c["N"]))
        self.m_state.set(c["state"])
        self.m_topo.set(c.get("topology", "chain"))
        self.m_alpha.delete(0, "end")
        self.m_alpha.insert(0, f"{c.get('alpha', 30.0):g}")
        self.reset_mparams()
        for k, v in c.get("params", {}).items():
            self.MP[k].set(v)
        self.stop_entry.delete(0, "end")
        self.stop_entry.insert(0, f"{c['t_stop']:g}")
        self.on_multi_apply()

    # ---------------- drawing ----------------
    def multi_positions(self):
        N = self.multi.N
        if self.multi.topology == "chain":
            return np.array([[(k - (N - 1) / 2) * 2.8, 0.0, 0.0] for k in range(N)])
        R = 2.8 / (2 * np.sin(np.pi / N))
        a = 2 * np.pi * np.arange(N) / N + np.pi / 2
        return np.array([[R * np.cos(x), R * np.sin(x), 0.0] for x in a])

    def draw_multi(self):
        ax = self.ax
        elev, azim = ax.elev, ax.azim
        ax.clear()
        ax.view_init(elev, azim)
        S = self.multi
        m, N = S.m, S.N
        P = self.multi_positions()
        cmap = matplotlib.colormaps["plasma"]
        for i in range(N):
            for j in range(i + 1, N):
                C = m["C"][i, j]
                if C > 0.02:
                    ax.plot([P[i][0], P[j][0]], [P[i][1], P[j][1]], [0, 0], color=cmap(min(C, 1.0) * 0.85),
                            lw=1 + 8 * C, alpha=0.4 + 0.5 * C)
        for k in range(N):
            self.draw_sphere(ax, P[k], 0.9, f"Q{k + 1}")
            self.draw_vector(ax, P[k], m["r"][k], S.trails[k], COLORS[k % len(COLORS)])
        half = max(float(np.abs(P).max()), 0.0) + 1.4
        ax.set_xlim(-half, half); ax.set_ylim(-half, half); ax.set_zlim(-half, half)
        ax.set_box_aspect((1, 1, 1), zoom=1.3 * self.zoom)
        ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
        ax.text2D(0.02, 0.97, f"{S.state_name}, N={N}, {S.topology}:  {m['status']}", transform=ax.transAxes, fontsize=8, va="top")
        ax.text2D(0.02, 0.92, "link width/colour = pair concurrence", transform=ax.transAxes, fontsize=7, color="#555", va="top")

        ax2 = self.ax2
        ax2.clear()
        H = S.hist[-800:]
        t = [h[0] for h in H]
        norm = 2.0 ** (N - 1)
        series = [("min-cut E_N [ebit]", lambda x: x["minE"], "#8338ec", "-", 2.2),
                  ("purity", lambda x: x["purity"], "k", "--", 1.3),
                  ("fidelity F", lambda x: x["fidelity"], "#3a86ff", "-", 1.2),
                  ("mean |r|", lambda x: x["mean_r"], "#2a9d8f", "-", 1),
                  ("mean pair conc.", lambda x: x["mean_C"], "#ff006e", "-", 1),
                  (f"Mermin M/2^{N - 1}", lambda x: x["mermin"] / norm, "#f4a261", "-", 1.2)]
        for name, fn, color, ls, lw in series:
            ax2.plot(t, [fn(h[1]) for h in H], label=name, color=color, ls=ls, lw=lw)
        ax2.axhline(S.fbi, color="#3a86ff", ls=":", lw=1, label="F_bi (GME if F above)")
        ax2.axhline(mp.mermin_bound(N) / norm, color="#f4a261", ls=":", lw=1, label="Mermin local bound")
        ax2.set_ylim(-1.1, 1.1)
        ax2.set_xlabel("time [µs]"); ax2.set_ylabel("value (E_N in ebit)")
        ax2.set_title("Multipartite entanglement: cuts, purity, witness and Mermin", fontsize=9)
        ax2.legend(loc="upper right", fontsize=6, ncol=4)
        ax2.grid(alpha=0.3)

        g = self.mparams()
        Om = mp.GAMMA_E * np.array([g["Bx"], g["By"], g["Bz"]]) + mp.KAPPA_E * np.array([g["Ex"], g["Ey"], g["Ez"]])
        om = float(np.linalg.norm(Om))
        T1 = f"{1 / g['G1']:.2f} µs" if g["G1"] > 0 else "inf"
        Tp = f"{1 / g['Gphi']:.2f} µs" if g["Gphi"] > 0 else "inf"
        self.m_read.config(text=(
            f"t = {self.t:.2f} µs   N={N}\n"
            f"purity        = {m['purity']:.3f}\n"
            f"fidelity F    = {m['fidelity']:.3f}  (F_bi={m['fbi']:.3f})\n"
            f"witness <W>   = {m['witness']:+.3f}  (<0 => GME)\n"
            f"min-cut E_N   = {m['minE']:.3f} ebit (cut {m['minE_cut']})\n"
            f"mean-cut E_N  = {m['meanE']:.3f} ebit\n"
            f"mean pair C   = {m['mean_C']:.3f}\n"
            f"Mermin M      = {m['mermin']:+.3f} (local bound {m['mermin_bound']:.0f})\n"
            f"mean |r|      = {m['mean_r']:.3f}   mean S = {m['mean_S']:.3f} bit\n"
            f"|Omega| = {om:.3f} rad/µs = {om / (2 * np.pi):.3f} MHz\n"
            f"2π·J = {2 * np.pi * g['J']:+.3f} rad/µs   T1 = {T1}   Tφ = {Tp}\n"
            f"{m['status']}"))
        for i, (lab, neg, en) in enumerate(m["cuts"]):
            iid = f"cut{i}"
            if self.m_tree.exists(iid):
                self.m_tree.item(iid, values=(lab, f"{neg:.4f}", f"{en:.4f}"))

    # ---------------- settings text for the exported CSV ----------------
    def multi_settings_text(self):
        S = self.multi
        lines = [f"{APP_NAME} settings", "mode: multipartite", f"N: {S.N}", f"state: {S.state_name}",
                 f"alpha_deg (generalised GHZ only): {S.alpha}", f"topology: {S.topology}",
                 f"dt: {DT} us", f"final t: {self.t:.4f} us", f"F_bi (biseparable bound): {S.fbi:.5f}",
                 f"gamma_e: {mp.GAMMA_E} rad/us per uT", f"kappa_E (assumed): {mp.KAPPA_E} rad/us per MV/m"]
        for key, label, unit, *_ in mp.PARAMS:
            lines.append(f"{key} ({label}) [{unit}]: {self.MP[key].get()}")
        return "\n".join(lines)

    # ---------------- test table window ----------------
    def open_test_table(self):
        if getattr(self, "tt_win", None) is not None and self.tt_win.winfo_exists():
            self.tt_win.lift()
            return
        win = tk.Toplevel(self.root)
        self.tt_win = win
        win.title("Multipartite test table - values, units and expected results")
        win.geometry("1300x600")
        cols = ("id", "name", "N", "state", "topo", "tstop", "cond")
        heads = ("ID", "Test", "N [qubits]", "Initial state", "Topology", "Run to t [µs]", "Non-zero values (with units)")
        widths = (45, 290, 70, 190, 80, 90, 520)
        tree = ttk.Treeview(win, columns=cols, show="headings", height=15)
        for c, h, w in zip(cols, heads, widths):
            tree.heading(c, text=h)
            tree.column(c, width=w, anchor="w")
        for c in mp.TEST_CASES:
            tree.insert("", "end", iid=c["id"], values=(c["id"], c["name"], c["N"], c["state"], c.get("topology", "chain"),
                                                        f"{c['t_stop']:g}", mp.conditions_text(c)))
        tree.pack(fill="x", padx=6, pady=6)
        note = ("Everything not listed is at its default: fields = 0 µT / 0 MV/m, J = 0 MHz, all rates = 0 µs⁻¹, "
                "σ = 0 rad/√µs, f0 = 10 GHz, T = 20 mK, spacing = 100 nm, gradient = 0 µT/nm.")
        ttk.Label(win, text=note, foreground="#555").pack(anchor="w", padx=8)
        detail = tk.Text(win, height=9, wrap="word", font=("Consolas", 10))
        detail.pack(fill="both", expand=True, padx=6, pady=6)

        def show(_e=None):
            sel = tree.selection()
            if not sel:
                return
            c = next(x for x in mp.TEST_CASES if x["id"] == sel[0])
            detail.config(state="normal")
            detail.delete("1.0", "end")
            detail.insert("end", f"{c['id']}  {c['name']}\n\nPurpose : {c['purpose']}\n\n"
                                 f"Values  : N = {c['N']} qubits, {c['state']}, topology {c.get('topology', 'chain')}, "
                                 f"run to t = {c['t_stop']:g} µs\n          {mp.conditions_text(c)}\n\n"
                                 f"Expect  : {c['expect']}")
            detail.config(state="disabled")

        tree.bind("<<TreeviewSelect>>", show)
        tree.selection_set(mp.TEST_CASES[0]["id"])
        show()
        bar = ttk.Frame(win)
        bar.pack(fill="x", padx=6, pady=(0, 6))

        def load():
            sel = tree.selection()
            if sel:
                self.load_case(next(x for x in mp.TEST_CASES if x["id"] == sel[0]))
                self.root.lift()

        ttk.Button(bar, text="Load selected into the app (then press Run, or Run instantly)", command=load).pack(side="left")
        ttk.Button(bar, text="Run ALL tests → CSV files", command=self.run_all_tests).pack(side="left", padx=8)

    # ---------------- run every test case and save CSVs ----------------
    def run_all_tests(self):
        if self._busy:
            return
        path = self.ask_csv()
        if not path:
            return
        self._busy = True
        base = os.path.splitext(path)[0]
        win = tk.Toplevel(self.root)
        win.title("Running all tests")
        lab = ttk.Label(win, text="starting…", padding=20)
        lab.pack()
        win.update()
        asc = {"uT": "uT", "MV/m": "MV_per_m", "GHz": "GHz", "mK": "mK", "uT/nm": "uT_per_nm", "nm": "nm", "MHz": "MHz",
               "1/us": "per_us", "rad/sqrt(us)": "rad_per_sqrt_us", "qubit #": "index", "x": "mult"}
        head = (["test_id", "name", "N_qubits", "state", "topology", "angle_a_deg", "run_to_t_us"]
                + [f"{k}_{asc[u]}" for k, _l, u, *_r in mp.PARAMS]
                + ["final_purity", "final_fidelity", "F_biseparable_bound", "final_min_cut_log_negativity_ebit",
                   "peak_min_cut_log_negativity_ebit", "t_of_peak_us", "t_min_cut_below_0.01_us", "min_fidelity",
                   "final_mean_pair_concurrence", "final_mermin_M", "mermin_local_bound", "final_mean_bloch_length",
                   "status", "expected_reference"])
        rows = []
        try:
            for c in mp.TEST_CASES:
                lab.config(text=f"Running {c['id']}  {c['name']}   (N={c['N']}, to {c['t_stop']:g} µs)")
                win.update()
                s = mp.run_case(c)
                with open(f"{base}_{c['id']}.csv", "w", newline="") as fh:
                    w = csv.writer(fh)
                    w.writerow(mp.csv_header(s.N))
                    for t, m in s.hist:
                        w.writerow(mp.csv_row(t, m))
                m = s.m
                T = [h[0] for h in s.hist]
                E = [h[1]["minE"] for h in s.hist]
                F = [h[1]["fidelity"] for h in s.hist]
                ip = int(np.argmax(E))
                dead = next((f"{t:.2f}" for t, e in zip(T, E) if e < 0.01 and t >= T[ip]), "")
                g = dict(mp.DEFAULTS)
                g.update(c.get("params", {}))
                rows.append([c["id"], c["name"], c["N"], c["state"], c.get("topology", "chain"),
                             c.get("alpha", "") if c["state"].startswith("Generalised") else "", c["t_stop"]]
                            + [g[k] for k, *_r in mp.PARAMS]
                            + [f"{m['purity']:.5f}", f"{m['fidelity']:.5f}", f"{m['fbi']:.5f}", f"{m['minE']:.5f}",
                               f"{E[ip]:.5f}", f"{T[ip]:.2f}", dead, f"{min(F):.5f}", f"{m['mean_C']:.5f}",
                               f"{m['mermin']:.5f}", f"{m['mermin_bound']:.0f}", f"{m['mean_r']:.5f}", m["status"], c["expect"]])
            with open(path, "w", newline="", encoding="utf-8-sig") as fh:
                w = csv.writer(fh)
                w.writerow(head)
                w.writerows(rows)
        finally:
            win.destroy()
            self._busy = False
        messagebox.showinfo("Run all tests", f"Summary: {path}\nPer-test time series: {os.path.basename(base)}_T01.csv … _T{len(mp.TEST_CASES):02d}.csv")

    # ---------------- parameter sweep window ----------------
    def open_sweep(self):
        if getattr(self, "sw_win", None) is not None and self.sw_win.winfo_exists():
            self.sw_win.lift()
            return
        win = tk.Toplevel(self.root)
        self.sw_win = win
        win.title("Parameter sweep - one run per value, summary plotted with units")
        win.geometry("900x640")
        keys = [k for k, *_ in mp.PARAMS]
        names = [f"{lab}  [{mp.disp_unit(u)}]" for _k, lab, u, *_r in mp.PARAMS]
        bar = ttk.Frame(win)
        bar.pack(fill="x", padx=6, pady=4)
        sw = self.sw = {"keys": keys, "names": names}
        ttk.Label(bar, text="Sweep value").grid(row=0, column=0, sticky="e")
        sw["param"] = ttk.Combobox(bar, state="readonly", values=names, width=48)
        sw["param"].current(keys.index("Gphi"))
        sw["param"].grid(row=0, column=1, columnspan=5, sticky="w", padx=4)
        ttk.Label(bar, text="from").grid(row=1, column=0, sticky="e")
        sw["lo"] = ttk.Entry(bar, width=8); sw["lo"].insert(0, "0"); sw["lo"].grid(row=1, column=1)
        ttk.Label(bar, text="to").grid(row=1, column=2, sticky="e")
        sw["hi"] = ttk.Entry(bar, width=8); sw["hi"].insert(0, "1"); sw["hi"].grid(row=1, column=3)
        ttk.Label(bar, text="points [count]").grid(row=1, column=4, sticky="e")
        sw["n"] = ttk.Entry(bar, width=6); sw["n"].insert(0, "11"); sw["n"].grid(row=1, column=5)
        ttk.Label(bar, text="run each to t [µs]").grid(row=2, column=0, sticky="e")
        sw["t"] = ttk.Entry(bar, width=8); sw["t"].insert(0, "4"); sw["t"].grid(row=2, column=1)
        ttk.Label(bar, text="plot").grid(row=2, column=2, sticky="e")
        sw["meas"] = ttk.Combobox(bar, state="readonly", values=[m for m, _ in mp.SWEEP_MEASURES], width=36)
        sw["meas"].current(0)
        sw["meas"].grid(row=2, column=3, columnspan=3, sticky="w", padx=4)
        ttk.Button(bar, text="Run sweep", command=self.do_sweep).grid(row=3, column=1, pady=4)
        ttk.Button(bar, text="Save sweep CSV", command=self.save_sweep).grid(row=3, column=3, pady=4)
        sw["info"] = ttk.Label(bar, text="Uses the N / state / topology / values currently set in the Multi tab.")
        sw["info"].grid(row=4, column=0, columnspan=6, sticky="w")
        sw["fig"] = Figure(figsize=(8, 4.8), dpi=100)
        sw["ax"] = sw["fig"].add_subplot(111)
        sw["canvas"] = FigureCanvasTkAgg(sw["fig"], master=win)
        sw["canvas"].get_tk_widget().pack(fill="both", expand=True)
        sw["rows"] = []

    def do_sweep(self):
        if self._busy:
            return
        sw = self.sw
        try:
            lo, hi, n, t_stop = float(sw["lo"].get()), float(sw["hi"].get()), int(sw["n"].get()), float(sw["t"].get())
        except ValueError:
            messagebox.showerror("Sweep", "from / to / points / t must be numbers.")
            return
        if not (2 <= n <= 41) or t_stop <= 0:
            messagebox.showerror("Sweep", "points must be 2-41 and t > 0.")
            return
        key = sw["keys"][max(sw["param"].current(), 0)]
        unit = mp.disp_unit(mp.UNITS[key])
        S = self.multi
        vals = np.linspace(lo, hi, n)

        def prog(i, tot):
            sw["info"].config(text=f"running {i}/{tot} …")
            self.root.update()

        self._busy = True
        try:
            rows = mp.sweep(S.N, S.state_name, S.topology, S.alpha, self.mparams(), key, vals, t_stop, progress=prog)
        finally:
            self._busy = False
        sw["rows"], sw["key"], sw["t_stop"] = rows, key, t_stop
        field = dict(mp.SWEEP_MEASURES)[sw["meas"].get()]
        ax = sw["ax"]
        ax.clear()
        ax.plot([r["value"] for r in rows], [r[field] for r in rows], "o-", color="#8338ec")
        label = next(l for k, l, *_ in mp.PARAMS if k == key)
        ax.set_xlabel(f"{label} [{unit}]")
        ax.set_ylabel(sw["meas"].get().replace("[us]", "[µs]"))
        ax.set_title(f"{S.state_name}, N={S.N}, {S.topology}, each run to t = {t_stop:g} µs", fontsize=10)
        ax.grid(alpha=0.3)
        sw["canvas"].draw_idle()
        sw["info"].config(text=f"done: {n} runs of {t_stop:g} µs. (NaN time = never fell below 0.01 within the run)")

    def save_sweep(self):
        sw = self.sw
        if not sw.get("rows"):
            messagebox.showinfo("Sweep", "Run a sweep first.")
            return
        path = self.ask_csv()
        if not path:
            return
        asc = {"uT": "uT", "MV/m": "MV_per_m", "GHz": "GHz", "mK": "mK", "uT/nm": "uT_per_nm", "nm": "nm", "MHz": "MHz",
               "1/us": "per_us", "rad/sqrt(us)": "rad_per_sqrt_us", "qubit #": "index", "x": "mult"}
        key = sw["key"]
        with open(path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow([f"{key}_{asc[mp.UNITS[key]]}", "final_min_cut_log_negativity_ebit", "final_fidelity", "final_purity",
                        "final_mermin_over_2^(N-1)", "peak_min_cut_log_negativity_ebit", "t_min_cut_below_0.01_us"])
            for r in sw["rows"]:
                w.writerow([f"{r['value']:.6g}", f"{r['final_minE']:.5f}", f"{r['final_F']:.5f}", f"{r['final_purity']:.5f}",
                            f"{r['final_mermin_norm']:.5f}", f"{r['peak_minE']:.5f}", f"{r['t_dead']:.3f}"])

    # ---------------- units window ----------------
    def open_units(self):
        if getattr(self, "un_win", None) is not None and self.un_win.winfo_exists():
            self.un_win.lift()
            return
        win = tk.Toplevel(self.root)
        self.un_win = win
        win.title("Units reference - Multi tab")
        win.geometry("980x640")
        txt = tk.Text(win, wrap="word", font=("Consolas", 10), padx=8, pady=8)
        sb = ttk.Scrollbar(win, orient="vertical", command=txt.yview)
        txt.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        txt.pack(fill="both", expand=True)
        txt.insert("end", UNITS_TEXT)
        txt.config(state="disabled")

    # =================================================================
    #  VERIFIER MODULE  (Verify tab)
    # =================================================================
    def build_verify_tab(self, tv):
        ttk.Label(tv, text="Verifier", font=("TkDefaultFont", 10, "bold")).pack(anchor="w")
        ttk.Label(tv, wraplength=260, justify="left", foreground="#555",
                  text="Re-solves the same physics EXACTLY (matrix exponential) and compares it with what the app "
                       "computed. The exact solver is itself checked against textbook formulas.").pack(anchor="w", pady=(0, 4))
        self.v_auto = tk.BooleanVar(value=True)
        ttk.Checkbutton(tv, text="Auto-check every run when it reaches its stop time", variable=self.v_auto).pack(anchor="w")
        ttk.Button(tv, text="Verify the current run now", command=self.verify_live).pack(fill="x", pady=2)
        self.v_big = tk.BooleanVar(value=True)
        ttk.Button(tv, text="Verify EVERYTHING (single, pair, all 17 tests)", command=self.verify_everything).pack(fill="x", pady=2)
        ttk.Checkbutton(tv, text="include N = 5, 6 tests (slower)", variable=self.v_big).pack(anchor="w")
        self.v_status = tk.Label(tv, text="no checks run yet", font=("TkDefaultFont", 10, "bold"), fg="#555",
                                 wraplength=270, justify="left", anchor="w")
        self.v_status.pack(fill="x", pady=4)
        self.v_fail_only = tk.BooleanVar(value=False)
        ttk.Checkbutton(tv, text="show failures / skips only", variable=self.v_fail_only, command=self.v_refresh).pack(anchor="w")
        fr = ttk.Frame(tv)
        fr.pack(fill="x")
        self.v_tree = ttk.Treeview(fr, columns=("res", "sec", "chk"), show="headings", height=11)
        for c, h, w in (("res", "result", 48), ("sec", "section", 78), ("chk", "check", 190)):
            self.v_tree.heading(c, text=h)
            self.v_tree.column(c, width=w, anchor="w")
        self.v_tree.tag_configure("PASS", foreground="#117733")
        self.v_tree.tag_configure("FAIL", foreground="#cc0000", background="#ffe5e5")
        self.v_tree.tag_configure("SKIP", foreground="#777777")
        sb = ttk.Scrollbar(fr, orient="vertical", command=self.v_tree.yview)
        self.v_tree.configure(yscrollcommand=sb.set)
        self.v_tree.pack(side="left", fill="x", expand=True)
        sb.pack(side="right", fill="y")
        self.v_tree.bind("<<TreeviewSelect>>", self.v_show_detail)
        self.v_detail = tk.Label(tv, text="", font=("Consolas", 8), justify="left", anchor="w", wraplength=270)
        self.v_detail.pack(fill="x", pady=3)
        ttk.Button(tv, text="Open full results table…", command=self.v_open_table).pack(fill="x", pady=1)
        ttk.Button(tv, text="Save verification report (CSV)", command=self.v_save).pack(fill="x", pady=1)
        self.v_rows = []

    # ---- stability tracking: exact comparison is only valid if no value changed during the run ----
    def v_snapshot(self, g):
        gg = tuple(sorted((k, v) for k, v in g.items() if k != "Speed"))
        qs = tuple((q.tmult, q.nscale, tuple(q.r0)) for q in self.qubits)
        mm = tuple(sorted(self.mparams().items())) if self.multi_mode.get() else None
        return (self.multi_mode.get(), self.pair_mode.get(), gg, qs, mm)

    def v_track(self, g):
        snap = self.v_snapshot(g)
        if self.v_ref is None:
            self.v_ref = snap
            self.v_resets = Qubit.reset_count
        elif snap != self.v_ref or Qubit.reset_count != self.v_resets:
            self.v_stable = False

    # ---- drive the APP's own step functions on scratch objects (the live run is untouched) ----
    def _run_single(self, th, ph, g, t, ns, tm):
        saved = self.qubits
        try:
            self.qubits = [Qubit(th, ph, (0, 0, 0), "k", tm, ns, track=False)]
            for _ in range(int(round(t / DT))):
                self.step_single(g)
            return self.qubits[0].r.copy()
        finally:
            self.qubits = saved

    def _run_pair(self, psi, g, t):
        saved = self.pair
        try:
            self.pair = Pair(psi)
            for _ in range(int(round(t / DT))):
                self.step_pair(g)
            return self.pair.rho.copy()
        finally:
            self.pair = saved

    # ---- display ----
    def v_set_rows(self, rows, prefix=""):
        self.v_rows = rows
        p, f, s = verifier.summarize(rows)
        self.v_status.config(text=prefix + verifier.summary_text(rows), fg="#cc0000" if f else "#117733")
        self.v_refresh()

    def v_refresh(self):
        self.v_tree.delete(*self.v_tree.get_children())
        for i, r in enumerate(self.v_rows):
            if self.v_fail_only.get() and r[-1] == "PASS":
                continue
            self.v_tree.insert("", "end", iid=f"v{i}", tags=(r[-1],), values=(r[-1], r[0], r[1]))

    def v_show_detail(self, _e=None):
        sel = self.v_tree.selection()
        if not sel:
            return
        r = self.v_rows[int(sel[0][1:])]
        self.v_detail.config(text=f"{r[0]}: {r[1]}\ngot {r[2]:.6g}   expected {r[3]:.6g}\n|diff| {r[4]:.2e}   tolerance {r[5]:.0e}   -> {r[6]}")

    def v_open_table(self):
        if not self.v_rows:
            messagebox.showinfo("Verifier", "Run a verification first.")
            return
        win = tk.Toplevel(self.root)
        win.title("Verification results")
        win.geometry("1150x560")
        cols = ("res", "sec", "chk", "got", "want", "diff", "tol")
        tree = ttk.Treeview(win, columns=cols, show="headings")
        for c, h, w in zip(cols, ("result", "section", "check", "got", "expected", "|diff|", "tolerance"),
                           (60, 130, 560, 100, 100, 90, 80)):
            tree.heading(c, text=h)
            tree.column(c, width=w, anchor="w" if c in ("chk", "sec") else "center")
        tree.tag_configure("PASS", foreground="#117733")
        tree.tag_configure("FAIL", foreground="#cc0000", background="#ffe5e5")
        tree.tag_configure("SKIP", foreground="#777777")
        for r in self.v_rows:
            tree.insert("", "end", tags=(r[-1],), values=(r[6], r[0], r[1], f"{r[2]:.6g}", f"{r[3]:.6g}", f"{r[4]:.2e}", f"{r[5]:.0e}"))
        sb = ttk.Scrollbar(win, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        tree.pack(fill="both", expand=True)

    def v_save(self):
        if not self.v_rows:
            messagebox.showinfo("Verifier", "Run a verification first.")
            return
        path = self.ask_csv()
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(["section", "check", "got", "expected", "abs_diff", "tolerance", "result"])
            for r in self.v_rows:
                w.writerow([r[0], r[1], f"{r[2]:.8g}", f"{r[3]:.8g}", f"{r[4]:.3e}", f"{r[5]:.0e}", r[6]])

    # ---- verify everything ----
    def verify_everything(self):
        if self._busy:
            return
        self._busy = True

        def say(msg):
            self.v_status.config(text=msg, fg="#555")
            self.root.update()
        try:
            rows = verifier.run_everything(self._run_single, self._run_pair, say, include_big=self.v_big.get())
        except Exception as e:                       # never let the verifier break the app
            self.v_status.config(text=f"verifier error: {e}", fg="#cc0000")
            return
        finally:
            self._busy = False
        self.v_set_rows(rows, "FULL CHECK: ")

    # ---- verify the run that is currently on screen ----
    def v_match_case(self, p):
        S = self.multi
        for c in mp.TEST_CASES:
            if c["N"] != S.N or c["state"] != S.state_name or c.get("topology", "chain") != S.topology:
                continue
            if c["state"].startswith("Generalised") and abs(c.get("alpha", 30.0) - S.alpha) > 1e-9:
                continue
            want = dict(mp.DEFAULTS)
            want.update(c.get("params", {}))
            if all(abs(p[k] - want[k]) < 1e-9 for k in want):
                return c
        return None

    def verify_live(self, auto=False):
        t = int(round(self.t / DT)) * DT
        rows = []
        try:
            if self.multi_mode.get():
                S, p, sec = self.multi, self.mparams(), "Live multi"
                for d, got, want, tol in verify_results.collective_checks(S, {"id": "live"}):
                    rows.append(verifier.row(sec, d, got, want, tol))
                case = self.v_match_case(p)
                if case is not None and abs(t - case["t_stop"]) < 1e-6 and abs(S.hist[-1][0] - t) < 1e-6:
                    for d, got, want, tol in verify_results.specific_checks(S, case):
                        rows.append(verifier.row(sec, f"{case['id']} closed form: {d}", got, want, tol))
                if not self.v_stable:
                    rows.append(verifier.skip(sec, "exact-solution comparison", "a value was changed during the run"))
                elif p["sigma"] > 0:
                    rows.append(verifier.skip(sec, "exact-solution comparison", "random noise is on"))
                elif S.N > 4:
                    rows.append(verifier.skip(sec, "exact-solution comparison", f"N = {S.N} > 4"))
                elif t > 0:
                    ex = verifier.exact_multi(S.N, S.topology, S.rho0, p, t)
                    rows.append(verifier.row(sec, f"engine vs exact solution at t = {t:.2f} µs (max |d rho|)",
                                             verifier.maxdiff(S.rho, ex), 0.0, verifier.TOL_MULTI))
            elif self.pair_mode.get():
                g, sec, P = self.params(), "Live pair", self.pair
                rows += verifier.rho_rows(sec, P.rho)
                m = P.m
                rows.append(verifier.row(sec, "0 <= concurrence <= 1 (worst excess)", max(m["concurrence"] - 1, -m["concurrence"], 0), 0.0, 1e-6))
                rows.append(verifier.row(sec, "negativity <= 1/2 (excess)", max(m["negativity"] - 0.5, 0), 0.0, 1e-6))
                rows.append(verifier.row(sec, "CHSH S_max <= 2*sqrt(2) (excess)", max(verifier.chsh_from_corr(m["corr"]) - 2 * np.sqrt(2), 0), 0.0, 1e-6))
                if not self.v_stable:
                    rows.append(verifier.skip(sec, "exact-solution comparison", "a value was changed during the run"))
                elif g["Stochastic field noise"] > 0:
                    rows.append(verifier.skip(sec, "exact-solution comparison", "random noise is on"))
                elif t > 0:
                    ex = verifier.exact_pair(P.rho0, g, t)
                    rows.append(verifier.row(sec, f"app vs exact solution at t = {t:.2f} µs (max |d rho|)",
                                             verifier.maxdiff(P.rho, ex), 0.0, verifier.TOL_PAIR))
            else:
                g, sec = self.params(), "Live single"
                for i, q in enumerate(self.qubits):
                    n = float(np.linalg.norm(q.r))
                    rows.append(verifier.row(sec, f"Q{i + 1}: finite and |r| <= 1", max(n - 1, 0) if np.isfinite(n) else 1.0, 0.0, 1e-6))
                    if not self.v_stable:
                        rows.append(verifier.skip(sec, f"Q{i + 1} exact-solution comparison", "a value was changed during the run"))
                    elif g["Stochastic field noise"] > 0:
                        rows.append(verifier.skip(sec, f"Q{i + 1} exact-solution comparison", "random noise is on"))
                    elif t > 0:
                        ex = verifier.exact_single(q.r0, g, t, q.nscale, q.tmult)
                        rows.append(verifier.row(sec, f"Q{i + 1}: app vs exact solution at t = {t:.2f} µs (max |dr|)",
                                                 verifier.maxdiff(q.r, ex), 0.0, verifier.TOL_SINGLE))
            if not rows:
                rows.append(verifier.skip("Live", "nothing to check yet", "run the simulation first"))
        except Exception as e:
            self.v_status.config(text=f"verifier error: {e}", fg="#cc0000")
            return
        self.v_set_rows(rows, ("AUTO-CHECK at t = %.2f µs: " if auto else "CURRENT RUN at t = %.2f µs: ") % t)

    def auto_verify(self):
        if self.v_auto.get():
            self.verify_live(auto=True)

    # ---------------- recording ----------------
    def settings_text(self):
        if self.multi_mode.get():
            return self.multi_settings_text()
        g = self.params()
        lines = [f"{APP_NAME} settings", f"mode: {'entangled pair' if self.pair_mode.get() else 'independent qubits'}",
                 f"dt: {DT} µs", f"final t: {self.t:.4f} µs"]
        lines += [f"{k}: {v}" + (f"  [{UNIT_OF[k]}]" if k in UNIT_OF else "") for k, v in g.items()]
        if self.pair_mode.get():
            lines.append("initial pair state (rho0 diagonal): " + ", ".join(f"{x:.4f}" for x in np.real(np.diag(self.pair.rho0))))
        else:
            for i, q in enumerate(self.qubits):
                lines.append(f"Q{i+1}: r0={np.round(q.r0, 5).tolist()} temp_mult={q.tmult} noise_scale={q.nscale}")
        return "\n".join(lines)

    def ask_csv(self):
        return filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")])

    def export_csv(self):
        if not self.qubits and not self.pair_mode.get() and not self.multi_mode.get():
            messagebox.showinfo("Export", "There is no recorded data yet (add a qubit or switch on a mode first).")
            return
        path = self.ask_csv()
        if not path:
            return
        with open(path, "w", newline="") as fh:
            w = csv.writer(fh)
            if self.multi_mode.get():
                w.writerow(mp.csv_header(self.multi.N))
                for t, m in self.multi.hist:
                    w.writerow(mp.csv_row(t, m))
            elif self.pair_mode.get():
                w.writerow(["t", "concurrence", "negativity", "global_purity", "entropy_A_bits", "purity_A", "purity_B",
                            "fidelity_to_initial", "xA", "yA", "zA", "xB", "yB", "zB", "bloch_length_A", "bloch_length_B",
                            "XX", "XY", "XZ", "YX", "YY", "YZ", "ZX", "ZY", "ZZ"])
                for t, m in self.pair.hist:
                    w.writerow([f"{t:.4f}"] + [f"{m[k]:.5f}" for k in ("concurrence", "negativity", "purity", "entropyA",
                                                                       "purityA", "purityB", "fidelity")]
                               + [f"{v:.5f}" for v in (*m["rA"], *m["rB"], m["nA"], m["nB"], *m["corr"].flatten())])
            else:
                w.writerow(["qubit", "t", "x", "y", "z", "theta_deg", "phi_deg", "bloch_length", "purity",
                            "fidelity_to_initial", "temp_mult", "noise_scale"])
                for i, q in enumerate(self.qubits):
                    for t, x, y, z in q.hist:
                        r = np.array([x, y, z])
                        th, ph, n = self.angles(r)
                        w.writerow([f"Q{i+1}", f"{t:.4f}", f"{x:.5f}", f"{y:.5f}", f"{z:.5f}", f"{th:.3f}", f"{ph:.3f}",
                                    f"{n:.5f}", f"{(1+n*n)/2:.5f}", f"{(1+np.dot(r, q.r0))/2:.5f}", q.tmult, q.nscale])
        with open(os.path.splitext(path)[0] + "_settings.txt", "w", encoding="utf-8") as fh:
            fh.write(self.settings_text())
        messagebox.showinfo("Export", f"Saved to {path}\n(and {os.path.basename(os.path.splitext(path)[0])}_settings.txt)")

    def export_rho(self):
        if self.multi_mode.get():
            messagebox.showinfo("Export", "Density-matrix export is for pair mode.\nIn multipartite mode use "
                                          "'Export recorded data (CSV)' (all measures, Bloch vectors and every cut).")
            return
        if not self.pair_mode.get():
            messagebox.showinfo("Export", "Switch on entangled-pair mode first.")
            return
        path = self.ask_csv()
        if not path:
            return
        head = ["t"] + [f"rho_{a}{b}_{part}" for a in ("00", "01", "10", "11") for b in ("00", "01", "10", "11") for part in ("re", "im")]
        with open(path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(head)
            for (t, _), rho in zip(self.pair.hist, self.pair.rhos):
                row = [f"{t:.4f}"]
                for z in rho.flatten():
                    row += [f"{z.real:.6f}", f"{z.imag:.6f}"]
                w.writerow(row)
        messagebox.showinfo("Export", f"Saved to {path}")

    def snapshot(self):
        path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png")])
        if path:
            self.fig.savefig(path, dpi=200)


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
