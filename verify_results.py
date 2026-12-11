"""Verify the QubitLab multipartite test runs.

  python verify_results.py            -> small window (Run & verify / Verify a summary CSV)
  python verify_results.py --cli      -> same checks in the terminal

Two kinds of check
  1. Closed-form checks: the number the simulation gives must match an exact formula (decay laws,
     Larmor rotation, relaxation, cluster creation ...).  The formulas are written here independently
     of the simulator.
  2. Sanity rules every run must obey: trace = 1, density matrix positive, purity/fidelity in range,
     0 <= min-cut E_N <= 1 ebit, |Mermin| <= 2^(N-1).
A summary CSV written by "Run ALL tests -> CSV files" is checked by re-running each test and comparing the
final values, plus the same range rules on the CSV numbers.
"""
import csv
import sys

import numpy as np

import multipartite as mp

D = mp.DEFAULTS


def _p(case, key):
    return case.get("params", {}).get(key, D[key])


def _hist(s, key):
    return np.array([h[1][key] for h in s.hist])


def _z(s):
    return s.m["r"][:, 2]


def w_cut_E(N):
    """log-negativity of a W state across a 1|rest cut (closed form)."""
    lam = np.array([(N - 1) / N, 1 / N])
    neg = ((np.sqrt(lam).sum()) ** 2 - 1) / 2
    return float(np.log2(1 + 2 * neg))


def collective_checks(s, c):
    """Generic rules every run must satisfy (checked over the whole history)."""
    N = s.N
    rho = s.rho
    ev = np.linalg.eigvalsh((rho + rho.conj().T) / 2)
    P, F, E, M, R = (_hist(s, k) for k in ("purity", "fidelity", "minE", "mermin", "mean_r"))
    return [
        ("trace of rho = 1", float(np.real(np.trace(rho))), 1.0, 1e-9),
        ("rho Hermitian (max |rho - rho^dagger|)", float(np.abs(rho - rho.conj().T).max()), 0.0, 1e-9),
        ("rho positive (most negative eigenvalue; RK4 round-off < 1e-4)", max(0.0, -float(ev.min())), 0.0, 1e-4),
        ("purity within [2^-N, 1] (worst excess)", float(max(P.max() - 1, 2.0 ** -N - P.min(), 0)), 0.0, 1e-8),
        ("fidelity within [0, 1] (worst excess)", float(max(F.max() - 1, -F.min(), 0)), 0.0, 1e-8),
        ("0 <= min-cut E_N <= 1 ebit (worst excess, round-off < 1e-4)", float(max(E.max() - 1, -E.min(), 0)), 0.0, 1e-4),
        ("|Mermin| <= 2^(N-1) (worst excess)", float(max(np.abs(M).max() - 2 ** (N - 1), 0)), 0.0, 1e-6),
        ("mean Bloch length within [0, 1] (worst excess)", float(max(R.max() - 1, 0)), 0.0, 1e-8),
    ]


def specific_checks(s, c):
    """Closed-form checks per test id: (description, got, expected, tolerance)."""
    i, N, t = c["id"], s.N, c["t_stop"]
    m = s.m
    out = []
    M0 = 2.0 ** (N - 1)
    if i == "T01":
        out += [("purity = 1", m["purity"], 1, 1e-6), ("fidelity F = 1", m["fidelity"], 1, 1e-6),
                ("min-cut E_N = 1 ebit", m["minE"], 1, 1e-6), ("Mermin M = 2^(N-1) = 4", m["mermin"], 4, 1e-5),
                ("F_bi = 1/2", m["fbi"], 0.5, 1e-9)]
    elif i in ("T02", "T03", "T15", "T17"):
        g = _p(c, "Gphi")
        rate = N * g if i != "T17" else (N - 1 + _p(c, "sp_noise")) * g
        out += [(f"Mermin = 2^(N-1)*exp(-{rate:g}*t)", m["mermin"], M0 * np.exp(-rate * t), 2e-3 * M0),
                ("fidelity F = (1 + exp(-rate*t))/2", m["fidelity"], (1 + np.exp(-rate * t)) / 2, 2e-3)]
    elif i == "T04":
        cc = _p(c, "Gcoll")
        out.append(("Mermin = 2^(N-1)*exp(-2 N^2 c t)", m["mermin"], M0 * np.exp(-2 * N * N * cc * t), 2e-3 * M0))
    elif i == "T05":
        out += [("purity stays 1 (decoherence-free)", _hist(s, "purity").min(), 1, 1e-6),
                ("F stays 1", _hist(s, "fidelity").min(), 1, 1e-6),
                ("min-cut E_N = W-state closed form", m["minE"], w_cut_E(N), 1e-6)]
    elif i == "T06":
        out += [("F_bi = (N-1)/N", m["fbi"], (N - 1) / N, 1e-9),
                ("each <z> unchanged by dephasing = 1-2/N", float(np.abs(_z(s) - (1 - 2 / N)).max()), 0.0, 2e-3)]
    elif i == "T07":
        om = mp.GAMMA_E * _p(c, "Bz")
        out += [("F = cos^2(N*Omega*t/2)", m["fidelity"], np.cos(N * om * t / 2) ** 2, 2e-3),
                ("Mermin = 2^(N-1)*cos(N*Omega*t)", m["mermin"], M0 * np.cos(N * om * t), 5e-3 * M0),
                ("min-cut E_N = 1 all run (local rotation)", float(np.abs(_hist(s, "minE") - 1).max()), 0.0, 1e-6)]
    elif i in ("T08", "T16"):
        out += [("min-cut E_N = 1 ebit at J*t = pi/2", m["minE"], 1.0, 2e-3),
                ("purity = 1 throughout", _hist(s, "purity").min(), 1.0, 1e-6)]
    elif i == "T09":
        g1 = _p(c, "G1")
        zeq = -np.tanh(mp.BOLTZ_X * _p(c, "f0") / _p(c, "T"))
        out += [("F_bi = 1/2 (graph state)", m["fbi"], 0.5, 1e-9),
                ("each <z> = z_eq*(1 - exp(-G1*t))", float(np.abs(_z(s) - zeq * (1 - np.exp(-g1 * t))).max()), 0.0, 3e-3)]
    elif i == "T10":
        g1 = _p(c, "G1")
        want = []
        for k in range(N):
            T = _p(c, "sp_T") if k + 1 == int(_p(c, "sp_idx")) else _p(c, "T")
            zeq = -np.tanh(mp.BOLTZ_X * _p(c, "f0") / T)
            want.append(zeq + (1 - zeq) * np.exp(-g1 * t))
        out.append(("each <z> = z_eq + (1-z_eq)*exp(-G1*t) (hot qubit has own z_eq)",
                    float(np.abs(_z(s) - np.array(want)).max()), 0.0, 3e-3))
    elif i == "T11":
        out += [("min-cut E_N = 1 all run (local rotations)", float(np.abs(_hist(s, "minE") - 1).max()), 0.0, 1e-6),
                ("purity = 1 all run", _hist(s, "purity").min(), 1.0, 1e-6)]
    elif i == "T12":
        out.append(("purity = 1 (no noise)", _hist(s, "purity").min(), 1.0, 1e-6))
    elif i == "T13":
        out += [("min-cut E_N = 0 (two Bell pairs)", m["minE"], 0.0, 1e-6), ("F_bi = 1", m["fbi"], 1.0, 1e-9),
                ("mean pair concurrence = 1/3", m["mean_C"], 1 / 3, 1e-6)]
    elif i == "T14":
        a = np.radians(c.get("alpha", 30.0))
        out += [("min-cut E_N = log2(1 + sin 2a)", m["minE"], np.log2(1 + np.sin(2 * a)), 1e-6),
                ("F_bi = cos^2 a", m["fbi"], np.cos(a) ** 2, 1e-9),
                ("Mermin = 2^(N-1) sin 2a", m["mermin"], M0 * np.sin(2 * a), 1e-5)]
    return out


def verify_case(c):
    s = mp.run_case(c)
    rows = []
    for desc, got, want, tol in collective_checks(s, c) + specific_checks(s, c):
        ok = abs(got - want) <= tol
        rows.append((c["id"], desc, got, want, abs(got - want), tol, "PASS" if ok else "FAIL"))
    return s, rows


def convergence_rows():
    """Step-size check: halving dt must not change the answer (RK4 integration error is small)."""
    c = next(x for x in mp.TEST_CASES if x["id"] == "T12")
    a = mp.run_case(c, dt=0.02, sample_every=5).m
    b = mp.run_case(c, dt=0.01, sample_every=10).m
    rows = []
    for key, name in (("minE", "min-cut E_N"), ("purity", "purity"), ("mean_r", "mean Bloch length")):
        d = abs(a[key] - b[key])
        rows.append(("conv", f"T12 {name}: dt=0.02 vs dt=0.01 us", a[key], b[key], d, 1e-4, "PASS" if d <= 1e-4 else "FAIL"))
    # strong-field regression: a CLOSED system must keep purity 1 (plain RK4 used to leak purity here)
    g = dict(D)
    g.update(Bx=30, By=30, Bz=30, Ex=10, Ey=10, Ez=10, J=0.5, grad=0.1)
    st = mp.MultiSystem(4, "GHZ")
    for _ in range(250):
        st.step(g)
    st.record(5.0)
    d = abs(st.m["purity"] - 1.0)
    rows.append(("conv", "strong fields, no noise: purity stays 1 (N=4, all fields/J/gradient at maximum, 5 us)",
                 st.m["purity"], 1.0, d, 1e-6, "PASS" if d <= 1e-6 else "FAIL"))
    # N = 6 with the shared-bath rate at its slider maximum: RK4 alone is unstable here (2*N^2*c*dt = 2.9 > 2.78)
    g = dict(D)
    g.update(Gcoll=2.0)
    st = mp.MultiSystem(6, "GHZ")
    for _ in range(100):
        st.step(g)
    st.record(2.0)
    d = abs(st.m["purity"] - 0.5)
    rows.append(("conv", "N=6 GHZ, shared-bath rate at maximum: stable, purity -> 1/2 (no blow-up)",
                 st.m["purity"], 0.5, d, 1e-6, "PASS" if d <= 1e-6 else "FAIL"))
    g.update(Gcoll=0.02)
    st = mp.MultiSystem(6, "GHZ")
    for _ in range(50):
        st.step(g)
    st.record(1.0)
    want = np.exp(-2 * 36 * 0.02 * 1.0)
    d = abs(st.m["mermin"] / 32 - want)
    rows.append(("conv", "N=6 GHZ shared-bath: Mermin/32 = exp(-2 N^2 c t) (exact)", st.m["mermin"] / 32, want, d, 1e-9,
                 "PASS" if d <= 1e-9 else "FAIL"))
    return rows


def verify_all(progress=None):
    rows = []
    for n, c in enumerate(mp.TEST_CASES):
        if progress:
            progress(n, len(mp.TEST_CASES), c)
        rows += verify_case(c)[1]
    return rows + convergence_rows()


def verify_csv(path, progress=None):
    """Check a 'Run ALL tests' summary CSV: re-run every test and compare the stored final values."""
    cols = {"final_purity": "purity", "final_fidelity": "fidelity", "F_biseparable_bound": "fbi",
            "final_min_cut_log_negativity_ebit": "minE", "final_mean_pair_concurrence": "mean_C",
            "final_mermin_M": "mermin", "final_mean_bloch_length": "mean_r"}
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        data = list(csv.DictReader(fh))
    by = {c["id"]: c for c in mp.TEST_CASES}
    for n, r in enumerate(data):
        c = by.get(r.get("test_id"))
        if c is None:
            rows.append((r.get("test_id", "?"), "test id known", 0, 1, 1, 0, "FAIL"))
            continue
        if progress:
            progress(n, len(data), c)
        s = mp.run_case(c)
        for col, key in cols.items():
            try:
                got = float(r[col])
            except (KeyError, ValueError):
                rows.append((c["id"], f"{col} present", 0, 1, 1, 0, "FAIL"))
                continue
            want = s.m[key]
            rows.append((c["id"], f"CSV {col} equals fresh run", got, want, abs(got - want), 2e-4,
                         "PASS" if abs(got - want) <= 2e-4 else "FAIL"))
    return rows


def summary(rows):
    bad = sum(1 for r in rows if r[-1] == "FAIL")
    return f"{len(rows) - bad}/{len(rows)} checks passed" + ("" if not bad else f"  -  {bad} FAILED")


# ------------------------------------------------------------------ GUI
def gui():
    import tkinter as tk
    from tkinter import ttk, filedialog

    root = tk.Tk()
    root.title("QubitLab - verify test results")
    root.geometry("1100x560")
    top = ttk.Frame(root, padding=6)
    top.pack(fill="x")
    status = ttk.Label(top, text="Press a button to start.")
    cols = ("test", "check", "got", "expected", "diff", "tol", "result")
    tree = ttk.Treeview(root, columns=cols, show="headings")
    for c, w in zip(cols, (50, 470, 110, 110, 90, 80, 60)):
        tree.heading(c, text=c)
        tree.column(c, width=w, anchor="w" if c == "check" else "center")
    tree.tag_configure("PASS", foreground="#117733")
    tree.tag_configure("FAIL", foreground="#cc0000", background="#ffe5e5")
    sb = ttk.Scrollbar(root, orient="vertical", command=tree.yview)
    tree.configure(yscrollcommand=sb.set)

    def show(rows):
        tree.delete(*tree.get_children())
        for r in rows:
            tree.insert("", "end", tags=(r[-1],), values=(r[0], r[1], f"{r[2]:.5g}", f"{r[3]:.5g}", f"{r[4]:.2e}", f"{r[5]:.0e}", r[6]))
        status.config(text=summary(rows))

    def prog(n, tot, c):
        status.config(text=f"running {c['id']} ({n + 1}/{tot}) …")
        root.update()

    def run_all():
        show(verify_all(prog))

    def run_csv():
        path = filedialog.askopenfilename(title="Summary CSV from 'Run ALL tests'", filetypes=[("CSV", "*.csv")])
        if path:
            show(verify_csv(path, prog))

    ttk.Button(top, text="Run & verify all tests", command=run_all).pack(side="left")
    ttk.Button(top, text="Verify a summary CSV…", command=run_csv).pack(side="left", padx=6)
    status.pack(side="left", padx=10)
    sb.pack(side="right", fill="y")
    tree.pack(fill="both", expand=True)
    root.mainloop()


if __name__ == "__main__":
    if "--cli" in sys.argv:
        rows = verify_all(lambda n, t, c: print(f"running {c['id']} …", flush=True))
        for r in rows:
            print(f"[{r[-1]}] {r[0]}  {r[1]}: got {r[2]:.5g}, expected {r[3]:.5g} (tol {r[5]:.0e})")
        print("\n" + summary(rows))
        sys.exit(1 if any(r[-1] == "FAIL" for r in rows) else 0)
    gui()
