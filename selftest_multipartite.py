"""Quick physics self-test for the multipartite module (no GUI needed).  Run:  python selftest_multipartite.py
Each line compares the simulation with a closed-form result."""
import numpy as np
import multipartite as mp

ok_all = True


def check(name, got, want, tol=2e-3):
    global ok_all
    ok = abs(got - want) <= tol
    ok_all &= ok
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: got {got:.5f}, expected {want:.5f}")


def run(**kw):
    return mp.run_case(kw)


m = run(N=3, state="GHZ", t_stop=1.0).m
check("GHZ-3 min-cut log-negativity [ebit]", m["minE"], 1.0)
check("GHZ-3 Mermin M (2^(N-1))", m["mermin"], 4.0)
check("GHZ-3 biseparable bound F_bi", m["fbi"], 0.5)
m = run(N=3, state="W", t_stop=0.1).m
check("W-3 F_bi = (N-1)/N", m["fbi"], 2 / 3)
for N in (3, 5):
    m = run(N=N, state="GHZ", t_stop=2.0, params=dict(Gphi=0.25)).m
    check(f"GHZ-{N} local dephasing: M/2^(N-1) = exp(-N*Gphi*t)", m["mermin"] / 2 ** (N - 1), np.exp(-N * 0.25 * 2.0))
m = run(N=3, state="GHZ", t_stop=0.5, params=dict(Gcoll=0.1)).m
check("GHZ-3 collective dephasing: M/4 = exp(-2 N^2 c t)", m["mermin"] / 4, np.exp(-2 * 9 * 0.1 * 0.5))
m = run(N=3, state="W", t_stop=3.0, params=dict(Gcoll=0.1)).m
check("W-3 collective dephasing: purity stays 1 (decoherence-free)", m["purity"], 1.0)
Om = mp.GAMMA_E * 2.0
m = run(N=4, state="GHZ", t_stop=2.0, params=dict(Bz=2.0)).m
check("GHZ-4 Larmor: F = cos^2(N*Omega*t/2)", m["fidelity"], np.cos(4 * Om * 2.0 / 2) ** 2)
m = run(N=4, state="Product |+>^N", t_stop=1.0, params=dict(J=0.25)).m
check("cluster generation at J*t = pi/2: min-cut E_N", m["minE"], 1.0)
m = run(N=4, state="Bell pairs (control, biseparable)", t_stop=0.1).m
check("two Bell pairs: min-cut E_N = 0", m["minE"], 0.0)
m = run(N=3, state="Generalised GHZ (angle a)", alpha=20.0, t_stop=0.1).m
check("generalised GHZ a=20: E_N = log2(1+sin 2a)", m["minE"], np.log2(1 + np.sin(np.radians(40))))
m = run(N=3, state="GHZ", t_stop=5.0, params=dict(sigma=0.3)).m
check("random local rotations keep min-cut E_N = 1", m["minE"], 1.0)
m = run(N=4, state="GHZ", t_stop=5.0, params=dict(Bx=30, By=30, Bz=30, Ex=10, Ey=10, Ez=10, J=0.5, grad=0.1)).m
check("strong fields, no noise: purity stays 1", m["purity"], 1.0, 1e-6)
m = run(N=6, state="GHZ", t_stop=2.0, params=dict(Gcoll=2.0)).m
check("N=6, shared-bath rate at maximum stays stable (purity -> 1/2)", m["purity"], 0.5, 1e-6)
import numpy as _np
_np.random.seed(7); _a = _np.random.rand()
_np.random.seed(7); run(N=3, state="GHZ", t_stop=0.1, params=dict(sigma=0.3)); _b = _np.random.rand()
check("run_case leaves the global NumPy seed alone", _b, _a, 0.0)
print("\nALL PASS" if ok_all else "\nSOME CHECKS FAILED")
