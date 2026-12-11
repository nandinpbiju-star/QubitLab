# QubitLab

A desktop simulator for 1–6 qubits (Bloch-sphere dynamics, two-qubit entanglement, and multipartite states) with an exact-solution verifier.

## Project structure

```
.
├── qubit_lab.py            # Main app (Tkinter GUI + single/pair simulation)
├── multipartite.py         # Multipartite entanglement engine (3-6 qubits)
├── verifier.py             # Independent exact-solution verifier
├── verify_results.py       # Standalone verification runner / window
├── selftest_multipartite.py# Command-line multipartite self-test
├── requirements.txt        # Python runtime dependencies
├── QubitLab.spec           # PyInstaller spec
├── assets/                 # App icon and preview image
└── scripts/                # Helper scripts (install/run, build, icon generation)
```

Generated folders like `build/`, `dist/`, and `__pycache__/` are local artifacts and are ignored by git.

## Install and run (Windows)
1. Install Python 3.9+ from https://www.python.org/downloads/ and tick **Add python.exe to PATH** (keep "tcl/tk" ticked).
2. Unzip/open this folder and double-click `scripts\install_and_run.bat` (installs numpy and matplotlib, then starts the app).
   Manual way: `python -m pip install -r requirements.txt` then `python qubit_lab.py`.
3. Optional .exe: run `scripts\build_exe.bat` -> `dist\QubitLab.exe` (single file), or `scripts\build_exe_folder.bat` ->
   `dist\QubitLab\QubitLab.exe` (a folder; starts faster and is flagged by antivirus less often).

Linux/macOS: `pip install -r requirements.txt` (Linux may also need `sudo apt install python3-tk`), then `python3 qubit_lab.py`.

## Tabs on the left
| Tab | What it does |
|---|---|
| Qubits / Fields / Noise | the original single-qubit Bloch-sphere simulator |
| Entangle | the original two-qubit entangled-pair simulator (now with a CHSH Bell-test readout) |
| **Multi** | 3-6 qubits: GHZ, W, Dicke, cluster, graph states; per-cut log-negativity, GME fidelity witness, Mermin value; 17 ready test cases; parameter sweep; save/load a setup (JSON); *Units reference* |
| **Verify** | re-solves the physics exactly and checks every run (see below) |

Every value, readout, plot axis and exported CSV carries its unit. Original-tab sliders are in model units with
1 model time unit = 1 µs; each label gives the conversion (for example "1 unit = 5.68 µT").

## Verify tab
* **Auto-check** (on by default): when a run reaches its *Stop at t* time (or after *Run instantly*) it is checked automatically.
* **Verify the current run now**: sanity rules (trace, positivity, ranges, Bell limit) plus an exact-solution comparison.
  The exact comparison is skipped (and says why) if you moved a slider during the run, random noise is on, or N > 4.
  If the Multi setup equals one of the 17 test cases, that test's closed-form formulas are checked too.
* **Verify EVERYTHING**: the exact solvers vs textbook formulas, the app's single-qubit and pair engines vs exact solutions
  (10 + 9 scenarios), and all 17 multipartite tests vs closed forms and exact solutions, plus a step-size convergence check
  (about 235 checks, a few seconds). *Open full results table* and *Save verification report (CSV)* give the details.
Command-line versions: `python verify_results.py` (window) or `python verify_results.py --cli`; `python selftest_multipartite.py`.

## Windows warnings / slow first run
* Packages (numpy, matplotlib, about 60 MB) download only once; later runs skip the install step.
* Files from the internet carry a "blocked" mark: right-click the zip -> Properties -> **Unblock** before extracting
  (or just run `python qubit_lab.py` from a terminal). Unsigned exes built by PyInstaller can trigger SmartScreen /
  antivirus false alarms; the folder build above triggers them least.

## Changes in this version (bug-fix release)
1. **Numerics:** the field/coupling part of every step is now applied exactly (rotation / matrix exponential); only the noise
   terms use RK4. Before, strong fields made the state lose purity with no noise switched on (e.g. GHZ-4 at maximum fields:
   purity 0.59 after 10 µs). Now it stays 1.000. A regression check was added to *Verify* and `selftest_multipartite.py`.
2. **Verify EVERYTHING** no longer makes the live-run check report "a value was changed during the run".
3. **Random noise** no longer repeats the same sequence after running tests, sweeps or verification (private seeded generator).
4. **Loading a bad setup JSON** (wrong state / topology / N) now shows an error and leaves the app untouched.
5. **Qubits added or updated mid-run** start their history at the current time (plot and CSV).
6. **Qubit list numbers** always match the numbers drawn in the 3D view after removing a qubit.
7. **Run loop** is protected: an error pauses the run with a message instead of freezing it; Run at/after the stop time no longer takes one extra step.
8. **N = 6 with shared-bath dephasing near its maximum** (rate 2 N² c · dt > 2.78) made RK4 blow up (purity ~10¹², E_N 20 ebit). That term
   is diagonal, so it is now applied exactly; it is also exact at any N and rate.
9. **Strong fields together with strong noise** are integrated on up to 8 sub-steps (second-order splitting error). Worst error over
   random settings of every slider is now ≈ 4e-5 (single), 8e-6 (pair), 5e-6 (Multi); it was 2e-3, 5e-4 and 1.2e-4.
10. "Run ALL tests" and the sweep now report the same "time min-cut E_N < 0.01" for states that are never entangled (e.g. T13).
11. Sweep / Run ALL tests / Verify EVERYTHING can no longer be started twice at once; Export shows a message when there is nothing to export.
12. Minor: mouse-wheel scrolling on Linux/macOS, special-qubit index limited to N, S_A label clarified, README/pillow note, dead code removed.
