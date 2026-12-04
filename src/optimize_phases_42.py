
from pathlib import Path
import csv
import numpy as np
from lta_udp import udp

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

SEED_PATH = RESULTS / "best_solution_43.npy"
CSV_PATH = RESULTS / "single_removal_analysis.csv"

# Testojme 3 kandidatet me MSE me te ulet
TOP_CANDIDATES = 3

# 12 faza te ndryshme per secilin spacecraft
PHASE_GRID = 12

x43 = np.load(SEED_PATH).copy()

# Lexo rezultatet e heqjeve
with open(CSV_PATH, newline="") as f:
    rows = list(csv.DictReader(f))

rows.sort(key=lambda r: float(r["mse"]))
rows = rows[:TOP_CANDIDATES]

global_best = None
global_best_mse = float("inf")

print("=" * 60)
print("PHASE OPTIMIZATION - 42 SPACECRAFT")
print("=" * 60)

for candidate_number, row in enumerate(rows, start=1):

    orbit = int(row["orbit"])
    slot = int(row["removed_slot"])

    x = x43.copy()

    selection = int(round(x[orbit]))

    # Indekset e fazave per kete orbit
    phase_start = udp.num_orbits + orbit * udp.max_per_orbit
    last_active = phase_start + selection - 1
    removed_phase = phase_start + slot

    # Largo nje spacecraft duke kompaktuar fazat aktive
    if slot != selection - 1:
        x[removed_phase] = x[last_active]

    x[orbit] -= 1

    _, count, initial_mse = udp.fitness(x, postprocess=True)

    print(f"\nCandidate {candidate_number}")
    print(f"Removed orbit: {orbit}, slot: {slot}")
    print(f"Initial MSE: {initial_mse:.12f}")

    best_x = x.copy()
    best_mse = initial_mse

    # Optimizimi koordinativ i fazave
    active_phases = []

    for orbit_idx in range(udp.num_orbits):
        active_count = int(round(x[orbit_idx]))

        for j in range(active_count):
            active_phases.append(
                udp.num_orbits
                + orbit_idx * udp.max_per_orbit
                + j
            )

    angles = np.linspace(
        0,
        2 * np.pi,
        PHASE_GRID,
        endpoint=False
    )

    total_tests = 0

    # Nje kalim neper te gjitha fazat aktive
    for phase_index in active_phases:

        current_best_phase = best_x[phase_index]
        current_phase_mse = best_mse

        for angle in angles:

            trial = best_x.copy()
            trial[phase_index] = angle

            _, _, mse = udp.fitness(
                trial,
                postprocess=True
            )

            total_tests += 1

            if mse < current_phase_mse:
                current_phase_mse = mse
                current_best_phase = angle

        best_x[phase_index] = current_best_phase
        best_mse = current_phase_mse

    print(f"Tests: {total_tests}")
    print(f"Final MSE: {best_mse:.12f}")
    print(f"Improvement: {initial_mse - best_mse:.12f}")
    print(f"Feasible: {best_mse <= udp.mse_thresh}")

    # Ruaj secilin kandidat veçmas
    candidate_path = RESULTS / f"phase_candidate_{candidate_number}.npy"
    np.save(candidate_path, best_x)

    if best_mse < global_best_mse:
        global_best_mse = best_mse
        global_best = best_x.copy()

# Ruaj kandidatin me te mire
if global_best is not None:
    best_path = RESULTS / "best_phase_optimized_42.npy"
    np.save(best_path, global_best)

    _, count, mse = udp.fitness(
        global_best,
        postprocess=True
    )

    print("\n" + "=" * 60)
    print("BEST RESULT")
    print("=" * 60)
    print(f"Spacecraft: {count}")
    print(f"MSE: {mse:.12f}")
    print(f"Feasible: {mse <= udp.mse_thresh}")
    print(f"Saved: {best_path}")
