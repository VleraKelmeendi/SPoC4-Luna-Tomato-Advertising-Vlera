from pathlib import Path
import csv
import numpy as np
from lta_udp import udp

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

SEED_PATH = RESULTS / "best_solution_29_v19.npy"
CSV_PATH = RESULTS / "removal_analysis_29.csv"

TOP_CANDIDATES = 3
INITIAL_STEP = 0.2
MIN_STEP = 0.001
MAX_SWEEPS = 3

x29 = np.load(SEED_PATH).astype(float)

with open(CSV_PATH, newline="", encoding="utf-8") as f:
    rows = sorted(
        csv.DictReader(f),
        key=lambda r: float(r["mse"])
    )[:TOP_CANDIDATES]

global_best = None
global_best_mse = float("inf")

for number, row in enumerate(rows, start=1):

    orbit = int(row["orbit"])

    x = x29.copy()

    selection = int(round(x[orbit]))

    phase_start = udp.num_orbits + orbit * udp.max_per_orbit
    removed_slot = selection - 1

    removed_phase = phase_start + removed_slot

    x[orbit] -= 1
    x[removed_phase] = 0.0

    _, count, mse = udp.fitness(x, postprocess=True)

    print("\n" + "=" * 55)
    print(f"CANDIDATE {number} | Removed orbit {orbit}")
    print(f"Initial MSE: {mse:.12f}")

    active_phases = []

    selections, _ = udp._decode_chromosome(x)

    for orbit_idx in range(udp.num_orbits):
        active_count = int(round(selections[orbit_idx]))

        for j in range(active_count):
            active_phases.append(
                udp.num_orbits
                + orbit_idx * udp.max_per_orbit
                + j
            )

    best_x = x.copy()
    best_mse = mse
    step = INITIAL_STEP

    while step >= MIN_STEP:

        for sweep in range(MAX_SWEEPS):

            sweep_improved = False

            for phase_index in active_phases:

                current = best_x[phase_index]
                local_best = best_mse
                local_phase = current

                for direction in (-1, 1):

                    trial = best_x.copy()

                    trial[phase_index] = (
                        current + direction * step
                    ) % (2 * np.pi)

                    _, _, trial_mse = udp.fitness(
                        trial,
                        postprocess=True
                    )

                    if trial_mse < local_best - 1e-12:
                        local_best = trial_mse
                        local_phase = trial[phase_index]

                if local_best < best_mse - 1e-12:
                    best_x[phase_index] = local_phase
                    best_mse = local_best
                    sweep_improved = True

            if not sweep_improved:
                break

        print(
            f"Step {step:.4f} | "
            f"MSE {best_mse:.12f}"
        )

        step /= 2

    candidate_path = RESULTS / f"phase_candidate_28_{number}.npy"
    np.save(candidate_path, best_x)

    print(f"Final MSE: {best_mse:.12f}")
    print(f"Feasible: {best_mse <= udp.mse_thresh}")
    print(f"Saved: {candidate_path}")

    if best_mse < global_best_mse:
        global_best_mse = best_mse
        global_best = best_x.copy()

if global_best is not None:

    best_path = RESULTS / "best_phase_candidate_28.npy"
    np.save(best_path, global_best)

    _, count, mse = udp.fitness(
        global_best,
        postprocess=True
    )

    print("\n" + "=" * 55)
    print("BEST RESULT FOR 28 SPACECRAFT")
    print("=" * 55)
    print(f"Spacecraft: {int(count)}")
    print(f"MSE: {mse:.12f}")
    print(f"Feasible: {mse <= udp.mse_thresh}")
    print(f"Saved: {best_path}")