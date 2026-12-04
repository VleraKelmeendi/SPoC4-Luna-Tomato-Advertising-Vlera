
from pathlib import Path
import numpy as np
from lta_udp import udp

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

# Nisemi nga kandidati me i mire prej optimizimit lokal
SEED_PATH = RESULTS / "best_phase_local_42.npy"

# Ruajme rezultat te ri, pa prekur kandidatin paraprak
OUTPUT_PATH = RESULTS / "best_phase_fine_42.npy"

INITIAL_STEP = 0.0016
MIN_STEP = 0.000025
MAX_SWEEPS = 3

x = np.load(SEED_PATH).copy()

_, count, initial_mse = udp.fitness(x, postprocess=True)

print("=" * 55)
print("FINE PHASE OPTIMIZATION - 42 SPACECRAFT")
print("=" * 55)
print(f"Initial spacecraft: {count}")
print(f"Initial MSE: {initial_mse:.12f}")

if count != 42:
    raise ValueError(f"Expected 42 spacecraft, got {count}")

active_phases = []

for orbit_idx in range(udp.num_orbits):
    active_count = int(round(x[orbit_idx]))

    for j in range(active_count):
        phase_index = (
            udp.num_orbits
            + orbit_idx * udp.max_per_orbit
            + j
        )
        active_phases.append(phase_index)

best_x = x.copy()
best_mse = initial_mse
step = INITIAL_STEP

while step >= MIN_STEP:

    improved_at_step = False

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

                _, trial_count, trial_mse = udp.fitness(
                    trial,
                    postprocess=True
                )

                if trial_count != 42:
                    continue

                if trial_mse < local_best - 1e-12:
                    local_best = trial_mse
                    local_phase = trial[phase_index]

            if local_best < best_mse - 1e-12:
                best_x[phase_index] = local_phase
                best_mse = local_best
                sweep_improved = True
                improved_at_step = True

        if not sweep_improved:
            break

    print(
        f"Step {step:.7f} | "
        f"MSE {best_mse:.12f} | "
        f"Improved: {improved_at_step}"
    )

    step /= 2

np.save(OUTPUT_PATH, best_x)

_, final_count, final_mse = udp.fitness(
    best_x,
    postprocess=True
)

print("\n" + "=" * 55)
print("BEST FINE PHASE RESULT")
print("=" * 55)
print(f"Spacecraft: {final_count}")
print(f"MSE: {final_mse:.12f}")
print(f"Feasible: {final_mse <= udp.mse_thresh}")
print(f"Saved: {OUTPUT_PATH}")
