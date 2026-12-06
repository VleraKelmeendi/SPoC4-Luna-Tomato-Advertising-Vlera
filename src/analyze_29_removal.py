from pathlib import Path
import numpy as np
from lta_udp import udp

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

SEED_PATH = RESULTS / "best_solution_29_v19.npy"
CSV_PATH = RESULTS / "removal_analysis_29.csv"

x29 = np.load(SEED_PATH).astype(float)

selections, phases = udp._decode_chromosome(x29)

candidates = [
    orbit
    for orbit, count in enumerate(selections)
    if count >= 2
]

rows = []

print("\nANALIZA E HEQJES - BASELINE 29")
print("=" * 50)

for orbit in candidates:

    x = x29.copy()

    selection = int(round(x[orbit]))

    phase_start = udp.num_orbits + orbit * udp.max_per_orbit

    removed_slot = selection - 1

    removed_phase = phase_start + removed_slot

    x[orbit] -= 1

    x[removed_phase] = 0.0

    _, count, mse = udp.fitness(x, postprocess=True)

    feasible = mse <= udp.mse_thresh

    rows.append(
        (orbit, removed_slot, int(count), float(mse), feasible)
    )

    print(
        f"Orbit {orbit} | Removed slot {removed_slot} | "
        f"Spacecraft {int(count)} | MSE {mse:.12f} | "
        f"Feasible {feasible}"
    )

rows.sort(key=lambda row: row[3])

with open(CSV_PATH, "w", encoding="utf-8") as f:
    f.write("orbit,removed_slot,spacecraft,mse,feasible\n")

    for row in rows:
        f.write(
            f"{row[0]},{row[1]},{row[2]},"
            f"{row[3]},{row[4]}\n"
        )

print("\nKANDIDATI ME MSE ME TE ULET:")
for row in rows[:10]:
    print(row)

print(f"\nCSV saved: {CSV_PATH}")