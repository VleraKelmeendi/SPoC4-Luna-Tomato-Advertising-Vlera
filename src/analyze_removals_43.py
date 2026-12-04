
from pathlib import Path
import csv
import numpy as np

from lta_udp import udp


# Project folders
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

# Load the safe 43-spacecraft solution
solution_path = RESULTS / "best_solution_43.npy"
x43 = np.load(solution_path).copy()

# Check original solution
base_fitness, base_count, base_mse = udp.fitness(x43, postprocess=True)

print("=" * 55)
print("BASE SOLUTION")
print("=" * 55)
print(f"Spacecraft: {base_count}")
print(f"MSE: {base_mse:.12f}")
print(f"Feasible: {base_mse <= udp.mse_thresh}")

results = []

# Test removing every active spacecraft individually
for orbit_idx in range(udp.num_orbits):

    selection = int(round(x43[orbit_idx]))

    if selection == 0:
        continue

    for slot in range(selection):

        candidate = x43.copy()

        # Phase positions for this orbit
        phase_start = udp.num_orbits + orbit_idx * udp.max_per_orbit
        phase_to_remove = phase_start + slot
        last_active_phase = phase_start + selection - 1

        # Move the last active phase into the removed slot
        if slot != selection - 1:
            candidate[phase_to_remove] = candidate[last_active_phase]

        # Remove one spacecraft
        candidate[orbit_idx] -= 1

        fitness, count, mse = udp.fitness(
            candidate,
            postprocess=True
        )

        results.append({
            "orbit": orbit_idx,
            "removed_slot": slot,
            "spacecraft": int(count),
            "mse": float(mse),
            "feasible": bool(mse <= udp.mse_thresh),
            "candidate": candidate
        })

        print(
            f"Orbit {orbit_idx:3d} | "
            f"Slot {slot} | "
            f"MSE {mse:.12f} | "
            f"Feasible: {mse <= udp.mse_thresh}"
        )

# Sort by lowest MSE
results.sort(key=lambda item: item["mse"])

# Save a CSV report
csv_path = RESULTS / "single_removal_analysis.csv"

with open(csv_path, "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow([
        "orbit",
        "removed_slot",
        "spacecraft",
        "mse",
        "feasible"
    ])

    for item in results:
        writer.writerow([
            item["orbit"],
            item["removed_slot"],
            item["spacecraft"],
            item["mse"],
            item["feasible"]
        ])

# Save the best single-removal candidate separately
best = results[0]
candidate_path = RESULTS / "best_single_removal_42.npy"
np.save(candidate_path, best["candidate"])

print("\n" + "=" * 55)
print("TOP 10 REMOVAL CANDIDATES")
print("=" * 55)

for rank, item in enumerate(results[:10], start=1):
    print(
        f"{rank:2d}. Orbit {item['orbit']:3d} | "
        f"Slot {item['removed_slot']} | "
        f"MSE={item['mse']:.12f} | "
        f"Feasible={item['feasible']}"
    )

print("\nSaved report:", csv_path)
print("Saved best candidate:", candidate_path)
