from pathlib import Path
import csv
import numpy as np
from lta_udp import udp

# Fixed-count Large Neighborhood Search: destroy several craft and repair
# their orbit assignments. No crossover or simulated-annealing acceptance.
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SEED42 = RESULTS / "best_phase_fine_42.npy"
SEED43 = RESULTS / "best_solution_43.npy"
REMOVAL_CSV = RESULTS / "single_removal_analysis.csv"
OUTPUT = RESULTS / "lns_best_42.npy"

ITERATIONS = 6000
PHASE_TRIALS = 8
RNG = np.random.default_rng(42026)
TAU = 2 * np.pi


def evaluate(x):
    _, count, mse = udp.fitness(x, postprocess=True)
    return int(count), float(mse)


def remove_one(x, orbit, slot):
    y = x.copy()
    count = int(round(y[orbit]))
    if count <= 0 or slot < 0 or slot >= count:
        return None
    start = udp.num_orbits + orbit * udp.max_per_orbit
    last = start + count - 1
    if slot != count - 1:
        y[start + slot] = y[last]
    y[orbit] -= 1
    return y


def add_one(x, orbit, phase):
    y = x.copy()
    count = int(round(y[orbit]))
    if count >= udp.max_per_orbit:
        return None
    start = udp.num_orbits + orbit * udp.max_per_orbit
    y[start + count] = float(phase) % TAU
    y[orbit] += 1
    return y


def destroy_repair(base, k):
    y = base.copy()
    removed_phases = []
    for _ in range(k):
        occupied = np.flatnonzero(np.rint(y[:udp.num_orbits]).astype(int) > 0)
        if not len(occupied):
            return base.copy()
        donor = int(RNG.choice(occupied))
        cnt = int(round(y[donor]))
        slot = int(RNG.integers(0, cnt))
        phase_start = udp.num_orbits + donor * udp.max_per_orbit
        removed_phases.append(float(y[phase_start + slot]))
        y = remove_one(y, donor, slot)

    # Repair same spacecraft count, prioritizing currently empty orbits.
    for phase in removed_phases:
        counts = np.rint(y[:udp.num_orbits]).astype(int)
        available = np.flatnonzero(counts < udp.max_per_orbit)
        if not len(available):
            return base.copy()
        unused = available[counts[available] == 0]
        receiver = int(RNG.choice(unused if len(unused) and RNG.random() < 0.65 else available))
        inherited = phase if RNG.random() < 0.7 else float(RNG.uniform(0, TAU))
        y = add_one(y, receiver, inherited)
    return y


def phase_refine(x, trials):
    current = x.copy()
    _, best = evaluate(current)
    active = []
    for orbit in range(udp.num_orbits):
        count = int(round(current[orbit]))
        start = udp.num_orbits + orbit * udp.max_per_orbit
        active.extend(range(start, start + count))
    radii = [0.002, 0.01, 0.04, 0.15, 0.4, 0.9, np.pi]
    for _ in range(trials):
        if not active:
            break
        child = current.copy()
        index = int(RNG.choice(active))
        radius = float(RNG.choice(radii))
        child[index] = (child[index] + RNG.uniform(-radius, radius)) % TAU
        count, mse = evaluate(child)
        if count == 42 and mse < best - 1e-12:
            current, best = child, mse
    return current, best


def load_seeds():
    seeds = []
    if SEED42.exists():
        seeds.append(np.load(SEED42).copy())
    if SEED43.exists() and REMOVAL_CSV.exists():
        x43 = np.load(SEED43).copy()
        with open(REMOVAL_CSV, newline="", encoding="utf-8") as f:
            rows = sorted(csv.DictReader(f), key=lambda row: float(row["mse"]))
        for row in rows[:30]:
            candidate = remove_one(x43, int(row["orbit"]), int(row["removed_slot"]))
            if candidate is not None and evaluate(candidate)[0] == 42:
                seeds.append(candidate)
    valid = [(evaluate(x)[1], x) for x in seeds if evaluate(x)[0] == 42]
    if not valid:
        raise FileNotFoundError("Need best_phase_fine_42.npy or best_solution_43.npy plus single_removal_analysis.csv")
    valid.sort(key=lambda item: item[0])
    return [x.copy() for _, x in valid[:12]]


def main():
    pool = load_seeds()
    best_x = min(pool, key=lambda x: evaluate(x)[1]).copy()
    best_x, best_mse = phase_refine(best_x, 120)
    np.save(OUTPUT, best_x)
    current_x, current_mse = best_x.copy(), best_mse
    stagnation = 0
    improvements = 0

    print("=" * 58)
    print("LARGE-NEIGHBORHOOD SEARCH | 42 SPACECRAFT")
    print(f"Starting MSE: {best_mse:.12f}")
    print(f"Iterations: {ITERATIONS}")
    print(f"Output: {OUTPUT}")
    print("=" * 58)

    for it in range(1, ITERATIONS + 1):
        k = int(RNG.integers(2, 7)) if stagnation < 80 else int(RNG.integers(4, 11))
        candidate = destroy_repair(current_x, k)
        count, mse = evaluate(candidate)
        if count == 42:
            candidate, mse = phase_refine(candidate, PHASE_TRIALS)

        # Strict greedy acceptance, with restart/diversification.
        if count == 42 and mse < current_mse - 1e-12:
            current_x, current_mse = candidate.copy(), mse
            stagnation = 0
        else:
            stagnation += 1

        if count == 42 and mse < best_mse - 1e-12:
            best_x, best_mse = candidate.copy(), mse
            current_x, current_mse = best_x.copy(), best_mse
            improvements += 1
            np.save(OUTPUT, best_x)
            print(f"NEW BEST | iter={it} | MSE={best_mse:.12f} | #{improvements}")

        if it % 250 == 0:
            current_x, current_mse = best_x.copy(), best_mse
            print(f"Progress {it}/{ITERATIONS} | best MSE={best_mse:.12f} | stagnant={stagnation}")

    count, mse = evaluate(best_x)
    np.save(OUTPUT, best_x)
    print("\nFINAL")
    print(f"Spacecraft: {count}")
    print(f"MSE: {mse:.12f}")
    print(f"Feasible: {mse <= udp.mse_thresh}")
    print(f"Improvements: {improvements}")
    print(f"Saved: {OUTPUT}")


if __name__ == "__main__":
    main()
