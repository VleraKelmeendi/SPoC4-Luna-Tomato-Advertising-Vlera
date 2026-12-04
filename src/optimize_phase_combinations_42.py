
from pathlib import Path
import csv
import numpy as np
from lta_udp import udp

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

SEED_43 = RESULTS / "best_solution_43.npy"
SEED_42 = RESULTS / "best_phase_fine_42.npy"
CSV_PATH = RESULTS / "single_removal_analysis.csv"

OUTPUT_PATH = RESULTS / "hybrid_best_42.npy"

POPULATION_SIZE = 8
ITERATIONS = 10000
RANDOM_SEED = 2026

rng = np.random.default_rng(RANDOM_SEED)

x43 = np.load(SEED_43).copy()
x42 = np.load(SEED_42).copy()

def evaluate(x):
    _, count, mse = udp.fitness(x, postprocess=True)
    return count, mse

def remove_spacecraft(x, orbit, slot):
    candidate = x.copy()

    count = int(round(candidate[orbit]))

    if count <= 0 or slot >= count:
        return None

    phase_start = udp.num_orbits + orbit * udp.max_per_orbit
    removed_index = phase_start + slot
    last_index = phase_start + count - 1

    if slot != count - 1:
        candidate[removed_index] = candidate[last_index]

    candidate[orbit] -= 1

    return candidate

def mutate(candidate):
    child = candidate.copy()

    # 65% orbit transfer, 35% phase mutation
    if rng.random() < 0.65:

        donors = [
            i for i in range(udp.num_orbits)
            if int(round(child[i])) > 0
        ]

        receivers = [
            i for i in range(udp.num_orbits)
            if int(round(child[i])) < udp.max_per_orbit
        ]

        if donors and receivers:

            donor = int(rng.choice(donors))
            possible_receivers = [
                i for i in receivers if i != donor
            ]

            if possible_receivers:

                receiver = int(rng.choice(possible_receivers))

                donor_count = int(round(child[donor]))
                receiver_count = int(round(child[receiver]))

                donor_start = (
                    udp.num_orbits + donor * udp.max_per_orbit
                )

                receiver_start = (
                    udp.num_orbits + receiver * udp.max_per_orbit
                )

                slot = int(rng.integers(0, donor_count))

                removed_index = donor_start + slot
                last_index = donor_start + donor_count - 1

                transferred_phase = child[removed_index]

                if slot != donor_count - 1:
                    child[removed_index] = child[last_index]

                child[donor] -= 1
                child[receiver] += 1

                new_phase_index = receiver_start + receiver_count

                # 50% inherited phase, 50% random phase
                if rng.random() < 0.5:
                    child[new_phase_index] = transferred_phase
                else:
                    child[new_phase_index] = rng.uniform(
                        0, 2 * np.pi
                    )

    else:
        # Mutate 1-3 active phases
        active_phases = []

        for orbit in range(udp.num_orbits):
            count = int(round(child[orbit]))

            for j in range(count):
                active_phases.append(
                    udp.num_orbits
                    + orbit * udp.max_per_orbit
                    + j
                )

        if active_phases:

            how_many = min(
                int(rng.integers(1, 4)),
                len(active_phases)
            )

            chosen = rng.choice(
                active_phases,
                size=how_many,
                replace=False
            )

            for index in chosen:

                step = rng.choice([
                    0.001,
                    0.005,
                    0.02,
                    0.08,
                    0.2,
                    0.5,
                    1.0
                ])

                child[index] = (
                    child[index]
                    + rng.uniform(-step, step)
                ) % (2 * np.pi)

    return child

def crossover(parent_a, parent_b):
    child = parent_a.copy()

    counts_a = np.rint(
        parent_a[:udp.num_orbits]
    ).astype(int)

    counts_b = np.rint(
        parent_b[:udp.num_orbits]
    ).astype(int)

    # Mix orbit counts from both parents
    new_counts = np.where(
        rng.random(udp.num_orbits) < 0.5,
        counts_a,
        counts_b
    )

    # Keep total spacecraft exactly 42
    total = int(np.sum(new_counts))

    while total > 42:

        possible = np.where(new_counts > 0)[0]

        orbit = int(rng.choice(possible))

        new_counts[orbit] -= 1
        total -= 1

    while total < 42:

        possible = np.where(
            new_counts < udp.max_per_orbit
        )[0]

        orbit = int(rng.choice(possible))

        new_counts[orbit] += 1
        total += 1

    child[:udp.num_orbits] = new_counts

    # Inherit phase values by orbit and active slot
    for orbit in range(udp.num_orbits):

        phase_start = (
            udp.num_orbits + orbit * udp.max_per_orbit
        )

        count = int(new_counts[orbit])

        for j in range(count):

            phase_index = phase_start + j

            if rng.random() < 0.5:
                child[phase_index] = parent_a[phase_index]
            else:
                child[phase_index] = parent_b[phase_index]

    return child

# --------------------------------------------------
# INITIAL POPULATION
# --------------------------------------------------

population = [x42.copy()]

with open(CSV_PATH, newline="") as f:

    rows = sorted(
        csv.DictReader(f),
        key=lambda row: float(row["mse"])
    )

for row in rows:

    orbit = int(row["orbit"])
    slot = int(row["removed_slot"])

    candidate = remove_spacecraft(x43, orbit, slot)

    if candidate is None:
        continue

    count, mse = evaluate(candidate)

    if count == 42:
        population.append(candidate)

    if len(population) >= POPULATION_SIZE:
        break

# Fill population with mutated variants
while len(population) < POPULATION_SIZE:

    parent = population[
        int(rng.integers(0, len(population)))
    ]

    child = mutate(parent)

    count, mse = evaluate(child)

    if count == 42:
        population.append(child)

scores = [
    evaluate(individual)[1]
    for individual in population
]

best_index = int(np.argmin(scores))

best_x = population[best_index].copy()
best_mse = scores[best_index]

current_x = best_x.copy()
current_mse = best_mse

print("=" * 60)
print("HYBRID GA + SA + LOCAL SEARCH")
print("=" * 60)
print(f"Population: {len(population)}")
print(f"Starting best MSE: {best_mse:.12f}")
print(f"Iterations: {ITERATIONS}")

improvements = 0
accepted = 0

# --------------------------------------------------
# HYBRID SEARCH
# --------------------------------------------------

for iteration in range(1, ITERATIONS + 1):

    # Genetic parent selection
    parent_a = population[
        int(rng.integers(0, len(population)))
    ]

    parent_b = population[
        int(rng.integers(0, len(population)))
    ]

    child = crossover(parent_a, parent_b)

    # Mutation + local search
    child = mutate(child)

    _, child_mse = evaluate(child)

    progress = iteration / ITERATIONS

    temperature = 0.004 * (
        (0.0003 / 0.004) ** progress
    )

    # Simulated annealing acceptance
    delta = child_mse - current_mse

    if delta <= 0:

        accept = True

    else:

        probability = np.exp(
            -delta / max(temperature, 1e-12)
        )

        accept = rng.random() < probability

    if accept:

        current_x = child.copy()
        current_mse = child_mse
        accepted += 1

    # Elitism: update global best
    if child_mse < best_mse - 1e-12:

        best_x = child.copy()
        best_mse = child_mse
        improvements += 1

        np.save(OUTPUT_PATH, best_x)

        print(
            f"NEW BEST | Iteration {iteration} | "
            f"MSE={best_mse:.12f} | "
            f"Improvement #{improvements}"
        )

    # Replace worst individual if child is better
    worst_index = int(np.argmax(scores))

    if child_mse < scores[worst_index]:

        population[worst_index] = child.copy()
        scores[worst_index] = child_mse

    # Diversification restart from global best
    if iteration % 500 == 0:

        current_x = best_x.copy()
        current_mse = best_mse

        print(
            f"Progress {iteration}/{ITERATIONS} | "
            f"Best MSE: {best_mse:.12f} | "
            f"Accepted: {accepted}"
        )

# --------------------------------------------------
# FINAL
# --------------------------------------------------

np.save(OUTPUT_PATH, best_x)

final_count, final_mse = evaluate(best_x)

print("\n" + "=" * 60)
print("HYBRID FINAL RESULT")
print("=" * 60)
print(f"Spacecraft: {final_count}")
print(f"MSE: {final_mse:.12f}")
print(f"Feasible: {final_mse <= udp.mse_thresh}")
print(f"Improvements: {improvements}")
print(f"Accepted moves: {accepted}")
print(f"Saved: {OUTPUT_PATH}")
