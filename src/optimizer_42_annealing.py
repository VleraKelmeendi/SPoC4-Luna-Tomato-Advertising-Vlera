import numpy as np
import random
import math
from pathlib import Path

MAX_PER_ORBIT = 5
PHASE_MAX = 2 * np.pi
FEASIBILITY_LIMIT = 0.05


def phase_index(udp, orbit, slot):
    return udp.num_orbits + orbit * MAX_PER_ORBIT + slot


def remove_spacecraft(solution, udp, orbit, slot):
    candidate = solution.copy()
    count = int(candidate[orbit])
    if count < 1 or slot < 0 or slot >= count:
        raise ValueError("Invalid spacecraft slot.")
    last_slot = count - 1
    chosen_gene = phase_index(udp, orbit, slot)
    last_gene = phase_index(udp, orbit, last_slot)
    if slot != last_slot:
        candidate[chosen_gene] = candidate[last_gene]
    candidate[last_gene] = 0.0
    candidate[orbit] -= 1
    return candidate


def measure(udp, solution):
    result = udp.fitness(solution, postprocess=True)
    spacecraft = int(np.asarray(result[1]).item())
    mse = float(np.asarray(result[2]).item())
    objective = float(np.asarray(result[0][0]).item())
    return spacecraft, mse, objective


def mutate_phase(solution, udp, rng):
    candidate = solution.copy()
    active_orbits = np.flatnonzero(candidate[:udp.num_orbits] > 0)
    if active_orbits.size == 0:
        return candidate
    orbit = int(rng.choice(active_orbits))
    slot = rng.randrange(int(candidate[orbit]))
    gene = phase_index(udp, orbit, slot)
    old_phase = float(candidate[gene])
    r = rng.random()
    if r < 0.08:
        candidate[gene] = rng.uniform(0.0, PHASE_MAX)
    elif r < 0.70:
        jump = rng.choice([0.01, 0.025, 0.05, 0.10, 0.20])
        candidate[gene] = (old_phase + rng.uniform(-jump, jump)) % PHASE_MAX
    else:
        jump = rng.choice([0.35, 0.70, 1.20, 2.00])
        candidate[gene] = (old_phase + rng.uniform(-jump, jump)) % PHASE_MAX
    return candidate


def mutate_orbit_assignment(solution, udp, rng):
    counts = solution[:udp.num_orbits].astype(int)
    sources = np.flatnonzero(counts > 0)
    targets = np.flatnonzero(counts < MAX_PER_ORBIT)
    if sources.size == 0 or targets.size == 0:
        return mutate_phase(solution, udp, rng)
    source = int(rng.choice(sources))
    valid_targets = targets[targets != source]
    if valid_targets.size == 0:
        return mutate_phase(solution, udp, rng)
    target = int(rng.choice(valid_targets))
    source_slot = rng.randrange(int(counts[source]))
    candidate = remove_spacecraft(solution, udp, source, source_slot)
    target_slot = int(candidate[target])
    candidate[target] += 1
    candidate[phase_index(udp, target, target_slot)] = rng.uniform(0.0, PHASE_MAX)
    return candidate


def main():
    from lta_udp import celestial_morse_code

    project_folder = Path(__file__).resolve().parents[1]
    results_folder = project_folder / "results"
    input_path = results_folder / "best_solution_42.npy"
    output_path = results_folder / "best_solution_42_sa_v2.npy"
    checkpoint_path = results_folder / "best_solution_42_sa_v2_checkpoint.npy"
    if not input_path.exists():
        raise FileNotFoundError(f"Missing input candidate: {input_path}")

    print("Initializing UDP...", flush=True)
    udp = celestial_morse_code()
    best = np.load(input_path)
    best_sc, best_mse, _ = measure(udp, best)
    if best_sc != 42:
        raise RuntimeError(f"Expected 42 spacecraft, but input has {best_sc}.")
    print(f"Starting candidate: SC={best_sc}, MSE={best_mse:.12f}", flush=True)

    current = best.copy()
    current_mse = best_mse
    rng = random.Random(20261204)
    iterations = 300
    start_temperature = 0.00020
    end_temperature = 0.00001
    accepted_since_report = 0
    improvements = 0

    for iteration in range(1, iterations + 1):
        progress = iteration / iterations
        temperature = start_temperature * (end_temperature / start_temperature) ** progress
        candidate = (
            mutate_orbit_assignment(current, udp, rng)
            if rng.random() < 0.18
            else mutate_phase(current, udp, rng)
        )
        candidate_sc, candidate_mse, _ = measure(udp, candidate)
        if candidate_sc != 42:
            continue

        delta = candidate_mse - current_mse
        accept = delta <= 0.0
        if not accept and temperature > 0:
            accept = rng.random() < math.exp(-delta / temperature)
        if accept:
            current = candidate
            current_mse = candidate_mse
            accepted_since_report += 1

        if candidate_mse < best_mse:
            best = candidate.copy()
            best_mse = candidate_mse
            improvements += 1
            np.save(checkpoint_path, best)
            print(
                f"BEST UPDATE {iteration}/{iterations}: MSE={best_mse:.12f} "
                f"| improvements={improvements}",
                flush=True,
            )
            if best_mse <= FEASIBILITY_LIMIT:
                np.save(results_folder / "best_solution_42.npy", best)
                np.save(output_path, best)
                print("FEASIBLE 42-spacecraft solution found and saved!", flush=True)
                return

        if iteration % 10 == 0:
            print(
                f"Progress {iteration}/{iterations} | current MSE={current_mse:.12f} "
                f"| best MSE={best_mse:.12f} | accepted since report={accepted_since_report}",
                flush=True,
            )
            accepted_since_report = 0

    np.save(output_path, best)
    print("\n--- FINAL BEST CANDIDATE ---", flush=True)
    final_sc, final_mse, final_obj = measure(udp, best)
    print(f"Spacecraft: {final_sc}", flush=True)
    print(f"MSE: {final_mse:.12f}", flush=True)
    print(f"Objective: {final_obj}", flush=True)
    print(f"Feasible: {final_mse <= FEASIBILITY_LIMIT}", flush=True)
    print(f"Saved to: {output_path}", flush=True)
    print(f"Checkpoint: {checkpoint_path}", flush=True)
    print("The original 43-spacecraft solution remains unchanged.", flush=True)


if __name__ == "__main__":
    main()
