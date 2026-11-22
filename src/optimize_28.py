import numpy as np
import random
from lta_udp import celestial_morse_code

MAX_PER_ORBIT = 5
PHASE_MAX = 2 * np.pi
MSE_LIMIT = 0.05

RESTARTS = 100
PHASE_TRIALS = 100

random.seed()
np.random.seed()


def evaluate(udp, solution):
    result = udp.fitness(solution, postprocess=True)
    return int(result[1]), float(result[2])


def remove_spacecraft(solution, udp, orbit, index):
    candidate = solution.copy()
    count = int(candidate[orbit])

    start = udp.num_orbits + orbit * MAX_PER_ORBIT
    last = start + count - 1
    removed = start + index

    if index != count - 1:
        candidate[removed] = candidate[last]

    candidate[last] = 0.0
    candidate[orbit] -= 1

    return candidate


def optimize_phases(udp, solution, trials=PHASE_TRIALS):
    best = solution.copy()
    _, best_mse = evaluate(udp, best)

    active = []

    for orbit in range(udp.num_orbits):
        count = int(best[orbit])
        start = udp.num_orbits + orbit * MAX_PER_ORBIT

        for i in range(count):
            active.append(start + i)

    for _ in range(trials):
        if not active:
            break

        candidate = best.copy()
        index = random.choice(active)

        if random.random() < 0.5:
            candidate[index] = random.uniform(0, PHASE_MAX)
        else:
            candidate[index] = (
                candidate[index] + random.uniform(-0.5, 0.5)
            ) % PHASE_MAX

        _, mse = evaluate(udp, candidate)

        if mse < best_mse:
            best = candidate.copy()
            best_mse = mse

    return best


def main():
    udp = celestial_morse_code()

    current = np.load(
        "results/best_solution_60_backup.npy"
    )

    count, mse = evaluate(udp, current)

    print("Starting:", count, "spacecraft")
    print("MSE:", mse)

    best_feasible = current.copy()

    target = count - 1

    while target >= 1:

        print(f"\nSearching for {target} spacecraft...")
        found = False

        # Try different random removals
        for restart in range(1, RESTARTS + 1):

            candidate = best_feasible.copy()

            counts = candidate[:udp.num_orbits].astype(int)
            active_orbits = np.where(counts > 0)[0]

            if len(active_orbits) == 0:
                break

            orbit = random.choice(active_orbits.tolist())
            index = random.randrange(int(candidate[orbit]))

            candidate = remove_spacecraft(
                candidate, udp, orbit, index
            )

            candidate = optimize_phases(
                udp, candidate, PHASE_TRIALS
            )

            new_count, new_mse = evaluate(udp, candidate)

            print(
                f"Trial {restart}/{RESTARTS} | "
                f"{new_count} spacecraft | MSE={new_mse:.8f}"
            )

            if new_count == target and new_mse <= MSE_LIMIT:

                best_feasible = candidate.copy()
                found = True

                np.save(
                    "results/best_solution_search_fast.npy",
                    best_feasible
                )

                print("\n!!! FEASIBLE SOLUTION FOUND !!!")
                print("Spacecraft:", new_count)
                print("MSE:", new_mse)
                print("Saved safely!")

                break

        if not found:
            print(f"\nNo solution found for {target}.")
            print("Keeping previous feasible solution.")
            break

        target -= 1

    final_count, final_mse = evaluate(udp, best_feasible)

    print("\n" + "=" * 50)
    print("BEST FEASIBLE RESULT")
    print("=" * 50)
    print("Spacecraft:", final_count)
    print("MSE:", final_mse)
    print("Feasible:", final_mse <= MSE_LIMIT)


if __name__ == "__main__":
    main()