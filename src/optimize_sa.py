import numpy as np
import random
import math

from lta_udp import celestial_morse_code
from optimizer import create_neighbor

MSE_LIMIT = 0.05

ITERATIONS = 10000
RESTARTS = 15

INITIAL_TEMP = 1.0
COOLING_RATE = 0.999


def evaluate(udp, solution):

    result = udp.fitness(
        solution,
        postprocess=True
    )

    objective = float(result[0][0])
    spacecraft = int(result[1])
    mse = float(result[2])

    return objective, spacecraft, mse


def main():

    udp = celestial_morse_code()

    # Load our safe solution
    safe_solution = np.load("results/best_solution_sa.npy")

    _, spacecraft, mse = evaluate(
        udp,
        safe_solution
    )

    best_feasible = safe_solution.copy()
    best_count = spacecraft
    best_mse = mse

    print("=" * 60)
    print("SIMULATED ANNEALING SEARCH")
    print("=" * 60)
    print("Starting spacecraft:", spacecraft)
    print("Starting MSE:", mse)
    print("=" * 60)

    for restart in range(1, RESTARTS + 1):

        print(f"\nRESTART {restart}/{RESTARTS}")

        current = best_feasible.copy()

        current_objective, current_count, current_mse = (
            evaluate(udp, current)
        )

        temperature = INITIAL_TEMP

        for iteration in range(1, ITERATIONS + 1):

            neighbor = create_neighbor(
                current,
                udp
            )

            neighbor_objective, neighbor_count, neighbor_mse = (
                evaluate(udp, neighbor)
            )

            delta = (
                neighbor_objective
                - current_objective
            )

            # Accept better solutions
            if delta < 0:

                current = neighbor.copy()
                current_objective = neighbor_objective
                current_count = neighbor_count
                current_mse = neighbor_mse

            # Sometimes accept worse solutions
            elif temperature > 1e-12:

                probability = math.exp(
                    -delta / temperature
                )

                if random.random() < probability:

                    current = neighbor.copy()
                    current_objective = neighbor_objective
                    current_count = neighbor_count
                    current_mse = neighbor_mse

            # Check feasibility
            if (
                current_mse <= MSE_LIMIT
                and current_count < best_count
            ):

                best_feasible = current.copy()
                best_count = current_count
                best_mse = current_mse

                np.save(
                    "results/best_solution_sa.npy",
                    best_feasible
                )

                print("\n*** NEW BEST FEASIBLE SOLUTION ***")
                print("Spacecraft:", best_count)
                print("MSE:", best_mse)
                print("Saved safely!")
                print("*" * 40)

            # Also improve MSE for the same count
            elif (
                current_mse <= MSE_LIMIT
                and current_count == best_count
                and current_mse < best_mse
            ):

                best_feasible = current.copy()
                best_mse = current_mse

                np.save(
                    "results/best_solution_sa.npy",
                    best_feasible
                )

                print("\n*** BETTER MSE FOUND ***")
                print("Spacecraft:", best_count)
                print("MSE:", best_mse)

            temperature *= COOLING_RATE

            if iteration % 500 == 0:

                print(
                    f"Iteration {iteration}/{ITERATIONS} | "
                    f"Current: {current_count} | "
                    f"MSE: {current_mse:.8f} | "
                    f"Best feasible: {best_count}"
                )

        print(
            f"\nRestart {restart} completed. "
            f"Best feasible: {best_count}"
        )

    print("\n" + "=" * 60)
    print("FINAL BEST FEASIBLE SOLUTION")
    print("=" * 60)

    print("Spacecraft:", best_count)
    print("MSE:", best_mse)
    print("Feasible:", best_mse <= MSE_LIMIT)

    np.save(
        "results/best_solution_sa.npy",
        best_feasible
    )

    print(
        "\nSaved to results/best_solution_sa.npy"
    )


if __name__ == "__main__":
    main()