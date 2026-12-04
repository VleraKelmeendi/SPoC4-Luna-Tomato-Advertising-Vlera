"""
Advanced local-search experiment for ESA SpOC4 Luna Tomato Advertising.

Safety:
- Loads the known feasible 43-spacecraft chromosome.
- Never overwrites best_solution_43.npy.
- Saves 42-spacecraft results under separate filenames.
- Uses the official UDP fitness() for every score.

Run from the project root in the luna conda environment:
    python src/optimizer_advanced.py
"""

from pathlib import Path
import numpy as np

from lta_udp import celestial_morse_code

MAX_PER_ORBIT = 5
MSE_LIMIT = 0.05
TARGET_SPACECRAFT = 42

# Runtime knobs. Increase carefully after a first successful run.
SHORTLIST_REMOVALS = 3
PHASE_GRID_POINTS = 12
PHASE_PASSES = 2
RANDOM_RESTARTS = 1
RNG_SEED = 20261204

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
BASE_FILE = RESULTS / "best_solution_43.npy"
CANDIDATE_FILE = RESULTS / f"best_solution_{TARGET_SPACECRAFT}_advanced_candidate.npy"
FEASIBLE_FILE = RESULTS / f"best_solution_{TARGET_SPACECRAFT}_advanced_feasible.npy"
LOG_FILE = RESULTS / f"advanced_{TARGET_SPACECRAFT}_search_log.txt"


def score(udp, chromosome):
    """Return (spacecraft count, mse) using the UDP's official evaluator."""
    _, count, mse = udp.fitness(chromosome, postprocess=True)
    return int(count), float(mse)


def active_phase_indices(udp, selections):
    """Phase chromosome indices corresponding to currently selected spacecraft."""
    n = udp.num_orbits
    indices = []
    for orbit_idx, amount in enumerate(selections):
        for slot in range(int(amount)):
            indices.append(n + orbit_idx * MAX_PER_ORBIT + slot)
    return indices


def make_42_removal_candidates(udp, base):
    """Generate each one-spacecraft removal from the 43-spacecraft seed."""
    selections = np.rint(base[:udp.num_orbits]).astype(int)
    phase_genes = base[udp.num_orbits:].copy()
    candidates = []

    # Phase genes are laid out in orbit-major blocks of five. Guard explicitly
    # against a malformed/short chromosome instead of allowing an empty slice.
    expected_phase_count = udp.num_orbits * MAX_PER_ORBIT
    if phase_genes.size != expected_phase_count:
        raise ValueError(
            f"Chromosome phase section has {phase_genes.size} genes; "
            f"expected {expected_phase_count}. Check the .npy seed format."
        )

    for orbit_idx in np.flatnonzero(selections > 0):
        orbit_idx = int(orbit_idx)
        phase_start = udp.num_orbits + orbit_idx * MAX_PER_ORBIT
        orbit_phases = base[phase_start:phase_start + MAX_PER_ORBIT].copy()

        # Consider dropping each active slot, while compacting only the used
        # phase genes within this orbit. This keeps phase block offsets valid.
        active_slots = int(selections[orbit_idx])
        for slot in range(active_slots):
            new_sel = selections.copy()
            new_sel[orbit_idx] -= 1

            chromosome = base.copy()
            chromosome[:udp.num_orbits] = new_sel

            compacted = orbit_phases.copy()
            compacted[:active_slots - 1] = np.delete(orbit_phases[:active_slots], slot)
            compacted[active_slots - 1] = 0.0
            chromosome[phase_start:phase_start + MAX_PER_ORBIT] = compacted

            count, mse = score(udp, chromosome)
            candidates.append((mse, chromosome, orbit_idx, slot))
            print(f"Drop orbit {orbit_idx} slot {slot}: {count} SC, MSE={mse:.10f}")

    candidates.sort(key=lambda item: item[0])
    return candidates


def phase_coordinate_search(udp, chromosome, rng, grid_points, passes):
    """Coordinate descent over active phase genes using a full-circle grid."""
    best = chromosome.copy()
    count, best_mse = score(udp, best)
    phase_indices = active_phase_indices(
        udp, np.rint(best[:udp.num_orbits]).astype(int)
    )
    grid = np.linspace(0.0, 2.0 * np.pi, grid_points, endpoint=False)

    for pass_no in range(1, passes + 1):
        rng.shuffle(phase_indices)
        improved_this_pass = 0
        print(f"\nPhase pass {pass_no}/{passes} | current MSE={best_mse:.10f}")

        for step_no, gene_idx in enumerate(phase_indices, start=1):
            old_phase = float(best[gene_idx])
            local_best_phase = old_phase
            local_best_mse = best_mse

            # Include the current value in addition to the evenly spaced grid.
            for phase in grid:
                trial = best.copy()
                trial[gene_idx] = phase
                _, trial_mse = score(udp, trial)
                if trial_mse < local_best_mse - 1e-12:
                    local_best_mse = trial_mse
                    local_best_phase = float(phase)

            if local_best_mse < best_mse - 1e-12:
                best[gene_idx] = local_best_phase
                best_mse = local_best_mse
                improved_this_pass += 1

            if step_no % 5 == 0 or step_no == len(phase_indices):
                print(
                    f"  phase genes {step_no}/{len(phase_indices)} | "
                    f"MSE={best_mse:.10f} | changes={improved_this_pass}"
                )

        if improved_this_pass == 0:
            print("No phase improvements this pass; stopping coordinate search.")
            break

    return best, best_mse


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    if not BASE_FILE.exists():
        raise FileNotFoundError(
            f"Could not find {BASE_FILE}\n"
            "Ensure the known feasible best_solution_43.npy is in the project's results folder."
        )

    rng = np.random.default_rng(RNG_SEED)
    udp = celestial_morse_code(data_dir=ROOT / "data")

    base = np.load(BASE_FILE)
    base = np.asarray(base, dtype=float).copy()
    base[:udp.num_orbits] = np.rint(base[:udp.num_orbits])

    base_count, base_mse = score(udp, base)
    print("=" * 68)
    print(f"BASE SEED: {base_count} spacecraft | MSE={base_mse:.10f}")
    print(f"Target: {TARGET_SPACECRAFT} spacecraft | feasibility MSE <= {MSE_LIMIT}")
    print(f"Output candidate: {CANDIDATE_FILE}")
    print("=" * 68)

    if base_count != TARGET_SPACECRAFT + 1:
        raise ValueError(
            f"Expected seed with {TARGET_SPACECRAFT + 1} spacecraft, got {base_count}. "
            "Change TARGET_SPACECRAFT or choose the correct seed file."
        )

    removals = make_42_removal_candidates(udp, base)
    shortlist = removals[:SHORTLIST_REMOVALS]
    print("\nTop removal candidates before phase refinement:")
    for rank, (mse, _, orbit, slot) in enumerate(shortlist, start=1):
        print(f"  {rank}. orbit {orbit}, slot {slot}, MSE={mse:.10f}")

    best_chromosome = shortlist[0][1].copy()
    best_mse = shortlist[0][0]

    # Try phase-coordinate refinement on a small shortlist; preserve all logs.
    for rank, (initial_mse, chromosome, orbit, slot) in enumerate(shortlist, start=1):
        print("\n" + "=" * 68)
        print(f"REFINING CANDIDATE {rank}/{len(shortlist)} "
              f"(removed orbit {orbit}, slot {slot}; start MSE={initial_mse:.10f})")
        refined, refined_mse = phase_coordinate_search(
            udp, chromosome, rng, PHASE_GRID_POINTS, PHASE_PASSES
        )
        if refined_mse < best_mse:
            best_chromosome = refined.copy()
            best_mse = refined_mse

        np.save(CANDIDATE_FILE, best_chromosome)
        print(f"Saved current best candidate: MSE={best_mse:.10f}")

    final_count, final_mse = score(udp, best_chromosome)
    np.save(CANDIDATE_FILE, best_chromosome)

    summary = (
        f"Advanced local search finished\n"
        f"Spacecraft: {final_count}\n"
        f"MSE: {final_mse:.12f}\n"
        f"Feasible (MSE <= {MSE_LIMIT}): {final_mse <= MSE_LIMIT}\n"
        f"Candidate file: {CANDIDATE_FILE.name}\n"
        f"Base file untouched: {BASE_FILE.name}\n"
    )
    print("\n" + summary)

    LOG_FILE.write_text(summary, encoding="utf-8")

    if final_mse <= MSE_LIMIT:
        np.save(FEASIBLE_FILE, best_chromosome)
        print(f"FEASIBLE RESULT SAVED: {FEASIBLE_FILE}")
    else:
        print(
            "This 42-spacecraft candidate is not feasible yet. "
            "The safe 43-spacecraft solution remains untouched."
        )


if __name__ == "__main__":
    main()
