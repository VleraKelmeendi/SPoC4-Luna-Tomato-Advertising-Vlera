"""
SpOC4 Luna Tomato Advertising — fixed-count Simulated Annealing optimizer.

Run from project root (luna environment):
    python src/optimizer_sa_42.py

Safeguards:
- Loads results/best_solution_43.npy read-only.
- Writes new files with the _sa42 suffix.
- Keeps exactly 42 spacecraft during the annealing stage.
- Reports feasibility using UDP's official MSE threshold.
"""
from pathlib import Path
import math
import time
import numpy as np

from lta_udp import celestial_morse_code

MAX_PER_ORBIT = 5
TARGET_SC = 42
SEED_FILE = Path("results/best_solution_43.npy")
OUT_CANDIDATE = Path("results/best_solution_42_sa_candidate.npy")
OUT_FEASIBLE = Path("results/best_solution_42_sa_feasible.npy")
LOG_FILE = Path("results/sa42_log.txt")

# Tune runtime vs exploration. Fitness evaluations can be costly.
ITERATIONS = 25000
REPORT_EVERY = 250
RESTARTS = 4
START_TEMP = 0.0018
END_TEMP = 0.00004
RNG_SEED = 20261204

def evaluate(udp, chromosome):
    _, count, mse = udp.fitness(chromosome, postprocess=True)
    return int(round(count)), float(mse)

def active_phase_indices(selection, n_orbits):
    """Phase genes are laid out as N orbit groups, each with 5 phase slots."""
    return [
        n_orbits + orbit * MAX_PER_ORBIT + slot
        for orbit, count in enumerate(selection)
        for slot in range(int(count))
    ]

def make_42_starts(udp, seed):
    n = udp.num_orbits
    selection = np.rint(seed[:n]).astype(int)
    phases = seed[n:].copy()
    if len(phases) != n * MAX_PER_ORBIT:
        raise ValueError(f"Unexpected phase vector length {len(phases)}; expected {n*MAX_PER_ORBIT}")
    if selection.sum() != 43:
        raise ValueError(f"Seed has {selection.sum()} spacecraft, expected 43.")

    starts = []
    for orbit in np.flatnonzero(selection > 0):
        for slot in range(selection[orbit]):
            candidate = seed.copy()
            candidate[orbit] -= 1
            # Shift active phases within this orbit left, preserving the remaining slots.
            base = n + int(orbit) * MAX_PER_ORBIT
            for j in range(slot, int(selection[orbit]) - 1):
                candidate[base + j] = candidate[base + j + 1]
            candidate[base + int(selection[orbit]) - 1] = np.random.uniform(0, 2*np.pi)
            count, mse = evaluate(udp, candidate)
            starts.append((mse, candidate))
            print(f"Drop orbit {orbit}, slot {slot}: count={count}, MSE={mse:.10f}")
    starts.sort(key=lambda x: x[0])
    return starts

def propose(udp, current, rng, step):
    n = udp.num_orbits
    proposal = current.copy()
    selection = np.rint(proposal[:n]).astype(int)
    phase_start = n
    active = active_phase_indices(selection, n)
    op = rng.random()

    # 42 SC kept constant: replace one spacecraft's orbit by another.
    if op < 0.52:
        donors = np.flatnonzero(selection > 0)
        receivers = np.flatnonzero(selection < MAX_PER_ORBIT)
        if len(donors) and len(receivers):
            donor = int(rng.choice(donors))
            receiver_choices = receivers[receivers != donor]
            if len(receiver_choices):
                receiver = int(rng.choice(receiver_choices))
                donor_count = int(selection[donor])
                # Choose an active slot from donor and compact phase slots.
                slot = int(rng.integers(0, donor_count))
                donor_base = phase_start + donor * MAX_PER_ORBIT
                moved_phase = proposal[donor_base + slot]
                for j in range(slot, donor_count - 1):
                    proposal[donor_base + j] = proposal[donor_base + j + 1]
                proposal[donor_base + donor_count - 1] = rng.uniform(0, 2*np.pi)
                receiver_slot = int(selection[receiver])
                receiver_base = phase_start + receiver * MAX_PER_ORBIT
                proposal[receiver_base + receiver_slot] = moved_phase
                proposal[receiver] -= 1
                proposal[receiver] += 1  # temporary? below apply proper donor/receiver
                proposal[donor] -= 1
                proposal[receiver] += 1
                # Phase of moved spacecraft randomized sometimes, to explore receiver's frequency.
                if rng.random() < 0.65:
                    proposal[receiver_base + receiver_slot] = rng.uniform(0, 2*np.pi)
    elif op < 0.86 and active:
        # Change phase with either a small wrapped perturbation or a broad random jump.
        idx = int(rng.choice(active))
        if rng.random() < 0.7:
            proposal[idx] = (proposal[idx] + rng.normal(0, step)) % (2*np.pi)
        else:
            proposal[idx] = rng.uniform(0, 2*np.pi)
    else:
        # Rearrange counts between two orbits; total remains constant.
        donors = np.flatnonzero(selection > 0)
        receivers = np.flatnonzero(selection < MAX_PER_ORBIT)
        if len(donors) and len(receivers):
            donor = int(rng.choice(donors))
            rc = receivers[receivers != donor]
            if len(rc):
                receiver = int(rng.choice(rc))
                proposal[donor] -= 1
                proposal[receiver] += 1
                # Assign a new phase to receiver's newly active slot.
                receiver_slot = int(selection[receiver])
                proposal[phase_start + receiver*MAX_PER_ORBIT + receiver_slot] = rng.uniform(0, 2*np.pi)

    # Guard selection integer bounds and fixed spacecraft count.
    proposal[:n] = np.rint(proposal[:n]).astype(int)
    if proposal[:n].sum() != TARGET_SC or np.any(proposal[:n] < 0) or np.any(proposal[:n] > MAX_PER_ORBIT):
        return current.copy()
    return proposal

def main():
    np.random.seed(RNG_SEED)
    rng = np.random.default_rng(RNG_SEED)
    if not SEED_FILE.exists():
        raise FileNotFoundError(f"Missing safe seed: {SEED_FILE}")
    udp = celestial_morse_code()
    seed = np.load(SEED_FILE)
    _, seed_count, seed_mse = udp.fitness(seed, postprocess=True)
    print(f"SAFE SEED: {seed_count} spacecraft | MSE={seed_mse:.10f}")
    print(f"Searching for {TARGET_SC} spacecraft, feasible MSE <= {udp.mse_thresh}")
    starts = make_42_starts(udp, seed)
    best_mse, best_x = starts[0]
    np.save(OUT_CANDIDATE, best_x)
    log_lines = [f"seed43_mse={seed_mse:.12f}", f"best42_initial_mse={best_mse:.12f}"]
    if best_mse <= udp.mse_thresh:
        np.save(OUT_FEASIBLE, best_x)
        print(f"FEASIBLE immediately! saved {OUT_FEASIBLE}")
        return

    start_pool = starts[:min(8, len(starts))]
    t0 = time.time()
    for restart in range(RESTARTS):
        current_mse, current_x = start_pool[restart % len(start_pool)]
        current_x = current_x.copy()
        current_count, current_mse = evaluate(udp, current_x)
        restart_best_mse, restart_best_x = current_mse, current_x.copy()
        print(f"\nRESTART {restart+1}/{RESTARTS}: starting MSE={current_mse:.10f}")
        for it in range(1, ITERATIONS + 1):
            fraction = (it - 1) / max(1, ITERATIONS - 1)
            temp = START_TEMP * (END_TEMP / START_TEMP) ** fraction
            step = 0.45 * (1.0 - fraction) + 0.04
            trial_x = propose(udp, current_x, rng, step)
            trial_count, trial_mse = evaluate(udp, trial_x)
            delta = trial_mse - current_mse
            accept = delta <= 0 or rng.random() < math.exp(-delta / max(temp, 1e-12))
            if accept:
                current_x, current_mse = trial_x, trial_mse
            if current_mse < restart_best_mse:
                restart_best_mse, restart_best_x = current_mse, current_x.copy()
            if restart_best_mse < best_mse:
                best_mse, best_x = restart_best_mse, restart_best_x.copy()
                np.save(OUT_CANDIDATE, best_x)
                print(f"NEW BEST: MSE={best_mse:.10f} at restart {restart+1}, iter {it}")
                log_lines.append(f"restart={restart+1},iter={it},mse={best_mse:.12f}")
                if best_mse <= udp.mse_thresh:
                    np.save(OUT_FEASIBLE, best_x)
                    print(f"\nFEASIBLE FOUND: {TARGET_SC} spacecraft | MSE={best_mse:.10f}")
                    print(f"Saved: {OUT_FEASIBLE}")
                    LOG_FILE.write_text("\n".join(log_lines), encoding="utf-8")
                    return
            if it % REPORT_EVERY == 0:
                elapsed = time.time() - t0
                print(f"Restart {restart+1} iter {it}/{ITERATIONS} | current={current_mse:.8f} | restart best={restart_best_mse:.8f} | global best={best_mse:.8f} | {elapsed/60:.1f} min")
        # Adaptive reheating: seed next restart from global best with some active phases randomized.
        if restart + 1 < RESTARTS:
            kick = best_x.copy()
            selection = np.rint(kick[:udp.num_orbits]).astype(int)
            active = active_phase_indices(selection, udp.num_orbits)
            for idx in rng.choice(active, size=max(1, len(active)//4), replace=False):
                kick[idx] = rng.uniform(0, 2*np.pi)
            count, mse = evaluate(udp, kick)
            start_pool.append((mse, kick))
            start_pool.sort(key=lambda x: x[0])
    LOG_FILE.write_text("\n".join(log_lines), encoding="utf-8")
    count, final_mse = evaluate(udp, best_x)
    print("\nSEARCH FINISHED")
    print(f"Best: {count} spacecraft | MSE={final_mse:.12f} | feasible={final_mse <= udp.mse_thresh}")
    print(f"Candidate saved: {OUT_CANDIDATE}")
    print(f"Safe 43-SC seed untouched: {SEED_FILE}")

if __name__ == "__main__":
    main()
