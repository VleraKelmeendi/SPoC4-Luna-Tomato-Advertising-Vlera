import os
import sys
import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

from lta_udp import celestial_morse_code

udp = celestial_morse_code()

SRC = os.path.join(BASE, "results", "candidate_29_dive_E574_1796493016.npy")

# Lexo zgjidhjen
x = np.load(SRC).astype(float)

# Verifikimi zyrtar
f, num_sc, mse = udp.fitness(x, postprocess=True)

valid = bool(mse <= udp.mse_thresh)

# Rikonstrukto sinjalin
selections, phases = udp._decode_chromosome(x)
A = udp._build_occultation_matrix(selections, phases)

rec = np.clip(A @ np.ones(A.shape[1]), 0, 1)

# Mostrat e gabuara
errors = int(np.sum((rec - udp.target_signal) ** 2))

print("\n========== TESTIMI FINAL ==========")
print(f"File: {SRC}")
print(f"Numri i spacecraft: {int(num_sc)}")
print(f"MSE: {mse:.10f}")
print(f"MSE Threshold: {udp.mse_thresh}")
print(f"Valid: {valid}")
print(f"Objective: {f[0]}")
print(f"Mostrat e gabuara: {errors}")
print(f"Numri total i mostrave: {len(udp.target_signal)}")
print(
    f"Orbitat e përdorura: "
    f"{[(o, int(selections[o])) for o in range(len(selections)) if selections[o] > 0]}"
)
print("==================================")