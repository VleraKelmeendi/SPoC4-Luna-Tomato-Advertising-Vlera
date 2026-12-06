import os, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- vendos këtu ----
SRC = "/kaggle/working/best_solution_42_v2.npy"   # zgjidhja që do ta ruash
TAG = "42"                                         # për emrat e file-ave
OUT = "/kaggle/working"
# ---------------------

x = np.load(SRC).astype(float)

# llogaritje zyrtare nga udp
f, num_sc, mse = udp.fitness(x, postprocess=True)
valid = bool(mse <= udp.mse_thresh)

# sinjali i rindërtuar (njësoj si në fitness)
selections, phases = udp._decode_chromosome(x)
A = udp._build_occultation_matrix(selections, phases)
rec = np.clip(A @ np.ones(A.shape[1]), 0, 1)
errors = int(np.sum((rec - udp.target_signal) ** 2))

print(f"spacecraft: {int(num_sc)} | MSE: {mse} | valid: {valid} | mostra gabim: {errors}")
assert valid, "Kjo zgjidhje NUK është valide, nuk e ruaj si finale."

def safe_path(name):
    p = os.path.join(OUT, name)
    assert not os.path.exists(p), f"{p} ekziston tashmë, nuk e mbishkruaj"
    return p

# 1) chromosome
np.save(safe_path(f"best_solution_{TAG}_final.npy"), x)

# 2) rezultatet me tekst
with open(safe_path(f"results_{TAG}.txt"), "w") as fh:
    fh.write(f"Spacecraft: {int(num_sc)}\n")
    fh.write(f"MSE: {mse}\n")
    fh.write(f"MSE threshold: {udp.mse_thresh}\n")
    fh.write(f"Valid: {valid}\n")
    fh.write(f"Objective (udp.fitness): {f[0]}\n")
    fh.write(f"Mostra te gabuara: {errors} nga {len(udp.target_signal)}\n")
    used = [(o, int(selections[o])) for o in range(len(selections)) if selections[o] > 0]
    fh.write(f"Orbitat e perdorura (indeksi, numri): {used}\n")

# 3) CSV për vizualizim
t = np.asarray(udp.t)
np.savetxt(safe_path(f"visualization_{TAG}.csv"),
           np.column_stack([t, udp.target_signal, rec]),
           delimiter=",", header="time_days,target,reconstructed", comments="")

# 4) PNG
fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
a1.plot(t, udp.target_signal); a1.set_title("Target Morse Signal"); a1.grid(True)
a2.plot(t, rec); a2.grid(True)
a2.set_title(f"Reconstructed | #{int(num_sc)} spacecraft | MSE {mse:.5f}")
a2.set_xlabel("Time (days)")
plt.tight_layout()
fig.savefig(safe_path(f"visualization_{TAG}.png"), dpi=150)
plt.close(fig)

print("U ruajtën:", sorted(p for p in os.listdir(OUT) if TAG in p))