"""Plot the timings written by efie_lu_{low,high}frequency.jl over N.

    python3 example/plot_efie_lu.py lowfrequency
"""
import sys
import numpy as np
import matplotlib.pyplot as plt

case = sys.argv[1] if len(sys.argv) > 1 else "lowfrequency"
here = __file__.rsplit("/", 1)[0]
# The first row includes precompilation.
d = np.genfromtxt(f"{here}/efie_lu_{case}.txt", names=True)[1:]

N = d["N"]
# LU and ldiv include the setup of their workspaces.
series = [
    ("assembly", d["tassembly"], "#2a78d6"),
    ("LU", d["tws_lu"] + d["tlu"], "#eb6834"),
    ("ldiv", d["tws_solve"] + d["tsolve"], "#1baf7a"),
]

fig, ax = plt.subplots(figsize=(6.4, 4.4), constrained_layout=True)
offsets = {"assembly": 7, "LU": -7, "ldiv": 0}
for label, t, c in series:
    ax.plot(N, t, "-o", color=c, lw=2, ms=6, mec="white", mew=1.5, label=label)
    ax.annotate(f"{label} {t[-1]:.0f} s", (N[-1], t[-1]), xytext=(8, offsets[label]), textcoords="offset points", va="center", fontsize=9)

ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xticks(N)
ax.set_xticklabels([f"{int(n/1000)}k" for n in N])
ax.minorticks_off()
ax.set_xlim(N[0] * 0.9, N[-1] * 2.4)
ax.set_xlabel("N (unknowns)")
ax.set_ylabel("time (s)")
ax.set_title(f"EFIE hierarchical LU, {case[:-9]} frequency (LU on {int(d['ntasks'][0])} tasks)", loc="left", fontsize=11)
ax.grid(True, color="0.9", lw=0.8)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, loc="upper left")
out = f"{here}/efie_lu_{case}.png"
fig.savefig(out, dpi=160)
print(out)
