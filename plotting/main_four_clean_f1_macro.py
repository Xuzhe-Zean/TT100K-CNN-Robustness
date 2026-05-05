import os
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# Data: clean-test Macro F1 comparison of four training regimes
# ============================================================

models = ["ResNet18", "AlexNet", "VGG16"]

regimes = [
    "A: Clean",
    "B: Low noise",
    "C: Low contrast",
    "D: Low noise + low contrast"
]

values = np.array([
    [0.741, 0.763, 0.783, 0.754],  # ResNet18
    [0.700, 0.718, 0.710, 0.665],  # AlexNet
    [0.747, 0.791, 0.823, 0.826],  # VGG16
])

# ============================================================
# Plot
# ============================================================

os.makedirs("../../fig", exist_ok=True)

x = np.arange(len(models))
bar_width = 0.18

fig, ax = plt.subplots(figsize=(10, 6))

for i, regime in enumerate(regimes):
    bars = ax.bar(
        x + (i - 1.5) * bar_width,
        values[:, i],
        width=bar_width,
        label=regime
    )

    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.008,
            f"{height:.3f}",
            ha="center",
            va="bottom",
            fontsize=9
        )

ax.set_title(
    "Clean-test Macro F1 comparison of the main four training regimes",
    pad=16
)
ax.set_ylabel("Macro F1")
ax.set_xticks(x)
ax.set_xticklabels(models)

# Increase y-axis limit so the legend sits in empty space.
ax.set_ylim(0, 1.00)

ax.grid(axis="y", linestyle="--", alpha=0.35)

# Put legend inside the axes, above the bars, not outside near the title.
ax.legend(
    loc="upper left",
    bbox_to_anchor=(0.01, 0.99),
    ncol=2,
    frameon=True,
    fontsize=9
)

plt.tight_layout()

plt.savefig("fig/main_four_clean_f1_macro.png", dpi=300, bbox_inches="tight")
plt.savefig("fig/main_four_clean_f1_macro.pdf", bbox_inches="tight")

plt.show()