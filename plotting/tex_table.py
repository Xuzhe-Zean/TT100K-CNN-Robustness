import json
from pathlib import Path

ROOT = Path("../../runs_robustness_all_versions")
INPUT_JSON = ROOT / "all_robustness_results.json"
OUTPUT_TEX = ROOT / "extended_family_tables_filled.tex"

if not INPUT_JSON.exists():
    raise FileNotFoundError(f"Cannot find: {INPUT_JSON}")

with open(INPUT_JSON, "r", encoding="utf-8") as f:
    data = json.load(f)

noise_rows = [
    ("ResNet18 B low noise", "resnet18_B_low_noise"),
    ("ResNet18 B medium noise", "resnet18_B_medium_noise"),
    ("ResNet18 B high noise", "resnet18_B_high_noise"),
    ("AlexNet B low noise", "alexnet_B_low_noise"),
    ("AlexNet B medium noise", "alexnet_B_medium_noise"),
    ("AlexNet B high noise", "alexnet_B_high_noise"),
    ("VGG16 B low noise", "vgg16_B_low_noise"),
    ("VGG16 B medium noise", "vgg16_B_medium_noise"),
    ("VGG16 B high noise", "vgg16_B_high_noise"),
]

contrast_rows = [
    ("ResNet18 C low contrast", "resnet18_C_low_contrast"),
    ("ResNet18 C medium low contrast", "resnet18_C_medium_low_contrast"),
    ("ResNet18 C high low contrast", "resnet18_C_high_low_contrast"),
    ("AlexNet C low contrast", "alexnet_C_low_contrast"),
    ("AlexNet C medium low contrast", "alexnet_C_medium_low_contrast"),
    ("AlexNet C high low contrast", "alexnet_C_high_low_contrast"),
    ("VGG16 C low contrast", "vgg16_C_low_contrast"),
    ("VGG16 C medium low contrast", "vgg16_C_medium_low_contrast"),
    ("VGG16 C high low contrast", "vgg16_C_high_low_contrast"),
]

combined_rows = [
    ("ResNet18 D low noise + low contrast", "resnet18_D_low_noise_low_contrast"),
    ("ResNet18 D medium noise + medium low contrast", "resnet18_D_medium_noise_medium_low_contrast"),
    ("ResNet18 D high noise + high low contrast", "resnet18_D_high_noise_high_low_contrast"),
    ("AlexNet D low noise + low contrast", "alexnet_D_low_noise_low_contrast"),
    ("AlexNet D medium noise + medium low contrast", "alexnet_D_medium_noise_medium_low_contrast"),
    ("AlexNet D high noise + high low contrast", "alexnet_D_high_noise_high_low_contrast"),
    ("VGG16 D low noise + low contrast", "vgg16_D_low_noise_low_contrast"),
    ("VGG16 D medium noise + medium low contrast", "vgg16_D_medium_noise_medium_low_contrast"),
    ("VGG16 D high noise + high low contrast", "vgg16_D_high_noise_high_low_contrast"),
]

def make_table(rows, caption, label):
    lines = []
    lines.append(r"\begin{table}[!htbp]")
    lines.append(r"\centering")
    lines.append(rf"\caption{{{caption}}}")
    lines.append(rf"\label{{{label}}}")
    lines.append(r"\begin{tabular}{lccc}")
    lines.append(r"\toprule")
    lines.append(r"Model version & Accuracy & Macro Recall & Macro F1 \\")
    lines.append(r"\midrule")

    for display_name, key in rows:
        if key not in data:
            raise KeyError(f"Missing key in JSON: {key}")
        m = data[key]["clean_metrics"]
        lines.append(
            f"{display_name} & "
            f"{m['accuracy']:.4f} & "
            f"{m['recall_macro']:.4f} & "
            f"{m['f1_macro']:.4f} \\\\"
        )

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines)

tables = []

tables.append(make_table(
    noise_rows,
    "Extended noise-family results.",
    "tab:noise_results"
))

tables.append("")
tables.append(make_table(
    contrast_rows,
    "Extended contrast-family results.",
    "tab:contrast_results"
))

tables.append("")
tables.append(make_table(
    combined_rows,
    "Extended combined-family results.",
    "tab:combined_results"
))

latex_text = "\n".join(tables)

with open(OUTPUT_TEX, "w", encoding="utf-8") as f:
    f.write(latex_text)

print("Finished.")
print(f"Saved filled LaTeX tables to: {OUTPUT_TEX.resolve()}")
print("\n========== COPY BELOW INTO YOUR LATEX ==========\n")
print(latex_text)