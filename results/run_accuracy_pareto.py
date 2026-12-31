from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 12,
    "axes.labelsize": 14,
    "axes.titlesize": 15,
    "legend.fontsize": 12,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "figure.dpi": 300,
})

path = Path(__file__).resolve().parent
df = pd.read_csv(path / "gp_comparison_summary.csv")

df = df.dropna(subset=['complexity', 'MAE test'])

# Pareto's frontier judgment function (less is better)
def is_pareto_efficient(costs):
    is_efficient = np.ones(costs.shape[0], dtype=bool)
    for i, c in enumerate(costs):
        if is_efficient[i]:
            is_efficient[is_efficient] = (
                np.any(costs[is_efficient] < c, axis=1) |
                np.all(costs[is_efficient] == c, axis=1)
            )
            is_efficient[i] = True
    return is_efficient

# complexity vs MAE test
cost_array = df[['complexity', 'MAE test']].values
pareto_mask = is_pareto_efficient(cost_array)
df['pareto'] = pareto_mask


color_map = {'r': '#1f77b4', 'q': '#2ca02c', 'r+q': '#ff7f0e'} 

fig, ax = plt.subplots(figsize=(6, 4.5))

for input_type in df['inputs'].unique():
    subset = df[df['inputs'] == input_type]
    ax.scatter(subset['complexity'], subset['MAE test'],
               label=input_type,
               color=color_map.get(input_type, 'gray'),
               s=60,
               edgecolors='black',
               linewidths=0.5,
               alpha=0.8)

# Pareto Line
pareto_points = df[df['pareto']].sort_values(by='complexity')
ax.scatter(pareto_points['complexity'], pareto_points['MAE test'],
           s=140, facecolors='none', edgecolors='red',
           linewidths=1.5, label='Pareto optimal')

for _, row in df.iterrows():
    offset = (7, -10) if row['ID'] == 8 else (-5, 7)
    ax.annotate(str(row['ID']),
                (row['complexity'], row['MAE test']),
                xytext=offset, textcoords='offset points',
                fontsize=9)

ax.set_xlabel('Expression complexity')
ax.set_yscale('log')
ax.margins(y=0.10)
ax.set_ylabel('Validation MAE')

ax.legend(frameon=False)
ax.grid(True, linestyle='--', linewidth=0.5, alpha=0.3)

plt.tight_layout()
plt.savefig(path / "Accuracy_Complexity.png", bbox_inches="tight")
print(pareto_points[["ID", "inputs", "complexity", "MAE test"]])
plt.show()

