# CGPM: Symbolic Regression for Coarse-Grained Potential Modeling

CGPM is a Python framework for discovering analytical force expressions from molecular dynamics data using symbolic regression. Developed during my research at Shenzhen Bay Laboratory, it automates the comparison of input representations and mathematical operator sets, with an emphasis on predictive accuracy, expression complexity, and computational efficiency.

The framework is built on [gplearn](https://github.com/trevorstephens/gplearn) and was originally developed for coarse-grained modeling of liquid methanol.

## Installation

```bash
git clone https://github.com/zeweyer/cgpm.git
cd cgpm
pip install -r requirements.txt
```

## Usage

The input dataset should be a CSV file containing two columns:

- `r`: intermolecular distance.
- `F`: corresponding force.

Distances must be positive, and all measurements should use consistent physical units.

```python
from symbolic_regression_model import cgpm

model = cgpm(
    data_path="force_pairs.csv",
    population_size=1000,
    generations=50
)

model()
```

The framework automatically trains and evaluates the predefined symbolic regression configurations. Search parameters can be adjusted through the `cgpm` class.

## Benchmark Configurations

CGPM evaluates twelve configurations by combining three input representations with four mathematical operator sets.

### Input Representations

| Configuration | Variables |
|---|---|
| R | $r$ |
| Q | $q = 1/r$ |
| RQ | $r, q$ |

### Operator Sets

| Set | Operators |
|---|---|
| 1 | `add`, `sub`, `mul`, `div`, `nsum` |
| 2 | Set 1 + `pow` |
| 3 | Set 1 + `aq` |
| 4 | Set 1 + `pow`, `aq` |

Expression complexity is penalized during symbolic search. The resulting models are compared using training and validation errors, expression length, and runtime.

## Results

Benchmark results are saved to `gp_comparison_summary.csv`. Trained models are serialized as `.pkl` files for subsequent analysis.

The framework is intended for force-expression discovery and model comparison. Discovered expressions require further physical validation before use in coarse-grained molecular simulations.

### Liquid Methanol

Among the twelve configurations evaluated for liquid methanol, Model 4 achieved both the lowest validation MAE (0.6412) and the shortest expression (38 nodes). The model uses intermolecular distance as its sole input.

![Validation error versus expression complexity](results/Accuracy_Complexity.png)

The original benchmark results are available in [gp_comparison_summary.csv](results/gp_comparison_summary.csv).

## License

Released under the [GNU Lesser General Public License v2.1](LICENSE).
