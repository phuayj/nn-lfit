# NN-LFIT: Neural Network Learning from Interpretation Transitions

A Pytorch reimplementation of the NN-LFIT algorithm for learning interpretable logical rules from time-series state transition data using neural networks. This implementation combines constructive neural network learning with symbolic rule extraction to discover Boolean functions and gene regulatory network dynamics.

## Overview

NN-LFIT (Neural Network Learning from Interpretation Transitions) is a machine learning technique that:
- **Learns from state transitions** in temporal data (e.g., gene expression, Boolean networks)
- **Constructs interpretable rules** by extracting Disjunctive Normal Form (DNF) logic from trained networks
- **Iteratively refines** network architecture through initialization, construction, pruning, and discretization phases
- **Handles multi-output problems** with both combined and per-variable learning strategies

This repository provides complete implementations for the original Boolean benchmarks and the DREAM4 in-silico gene network challenge, with comprehensive tools for network inspection, rule extraction, and validation.

### Key Features

- **GPU-accelerated training** with PyTorch backend (auto-detects CUDA)
- **Constructive learning algorithm** that dynamically adds neurons during training
- **Weight pruning** for network sparsification and improved interpretability
- **K-means-based discretization** for converting continuous activations to Boolean logic
- **SAT solver integration** (python-sat) for minimal DNF rule extraction
- **Comprehensive visualization** of errors, timing, and rule distributions
- **Dual-knockout prediction** for gene regulatory network analysis

## Citation

NN-LFIT was first described in:

```bibtex
@inproceedings{gentet2016learning,
  title     = {Learning from Interpretation Transition using Feed-Forward Neural Networks.},
  author    = {Gentet, Enguerrand and Tourret, Sophie and Inoue, Katsumi},
  booktitle = {ILP (Short Papers)},
  pages     = {27--33},
  year      = {2016}
}
```

## Architecture & Repository Structure

### Core Modules

#### `nn/` - Neural Network Implementation
- **`neural_net.py`** - Main `NeuralNet` class with PyTorch backend
  - Forward/backward propagation with automatic differentiation
  - Dynamic architecture modification (add/remove neurons)
  - Weight pruning and network sparsification
  - Discretized forward pass for rule extraction
  - Early stopping and validation-based training
- **`activations.py`** - Activation functions (sigmoid, relu, softplus, step, softmax) with derivatives

#### `nn_lfit/` - NN-LFIT Algorithm Pipeline
- **`funcs.py`** - Core pipeline implementation
  - `initialize_nn()` - Creates initial small network from random seed
  - `construct_nn()` - Constructive algorithm: iteratively adds neurons
  - `prune_nn()` - Magnitude-based weight pruning and neuron removal
  - `discretize_nn()` - K-means clustering for Boolean discretization
- **`experiment.py`** - Experiment orchestration
  - Train/test data splitting with stratification
  - Combined pipeline (all outputs together)
  - Split pipeline (per-variable refinement)
  - Result aggregation and metrics collection
- **`black_box.py`** - Rule extraction and visualization
  - DNF (Disjunctive Normal Form) generation from discretized networks
  - SAT solver integration for minimal clause enumeration
  - Rule validation against test data
  - Distribution plots (valid/wrong/missing clauses)

#### `tools/` - Utilities
- **`data_loader.py`** - Dataset loaders
  - Boolean benchmark parser (`.st` transition files)
  - DREAM4 timeseries loader (Size 10/100 networks)
  - Dual-knockout and drug perturbation support
- **`utils.py`** - Command-line argument parsing
- **`logging_utils.py`** - Logging configuration

### Entry Points
- **`main.py`** - Boolean benchmark workflow (mammalian, fission, budding networks)
- **`dream4.py`** - DREAM4 in-silico challenge workflow (gene regulatory networks)

### Data
- **`benchmarks/`** - Boolean network state transition files (`.st` format)
  - `mammalian.st`, `fission.st`, `budding.st`
- **`DREAM4/`** - Gene expression timeseries data
  - `Size 10/` - Small networks (10 genes)
  - `Size 100/` - Large networks (100 genes)

### Tests
- **`tests/`** - Regression and integration tests
  - Training reproducibility, data loading, rule extraction, end-to-end workflows

## Algorithm Overview

The NN-LFIT pipeline consists of four iterative refinement steps:

1. **Initialization** - Train a small feed-forward neural network from random initialization with early stopping validation
2. **Construction** - Iteratively add neurons to hidden layers while validation error decreases (constructive learning)
3. **Pruning** - Remove low-magnitude weights and disconnected neurons to create sparse, interpretable networks
4. **Discretization** - Apply K-means clustering to neuron activations to convert continuous outputs to Boolean logic

After discretization, symbolic rules are extracted in Disjunctive Normal Form (DNF) using SAT solver enumeration (python-sat's Primer). The resulting rules can be validated against test data and visualized as clause distributions.

### Dual-Output Strategy

For multi-output problems (e.g., gene regulatory networks), NN-LFIT supports two complementary approaches:
- **Combined steps** - Train a single network to predict all output variables simultaneously
- **Split steps** - Refine individual per-variable networks after the combined phase for improved interpretability

## Installation & Requirements

### Prerequisites
- **Python 3.9+** (tested with 3.9-3.12)
- **PyTorch** with optional CUDA support for GPU acceleration
- All commands should be executed from the repository root

### Dependencies
```
numpy              # Numerical computations
matplotlib         # Visualization and plotting
scikit-learn       # K-means clustering
torch              # Neural network backend (GPU auto-detection)
python-sat         # SAT solver for rule minimization
```

### Setup

1. Create and activate a virtual environment (recommended):
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

2. Install runtime dependencies:
   ```bash
   pip install .
   ```

3. Install development tools (optional - for formatting, linting, and tests):
   ```bash
   pip install .[dev]
   ```

**Note:** PyTorch will automatically use GPU (CUDA) if available. For CPU-only installations, see [PyTorch installation guide](https://pytorch.org/get-started/locally/).

## Usage

### Running NN-LFIT on Boolean Benchmarks

The Boolean workflow learns logical rules from state transition data in biological networks (mammalian cell cycle, yeast fission, budding).

**Basic example:**
```bash
python main.py \
  --benchmarks mammalian fission \
  --comb_steps initialized constructed+ \
  --split_steps constructed+ pruned+ \
  --train_sizes 0.1 0.2 0.3 \
  --n_runs 5 \
  --name demo
```

**With rule extraction:**
```bash
python main.py \
  --benchmarks mammalian \
  --comb_steps initialized constructed+ pruned+ discretized+ \
  --train_sizes 0.5 \
  --n_runs 3 \
  --black_box 1 \
  --name rules_demo
```

#### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--benchmarks` | Network(s) to evaluate: `mammalian`, `fission`, `budding` | Required |
| `--comb_steps` | Pipeline steps for combined outputs (append `+` to plot) | `initialized+` |
| `--split_steps` | Pipeline steps for per-variable outputs | (empty) |
| `--train_sizes` | Training data fractions (0.0-1.0) | `0.1 0.2 0.3` |
| `--n_runs` | Independent trials per configuration | `5` |
| `--black_box 1` | Enable DNF rule extraction and visualization | `0` |
| `--name` | Results directory name under `results/` | `demo` |

**Pipeline steps:** `initialized`, `constructed`, `pruned`, `discretized`
Append `+` (e.g., `constructed+`) to include the step in error/timing plots.

### Running NN-LFIT on DREAM4 Gene Networks

The DREAM4 workflow analyzes in-silico gene regulatory networks from the DREAM4 challenge, learning dynamics from time-series expression data.

**Basic example:**
```bash
python dream4.py \
  --net_ids 1 2 3 \
  --is_size 100 \
  --comb_steps initialized constructed+ pruned+ \
  --train_size 1.0 \
  --name dream4_demo
```

**With dual-knockout predictions:**
```bash
python dream4.py \
  --net_ids 1 2 \
  --is_size 10 \
  --comb_steps initialized constructed+ discretized+ \
  --train_size 1.0 \
  --dual_knock_out 1 \
  --name knockout_analysis
```

#### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--net_ids` | Network IDs to evaluate (1-5) | Required |
| `--is_size` | Network size: `10` or `100` genes | `10` |
| `--comb_steps` | Pipeline steps (same as Boolean workflow) | `initialized+` |
| `--train_size` | Training data fraction | `1.0` |
| `--dual_knock_out 1` | Predict dual-knockout phenotypes | `0` |
| `--profile <file>` | Enable cProfile performance analysis | (disabled) |
| `--name` | Results directory name | `demo` |

**Datasets:**
- `DREAM4/Size 10/` - 10-gene networks with timeseries and knockout data
- `DREAM4/Size 100/` - 100-gene networks with expression trajectories

## Output Files & Visualizations

All results are written to the `results/` directory, organized by experiment name.

### Error and Timing Analysis
- **`results/errors/{name}/`** - Learning curves showing test error vs. training data size
  - Separate plots for each benchmark/network
  - Compares performance across pipeline steps (marked with `+`)
  - Error bars show variance across independent runs

- **`results/times/{name}/`** - Computational cost analysis
  - Processing time per pipeline step
  - Helps identify bottlenecks in the workflow

### Rule Extraction (with `--black_box 1`)
- **`results/blackBox/dnf/{benchmark}/`** - Extracted Boolean rules
  - CNF DIMACS format compatible with SAT solvers
  - One file per output variable
  - Minimal DNF clauses from Primer enumeration

- **`results/blackBox/distrib/{name}/`** - Rule validation plots
  - Valid clauses (correctly predict test data)
  - Wrong clauses (incorrect predictions)
  - Missing clauses (test transitions not covered)

### Knockout Predictions (DREAM4 with `--dual_knock_out 1`)
- **`results/dual_knock_out/{name}/`** - Predicted phenotypes
  - TSV files with gene pair knockout effects
  - Compared against wildtype baseline expression
  - Format compatible with DREAM4 evaluation tools

## Development & Testing

### Running Tests

The test suite includes regression tests, integration tests, and end-to-end workflow validation:

```bash
# Run all tests
python -m pytest

# Run with verbose output
python -m pytest -v

# Run specific test file
python -m pytest tests/test_training_parity.py
```

**Test coverage:**
- Neural network training reproducibility
- Data loader correctness (Boolean and DREAM4)
- Experiment pipeline orchestration
- Rule extraction and DNF export
- Smoke tests for complete workflows

### Code Quality

Format and lint the codebase (requires `pip install .[dev]`):

```bash
# Auto-format code
black .

# Run linter
ruff check .

# Fix auto-fixable linting issues
ruff check --fix .
```

## Advanced Configuration

### SAT Solver Options (Primer)

When using `--black_box 1` for rule extraction, the following Primer SAT solver options are available:

```bash
python main.py \
  --benchmarks mammalian \
  --black_box 1 \
  --primer_solver mcb \        # SAT solver backend (default: mcb)
  --primer_unsorted 1 \         # LBX-style enumeration
  --primer_trim 5 \             # Trim unsatisfiable cores N times
  --primer_minz 1 \             # Heuristic core minimization
  --primer_search lin           # Dual prime strategy: lin or bin
```

These options control the minimal hitting set enumeration for DNF clause extraction. See [python-sat documentation](https://pysathq.github.io/) for details.

### Network Architecture

The neural network architecture is configured internally by the NN-LFIT pipeline:
- **Initialization:** Small single hidden layer (~100 neurons)
- **Construction:** Adds 1-10 neurons per iteration based on validation improvement
- **Activations:** Sigmoid (default) for hidden layers, linear for output

Advanced users can modify `nn/neural_net.py` and `nn_lfit/funcs.py` to customize:
- Hidden layer sizes and activation functions
- Learning rates and optimization parameters
- Early stopping criteria
- Pruning thresholds

### Data Format Specification

**Boolean Benchmarks (.st files):**
```
# Variable declarations
VAR <name> <min_value> <max_value>

# State transitions (space-separated assignments)
var1=val1 var2=val2 ... : var1=new_val1 var2=new_val2 ...
```

**DREAM4 Timeseries:**
- TSV files with gene names in first column, timepoints in subsequent columns
- Multiple timeseries files per network ID
- Organized in `DREAM4/Size {10,100}/insilico_size{10,100}_{1-5}/`

## Troubleshooting

**ImportError: No module named 'torch'**
- Install PyTorch: `pip install torch` or see [pytorch.org](https://pytorch.org/get-started/locally/)

**CUDA out of memory errors**
- Reduce batch size or use CPU mode by setting `CUDA_VISIBLE_DEVICES=""`
- The network auto-detects GPU availability in `nn/neural_net.py`

**Tests failing after code changes**
- Run `black .` to ensure consistent formatting
- Check that bundled data files (`benchmarks/`, `DREAM4/`) are intact
- Verify Python version is 3.9+

## Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch (`git checkout -b feature/improvement`)
3. Add tests for new functionality
4. Run `black .` and `ruff check .` before committing
5. Submit a pull request with a clear description

## License

This project is released under the **MIT License** (see `LICENSE` file).

The MIT License permits commercial and private use, modification, and distribution with minimal restrictions.

## Acknowledgments

This implementation is based on the NN-LFIT algorithm described in:

**Gentet, E., Tourret, S., & Inoue, K.** (2016). Learning from Interpretation Transition using Feed-Forward Neural Networks. *ILP (Short Papers)*, 27-33.

The DREAM4 datasets are from the Dialogue for Reverse Engineering Assessments and Methods (DREAM) challenges for systems biology and network inference.
