# Dille 🍃

[![CI](https://github.com/wmeijer221/data-informed-linting/actions/workflows/ci.yml/badge.svg)](https://github.com/wmeijer221/data-informed-linting/actions/workflows/ci.yml)
[![GitHub release](https://img.shields.io/badge/Release-0.9.9-8A2BE2)](https://github.com/wmeijer221/data-informed-linting/releases/tag/0.9.9)
[![Project size](https://img.shields.io/badge/Project_size-6765_LOC,_4778_SLOC-146ab5)](./scripts/project_complexity/complexity_over_time.pdf)
[![Maintainability index](https://img.shields.io/badge/Maintainability-A_(69.5_±_19.5)-44cc11)](./scripts/project_complexity/complexity_over_time.pdf)


Dille is a static analysis prototype for machine learning and statistical software that detects semantic faults by leveraging data characteristics. It operates as a plugin for [Pylint](https://pylint.pycqa.org/).

## Features

Dille focuses on detecting semantic faults that standard linters miss, specifically in three categories:

- **Hyperparameter Faults**: Detects invalid or suboptimal hyperparameter configurations (e.g., initializing a `KNearestNeighborsClassifier` with $k < 1$).
- **Data-related Faults**: Identifies inconsistencies between the model and the data (e.g., training a `RandomForestClassifier` with a mix of continuous and categorical variables without proper handling).
- **Structural Faults**: Catches pipeline issues, such as preprocessing training data but neglecting to apply the same transformations to test data.

## Installation

You can install `dille` using pip:

```bash
pip install dille
```

Or using poetry:

```bash
poetry add dille
```

## Usage

Since `dille` is a Pylint plugin, you can use it by loading the plugin when running Pylint.

### Basic Usage

```bash
pylint --load-plugins=dille your_script.py
```

### Enabling Specific Checkers

To enable specific checkers (e.g., `non-unique-returns`):

```bash
pylint --load-plugins=dille --enable=non-unique-returns your_script.py
```

## Development

This project uses [Poetry](https://python-poetry.org/) for dependency management.

1.  Clone the repository:
    ```bash
    git clone https://github.com/wmeijer221/data-informed-linting.git
    cd data-informed-linting
    ```

2.  Install dependencies:
    ```bash
    poetry install
    ```

3.  Run tests:
    ```bash
    make test
    # or
    poetry run pytest
    ```

## Troubleshooting

### Tests etc. are not working in vscode

When, e.g., the tests fail to load in the vscode "Testing" panel, this might be because vscode uses the global Python installation rather than the virtual environment.
In this case, run `Ctrl+Shift+P` (to open the vscode's command panel), and type `Python: Select Interpreter`, where you should select the Python interpreter in the `.venv` folder.

## License

This project is licensed under the MIT License.

## Related pubications

- Willem Meijer, Kristian Sandahl, and Dániel Varró. 2026. Data-aware Static Analysis: Improving Detection of Semantic Faults in Machine Learning Code Using Data Characteristics. In _Proceedings of IEEE/ACM 48th International Conference on Software Engineering: New Ideas and Emerging Results (ICSE-NIER ’26)._ ACM, New York, NY, USA, 5 pages.
