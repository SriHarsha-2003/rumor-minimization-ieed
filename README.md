
# Rumour Minimization - IEED

Research implementation of the base rumour minimization paper.

## Objective

Implement and verify the original paper before introducing
dissertation-specific modifications.

## Environment

- Python 3.11
- NetworkX
- NumPy
- Pandas
- Matplotlib
- SciPy
- PyYAML
- pytest

## Project Structure

- graph: Graph loading and preprocessing
- diffusion: Rumour diffusion simulation
- algorithms: IEED and baseline algorithms
- metrics: Containment and evaluation metrics
- experiments: Experiment execution and analysis
- utils: Configuration and logging
- tests: Unit tests

## Setup

Create virtual environment:

    py -3.11 -m venv .venv

Activate:

    .\.venv\Scripts\Activate.ps1

Install dependencies:

    pip install -r requirements.txt

Install project:

    pip install -e .

## Status

Environment setup completed.
