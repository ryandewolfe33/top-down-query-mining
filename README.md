# Top Down Query Mining

This folder contains code and experiments for top-down query mining.

There are two sets of experiments
1. Synthetic data: Run `synthetic_benchmark.ipynb`.
2. ACME4 data: Run `acme4_parse.ipynb` then `acme4_benchmark.ipynb`.

We reccomend managing your python envrionment with uv.
To set up the environment, close the project, nagivate to the folder, and run
```{bash}
uv sync --frozen
```