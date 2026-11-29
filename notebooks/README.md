# Exploratory data analysis

Install the optional dependencies with `python -m pip install -r requirements-eda.txt` from the repository root. Launch `python -m jupyterlab`, open `01_data_exploration.ipynb`, and run all cells using the project environment. Alternatively use the VS Code Jupyter extension.

The notebook runs the frozen-dataset preflight before analysis. It uses training review text for length statistics and aggregate audit metadata for held-out splits; it does not download, split, edit or export review data. The outputs are descriptive, not evidence of model accuracy. Keep held-out text and metrics out of training and tuning. Share aggregate plots rather than individual reviewer text.
