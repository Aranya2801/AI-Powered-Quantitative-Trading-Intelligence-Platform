# Contributing

This is a personal research project, but issues and pull requests are welcome,
especially bug reports about the backtests. A look-ahead bug is the kind of
thing I most want to hear about.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
python scripts/download_data.py
pytest -q
```

## Ground rules for changes to the experiments

- Anything that makes a decision on day t may only use data up to the close
  of day t. If you add a signal, add a test like
  `test_filter_is_causal_and_smoother_is_not` that checks it.
- Report results after costs, next to the before-cost number.
- If you add a strategy, add it to the significance tests too. Adding rules
  and reporting only the best one is how most backtests go wrong.
- Keep `ruff check quantai scripts tests` and `pytest` passing.

## Adding an allocator

Write a function in `quantai/portfolio.py` that takes a DataFrame of daily
returns (no NaNs) and returns long-only weights summing to 1, then register
it in `ALLOCATORS`. The portfolio study and the API pick it up from there.
