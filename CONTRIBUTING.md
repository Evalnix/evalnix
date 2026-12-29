# Contributing to Evalnix

Thanks for helping. Bug reports, judge backends, dataset loaders and test cases from real failures are all welcome.

## Set up

```bash
git clone https://github.com/Evalnix/evalnix && cd evalnix
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

The tests use a scripted judge, so they need no model and run in under a second.

## Before you open a pull request

- Add a test for the behaviour you change.
- If you change a metric, run `python benchmarks/grouse.py --model qwen2.5:7b --repeats 3` before and after, and
  report the mean and range. Judges vary between runs, so one run cannot show a small improvement.
- Report bad answers caught as well as overall agreement. Accepting more good answers is easy if you let bad ones through.
- Do not commit datasets or benchmark outputs that contain dataset text.
