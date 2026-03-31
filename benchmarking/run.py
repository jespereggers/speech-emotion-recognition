"""
Deprecated legacy benchmark runner.

The old SERM-style routes have been removed from this repository. Use bench.py
with a model-local bench.csv and meta.json instead.
"""


def main():
    raise SystemExit(
        "benchmarking/run.py is deprecated. Legacy SERM routes were removed. "
        "Use: python3 bench.py <model-id>"
    )


if __name__ == "__main__":
    main()
