"""Single entry point for the Telecom customer churn prediction project.

    python main.py train            # compare every model, keep the best
    python main.py train --tune     # ...and run a hyperparameter search
    python main.py app              # launch the Streamlit app
    python main.py test             # run the test suite
    python main.py data             # regenerate data/processed/

This file is deliberately thin. All of the real logic lives in `src/`, which is
what lets the notebook, the Streamlit app and the tests import exactly the same
code that training uses - if the pipeline were defined here, none of them could
reach it, and each would end up with its own drifting copy.

Any arguments after the command are passed straight through, so
`python main.py train --tune --n-iter 40` reaches `src.train` untouched, and
`python main.py test -k torque` reaches pytest.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def cmd_train(extra: list[str]) -> int:
    """Delegate to src.train, which owns its own argument parsing."""
    from src.train import main as train_main

    # src.train reads sys.argv itself; hand it the pass-through arguments so
    # every flag it supports keeps working without being duplicated here.
    sys.argv = ["src.train", *extra]
    train_main()
    return 0


def cmd_app(extra: list[str]) -> int:
    """Launch Streamlit as a subprocess - it needs to own the main thread."""
    app = ROOT / "app" / "streamlit_app.py"
    return subprocess.call(
        [sys.executable, "-m", "streamlit", "run", str(app), *extra], cwd=ROOT
    )


def cmd_test(extra: list[str]) -> int:
    return subprocess.call(
        [sys.executable, "-m", "pytest", "tests/", "-q", *extra], cwd=ROOT
    )


def cmd_data(extra: list[str]) -> int:
    """Rebuild the cleaned dataset from the raw file.

    `data/processed/` is git-ignored precisely because this command exists:
    derived data is reproducible, so committing it only invites the repo to
    accumulate several near-identical CSVs with no way to tell which is current.
    """
    from src.config import PROCESSED_CSV
    from src.data import load_clean

    df = load_clean()
    PROCESSED_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_CSV, index=False)
    print(f"wrote {len(df):,} rows x {df.shape[1]} columns -> {PROCESSED_CSV.relative_to(ROOT)}")
    return 0


COMMANDS = {
    "train": (cmd_train, "Train and evaluate models (LogReg, LightGBM, XGBoost, RF)"),
    "app": (cmd_app, "Launch the interactive Streamlit app"),
    "test": (cmd_test, "Run the test suite"),
    "data": (cmd_data, "Regenerate data/processed/ from data/raw/"),
}


def usage() -> str:
    lines = [
        "Telecom customer churn prediction",
        "",
        "usage: python main.py <command> [options]",
        "",
        "commands:",
    ]
    lines += [f"  {name:<7} {help_}" for name, (_, help_) in COMMANDS.items()]
    lines += [
        "",
        "Options after the command are passed through, e.g.",
        "  python main.py train --tune --n-iter 40",
        "  python main.py test -k torque",
    ]
    return "\n".join(lines)


def _delegate_to_streamlit_app() -> None:
    """Render the real app when someone runs `streamlit run main.py`.

    That is an easy mistake to make, and the failure mode is genuinely awful:
    main.py is a command-line entry point, so under Streamlit it makes no st.*
    calls at all. Streamlit dutifully renders a page with nothing on it - a
    blank white screen, no error, no clue. Rather than leave that trap, hand
    over to app/streamlit_app.py and render what the user meant.
    """
    app = ROOT / "app" / "streamlit_app.py"
    exec(  # noqa: S102 - executing our own file, in-process, so Streamlit sees the widgets
        compile(app.read_text(), str(app), "exec"),
        {"__file__": str(app), "__name__": "__main__"},
    )


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] in {"-h", "--help", "help"}:
        print(usage())
        # No command is a request for help, not an error - exit 0 so it does not
        # trip up a shell script that runs this without arguments.
        return 0

    command, extra = sys.argv[1], sys.argv[2:]
    if command not in COMMANDS:
        print(f"unknown command: {command!r}\n", file=sys.stderr)
        print(usage(), file=sys.stderr)
        return 2

    return COMMANDS[command][0](extra)


if __name__ == "__main__":
    # `streamlit run main.py` imports streamlit before executing this file, which
    # is a cheap and reliable way to tell the two launch paths apart without
    # paying streamlit's import cost on the normal CLI path.
    if "streamlit" in sys.modules:
        _delegate_to_streamlit_app()
    else:
        raise SystemExit(main())
