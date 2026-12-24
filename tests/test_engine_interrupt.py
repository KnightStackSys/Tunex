"""Regression coverage for console interrupts while a batch is running."""
import os
from pathlib import Path
import signal
import subprocess
import sys
from unittest.mock import patch

import pytest

from tunex.engine import EngineError, UciEngine


ENGINE = """
import sys
for command in sys.stdin:
    if command.strip() == "uci":
        print("uciok", flush=True)
    elif command.strip() == "isready":
        print("readyok", flush=True)
    elif command.strip() == "quit":
        break
"""


def test_windows_engine_uses_new_process_group():
    # Inspect Windows options even on Linux CI, without sending a console
    # event that could interrupt the test runner.
    with patch("tunex.engine.sys", platform="win32"), \
         patch.object(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200, create=True), \
         patch.object(subprocess, "Popen", side_effect=OSError("probe")) as launch:
        with pytest.raises(EngineError, match="probe"):
            UciEngine("probe", name="probe").start()
    assert launch.call_args.kwargs["creationflags"] & 0x200


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX process groups")
def test_interrupt_finishes_batch(tmp_path):
    # Only signal an isolated subprocess group, never pytest's own group.
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(sys.path)
    subprocess.run([sys.executable, str(Path(__file__).resolve()), str(tmp_path)],
                   env=env, start_new_session=True, check=True, timeout=20)


if __name__ == "__main__":
    from tunex import cli
    from tunex.stats import WDL
    from test_sprt_resume import config

    class Runner:
        def __init__(self, cfg):
            pass

        def run(self, *, games, offset, **kwargs):
            assert offset == 0
            with UciEngine(sys.executable, name="mock", arguments=["-c", ENGINE]) as engine:
                os.killpg(os.getpgrp(), signal.SIGINT)
                engine.ready()
            return WDL(draws=games), []

    cfg = config(Path(sys.argv[1]))
    with patch.object(cli, "MatchRunner", Runner):
        assert cli.command_sprt(cfg) == 0
    total, played = cli._load_sprt_checkpoint(cfg)
    assert total.draws == played == cfg.sprt.batch_games
