from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass
import queue
import re
import subprocess
import sys
import threading
import time
from typing import Any


class EngineError(RuntimeError):
    pass


@dataclass(slots=True)
class SearchResult:
    bestmove: str
    score_cp: int | None = None
    score_mate: int | None = None
    pv: tuple[str, ...] = ()
    info_line: str = ""


_OPTION_RE = re.compile(r"^option name (.+?) type ")
_SCORE_CP_RE = re.compile(r"\bscore cp (-?\d+)")
_SCORE_MATE_RE = re.compile(r"\bscore mate (-?\d+)")
_PV_RE = re.compile(r"\bpv(?:\s+(.+))?$")
_CHECK_RE = re.compile(r"\bcheck:\s*(yes|no)\b", re.IGNORECASE)


class UciEngine:
    def __init__(
        self,
        path: str,
        *,
        name: str,
        startup_timeout: float = 10.0,
        move_timeout: float = 60.0,
        strict_options: bool = True,
        cancel_event: threading.Event | None = None,
        arguments: list[str] | None = None,
    ) -> None:
        self.path = path
        self.arguments = list(arguments or [])
        self.name = name
        self.startup_timeout = startup_timeout
        self.move_timeout = move_timeout
        self.strict_options = strict_options
        self.cancel_event = cancel_event
        self.process: subprocess.Popen[str] | None = None
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._reader: threading.Thread | None = None
        self.options: set[str] = set()

    def __enter__(self) -> "UciEngine":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def start(self) -> None:
        if self.process is not None:
            return
        try:
            self.process = subprocess.Popen(
                [self.path, *self.arguments],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                # Tunex owns Ctrl+C. Keep engines alive until the current
                # SPRT batch finishes or the runner explicitly cancels them.
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0,
                start_new_session=sys.platform != "win32",
            )
        except OSError as exc:
            raise EngineError(f"unable to start {self.name}: {exc}") from exc

        try:
            assert self.process.stdout is not None
            self._reader = threading.Thread(
                target=self._reader_loop, args=(self.process.stdout,), daemon=True
            )
            self._reader.start()
            self._handshake()
        except BaseException:
            # Failed startup must never orphan a subprocess or its pipes.
            self.close()
            raise

    def _handshake(self) -> None:
        self.send("uci")
        lines = self._read_until(lambda line: line == "uciok", self.startup_timeout)
        for line in lines:
            match = _OPTION_RE.match(line)
            if match:
                self.options.add(match.group(1))

    def _reader_loop(self, stdout) -> None:
        try:
            for raw in stdout:
                self._queue.put(raw.rstrip("\r\n"))
        except (OSError, ValueError):
            # Pipe may be invalidated by Windows during forced shutdown.
            pass
        finally:
            self._queue.put(None)

    def _check_running(self) -> None:
        if self.process is None:
            raise EngineError(f"{self.name} has not been started")
        code = self.process.poll()
        if code is not None:
            raise EngineError(f"{self.name} exited unexpectedly with code {code}")

    def send(self, command: str) -> None:
        self._check_running()
        assert self.process is not None and self.process.stdin is not None
        try:
            self.process.stdin.write(command + "\n")
            self.process.stdin.flush()
        except OSError as exc:
            raise EngineError(f"failed to write to {self.name}: {exc}") from exc

    def _read_line(self, timeout: float) -> str:
        deadline = time.monotonic() + max(timeout, 0.001)
        while True:
            if self.cancel_event is not None and self.cancel_event.is_set():
                raise EngineError(f"{self.name} interrupted")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise EngineError(f"timeout waiting for {self.name}")
            try:
                # Poll during searches so interrupted workers exit promptly.
                interval = min(remaining, 0.1) if self.cancel_event is not None else remaining
                line = self._queue.get(timeout=interval)
            except queue.Empty:
                continue
            if line is None:
                self._check_running()
                raise EngineError(f"{self.name} closed its output")
            return line

    def _read_until(self, predicate, timeout: float) -> list[str]:
        deadline = time.monotonic() + timeout
        lines: list[str] = []
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise EngineError(
                    f"timeout waiting for response from {self.name}; last output: "
                    + (lines[-1] if lines else "<none>")
                )
            line = self._read_line(remaining)
            lines.append(line)
            if predicate(line):
                return lines

    def ready(self) -> None:
        self.send("isready")
        self._read_until(lambda line: line == "readyok", self.startup_timeout)

    def set_option(self, name: str, value: Any) -> None:
        # Engines without a UseNNUE option are HCE-only. Do not send an
        # unsupported setoption command when NNUE was explicitly disabled.
        # Asking to ENABLE NNUE must still fail under strict validation.
        if name == "UseNNUE" and "UseNNUE" not in self.options and value is False:
            return
        if self.strict_options and self.options and name not in self.options:
            raise EngineError(f"{self.name} does not advertise UCI option {name!r}")
        if value is None:
            self.send(f"setoption name {name}")
        else:
            if isinstance(value, bool):
                value = "true" if value else "false"
            self.send(f"setoption name {name} value {value}")

    def configure(self, options: dict[str, Any]) -> None:
        for name, value in options.items():
            self.set_option(name, value)
        self.ready()

    def new_game(self) -> None:
        self.send("ucinewgame")
        self.ready()

    def search(self, position_command: str, go_command: str) -> SearchResult:
        self.send(position_command)
        self.send(go_command)

        deadline = time.monotonic() + self.move_timeout
        last_info = ""
        score_cp: int | None = None
        score_mate: int | None = None
        pv: tuple[str, ...] = ()

        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                try:
                    self.send("stop")
                except EngineError:
                    pass
                raise EngineError(f"{self.name} exceeded move timeout")

            line = self._read_line(remaining)
            if line.startswith("info "):
                last_info = line
                cp_match = _SCORE_CP_RE.search(line)
                mate_match = _SCORE_MATE_RE.search(line)
                if cp_match:
                    score_cp = int(cp_match.group(1))
                    score_mate = None
                elif mate_match:
                    score_mate = int(mate_match.group(1))
                    score_cp = None
                pv_match = _PV_RE.search(line)
                if pv_match and pv_match.group(1):
                    pv = tuple(pv_match.group(1).split())
            elif line.startswith("bestmove "):
                parts = line.split()
                bestmove = parts[1] if len(parts) >= 2 else "0000"
                return SearchResult(
                    bestmove=bestmove,
                    score_cp=score_cp,
                    score_mate=score_mate,
                    pv=pv,
                    info_line=last_info,
                )

    def static_eval_cp(self, fen: str) -> int:
        """Read the engine's *static*, side-to-move evaluation (not a search score).

        IronPhoenix and SpellWarden use 'info string eval cp N' in response
        to 'eval'. Reject missing or malformed responses, including bad FENs.
        """
        self.send(f"position fen {fen}")
        self.send("eval")
        self.send("isready")
        lines = self._read_until(lambda line: line == "readyok", self.startup_timeout)
        for line in lines:
            if line.startswith("info string ") and any(term in line.lower() for term in (
                "invalid", "illegal", "error", "failed", "requires", "refused",
            )):
                raise EngineError(f"{self.name}: {line}")
        scores = [
            re.fullmatch(r"info string eval cp (-?\d+)", line)
            for line in lines
            if line.startswith("info string eval cp ")
        ]
        if len(scores) != 1 or scores[0] is None:
            raise EngineError(
                f"{self.name} must support 'eval' -> 'info string eval cp N' "
                "for Texel tuning"
            )
        return int(scores[0].group(1))

    def opening_position(self, position_command: str) -> tuple[str, tuple[str, ...]]:
        """Get native FEN4 + legal UCI moves for SAN opening conversion.

        The complete position command is replayed before every conversion,
        so the native 4PC engine remains responsible for legal move generation
        (including check, en passant, castling and promotion rules).
        """
        self.send(position_command)
        self.send("fen")
        self.send("moves")
        self.send("isready")
        lines = self._read_until(lambda line: line == "readyok", self.startup_timeout)

        for line in lines:
            if line.startswith("info string ") and any(
                phrase in line.lower() for phrase in (
                    "move list error", "fen4 error", "startfen failed",
                    "expected: position", "moves supplied after terminal",
                )
            ):
                raise EngineError(f"{self.name}: invalid opening position: {line}")

        fen = next(
            (line for line in lines
             if line[:2].upper() in {"R-", "B-", "Y-", "G-"} and "/" in line),
            None,
        )
        listing = next((line for line in lines if line.startswith("legal moves (")), None)
        if fen is None or listing is None:
            raise EngineError(
                f"{self.name} must support the IronPhoenix 'fen' and 'moves' "
                "commands to convert SAN openings"
            )
        match = re.fullmatch(r"legal moves \((\d+)\):(.*)", listing)
        if match is None:
            raise EngineError(f"{self.name}: malformed legal move listing")
        moves = tuple(match.group(2).split())
        if len(moves) != int(match.group(1)):
            raise EngineError(f"{self.name}: incomplete legal move listing")
        return fen, moves

    def spell_status(self, position_command: str) -> tuple[str, bool]:
        """Read SpellWarden's board and exact side-to-move check status.

        The spell-aware attack rules belong to SpellWarden, not Tunex.
        Requires SpellWarden's 'd' command to emit 'info string check: yes/no'.
        """
        self.send(position_command)
        self.send("d")
        self.send("isready")
        lines = self._read_until(lambda line: line == "readyok", self.startup_timeout)
        for line in lines:
            if line.startswith("info string ") and any(
                token in line.lower() for token in (
                    "illegal move", "invalid move", "fen requires", "unknown command",
                )
            ):
                raise EngineError(f"{self.name}: {line}")
        fen = next(
            (line[len("info string FEN "):] for line in lines
             if line.startswith("info string FEN ")), None
        )
        check = next(
            (_CHECK_RE.search(line).group(1).lower() == "yes"
             for line in lines if _CHECK_RE.search(line)), None
        )
        if fen is None or check is None:
            raise EngineError(
                f"{self.name} needs SpellWarden's FEN and check status from 'd'; "
                "use the SpellWarden integration branch"
            )
        return fen, check

    def spell_legal_turns(self, position_command: str) -> set[str]:
        """Get full spell turns via SpellWarden's exhaustive legalmoves command."""
        self.send(position_command)
        self.send("legalmoves")
        self.send("isready")
        lines = self._read_until(lambda line: line == "readyok", self.startup_timeout)
        header = next(
            (line for line in lines if line.startswith("info string legal turns ")),
            None,
        )
        if header is None:
            raise EngineError(f"{self.name} does not support SpellWarden legalmoves")
        match = re.fullmatch(r"info string legal turns (\d+)", header)
        if match is None:
            raise EngineError(f"{self.name}: invalid legal turns header")
        start = lines.index(header) + 1
        count = int(match.group(1))
        turns = [
            line[len("info string "):] for line in lines[start:start + count]
            if line.startswith("info string ")
        ]
        if len(turns) != count:
            raise EngineError(f"{self.name}: incomplete legal turns listing")
        return set(turns)

    def side_in_check(self, position_command: str) -> bool | None:
        self.send(position_command)
        self.send("d")
        self.send("isready")
        deadline = time.monotonic() + self.startup_timeout
        check: bool | None = None
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise EngineError(f"timeout reading board state from {self.name}")
            line = self._read_line(remaining)
            match = _CHECK_RE.search(line)
            if match:
                check = match.group(1).lower() == "yes"
            if line == "readyok":
                return check

    def diagnostic(self) -> list[str]:
        self.send("tuneparams")
        self.send("isready")
        lines = self._read_until(lambda line: line == "readyok", self.startup_timeout)
        return [line for line in lines if line != "readyok"]

    def _quit_commands(self) -> str:
        return "stop\nquit\n"

    def close(self) -> None:
        proc = self.process
        if proc is None:
            return
        self.process = None
        try:
            if proc.poll() is None:
                if self.cancel_event is not None and self.cancel_event.is_set():
                    # Ctrl+C should not wait for an engine's long search.
                    with suppress(OSError, ValueError):
                        proc.kill()
                else:
                    if proc.stdin is not None:
                        with suppress(OSError, ValueError):
                            proc.stdin.write(self._quit_commands())
                            proc.stdin.flush()
                    try:
                        proc.wait(timeout=1.0)
                    except (subprocess.TimeoutExpired, OSError):
                        with suppress(OSError, ValueError):
                            proc.kill()
            with suppress(subprocess.TimeoutExpired, OSError):
                proc.wait(timeout=2.0)
        finally:
            if self._reader is not None:
                if self._reader.ident is not None:
                    self._reader.join(timeout=1.0)
                self._reader = None
            # Explicitly close all redirected handles before Python finalizes
            # TextIOWrapper, which can raise OSError(22) on Windows.
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    with suppress(OSError, ValueError):
                        stream.close()
