##############################################################################
#
# Name: workers.py
#
# Function:
#       WorkerPool class: run a function on several tasks at once, with the
#       messages in task order
#
# Copyright notice and license:
#       See LICENSE.md
#
# Author:
#       Terry Moore
#
##############################################################################

from __future__ import annotations

import concurrent.futures
import contextlib
import io
import logging
import logging.handlers
import multiprocessing
import signal
import sys
import traceback
from collections.abc import Callable, Generator, Sequence
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from typing import Any


class WorkerPool:
    """Run tasks in up to `count` processes.

    Processes, not threads: much of the work holds Python's global lock.
    Each worker keeps what a task prints and logs, and the parent repeats
    it when that task's turn comes, so the output reads as if the tasks
    had run one after another. With one task, or a count of 1, everything
    runs in this process.
    """

    class Error(Exception):
        """Raised when a worker process dies."""

    LOGGER = "invert_film_scans"

    @dataclass
    class Outcome:
        """What a task returned or raised, with its messages."""

        value: Any = None
        error: Exception | None = None
        # text for stdout and log records, in the order they came
        messages: list[str | logging.LogRecord] = field(default_factory=list)

        def get(self) -> Any:
            """Return the task's value, or raise its error."""
            if self.error is not None:
                raise self.error
            return self.value

    class _Stdout(io.TextIOBase):
        """Collects printed text."""

        def __init__(self, messages: list) -> None:
            self._messages = messages

        def write(self, text: str) -> int:
            self._messages.append(text)
            return len(text)

    class _LogHandler(logging.handlers.QueueHandler):
        """Collects log records, formatted so that they pickle."""

        def enqueue(self, record: logging.LogRecord) -> None:
            self.queue.append(record)

    def __init__(self, count: int, log_level: int) -> None:
        self.count = count
        self.log_level = log_level

    def map(self, func: Callable, tasks: Sequence[tuple]) -> Generator[Outcome]:
        """Call func(*task) for each task; yield an Outcome for each, in order.

        Closing the generator early (use contextlib.closing) drops the
        tasks that haven't started, waits for those that have, and shows
        their messages.
        """
        if self.count == 1 or len(tasks) < 2:
            return self._here(func, tasks)
        return self._in_workers(func, tasks)

    @classmethod
    def _here(cls, func: Callable, tasks: Sequence[tuple]) -> Generator[Outcome]:
        for task in tasks:
            try:
                outcome = cls.Outcome(value=func(*task))
            except Exception as e:  # raised again by get()
                outcome = cls.Outcome(error=e)
            yield outcome

    def _in_workers(self, func: Callable, tasks: Sequence[tuple]) -> Generator[Outcome]:
        pool = concurrent.futures.ProcessPoolExecutor(
            min(self.count, len(tasks)),
            # fork isn't safe once macOS libraries have started threads
            mp_context=multiprocessing.get_context("spawn"),
            initializer=self._start_worker,
            initargs=(self.log_level,),
        )
        waiting = [pool.submit(self._call, func, task) for task in tasks]
        try:
            while waiting:
                outcome = waiting[0].result()
                waiting.pop(0)
                self._show(outcome)
                yield outcome
        except BrokenProcessPool as e:
            raise self.Error(
                "a worker process died, perhaps for lack of memory; try fewer --jobs"
            ) from e
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
            for future in waiting:
                if not future.cancelled() and future.exception() is None:
                    outcome = future.result()
                    self._show(outcome)
                    if outcome.error is not None:
                        logging.getLogger(self.LOGGER).error("%s", outcome.error)

    @classmethod
    def _show(cls, outcome: Outcome) -> None:
        for m in outcome.messages:
            if isinstance(m, str):
                sys.stdout.write(m)
            else:
                logging.getLogger(cls.LOGGER).handle(m)
        sys.stdout.flush()

    # ------------------------------------------------------------------
    # in the worker process
    # ------------------------------------------------------------------
    @classmethod
    def _start_worker(cls, log_level: int) -> None:
        # Ctrl-C reaches the workers too: stop without a traceback from each
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        log = logging.getLogger(cls.LOGGER)
        log.setLevel(log_level)
        log.propagate = False

    @classmethod
    def _call(cls, func: Callable, task: tuple) -> Outcome:
        outcome = cls.Outcome()
        log = logging.getLogger(cls.LOGGER)
        handler = cls._LogHandler(outcome.messages)
        log.addHandler(handler)
        try:
            with contextlib.redirect_stdout(cls._Stdout(outcome.messages)):
                outcome.value = func(*task)
        except Exception as e:  # raised again by get()
            e.add_note(traceback.format_exc())  # the traceback itself doesn't pickle
            outcome.error = e
        finally:
            log.removeHandler(handler)
        return outcome
