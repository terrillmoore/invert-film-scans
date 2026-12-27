##############################################################################
#
# Name: test_workers.py
#
# Function:
#       Tests for WorkerPool, and for --jobs in App with real processes
#
# Copyright notice and license:
#       See LICENSE.md
#
# Author:
#       Terry Moore
#
##############################################################################

from __future__ import annotations

import contextlib
import logging
import os
import pathlib
import time

import numpy as np
import pytest
import tifffile

from invert_film_scans.app import App
from invert_film_scans.workers import WorkerPool


class _Work:
    """Functions for the pool to run (static, so that they pickle)."""

    @staticmethod
    def slow_first(n: int) -> tuple[int, int]:
        time.sleep(0.5 if n == 0 else 0)
        print(f"out {n}")
        logging.getLogger(WorkerPool.LOGGER).warning("log %d", n)
        logging.getLogger(WorkerPool.LOGGER).debug("detail %d", n)
        return n * n, os.getpid()

    @staticmethod
    def fails_on_one(n: int) -> int:
        print(f"out {n}")
        if n == 1:
            raise ValueError("one")
        return n

    @staticmethod
    def dies(n: int) -> int:
        os._exit(3)


class TestWorkerPool:
    @pytest.mark.parametrize("count", [1, 3])
    def test_results_and_messages_in_order(self, count, capsys, caplog):
        caplog.set_level(logging.WARNING)
        pool = WorkerPool(count, logging.WARNING)
        results = [o.get() for o in pool.map(_Work.slow_first, [(n,) for n in range(5)])]
        assert [r[0] for r in results] == [0, 1, 4, 9, 16]
        pids = {r[1] for r in results}
        assert (pids == {os.getpid()}) if count == 1 else (os.getpid() not in pids)
        assert capsys.readouterr().out.split("\n")[:-1] == [f"out {n}" for n in range(5)]
        assert [r.getMessage() for r in caplog.records] == [f"log {n}" for n in range(5)]

    @pytest.mark.parametrize("count", [1, 2])
    def test_error_comes_from_get(self, count, capsys):
        pool = WorkerPool(count, logging.WARNING)
        outcomes = list(pool.map(_Work.fails_on_one, [(n,) for n in range(3)]))
        assert outcomes[0].get() == 0
        with pytest.raises(ValueError, match="one"):
            outcomes[1].get()
        assert outcomes[2].get() == 2
        assert capsys.readouterr().out == "out 0\nout 1\nout 2\n"

    def test_one_task_stays_in_this_process(self):
        pool = WorkerPool(4, logging.WARNING)
        ((_, pid),) = [o.get() for o in pool.map(_Work.slow_first, [(1,)])]
        assert pid == os.getpid()

    def test_dead_worker(self):
        pool = WorkerPool(2, logging.WARNING)
        with pytest.raises(WorkerPool.Error, match="memory"):
            list(pool.map(_Work.dies, [(0,), (1,)]))

    def test_stopping_early_shows_what_finished(self, capsys):
        # the caller stops at the first; whatever ran still reports itself
        pool = WorkerPool(2, logging.WARNING)
        tasks = [(n,) for n in range(12)]
        with contextlib.closing(pool.map(_Work.slow_first, tasks)) as outcomes:
            next(outcomes)
        lines = capsys.readouterr().out.splitlines()
        assert lines == [f"out {n}" for n in range(len(lines))]
        assert len(lines) >= 2


class TestJobs:
    """App runs on TIFF inputs: worker processes don't see monkeypatches."""

    @pytest.fixture
    def tiffs(self, tmp_path, synthetic):
        fade = 10.0 ** (-0.02 * synthetic.scene)[..., None]
        faint = np.where(synthetic.holes[..., None], synthetic.blank, synthetic.blank * fade)
        images = {
            "blank": synthetic.blank,
            "a_faint": faint,  # no picture: done last, with the others' white
            "b": synthetic.negative,
            "c": synthetic.negative * np.array([1.0, 1.0, 0.98]),
            "d": synthetic.negative * 0.99,
        }
        for name, img in images.items():
            data = (np.clip(img, 0, 1) * 65535 + 0.5).astype(np.uint16)
            tifffile.imwrite(tmp_path / f"{name}.tif", data, photometric="rgb")
        return tmp_path

    @staticmethod
    def _run(d: pathlib.Path, out: str, names: str, *extra: str) -> int:
        fixed = ["-b", str(d / "blank.tif"), "--skip-metadata", "--group-gap", "0"]
        files = [str(d / f"{n}.tif") for n in names.split()]
        return App([*fixed, "-o", str(d / out), *extra, *files]).run()

    def test_option(self, capsys):
        assert App([]).args.jobs == 1
        assert App(["--jobs", "3"]).args.jobs == 3
        assert App(["-j", "2"]).args.jobs == 2
        for bad in ("0", "-1", "1.5", "x"):
            with pytest.raises(SystemExit):
                App(["--jobs", bad])

    def test_same_files_and_messages(self, tiffs, capsys, caplog):
        seen = []
        for out, jobs in (("one", "1"), ("two", "2")):
            caplog.clear()
            assert self._run(tiffs, out, "a_faint b c d", "--jobs", jobs) == 0
            text = capsys.readouterr().out.replace(f"/{out}/", "/OUT/")
            seen.append((text, [(r.levelname, r.getMessage()) for r in caplog.records]))
        assert seen[0] == seen[1]
        assert "median white point of 3 other frames" in str(seen[1][1])
        for name in ("a_faint", "b", "c", "d"):
            one, two = (tiffs / d / f"{name}_inv.tif" for d in ("one", "two"))
            assert one.read_bytes() == two.read_bytes()

    def test_error_stops_the_run(self, tiffs):
        tifffile.imwrite(tiffs / "bad.tif", np.zeros((8, 8), dtype=np.uint8))
        with pytest.raises(App.Error, match="bad.tif: not a 16-bit"):
            self._run(tiffs, "out", "b bad c", "--jobs", "2")
        assert (tiffs / "out" / "b_inv.tif").is_file()

    def test_refuses_two_negatives_with_one_output(self, tiffs):
        other = tiffs / "other"
        other.mkdir()
        (other / "b.tif").write_bytes((tiffs / "b.tif").read_bytes())
        with pytest.raises(App.Error, match="b_inv.tif"):
            self._run(tiffs, "out", "b other/b", "--jobs", "2")
        assert not (tiffs / "out").exists()
