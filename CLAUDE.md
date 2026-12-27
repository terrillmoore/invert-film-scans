# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with
code in this repository.

## Project

invert-film-scans is a CLI tool that turns raw camera captures of color
negatives into positive 16-bit TIFFs. It uses one capture of blank film from
the same roll and setup to remove illumination falloff, takes each frame's
base from its own rebate, then inverts in the density domain with per-channel
black and white points read from the same pixels. It copies the raw file's
metadata into each TIFF with exiftool, for annotate-film-scans.

## Build and Run

Requires Python >= 3.13, `uv`, and `exiftool` (installed separately).

```bash
make test        # uv run pytest
make lint        # uv run ruff check src tests
make build       # build distribution in dist/
make clean       # remove caches and egg-info
make distclean   # clean + remove dist/
```

Run directly:

```bash
uv run invert-film-scans -b BLANK.RW2 NEGATIVE.RW2 ...
```

After cloning, enable the hooks: `git config core.hooksPath .githooks`.

## Tests

pytest, in `tests/`. Write tests first (red/green).

- **conftest.py**: `SyntheticFactory` builds captures that behave like the
  real setup: off-center per-channel falloff, a gate on two sides, clipped
  sprocket holes, a clear rebate strip, and a negative made from a known
  scene with different contrast in each dye layer.
- **test_icc.py**, **test_flatfield.py**, **test_inverter.py**,
  **test_grouping.py**: the units.
- **test_pixelshift.py**: PixelShift on mosaics sampled from a known scene;
  finding and combining sets in App.
- **test_io.py**: RawLoader (with a stand-in for rawpy), TiffWriter, and
  ExifTool (skipped without exiftool).
- **test_app.py**, **test_main.py**: options and end-to-end runs, with
  `RawLoader.load` replaced by synthetic captures.
- **test_tools.py**: the scripts in `tools/`, loaded by path.
- **test_workers.py**: `WorkerPool`, and `--jobs` in App with real processes.
  They don't see monkeypatches, so these runs read TIFFs.
- **test_real_files.py**: runs on real raw files when
  `INVERT_FILM_SCANS_TEST_BLANK` and `INVERT_FILM_SCANS_TEST_NEGATIVE` name
  them; skipped otherwise. Raw files are too big for the repository.

Unit tests aren't enough for changes to the inversion or the masks; also run
real frames and look at the results. Soft edges (an out-of-focus gate, the
fade at the edge of the exposed frame) are the usual trouble: they pass
through every density and can set false endpoints.

## Architecture

Source modules in `src/invert_film_scans/`:

- **app.py**: `App` class. Argument parsing, checks, and the loop over
  negatives (raw files, or averaged negatives from `--negative-dir`); the
  white-point check across the run and `--white-from`. `__main__.main()`
  creates `App()` and calls `App.run()`.
- **rawloader.py**: `RawLoader`. LibRaw decode to linear camera RGB (raw
  color, unit white balance, no curve), 1.0 = white level. Also reads the
  photosites undemosaiced (`load_mosaic`).
- **flatfield.py**: `FlatField`. Degree-6 polynomial in the log of each
  channel of the blank frame, in normalized coordinates; evaluated
  separably.
- **inverter.py**: `Inverter`. The rebate (the clearest tiles) sets the base;
  density above base, the picture mask, same-pixel endpoints, rescaling, and
  the rebate check (variation along each edge's strip; steps between strips
  are the film, not a misfit).
- **grouping.py**: `FrameGrouper`. Groups repeated captures of one negative by
  capture time (`--group-gap`) or by count, in capture order
  (`--group-size`).
- **stack.py**: `FrameStack`. Checks each capture against the first of its
  group (phase correlation plus upsampled cross-power, after Guizar-Sicairos
  et al.) and averages the ones that line up, each pixel over the captures
  that hold film there (not the strip a shift wraps round the edges).
- **pixelshift.py**: `PixelShift`. Combines the four shots of a Sony
  pixel-shift set without demosaicing, after scaling them to one level; if
  the picture moved between shots, averages them with `FrameStack`, without
  any shot that is blurred.
- **icc.py**: `IccProfile`. Builds an Adobe RGB (1998) compatible matrix/TRC
  profile, so we don't ship Adobe's file. `CameraProfile`: the camera matrix
  as an A2B0 table, since camera (1, 1, 1) isn't white and ColorSync rescales
  matrix/TRC colorants that don't sum to D50.
- **tiffwriter.py**: `TiffWriter`. 16-bit deflate TIFF with an ICC profile:
  Adobe RGB compatible for positives; for averaged negatives, a linear
  `CameraProfile` from the camera's color matrix (`IccProfile.linear_camera`).
- **exiftool.py**: `ExifTool`. Copies all tags from the raw file except the
  ICC profile and the camera owner's name; reads capture times (with
  sub-seconds) for grouping, and each file's place in a pixel-shift set.
- **workers.py**: `WorkerPool`. Runs `App._process_group` in `--jobs`
  processes and repeats each task's output in task order. Not threads: the
  Python steps hold the global lock, so threads were slower.
- **readme.py**: `ReadmeReader`. Prints the README or a marked section; the
  wheel bundles README.md under `resources/`.

Scripts in `tools/` (not installed; run with `uv run python tools/NAME.py`;
the README's "Measurement tools" section gives their use):

- **compare_blanks.py**: `BlankComparison`. Level, falloff and drift between
  two blanks.
- **contact_sheet.py**: `ContactSheet`. Numbered thumbnails of a directory of
  TIFFs.
- **surge_marks.py**: `SurgeMarks`. Density folded on the sprocket-hole
  pitch, for streaks from development.

## Key Conventions

- Every source file starts with the standard header block (name, function,
  copyright reference to LICENSE.md, author).
- No bare functions outside classes, except `main()` in `__main__.py`.
- On/off options use `argparse.BooleanOptionalAction` with `default=False`;
  `App(..., _testing=True)` makes them default to `None` for tests.
- Dependencies are constrained as `>=X.Y, ==X.*` (pre-1.0: pin the minor).
- Linter suppressions need an explanation: `# noqa: CODE -- what; why`. Ask
  before adding markdownlint suppressions; wrap Markdown at 80 columns.
- Version is defined only in `pyproject.toml`; bump it with each feature.
- Densities come from camera RGB, never after a color matrix.
- Never change the copied camera tags: annotate-film-scans relies on them.
- README sections marked `invert-film-scans:NAME:start` / `:end` are printed
  by `--readme-section`; keep the list in the usage section in sync.
