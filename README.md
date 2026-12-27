# Invert Film Scans

`invert-film-scans` turns raw camera captures of color negatives into
positive 16-bit TIFF files, ready for spotting, Lightroom, and
[annotate-film-scans](https://github.com/terrillmoore/annotate-film-scans).

<!-- TOC depthFrom:2 updateOnSave:true -->

- [Introduction](#introduction)
- [Prerequisites](#prerequisites)
- [Capturing the negatives](#capturing-the-negatives)
- [Usage](#usage)
- [What the messages mean](#what-the-messages-mean)
- [How it works](#how-it-works)
- [Meta](#meta)

<!-- /TOC -->

## Introduction

If you digitize color negatives with a camera, a macro lens and a light
source, every frame needs the same three corrections before it looks like a
photograph: remove the light falloff of the lens and light source, remove the
orange mask of the film base, and invert the negative with the right contrast
in each dye layer. This program does all three, in batch, from the camera's
raw files.

It needs one extra capture per roll: a frame of blank film (processed but
unexposed, such as the leader) shot with the same setup. That frame gives the
falloff. Each negative's own rebate gives the base color, so every frame must
show some clear rebate.

The output files carry the camera's metadata, copied from the raw file, so
annotate-film-scans can move the camera and capture time to the scanner tags
as usual. The names that a camera can be set to write as artist, copyright and
owner are left out: the camera may be borrowed, and annotate-film-scans writes
the author.

## Prerequisites

- Python 3.13 or later, run with [uv](https://docs.astral.sh/uv/).
- [exiftool](https://exiftool.org/) 13.68 or later, installed separately
  (Homebrew, apt, or scoop). Older versions have CVE-2026-151084; the program
  refuses them. A distribution's package may carry the fix but still report
  an older version: once you have checked that it does, set
  `INVERT_FILM_SCANS_EXIFTOOL_OK` to the version it reports (for example
  `13.50`), and the program accepts that one version with a warning. Needed
  to copy metadata and to read capture times for grouping.
- Raw files that LibRaw can read. Tested with Panasonic RW2 files from a
  DMC-GX85, and Sony ARW files, including four-shot pixel-shift sets, from an
  ILCE-7RM4.

To run from a clone:

```bash
git clone https://github.com/terrillmoore/invert-film-scans
cd invert-film-scans
uv run invert-film-scans --help
```

## Capturing the negatives

<!-- invert-film-scans:capture:start -->
General rules:

- Use one setup for the roll: same lens, extension, aperture, focus, holder
  position and light. Changing any of them changes the falloff.
- Use the electronic shutter. On the GX85, the mechanical shutter adds an
  uneven exposure of 1 to 2% across the frame at short speeds. A DC-powered
  light source doesn't flicker, so the electronic shutter is safe with it.
- Expose as much as the film base allows: about 90% of full scale in the
  brightest channel of the raw data. Every part of the picture is denser than
  the base, so nothing in it clips if the base doesn't, and more light means
  less sensor noise. The camera's histogram is drawn from its JPEG, after a
  tone curve, and is a poor guide; check a raw frame of clear film instead.
  The program warns if the blank frame comes within 5% of clipping. Sprocket
  holes clip; that's expected and harmless.
- Shoot one frame of blank film from the same roll (leader, or an unexposed
  frame), with the film in the holder, at the same exposure as the negatives.
  It can be shot before or after the negatives. The film's position in the
  holder doesn't matter: the blank supplies only the falloff of the lens and
  light. The base can vary along a roll (uneven development near the spool
  end, for example), so each frame's base comes from its own rebate. Shoot a
  new blank if you change the lens, extension, aperture, focus or light.
- Take several captures of each negative, a second or two apart, without
  touching the camera or film: a burst, or repeated presses from the phone
  app. The program averages them, which cuts sensor noise by the square root
  of the number of captures. Eight cut it to about a third. This matters most
  in the dense parts of the negative (skies and highlights), where few
  photons reach the sensor. Advance the film between negatives; that takes
  longer than the averaging gap, so the captures of different negatives stay
  apart.
- Frame the whole negative with a little rebate around it, along at least one
  full edge. On Micro Four Thirds that is a magnification of about 0.44 (a 39
  x 29.5 mm field). The program stops on a frame with no clear rebate.
- Stop down more than you'd expect. Below 1:1 the film sees a smaller
  aperture than the f-number (f/11 at 0.44 is about f/36 as seen from the
  film), but a holder that doesn't hold the film flat needs the depth of
  field. Measure before deciding; see below.

The setup these rules came from, tested in November 2026: Panasonic GX85
(16 MP, no low-pass filter), Canon FL 50 mm f/3.5 Macro, 100 mm of Valoi
extension tubes (magnification 0.439), Valoi easy35 holder, battery-powered
DC light.

- Aperture: f/11. Fine detail measured 30 to 50% higher than at f/8, and
  higher still compared with f/3.5. The holder rocks about 0.75 mm in its
  seat and its film path bows the frame, so depth of field matters more than
  diffraction. Between f/3.5 and about f/5 the light doesn't change with the
  aperture (the light source's cone, not the iris, limits it); from f/5.6 down
  the iris takes over.
- Holder: a shim of about 0.75 mm (an old gift card) in the gap on the side of
  the insert nearer the lens takes up the play.
- Focus: at f/5.6 and 10x on the grain, at a point about a third of the way in
  from the left edge (as seen on the camera's screen), then stop down to f/11
  without touching the ring. The bow leaves the edges about one focus step
  farther than the center; focusing off-center splits the error.
- Exposure: 1/60 s at f/11 with the light freshly charged put the base at
  about 90% of full scale. The light dims as its battery runs down, so check
  the blank's level now and then.
- Eight captures per negative, triggered from the phone (Panasonic Image App,
  connected through the home network).

With a Sony camera that has Pixel Shift Multi Shooting:

- Choose 4 shots and the shortest interval. The program combines the four ARW
  files itself; don't merge them first. It can't combine 16-shot sets.
- On full frame, use a magnification of about 0.92 for 35 mm film. At 1:1 the
  picture fills the sensor and leaves no rebate.
- Don't touch the camera, film or table until the last shot is done. Movement
  of more than 0.25 pixel, on the sensor, spoils the combination.
- Shoot the blank as a pixel-shift set too, or as a single capture.

To check a holder for tilt and bow, shoot a focus series on the dark (fogged)
end of a leader: two frames at each of a dozen focus positions, stepped in one
direction, exposed so the leader reaches at least 15% of full scale.
<!-- invert-film-scans:capture:end -->

## Usage

<!-- invert-film-scans:usage:start -->
```bash
invert-film-scans [options] --blank BLANK.RW2 NEGATIVE.RW2 ...
```

Captures taken within a few seconds of each other are treated as repeats of
one negative and averaged. For each negative, the program writes
`NAME_inv.tif`, named after its first capture (16-bit, with an Adobe RGB
(1998) compatible profile, deflate compressed), next to the raw files or in
`--output-dir`, and copies the first capture's metadata into it.

A negative can also be an averaged negative written by `--negative-dir`
(`NAME_neg.tif`). It isn't grouped or averaged again, and its output is
named `NAME_inv.tif`. This makes a re-run of one frame quick: only the blank
is decoded.

The four ARW files of a Sony pixel-shift set are combined into one
full-color image, with no demosaicing. The program finds the sets from the
camera's own tags (this needs exiftool), so the files can be in any order;
the outputs are named after the first shot. A set counts as one capture for
`--group-gap` and `--group-size`. If a set lacks a shot, or has 16, the
program stops before it decodes anything.

Options:

- `-b FILE`, `--blank FILE`: raw capture of blank film from the same roll and
  setup. Required. For a pixel-shift set, name any one shot; the program
  finds the others in the same directory.
- `-o DIR`, `--output-dir DIR`: write the TIFFs here (created if needed).
  Default: next to each raw file.
- `--suffix TEXT`: added to each output name. Default: `_inv`.
- `--negative-dir DIR`: also write each averaged negative to DIR, as
  `NAME_neg.tif`, with the first capture's metadata. It holds the averaged
  linear camera RGB (1.0 = the raw white level), with no flat field or white
  balance, tagged with an ICC input profile that holds the camera's color
  matrix in a table, so it displays as the camera saw it.
- `--overwrite`: replace existing output files. Without it, existing files are
  skipped.
- `--dry-run`: check the inputs and show what would be written, without
  decoding anything.
- `--skip-metadata`: don't copy metadata (no exiftool needed).
- `--black-percentile P`: the darkest P percent of the picture, by mean
  density, sets black. Default: 0.3.
- `--white-percentile P`: the areas above percentile P set white. Default:
  99.7.
- `--group-gap SECONDS`: captures taken within this many seconds of the
  previous one are averaged. Default: 3. `0` turns averaging off. Reading the
  capture times needs exiftool.
- `--group-size N`: average each N captures, in capture order, whatever the
  gaps between them. The number of captures must divide by N. Use it when a
  pause within a burst can be longer than the move to the next frame.
  Default: 0 (group by `--group-gap`).
- `--white-from FILE`: take the white point's color (its red/green and
  blue/green ratios) from FILE instead of from this frame's lightest area;
  this frame's own green white still sets the level. FILE is a raw capture or
  an averaged negative from `--negative-dir`. Repeat to average several
  frames. Use it for a frame whose lightest area isn't neutral, such as a
  yellow flower.
- `--black-at-base`: map clear base to black, instead of the frame's darkest
  area. Use it for a frame with no real shadows, such as one of only sky:
  otherwise its thinnest area becomes black, and the stretch also brings out
  faint unevenness in the film.
- `--register MODE`: how averaged captures are lined up. `fourier` shifts
  each capture onto the first by the measured sub-pixel shift; `plain` adds
  them as they are. Default: `fourier`.
- `--max-shift PX`: accept captures that moved up to PX pixels from the first
  of their group, in place of the limit for `--register` (2 pixels, or 1 with
  `plain`). For a setup that drifts during a group, such as a vertical copy
  stand.
- `--ignore-pixel-shift`: treat the shots of a Sony pixel-shift set as
  ordinary captures: each is demosaiced, and they are averaged only as
  `--group-gap` or `--group-size` says.
- `--reverse`: mirror the positives left to right, for film shot with its
  emulsion side toward the camera. It applies to every negative in the run.
  Averaged negatives from `--negative-dir` stay as shot, so that the blank
  still fits them; give `--reverse` again when you re-run from one.
- `-j N`, `--jobs N`: work on N negatives at once, each in its own process.
  The files and messages are the same as with one, and the messages stay in
  order. Each process needs its own memory: about 5.5 GB for 60-megapixel
  captures. Default: 1.
- `-v`, `--verbose`: more detail; repeat for more.
- `--version`: print the version and exit.
- `--readme`: print this README and exit.
- `--readme-section NAME`: print one section of this README (`capture`,
  `usage`, `messages`, `method`) and exit.
- `--raw`: with `--readme` or `--readme-section`, print the Markdown source.

Every on/off option also has a `--no-` form.

Example:

```bash
invert-film-scans -b _1010753.RW2 -o inverted _1010752.RW2 _1010754.RW2
```

The blank frame is skipped if it also appears in the list of negatives, so
`invert-film-scans -b _1010756.RW2 *.RW2` works.

With eight captures of each negative, positives in `pos` and averaged
negatives in `neg`:

```bash
invert-film-scans -b blank.RW2 --group-size 8 \
    -o pos --negative-dir neg *.RW2
```

Before a capture is added to an average, the program checks that it lines up
with the first capture of its group. If the film moved more than 2 pixels
(1 pixel with `--register plain`, or the limit set by `--max-shift`), or the
capture shows a different picture, the program stops with an error naming the
capture: either the grouping by time went wrong or something moved, and both
need a look before the run goes on. With `--jobs`, it first finishes the
negatives it had already started.

With `--register fourier`, each capture is moved onto the first by a phase
ramp on its Fourier transform. That keeps all detail up to the sensor's
Nyquist frequency, where bilinear resampling would lose more than the shift
does. Pixels shifted off one edge come back at the opposite edge; that
strip, and two pixels beyond it, are left out of the average, so each pixel
is averaged over the captures that held film there. Near an edge that
moved, the average therefore has fewer captures and more noise. Hard edges
such as clipped sprocket holes can ring by a pixel or two.
<!-- invert-film-scans:usage:end -->

## What the messages mean

<!-- invert-film-scans:messages:start -->
For each negative the program prints the output name, how many captures were
averaged, the black and white points (density above base, red, green, blue),
and two measurements of the negative's rebate against the blank frame:

- **base**: rebate level divided by the blank frame's level, per channel. The
  program divides by this, so the rebate becomes the base for this frame. Near
  1.00 when the blank came from film developed like this frame's and was shot
  at the same exposure. Uneven development along the roll, or a different
  exposure, shows here as a few percent; that doesn't affect the result.
- **rebate varies**: how much the rebate still varies along one edge of the
  frame after the falloff correction, in stops, for the worst edge. Strips
  along different edges can differ by a fixed amount (the gap between frames,
  the strip beside the holes); that is the film, so only variation along a
  strip counts. Above 0.05 stop the program warns: the blank's falloff doesn't
  fit this frame, usually because the lens, extension or light changed. Shoot
  a new blank.

If a frame has no clear rebate (nothing within 0.15 density of the blank's
base), the program reports an error for that frame, writes no output for it,
and goes on to the next. It finds the rebate as the clearest film in the
frame, so it can't tell rebate from an even shadow along an edge that is as
clear as the base.

If a frame has no picture to read black and white points from (a badly
underexposed frame, almost clear base), the program still writes a positive,
so that every negative has one: black at the base, and white the median white
point of the `--white-from` frames if given, else of the run's other frames.
It warns, and decodes the frame again after the others. With no other frame
to take white from, it reports an error and writes no output for the frame.
To re-run such a frame alone from `neg/`, give `--white-from` and a
neighboring frame.

For a pixel-shift set, the program compares the four shots before it combines
them (`-v` prints the figures):

- **moved ... during the pixel-shift set**: the picture moved more than 0.25
  pixel beyond the sensor's own steps. The program demosaiced the shots, lined
  them up and averaged them, which is less sharp, so shoot the set again if
  you can. A shot that was blurred by the movement (it holds less than 70% of
  the fine detail in the others) is left out of the average, and the warning
  names it. If a shot that wasn't left out moved more than 2 pixels (or
  `--max-shift`), the program reports an error for that negative and goes on
  to the next.
- **exposures differ too much**: one shot is at least 1.5 times as bright as
  another. The program reports an error for that negative. Smaller
  differences are corrected.

The program also warns if the blank frame's brightest film area is within 5%
of clipping in any channel.

After all frames, if three or more were inverted without `--white-from`, the
program compares each frame's white point (red/green and blue/green) with
the median of the run. A frame more than about 16% off gets a warning: its
lightest area probably isn't neutral (a yellow flower, a red barn), and its
colors will be shifted the other way. Re-run it with `--white-from` and one
or more frames shot in the same light:

```bash
invert-film-scans -b blank.RW2 -o pos --overwrite \
    --white-from neg/_1020313_neg.tif --white-from neg/_1020329_neg.tif \
    neg/_1020321_neg.tif
```
<!-- invert-film-scans:messages:end -->

## Processing a roll

Each roll has its own directory, with the raw files in `rw2/`. The first and
last captures are blanks, shot on the leader at the start and end of the
session; every other capture is one of eight of a negative. Within a burst,
captures are 2.5 to 3 s apart, but a pause can reach 12 s, so group by count:

```bash
cd ROLL
invert-film-scans -b rw2/FIRST_BLANK.RW2 --group-size 8 \
    -o pos --negative-dir neg rw2/FIRST.RW2 ... rw2/LAST.RW2 \
    | tee ~/tmp/run-ROLL.txt
```

Leave the last blank off the list of negatives: a blank has no picture, so it
would be written as an almost black positive (with a warning), or, with
`--group-size`, leave a group short.

Then:

1. Compare the two blanks with `tools/compare_blanks.py` (below) for light
   drift and evenness.
2. Make a contact sheet of `pos` with `tools/contact_sheet.py` and look at
   it.
3. Re-run frames from `neg/`, with `--overwrite`: with `--white-from` for a
   frame flagged for its white point, with `--black-at-base` for a frame with
   no real shadows.

## Measurement tools

`tools/` holds scripts for checking a session. They aren't installed with the
program; run them from a clone of this repository, which supplies their
dependencies:

```bash
uv run --project ~/sandbox/invert-film-scans \
    python ~/sandbox/invert-film-scans/tools/SCRIPT.py ARGS
```

- `compare_blanks.py FIRST.RW2 LAST.RW2`: the peak level and falloff of each
  blank; the change from first to last in stops, per channel (light drift);
  and the green change in a 4 x 4 grid of tiles, which should be even.
- `contact_sheet.py DIR OUT.jpg`: numbered thumbnails of the TIFFs in DIR, in
  name order, so the numbers are the frame numbers.
- `surge_marks.py BLANK.RW2 NEG.tif`: density streaks in line with the
  sprocket holes, from an averaged negative written by `--negative-dir`.
  Use a frame of even sky. For each row of holes, it folds the density in a
  band of rows on the hole pitch; `--rows NEAR:FAR` sets the band, counted
  into the picture from the holes' inner edge (default 100:700). Only the
  picture's columns count, not the gate or the clear film between frames,
  which fall at the same phase on every frame; the report gives the columns
  used. Denser in line with the holes (phase 0) means surge marks from too
  much agitation; thinner means bromide drag from too little.

## How it works

<!-- invert-film-scans:method:start -->
1. Each raw file is decoded to linear camera RGB, with no color matrix, white
   balance or tone curve. Densities must come from the sensor's own channels;
   a color matrix mixes the channels before the log and distorts hues after
   inversion. Repeated captures of one negative are checked for movement
   (phase correlation, refined to about 0.05 pixel), shifted onto the first
   capture, and averaged. In a pixel-shift set, the sensor moves one pixel
   between shots, so each point of the picture is read once in red, twice in
   green and once in blue. The shots are scaled to the same level, because a
   difference in exposure would print a pattern at the pixel pitch; then each
   pixel takes its own four readings.
2. A smooth surface (a degree-6 polynomial in the log of each channel) is
   fitted to the blank frame, leaving out the gate, sprocket holes and a margin
   around them.
3. Each negative is divided by that surface, which removes the falloff. The
   rebate, the clearest film in the frame, is then measured in tiles around
   the frame, and the negative is divided by its level. The result is
   transmittance relative to this frame's base. Its negative log is density
   above base.
4. Black and white points are read from the same pixels in all three channels:
   the darkest and lightest areas of the picture by mean density. Reading each
   channel's own percentiles picks different objects in each channel and gives
   a color cast.
5. Each channel's density is rescaled so black is 0 and white is 1, and
   written as gamma-encoded Adobe RGB values. This gives each dye layer its own
   contrast, the way a print does.
<!-- invert-film-scans:method:end -->

## Meta

### Git repo (for code and issues)

<https://github.com/terrillmoore/invert-film-scans>

### Author

Terry Moore

### Status

2026-12-25: Version 0.6. Combines Sony four-shot pixel-shift sets. Takes
each frame's base from its own rebate; the blank frame supplies only the
falloff. Groups captures by count (`--group-size`), writes the averaged
negatives (`--negative-dir`) and takes them as input, warns about colored
white points (`--white-from`), and can put black at the base
(`--black-at-base`). Tested on Panasonic GX85 captures of 35 mm C-41 film,
and on Sony ILCE-7RM4 pixel-shift captures of larger film.

### License

Released under the MIT license. See [LICENSE.md](LICENSE.md).
