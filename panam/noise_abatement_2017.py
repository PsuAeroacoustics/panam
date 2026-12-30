"""Regenerate AAM source spheres from the FAA/NASA Noise Abatement flight tests (2017; 2019 too).

The spheres shipped in ``Sphere_Database`` were depropagated without any
ambient reference.  Depropagation multiplies the measured spectrum by
``(r/r_ref)^2`` and, when absorption is undone, by ``10^(alpha(f)(r-r_ref)/10)``.
A band that is ambient-limited at the microphone carries no source information,
so both factors amplify pure noise floor -- and because ``alpha`` reaches tens
of dB/km in the top third-octave bands, the result is physically impossible
source data.  ``Be407220.nc`` reaches 216 dB at 10 kHz on the aft pole this way,
against ~90 dB at theta=60 (air goes nonlinear around 194 dB).

This module rebuilds the spheres with :func:`flight_acoustics.depropagate_hemisphere`
driven by a *measured* ambient reference: the test flew dedicated ambient (AMB)
runs on each array layout and test day, so every flyover can be gated per
microphone, per frequency bin against real ambient from the same channel.

Layout of the dataset this module expects (``root``)::

    <aircraft>/<aircraft>FullRefList.csv       run index: condition, layout, times
    <aircraft>/<aircraft>_AC_Data/<run>AC.csv  tracking, local array frame
    <aircraft>/<aircraft>_Acoustic_Data/...    <run>_<mic>_pascal.nc, per channel
    <aircraft>/*MicFullList.csv, *StaticList.csv   instrument type per channel

The 2019 test (Coyle Field, NJ; the S-76D) has the same layout, read the same way, with
three differences: its weather is one whole-test station file,
``<aircraft>_all_SWS_weather.csv`` (:func:`run_atmosphere`); its reference list names the
run time ``utc_secs_from_mid``; and its tracks' z is not altitude less ``ref_elips_ft``
(``track_datum``, :meth:`NoiseAbatementTest.load_track`).

Conventions established by checking regenerated labels against the legacy
spheres (see :func:`steady_window`):

* ``z`` is positive *up*, and the tracking file's ``vz`` is positive *down* in
  every file except EC130B4 day 298's, where it is positive up; :func:`vz_sign`
  takes the sign from dz/dt, and the flight path angle is
  ``atan2(vz_up, hypot(vx, vy))``;
* the sphere's ``SPEED`` is mean ground speed in knots (``VGk``);
* both labels are means over the steady segment, and any steady sub-window
  reproduces them, so the segment need not match the legacy one exactly;
* the track frame's +x runs along the reference list's ``true_heading``, which
  differs between layouts (270 and 279 deg at Amedee, 140 and 92.3 at Eglin), and
  +y 90 deg to its left; every compass direction goes through
  :func:`frame_bearing_deg`.

Before depropagating, :func:`build_sphere` refuses a run whose track is impossible
over its window (:func:`check_track`: below or within 10 ft of the ground boards, or
a z that does not follow its altitude) and flags one worth a second look; it records
the run's gross weight, air density and, when the caller gives it, the wind at the
aircraft; and it can file azimuth by the INS heading instead of the ground track
(``azimuth_reference``).  ``docs/database_build.md`` describes all three and how to
run a build; ``docs/notes/2017_build_findings.md`` records what the track check found
across the six aircraft; ``docs/file_formats.md`` gives the sphere and database
variables.
"""

import contextlib
import functools
import os
import collections
import csv
import glob
import inspect
import logging
import multiprocessing
import pickle
import re
import warnings
from collections import defaultdict

import numpy as np
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from netCDF4 import Dataset

from panam import flight_acoustics as fa
from panam import local_paths
from panam import provenance
from panam import refracted_rays
from panam import sphere_statistics
from panam.geometry import tilt_directions
from panam.gridding import undersampled_share
from panam.sphere_io import PATH_ANGLE_REFERENCES

#: Name under which :mod:`local_paths` finds the dataset root.
DATA_ROOT_NAME = 'noise_abatement_2017'

#: Dataset directory name -> sphere-file prefix used by the legacy database.
#: These are not the dataset directory names: the shipped spheres are
#: ``Be407220.nc``, ``RO-66539.nc``, ``AS350368.nc`` and so on.
AIRCRAFT_SPHERE_PREFIX = {
    'AS350B3': 'AS350',
    'B206L3': 'Be206',
    'B407': 'Be407',
    'EC130B4': 'EC130',
    'R44': 'RO-44',
    'R66': 'RO-66',
    'S76D': 'S-76D',
}

#: Total width of the legacy spheres' ``title`` attribute, blank padded.
AAM_TITLE_WIDTH = 77

#: Year the test was flown when its recordings do not say (:attr:`NoiseAbatementTest.year`); run
#: ids carry the day of year, not the date.
TEST_YEAR = 2017

#: What a track's z is measured from (:meth:`NoiseAbatementTest.load_track`): ``'track'``, the
#: file's own z; ``'reference'``, altitude less the reference list's ``ref_elips_ft``, the datum
#: of the microphones' heights.  The two agree at Amedee; Eglin's tracks put z 2-3 ft above
#: ``alt - ref_elips_ft``, and Coyle Field's (2019) 8.5 ft (alt - z = 54.27 ft against 62.8).
TRACK_DATUMS = ('track', 'reference')

#: (dataset, run-number prefix) -> {microphone: why}: channels the test's own logs call bad, left out of every
#: run the prefix matches.  The prefix is usually a flight day.
BAD_CHANNELS = {
    ('S76D', '176'): {33: "the reference list's day-176 ambient run: 'Position 33 has spikes in data; BAD THROUGHOUT "
                          "ALL RUNS' (the microphone was changed on day 177)"},
}

#: Instrument types that sit on (or flush with) the ground and therefore see
#: pressure doubling.  Elevated microphones are excluded instead of corrected:
#: they are co-located with ground boards on this array, so they add no
#: directions, and their ground-reflection comb filtering would corrupt the
#: high-frequency bands this work is trying to clean up.
GROUND_BOARD_INSTRUMENTS = ('gdbdfl', 'invgb7')

#: The test site's ground (Amedee Army Airfield), fitted to the co-located
#: pole and ground-plate microphone pairs: variable porosity, effective flow
#: resistivity 200 kPa s/m^2 (docs/notes/ground_plane_corrections.md, path 4 and
#: the run-holdout profile).
SITE_GROUND = dict(model='variable_porosity', sigma_e=200.0, alpha_e=0.0)

#: Microphone height above its plate's top, feet, per ground-board instrument
#: type.  Every ground microphone in the NASA test was a flush GRAS 67AX in a
#: 400 mm GR1425 plate, at 3/4 of the radius, outboard of the track -- the
#: dataset's ``invgb7`` label ("inverted over a ground board with a 7 mm gap")
#: included, per the test team.  A true inverted layout (``axisymmetric_bem``'s
#: ``mic_height``, plus the microphone body over the gap, which is not yet
#: modeled) is for other tests.
BOARD_MIC_HEIGHT_FT = {'gdbdfl': 0.0, 'invgb7': 0.0}

#: Plate tables are computed at the run's sound speed rounded to this
#: relative step (they scale with frequency / sound speed).
PLATE_TABLE_SOUND_SPEED_STEP = 0.005

#: Legacy sphere reference radius, feet.
DEFAULT_R_REF_FT = 100.0

#: build_sphere's rim elevation, deg below the horizon, when max_rim_range_ft
#: is given without rim_elevation_deg.
DEFAULT_RIM_ELEVATION_DEG = 14.0

#: Threads used to warm the cloud-storage cache ahead of each run.
PREFETCH_WORKERS = 24

#: The atmosphere a run without usable ground weather is depropagated in:
#: 20 C, 101.325 kPa, 20 % relative humidity (fa.Atmosphere arguments).
STANDARD_DAY = dict(temperature=293.15, pressure=101.325, relative_humidity=20.0)

#: The command line's log format.
LOG_FORMAT = '%(asctime)s %(levelname)s %(message)s'

#: Third-octave band centers carried by the legacy spheres.
LEGACY_BAND_CENTERS_HZ = np.array([
    10.0, 12.5, 16.0, 20.0, 25.0, 31.5, 40.0, 50.0, 63.0, 80.0,
    100.0, 125.0, 160.0, 200.0, 250.0, 315.0, 400.0, 500.0, 630.0, 800.0,
    1000.0, 1250.0, 1600.0, 2000.0, 2500.0, 3150.0, 4000.0, 5000.0, 6300.0,
    8000.0, 10000.0,
])


# --------------------------------------------------------------------------
# Dataset indexing
# --------------------------------------------------------------------------

def reference_seconds(row):
    """A reference-list row's run time, seconds after midnight UTC, or NaN.  The 2017 lists
    call it ``utc_secs_from_mid_start``, the 2019 list ``utc_secs_from_mid``."""
    for name in ('utc_secs_from_mid_start', 'utc_secs_from_mid'):
        try:
            value = float((row or {}).get(name) or 'nan')
        except ValueError:
            continue
        if np.isfinite(value):
            return value
    return float('nan')


def is_steady_flight_card(row):
    """Whether a reference-list row describes a non-maneuvering pass.

    A run is treated as steady when the flight card's own ``bank_ang`` and
    ``accel_rate`` fields both read as an explicit zero.  An *unspecified*
    field (blank) is not the same as zero and is treated as maneuvering --
    checked empirically for the B407 "A" (approach) family, whose accel_rate
    is blank throughout: only 4 of its 25 runs even contain an 8 s window
    that :func:`steady_window` accepts, and those four still drift a median
    5.8 kt across it, against 2.9 kt for the "D" (descent) family and 1.3 kt
    for "L" (level).  They are decelerating approaches, not steady runs that
    the flight card simply forgot to annotate.

    Verified against the Be407 sphere set actually shipped in
    ``Sphere_Database``: this predicate reproduces all 113 of its source runs
    exactly (no omissions), and additionally admits 6 runs at repeated
    conditions (extra L4/L9/D4 passes, one flagged as an aborted approach in
    its comments) that the legacy build happened to skip.

    The approach family is refused by name as well, whatever its fields say.
    Not every aircraft's cards leave them blank: all 23 of the B206L3's and 2
    of the R66's carry an explicit zero bank and acceleration, which let
    them through as steady and built validation runs into those spheres.
    """
    condition = (row.get('test_cond') or '').strip()
    if condition == 'AMB' or re.match(r'^[AH]\d', condition):
        return False

    def explicit_zero(value):
        text = (value or '').strip()
        if text == '':
            return False
        try:
            return float(text) == 0.0
        except ValueError:
            return False

    return explicit_zero(row.get('bank_ang')) and explicit_zero(row.get('accel_rate'))


class NoiseAbatementTest:
    """Index one aircraft's directory of the 2017 Noise Abatement test."""

    def __init__(self, aircraft, root=None, track_datum='track'):
        """``root`` defaults to the ``noise_abatement_2017`` entry of :mod:`local_paths`;
        ``track_datum`` is one of :data:`TRACK_DATUMS`."""
        if track_datum not in TRACK_DATUMS:
            raise ValueError('track_datum must be one of {}, not {!r}'.format(TRACK_DATUMS, track_datum))
        self.aircraft = aircraft
        self.track_datum = track_datum
        self._year = None
        self.root = local_paths.data_path(DATA_ROOT_NAME, root)
        self.base = os.path.join(self.root, aircraft)
        if not os.path.isdir(self.base):
            raise FileNotFoundError('No such aircraft directory: ' + self.base)

        self.reference = self._load_reference_list()
        self.by_run = {row['combined']: row for row in self.reference}
        self.acoustic_files = self._index_acoustic_files()
        self.instrument_types = self._load_instrument_types()

    # -- loading -----------------------------------------------------------

    def _load_reference_list(self):
        pattern = os.path.join(self.base, '*FullRefList.csv')
        matches = glob.glob(pattern)
        if not matches:
            raise FileNotFoundError('No FullRefList.csv under ' + self.base)
        rows = []
        with _open_csv(matches[0]) as handle:
            for row in csv.DictReader(handle):
                clean = {k: (v.strip() if isinstance(v, str) else v) for k, v in row.items()}
                if clean.get('combined'):
                    rows.append(clean)
        return rows

    def _index_acoustic_files(self):
        """Map run id -> {mic number: path}, searching the day subdirectories."""
        index = defaultdict(dict)
        acoustic_root = os.path.join(self.base, self.aircraft + '_Acoustic_Data')
        for path in glob.glob(os.path.join(acoustic_root, '**', '*_pascal.nc'), recursive=True):
            name = os.path.basename(path)
            parts = name.split('_')
            if len(parts) < 3:
                continue
            run, mic = parts[0], parts[1]
            try:
                mic_number = int(mic)
            except ValueError:
                continue
            # Some runs appear both loose in the top level and inside a day
            # directory; either copy is fine, so first one wins.
            index[run].setdefault(mic_number, path)
        return dict(index)

    def _load_instrument_types(self):
        """Map microphone number -> instrument type, merged over the layout lists."""
        types = {}
        for pattern in ('*MicFullList.csv', '*StaticList.csv'):
            for path in glob.glob(os.path.join(self.base, pattern)):
                with _open_csv(path) as handle:
                    for row in csv.DictReader(handle):
                        try:
                            mic_number = int(str(row.get('M', '')).strip())
                        except (TypeError, ValueError):
                            continue
                        instrument = str(row.get('insttype', '')).strip()
                        # A microphone number can appear on more than one
                        # layout; keep the ground-board reading if any layout
                        # has one, since that is the channel we process.
                        if mic_number not in types or instrument in GROUND_BOARD_INSTRUMENTS:
                            types[mic_number] = instrument
        return types

    # -- queries -----------------------------------------------------------

    def runs(self, conditions=None, exclude_conditions=('AMB',), steady_only=False):
        """Run ids that have both acoustic data and a tracking file.

        ``steady_only=True`` additionally requires the flight card's own bank
        angle and acceleration-rate fields to read as zero -- see
        :func:`is_steady_flight_card`.  This is what determines which runs get
        a source sphere at all: turns and accelerating/decelerating passes
        smear directivity across azimuth in a way depropagation does not
        correct for.  Against the legacy Be407 sphere set, see
        :func:`is_steady_flight_card`.
        """
        out = []
        for row in self.reference:
            run = row['combined']
            if conditions is not None and row.get('test_cond') not in conditions:
                continue
            if exclude_conditions and row.get('test_cond') in exclude_conditions:
                continue
            if steady_only and not is_steady_flight_card(row):
                continue
            if run not in self.acoustic_files:
                continue
            if not os.path.exists(self.track_path(run)):
                continue
            out.append(run)
        return sorted(set(out))

    def track_path(self, run):
        return os.path.join(self.base, self.aircraft + '_AC_Data', run + 'AC.csv')

    def load_track(self, run):
        """:func:`load_track` of ``run``, its z referred to :attr:`track_datum`: with
        ``'reference'``, z is the track's altitude less the reference list's ``ref_elips_ft``,
        the datum the microphones' heights (their files' Z, the microphone lists) use."""
        track = load_track(self.track_path(run))
        if self.track_datum == 'reference':
            elips = _float_or_nan((self.by_run.get(run) or {}).get('ref_elips_ft'))
            if 'alt' not in track or not np.isfinite(elips):
                raise ValueError('run {}: track_datum "reference" needs the track\'s alt and the reference '
                                 'list\'s ref_elips_ft'.format(run))
            track['z'] = track['alt'] - elips
        return track

    @property
    def year(self):
        """The year the test was flown: the first four-digit year in a recording's ``date``
        attribute ("August 2017", "June/July 2019"), or :data:`TEST_YEAR`."""
        if self._year is None:
            path = next((p for files in self.acoustic_files.values() for p in files.values()), None)
            if path is not None:
                try:
                    with Dataset(path, mode='r') as handle:
                        self.note_recording_year(handle)
                except OSError:
                    pass
        return self._year or TEST_YEAR

    def note_recording_year(self, handle):
        """Take :attr:`year` from an open recording's ``date`` attribute, if not known yet: a
        build reads it from a channel it opens anyway, so no file is opened for it."""
        if self._year is None:
            found = re.search(r'(19|20)\d\d', str(getattr(handle, 'date', '')))
            # 0: looked, and the recordings do not say (TEST_YEAR then).
            self._year = int(found.group(0)) if found else 0

    def ambient_run(self, run):
        """The ambient run to gate ``run`` against.

        Prefers the same array layout and the same test day, then falls back to
        the same layout on any day, choosing whichever ambient run is closest in
        time.  Gating against a different layout would compare a channel with a
        microphone that was somewhere else, so that is refused.
        """
        row = self.by_run.get(run)
        if row is None:
            raise KeyError('Unknown run ' + str(run))
        layout = row.get('layout')
        candidates = [r for r in self.reference
                      if r.get('test_cond') == 'AMB'
                      and r.get('layout') == layout
                      and r['combined'] in self.acoustic_files]
        if not candidates:
            return None

        def day(candidate):
            return candidate['combined'][:3]

        seconds = reference_seconds

        same_day = [c for c in candidates if day(c) == day(row)]
        pool = same_day or candidates
        run_seconds = seconds(row)
        if np.isfinite(run_seconds):
            finite = [c for c in pool if np.isfinite(seconds(c))]
            if finite:
                return min(finite, key=lambda c: abs(seconds(c) - run_seconds))['combined']
        return pool[0]['combined']

    def ground_board_mics(self, run):
        """Microphone numbers for ``run`` that sit on a ground board."""
        available = self.acoustic_files.get(run, {})
        mics = []
        for mic_number in sorted(available):
            instrument = self.instrument_types.get(mic_number)
            if instrument is None:
                warnings.warn('Run {}: no instrument type for mic {}; skipping it'
                              .format(run, mic_number))
                continue
            if instrument in GROUND_BOARD_INSTRUMENTS and not self.bad_channel(run, mic_number):
                mics.append(mic_number)
        return mics

    def bad_channel(self, run, mic_number):
        """Why the test's logs call ``mic_number`` bad in ``run`` (:data:`BAD_CHANNELS`), or None."""
        for (aircraft, prefix), channels in BAD_CHANNELS.items():
            if aircraft == self.aircraft and str(run).startswith(prefix) and int(mic_number) in channels:
                return channels[int(mic_number)]
        return None


# --------------------------------------------------------------------------
# Tracking
# --------------------------------------------------------------------------

def _open_csv(path):
    """Open a dataset CSV tolerantly.

    ``R66FullRefList.csv`` carries a stray non-UTF-8 byte (0x89 at offset
    36283) in a comment field.  It decodes as U+FFFD (``errors='replace'``),
    so the run index still reads rather than the whole aircraft failing to load.
    """
    return open(path, encoding='utf-8-sig', errors='replace', newline='')


def vz_sign(track):
    """+1 if the track's ``vz`` is positive up, -1 if positive down, from ``z`` itself.

    The files do not agree: ``z`` is positive up throughout, and ``vz`` is
    positive DOWN in every file (agreement with ``d/dt`` of ``z`` around -0.99)
    except EC130B4 test day 298, whose 49 files have it positive UP (+1.000).
    Assuming down everywhere labeled those days' descents climbs.

    A track with too little vertical motion to judge -- level passes and hovers,
    about 40 files across the dataset, all leaning negative -- falls back to
    down, the form every day but one uses; there the sign hardly matters.
    """
    dz = np.gradient(track['z'], track['time'])
    vz = track['vz']
    # Uncentered, so a steady descent -- constant dz/dt, no variance to
    # correlate -- still decides: vz . dz/dt is +|dz|^2 when they agree.
    rms = lambda x: np.sqrt(np.mean(np.square(x)))
    if rms(vz) < 0.5 or rms(dz) < 0.5:                 # ft/s
        return -1.0
    agreement = np.mean(vz * dz) / (rms(vz) * rms(dz))
    if agreement > 0.5:
        return 1.0
    if agreement < -0.5:
        return -1.0
    warnings.warn('vz and dz/dt barely agree (cosine {:.2f}); taking vz as positive down, '
                  'as every day but EC130B4 day 298 stores it'.format(agreement))
    return -1.0


def load_track(path):
    """Load a tracking CSV, making the vertical velocity positive up.

    ``z`` is positive up, but whether ``vz`` is depends on the file (test day); see
    :func:`vz_sign`.  :func:`flight_acoustics.hemigen` only takes heading from
    the horizontal components, so the sign does not corrupt the hemisphere
    geometry, but it does set the flight path angle -- which is how a descent
    gets labeled as a climb.
    """
    data = np.genfromtxt(path, delimiter=',', names=True)
    if data.size < 2:
        raise ValueError('Tracking file has too few samples: ' + path)
    track = {name: np.asarray(data[name], dtype=float) for name in data.dtype.names}
    track['time'] = track['utcsec']
    track['vz_up'] = vz_sign(track) * track['vz']
    track['fpa_deg'] = np.degrees(np.arctan2(track['vz_up'],
                                             np.hypot(track['vx'], track['vy'])))
    track['ground_speed_knots'] = track['VGk']
    return track


def _true_runs(mask):
    """Half-open ``(starts, stops)`` index arrays of the runs of True in ``mask``."""
    edges = np.flatnonzero(np.diff(np.concatenate(([False], mask, [False]))))
    return edges[::2], edges[1::2]


def _close_short_gaps(ok, time, max_gap_s):
    """Fill interior runs of False shorter than ``max_gap_s``.

    Steadiness is judged sample by sample at 50 Hz, so one gust-induced roll
    spike marks a single sample unsteady and splits an otherwise good 40 s
    window into two 20 s halves.  Closing brief gaps keeps the window whole
    while still rejecting a real turn, which lasts seconds rather than
    hundredths.

    2.0 s (not the 0.5 s this was first tuned to) is what generalizes: tuned
    against Be407 alone, 0.5 s recovered every Be407 run but left every other
    aircraft with a 17-50% "steady segment too short" failure rate, because a
    lighter, twitchier airframe's gust response is a wider, longer-lived
    excursion, not sensor noise -- R44's median roll and turn rate sit
    comfortably inside the default tolerances (1.3 deg, 1.17 deg/s on one
    representative run) while a single gust spikes to 16 deg / 8 deg/s for a
    couple of seconds. Surveyed across every run that failed on duration in
    the six-aircraft rebuild (100 runs): 0% recovered at 0.5 s (all had
    already failed there), 48% at 1.0 s, 57% at 1.5 s, 62% at 2.0 s, 65% at
    3.0 s -- past 2 s the extra recovery is small, and a longer bridge starts
    rejoining what could be a genuine multi-second deviation rather than a
    gust. The steadiness bounds themselves (roll, turn rate, speed, FPA) are
    untouched by this -- only how long a brief excursion can be before it
    counts as a real break.

    Only a gap with steady flight on both sides is a gap: an unsteady stretch
    at the start or end of the record bridges nothing, so it is left alone,
    however short.
    """
    ok = np.asarray(ok, dtype=bool).copy()
    if max_gap_s <= 0.0:
        return ok
    for start, stop in zip(*_true_runs(~ok)):
        if start > 0 and stop < ok.size and time[stop] - time[start] <= max_gap_s:
            ok[start:stop] = True
    return ok


#: A sphere is refused when more than this share of the window that sets a pass's exposure
#: (|phi| to 60 deg, theta 30 to 150 deg) lies more than 30 deg from every sample: too much of
#: it is then extrapolation.  Of 584 spheres of five aircraft 93 percent have none.  Four built
#: from a run-in far short of the array were 3 to 5.5 dB rms off a repeat of their condition,
#: and 1 to 2 dB from a stretch over it.
MAX_UNDERSAMPLED_SHARE = 0.25


def steady_window(track, speed_tolerance_knots=4.0, fpa_tolerance_deg=2.0,
                  roll_tolerance_deg=5.0, turn_rate_tolerance_deg_s=1.5,
                  max_array_range=None, min_duration_s=8.0, max_gap_s=2.0, undersampled=None,
                  max_undersampled_share=MAX_UNDERSAMPLED_SHARE):
    """Longest contiguous stretch of steady flight in ``track`` that the array hears from below.

    Returns ``(index_start, index_stop)`` as a half-open slice.  Steadiness is
    judged against the median condition over the half of the record closest to
    the array, which is the part the microphones actually hear; taking the
    median over the whole record would be pulled by the turn-in and the
    climb-away at the ends.

    Speed and flight path angle alone do not exclude the turn onto the run:
    a level turn holds both.  Bank angle and turn rate do, so both are
    required as well -- a sphere built through a turn smears directivity
    across azimuth, since the airframe is rotating relative to the array.

    The speed and flight path angle tests are a band around the run's own
    median, so they bound scatter directly and a monotonic drift only through
    the band width.  Measured over the 113 Be407 conditions, the defaults
    leave a median end-to-end drift of 2.3 kt and 0.8 deg, with a worst case
    of 7.7 kt and 3.4 deg.  Tightening to +-3 kt / +-1.5 deg takes the worst
    case to 6.2 kt / 3.1 deg but costs 9 of the 113 runs, and +-2 / +-1 costs
    29 -- the tolerances are the knob for that trade.

    ``max_array_range``, when given, additionally restricts the window to
    where the vehicle is within that distance of the run's reference point,
    the track frame's origin (same units as the track).  That bounds the
    vehicle, not the propagation path -- this array spans over 6000 ft, so a
    microphone at the far end is still 5000+ ft away from a vehicle sitting
    over the reference point.  Bounding the path is what straight-ray validity actually asks for, and
    ``depropagate_hemisphere(max_range=)`` does it per emission point and
    microphone; this is the blunter instrument, off by default because it
    also throws away whole runs and, on a steep descent, selects the flare.

    ``undersampled``, when given, is called with a stretch's ``(index_start, index_stop)`` and
    returns the share (0 to 1) of the sphere's window that matters it leaves unsampled
    (:func:`window_undersampled_share`).  A run has often two or more steady stretches of at
    least ``min_duration_s``, and the longest may be the run-in, 6,000 to 12,000 ft out, whose
    sphere is then extrapolated from a few shallow directions ahead.  So the longest stretch is
    taken while it leaves at most ``max_undersampled_share`` unsampled; else the longest that
    does; and only when none does, the one that leaves least.  Without ``undersampled`` the
    longest is taken wherever it lies.
    """
    speed = track['ground_speed_knots']
    fpa = track['fpa_deg']
    slant = np.sqrt(track['x'] ** 2 + track['y'] ** 2 + track['z'] ** 2)
    near = slant <= np.median(slant)
    if not np.any(near):
        near = np.ones_like(slant, dtype=bool)
    speed_reference = float(np.median(speed[near]))
    fpa_reference = float(np.median(fpa[near]))

    ok = np.logical_and(np.abs(speed - speed_reference) <= speed_tolerance_knots,
                        np.abs(fpa - fpa_reference) <= fpa_tolerance_deg)
    if 'roll' in track:
        ok = np.logical_and(ok, np.abs(track['roll']) <= float(roll_tolerance_deg))
    if 'heading' in track and track['heading'].size > 1:
        # Unwrap before differentiating, or every pass through +/-180 reads as
        # a turn of several hundred degrees per second.
        heading = np.degrees(np.unwrap(np.radians(track['heading'])))
        turn_rate = np.gradient(heading, track['time'])
        ok = np.logical_and(ok, np.abs(turn_rate) <= float(turn_rate_tolerance_deg_s))
    ok = _close_short_gaps(ok, track['time'], float(max_gap_s))
    if max_array_range is not None:
        # Applied after closing: this one is a geometric window, not a
        # transient, so a gap in it is real.
        ok = np.logical_and(ok, slant <= float(max_array_range))
    if not np.any(ok):
        raise ValueError('No steady flight segment found')

    # Longest run of True first; a stable sort keeps the first of equally long ones first.
    starts, stops = _true_runs(ok)
    order = np.argsort(starts - stops, kind='stable')
    stretches = [(int(starts[i]), int(stops[i])) for i in order]

    def duration(stretch):
        return track['time'][stretch[1] - 1] - track['time'][stretch[0]]

    if duration(stretches[0]) < min_duration_s:
        raise ValueError('Steady segment is only {:.1f} s long (need {:.1f} s)'
                         .format(duration(stretches[0]), min_duration_s))
    if undersampled is None:
        return stretches[0]
    shares = []
    for stretch in stretches:
        if duration(stretch) < min_duration_s:
            continue
        share = float(undersampled(*stretch))
        if share <= float(max_undersampled_share):
            return stretch
        shares.append((share, stretch))
    return min(shares, key=lambda entry: entry[0])[1]


def window_undersampled_share(track, index_start, index_stop, ground_mics, *, max_range_ft=2000.0,
                              min_elevation_deg=2.0, point_stride=10,
                              flight_path_angle_reference='effective'):
    """Share (0 to 1) of the sphere's window that matters with no emission direction near it.

    From the geometry alone, before any audio: every ``point_stride``-th sample of the window
    to every ground board (``ground_mics``, (n, 3), ft, in the track frame) along a straight
    line, kept within ``max_range_ft`` and at least ``min_elevation_deg`` below the horizon, is
    a sample; the share is :func:`gridding.undersampled_share` of them, the azimuth measured
    from the ground velocity and, for an 'effective' ``flight_path_angle_reference``, the axes
    tilted with the window's force as :func:`build_sphere` tilts them.  1.0 when no pair is left.
    """
    window = slice(int(index_start), int(index_stop), max(1, int(point_stride)))
    source = np.column_stack([np.asarray(track[c], dtype=float)[window] for c in ('x', 'y', 'z')])
    velocity = np.column_stack([np.asarray(track[c], dtype=float)[window] for c in ('vx', 'vy', 'vz_up')])
    line = np.asarray(ground_mics, dtype=float).reshape(-1, 3)[None, :, :] - source[:, None, :]
    distance = np.linalg.norm(line, axis=-1)
    plan = np.hypot(line[..., 0], line[..., 1])
    elevation = np.degrees(np.arctan2(-line[..., 2], plan))
    course = np.arctan2(velocity[:, 1], velocity[:, 0])[:, None]
    # UMAPR: 180 ahead, 90 starboard, and the track frame's y is to port of x.
    azimuth = 180.0 + np.degrees(np.arctan2(line[..., 1], line[..., 0]) - course)
    kept = (distance <= float(max_range_ft)) & (elevation >= float(min_elevation_deg))
    if not kept.any():
        return 1.0
    if flight_path_angle_reference == 'effective':
        force = window_force(track, index_start, index_stop)
        if np.isfinite(force).all():
            azimuth, elevation = tilt_directions(azimuth, elevation, force, velocity)
    return undersampled_share(elevation[kept], azimuth[kept])


#: The steady-window references :func:`find_steady_window` reports: the run's median over the half
#: of the record nearest the array (:func:`steady_window`), or the window's own (the fallback).
STEADY_REFERENCES = ('near half', 'own')

#: The tolerances :func:`find_steady_window` passes on to either search.
STEADY_TOLERANCES = ('speed_tolerance_knots', 'fpa_tolerance_deg', 'roll_tolerance_deg',
                     'turn_rate_tolerance_deg_s', 'max_gap_s')


def card_path_sign(row):
    """The sign of the path a reference-list row's card flies: +1 climbing (a positive ``fpa``,
    or a climb named by power, such as the 2019 cards' BROC, best rate of climb), -1
    descending, 0 level, None when the card does not say (a blank or an approach procedure's
    name)."""
    text = (row.get('fpa') or '').strip().upper()
    if text in ('BROC', 'MCP'):
        return 1
    try:
        value = float(text)
    except ValueError:
        return None
    return int(np.sign(value))


def local_steady_window(track, speed_tolerance_knots=4.0, fpa_tolerance_deg=2.0,
                        roll_tolerance_deg=5.0, turn_rate_tolerance_deg_s=1.5,
                        min_duration_s=8.0, max_gap_s=2.0, path_sign=None):
    """Longest stretch of ``track`` steady about a condition of its own.

    :func:`steady_window` holds speed and flight path angle to a band about the run's median
    over the half of the record nearest the array.  A card whose condition is flown away from
    the array's middle has no window there: the 2019 S-76D climbs (C1, C2) dive to 80 ft before
    the array, pull up and climb at +11 to +23 deg past it, so that half's median path angle
    is a few degrees and the climb lies outside the band.  Here the band floats: the stretch's
    speed and path angle each stay within a band of the same width (twice the tolerance) about
    a value of the stretch's own, and the roll and turn-rate tests are :func:`steady_window`'s.
    O(n), with monotonic deques for the running extremes.

    A floating band also takes the run-in: the climbs' longest steady stretch is the shallow
    descent before the pull-up.  ``path_sign`` (:func:`card_path_sign`) keeps the card's own:
    +1 only samples climbing by more than the tolerance, -1 descending by more, 0 within twice
    it of level.
    """
    speed = np.asarray(track['ground_speed_knots'], dtype=float)
    fpa = np.asarray(track['fpa_deg'], dtype=float)
    time = np.asarray(track['time'], dtype=float)
    ok = np.isfinite(speed) & np.isfinite(fpa)
    if path_sign is not None:
        ok &= {1: fpa > fpa_tolerance_deg, -1: fpa < -fpa_tolerance_deg,
               0: np.abs(fpa) <= 2.0 * fpa_tolerance_deg}[int(path_sign)]
    if 'roll' in track:
        ok &= np.abs(track['roll']) <= float(roll_tolerance_deg)
    if 'heading' in track and track['heading'].size > 1:
        heading = np.degrees(np.unwrap(np.radians(track['heading'])))
        ok &= np.abs(np.gradient(heading, track['time'])) <= float(turn_rate_tolerance_deg_s)
    ok = _close_short_gaps(ok, time, float(max_gap_s))
    widths = (2.0 * float(speed_tolerance_knots), 2.0 * float(fpa_tolerance_deg))
    best = (0.0, 0, 0)
    for run_start, run_stop in zip(*_true_runs(ok)):
        values = (speed[run_start:run_stop], fpa[run_start:run_stop])
        lows, highs = ([collections.deque(), collections.deque()] for _ in range(2))
        left = 0
        for right in range(run_stop - run_start):
            for v, low, high in zip(values, lows, highs):
                while low and v[low[-1]] >= v[right]:
                    low.pop()
                low.append(right)
                while high and v[high[-1]] <= v[right]:
                    high.pop()
                high.append(right)
            while any(v[high[0]] - v[low[0]] > width for v, low, high, width in zip(values, lows, highs, widths)):
                left += 1
                for low, high in zip(lows, highs):
                    if low[0] < left:
                        low.popleft()
                    if high[0] < left:
                        high.popleft()
            duration = time[run_start + right] - time[run_start + left]
            if duration > best[0]:
                best = (duration, run_start + left, run_start + right + 1)
    if best[0] < min_duration_s:
        raise ValueError('Steady segment is only {:.1f} s long about its own condition (need {:.1f} s)'
                         .format(best[0], min_duration_s))
    return best[1], best[2]


def find_steady_window(track, *, local_fallback=False, min_duration_s=8.0, max_array_range=None,
                       path_sign=None, undersampled=None, tolerances=None):
    """``(index_start, index_stop, reference)``: :func:`steady_window`'s window, or with
    ``local_fallback`` and none there, :func:`local_steady_window`'s on the card's
    ``path_sign``; ``reference`` is the :data:`STEADY_REFERENCES` entry it was judged
    against.  The fallback ignores ``max_array_range``, so the two are not combined.
    ``undersampled`` is :func:`steady_window`'s, and ``tolerances`` a dict of the tolerances
    either window search takes (``speed_tolerance_knots``, ``fpa_tolerance_deg``,
    ``roll_tolerance_deg``, ``turn_rate_tolerance_deg_s``, ``max_gap_s``)."""
    tolerances = dict(tolerances or {})
    unknown = set(tolerances) - set(STEADY_TOLERANCES)
    if unknown:
        raise ValueError('unknown steady tolerances {}; they are {}'.format(
            ', '.join(sorted(unknown)), ', '.join(STEADY_TOLERANCES)))
    try:
        start, stop = steady_window(track, max_array_range=max_array_range, min_duration_s=min_duration_s,
                                    undersampled=undersampled, **tolerances)
        return start, stop, STEADY_REFERENCES[0]
    except ValueError:
        if not local_fallback or max_array_range is not None:
            raise
    start, stop = local_steady_window(track, min_duration_s=min_duration_s, path_sign=path_sign, **tolerances)
    return start, stop, STEADY_REFERENCES[1]


def flight_condition(track, index_start, index_stop):
    """Mean ground speed (knots) and flight path angle (deg) over a window."""
    speed = float(np.mean(track['ground_speed_knots'][index_start:index_stop]))
    fpa = float(np.mean(track['fpa_deg'][index_start:index_stop]))
    return speed, fpa


# --------------------------------------------------------------------------
# The track frame
# --------------------------------------------------------------------------

#: WGS84 semi-major axis (ft) and first eccentricity squared, for the local radii of
#: curvature that turn latitude and longitude into feet about a run's reference point.
WGS84_A_FT = 6378137.0 / 0.3048
WGS84_E2 = 6.69437999014e-3

#: A track frame's +x bearing fitted from the track's own latitude and longitude must agree
#: with the reference list's ``true_heading`` to this many degrees.  Over every track of the
#: six aircraft they agree to 0.4 deg (Amedee's flight layout 270, its hover layout 279;
#: Eglin's 140 and 92.3).
FRAME_BEARING_TOLERANCE_DEG = 1.0

#: The fit is attempted only over a track spanning at least this much ground (ft); a hover's
#: few feet of drift do not fix a direction.
FRAME_FIT_MIN_SPAN_FT = 500.0


def _float_or_nan(value):
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return float('nan')


def local_east_north_ft(lat_deg, lon_deg, lat0_deg, lon0_deg):
    """East and north (ft) of points from a reference point, on the WGS84 ellipsoid's
    local radii of curvature at the reference: good to a fraction of a foot over the few
    kilometers of an array."""
    lat0 = np.radians(float(lat0_deg))
    w = 1.0 - WGS84_E2 * np.sin(lat0) ** 2
    meridional = WGS84_A_FT * (1.0 - WGS84_E2) / w ** 1.5
    normal = WGS84_A_FT / np.sqrt(w)
    east = np.radians(np.asarray(lon_deg, dtype=float) - float(lon0_deg)) * normal * np.cos(lat0)
    north = np.radians(np.asarray(lat_deg, dtype=float) - float(lat0_deg)) * meridional
    return east, north


def east_north_to_frame(bearing_deg, east, north):
    """East/north components to the track frame, whose +x lies along compass ``bearing_deg``
    and +y along ``bearing_deg - 90`` (to the left of +x), z up: the frame of every 2017 AC
    track, fitted from their latitude and longitude."""
    b = np.radians(float(bearing_deg))
    east, north = np.asarray(east, dtype=float), np.asarray(north, dtype=float)
    return east * np.sin(b) + north * np.cos(b), -east * np.cos(b) + north * np.sin(b)


def frame_to_east_north(bearing_deg, x, y):
    """The inverse of :func:`east_north_to_frame`."""
    b = np.radians(float(bearing_deg))
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    return x * np.sin(b) - y * np.cos(b), x * np.cos(b) + y * np.sin(b)


def heading_to_frame(heading_deg, bearing_deg):
    """Unit (x, y) of compass headings in the track frame of :func:`east_north_to_frame`."""
    h = np.radians(np.asarray(heading_deg, dtype=float))
    return east_north_to_frame(bearing_deg, np.sin(h), np.cos(h))


def frame_bearing_deg(row, track=None, tolerance_deg=FRAME_BEARING_TOLERANCE_DEG):
    """Compass bearing of a run's track-frame +x axis.

    The reference list's ``true_heading`` is that bearing: 270 on Amedee's flight layout,
    279 on its hover (static) layout, 140 and 92.3 at Eglin.  It is not one value for the
    whole test, which is what the heading frame and the hovers need it for: a compass
    heading means nothing in the track frame until it is known.  When the track carries
    latitude and longitude and spans enough ground, the bearing is also fitted from them
    and must agree, so a wrong reference-list entry is refused rather than turning every
    heading by the error.  Without ``true_heading`` the
    fit alone is used.  Raises ValueError when neither is available.
    """
    listed = _float_or_nan(row.get('true_heading'))
    fitted = float('nan')
    lat0, lon0 = _float_or_nan(row.get('ref_lat')), _float_or_nan(row.get('ref_lon'))
    if track is not None and {'lat', 'lon', 'x'} <= set(track) and np.isfinite(lat0) and np.isfinite(lon0):
        east, north = local_east_north_ft(track['lat'], track['lon'], lat0, lon0)
        good = np.isfinite(east) & np.isfinite(north) & np.isfinite(track['x'])
        if good.sum() > 2 and np.ptp(east[good]) ** 2 + np.ptp(north[good]) ** 2 >= FRAME_FIT_MIN_SPAN_FT ** 2:
            a, b = np.linalg.lstsq(np.column_stack((east[good], north[good])), track['x'][good], rcond=None)[0]
            fitted = float(np.degrees(np.arctan2(a, b)) % 360.0)
    if np.isfinite(listed) and np.isfinite(fitted):
        difference = (fitted - listed + 180.0) % 360.0 - 180.0
        if abs(difference) > tolerance_deg:
            raise ValueError('the track frame fitted from latitude and longitude runs along {:.1f} deg, but the '
                             'reference list gives true_heading {:g}'.format(fitted, listed))
        return listed % 360.0
    if np.isfinite(listed):
        return listed % 360.0
    if np.isfinite(fitted):
        return fitted
    raise ValueError('no true_heading in the reference list and no latitude/longitude in the track to fit it '
                     'from, so a compass direction cannot be put into the track frame')


def ground_microphone_positions(test, run, numbers=None):
    """The run's layout's ground-board microphones in its track frame (ft), from the
    layout's microphone list (the reference list's ``mic_loc_file``).

    The list gives each microphone's latitude, longitude and ellipsoidal height in meters;
    the track's z is ellipsoidal height less ``ref_elips_ft`` (alt - z is that constant in
    every track).  Checked on run 285236: microphones 1, 3, 10, 17 and 36 land within
    0.6 ft in plan and 0.5 ft in height of the X, Y and Z their acoustic files carry.
    ``numbers`` keeps only those microphones (the list's ``M``).  Returns ``(positions, None)``,
    or ``(None, reason)`` when the list, the reference point or a column is missing.
    """
    row = test.by_run.get(run) or {}
    name = (row.get('mic_loc_file') or '').strip()
    if not name:
        return None, 'the reference list names no mic_loc_file'
    path = os.path.join(test.base, name)
    if not os.path.exists(path):
        return None, 'no microphone list {}'.format(path)
    lat0, lon0 = _float_or_nan(row.get('ref_lat')), _float_or_nan(row.get('ref_lon'))
    elips0 = _float_or_nan(row.get('ref_elips_ft'))
    if not (np.isfinite(lat0) and np.isfinite(lon0) and np.isfinite(elips0)):
        return None, 'the reference list gives no ref_lat/ref_lon/ref_elips_ft'
    try:
        bearing = frame_bearing_deg(row)
    except ValueError as error:
        return None, str(error)
    lat, lon, height_m = [], [], []
    with _open_csv(path) as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []

        def column(prefix):
            return next((f for f in fields if f and f.strip().lower().startswith(prefix)), None)
        # Ellipsoidal height: 'Hgt(m)' in the 2017 lists, 'Elips(m)' in the 2019 one.
        lat_key, lon_key, hgt_key = column('latitude'), column('longitude'), column('hgt') or column('elips')
        if None in (lat_key, lon_key, hgt_key):
            return None, '{} has no Latitude/Longitude/Hgt columns'.format(name)
        for entry in reader:
            if str(entry.get('insttype', '')).strip() not in GROUND_BOARD_INSTRUMENTS:
                continue
            if numbers is not None and _float_or_nan(entry.get('M')) not in numbers:
                continue
            values = [_float_or_nan(entry.get(key)) for key in (lat_key, lon_key, hgt_key)]
            if all(np.isfinite(values)):
                lat.append(values[0])
                lon.append(values[1])
                height_m.append(values[2])
    if not lat:
        return None, '{} lists no ground-board microphone with a position'.format(name)
    east, north = local_east_north_ft(lat, lon, lat0, lon0)
    x, y = east_north_to_frame(bearing, east, north)
    z = np.asarray(height_m) / 0.3048 - elips0
    return np.column_stack((x, y, z)), None


# --------------------------------------------------------------------------
# Track checks
# --------------------------------------------------------------------------

#: A run is refused when its tracked position comes closer than this (ft) to the ground
#: under it, the nearest ground board's height, anywhere in the window it is depropagated
#: from.  Below the microphones is impossible, and so is within 10 ft: the B407's antenna
#: reads 9-10 ft with the aircraft on the ground (runs 283421-2).  Every steady window of
#: the six aircraft but one stays above 27 ft; 285236 descends to 66 ft below the boards.
MIN_HEIGHT_ABOVE_ARRAY_FT = 10.0

#: A run is refused when its z departs from its own altitude (``alt - ref_elips_ft``) by
#: more than this (ft) in the window: z would then not be the height the frame says.  The
#: largest departure in any steady window of the six aircraft is 3.5 ft.
MAX_ALTITUDE_MISMATCH_FT = 10.0

#: A window is flagged when its along-track acceleration, averaged over
#: :data:`TRACK_CHECK_AVERAGING_S`, falls below minus this (ft/s^2, 1.8 kt/s) anywhere in it.
DECELERATION_FLAG_FT_S2 = 3.0

#: A window is flagged as ending at a decelerating level-off when, within
#: :data:`LEVEL_OFF_LOOKAHEAD_S` of its end, the aircraft both decelerates along track by
#: more than LEVEL_OFF_DECELERATION_FT_S2 and raises its flight path angle by more than
#: LEVEL_OFF_FPA_RISE_DEG over the window's mean (both averaged over
#: :data:`TRACK_CHECK_AVERAGING_S`).  Run 283101 (card D4) is the case: a level segment at
#: 75 ft whose window ends 2 s before an aborted pull-up.
LEVEL_OFF_DECELERATION_FT_S2 = 2.5
LEVEL_OFF_FPA_RISE_DEG = 1.5
LEVEL_OFF_LOOKAHEAD_S = 3.0

#: A window is flagged when its mean flight path angle is this far (deg) from the flight
#: card's ``fpa``: the window was not flown at the card's condition (283101, card -3 deg,
#: is a level segment).  The sphere is labeled with the window's own condition either way.
CARD_FPA_FLAG_DEG = 2.0

#: A window is flagged when its mean acceleration turns the effective flight path angle this far
#: (deg) from the track's.  A steady acceleration a tilts the force the rotor
#: carries as a climb of a/g would (1 ft/s^2, 0.6 kt/s, is 1.8 deg), and steady_window's speed
#: tolerance lets one through: 8 kt gained over 8 s is 1.7 ft/s^2.  The value is steady_window's
#: own tolerance on the flight path angle.  Of 685 windows of seven aircraft 10 pass it.  An
#: effective sphere (:func:`build_sphere`) is corrected for it, so the flag is then no fault.
EFFECTIVE_ANGLE_FLAG_DEG = 2.0

#: A window is flagged when its flight path angle, fitted by a straight line, changes by more
#: than this (deg) from end to end: all of the band the default tolerance of 2 deg either side
#: allows, so only a window accepted with wider ones (``steady_tolerances``) can pass it by much.
PATH_CHANGE_FLAG_DEG = 4.0

#: A run is refused when its roll passes this (deg) anywhere in the window.  steady_window
#: holds roll to 5 deg but closes gaps of up to 2 s, so a brief larger roll stays inside: up to
#: 7.7 deg in 1,152 windows of seven aircraft.  The other two read 63 and 85 deg (298265,
#: 298268): no bank, but the noise of a failed tracker, whose heights were wrong too.
MAX_ROLL_DEG = 15.0

#: A run is refused, or flagged, when its height departs by more than this (ft) from the
#: median of the other passes flown at its card's flight path angle, in the median over
#: :data:`SIBLING_X_FT`.  Passes at one angle aim at one point, so their heights agree: of 503
#: checked, 462 are within 50 ft and all but two within 142 ft.  The two, 505 and 1285 ft off
#: (298268, 298265), are heard at a third of the distance the tracker gives.
MAX_SIBLING_HEIGHT_FT = 300.0
SIBLING_HEIGHT_FLAG_FT = 100.0
SIBLING_X_FT = (-3000.0, 500.0)
MIN_SIBLINGS = 3

#: Running mean the acceleration and flight path tests take, s.
TRACK_CHECK_AVERAGING_S = 1.0


class TrackRefused(ValueError):
    """A run whose track fails :func:`check_track`; the message says why."""


class SphereUndersampled(ValueError):
    """A run whose samples leave too much of its sphere to extrapolation; the message says how much."""


class TrackCheck:
    """What :func:`check_track` found: ``refusals`` (reasons the run must not be
    depropagated), ``flags`` (worth knowing, not disqualifying) and ``metrics``."""

    def __init__(self, refusals, flags, metrics):
        self.refusals = list(refusals)
        self.flags = list(flags)
        self.metrics = dict(metrics)

    @property
    def refused(self):
        return bool(self.refusals)

    def __repr__(self):
        return 'TrackCheck(refusals={!r}, flags={!r})'.format(self.refusals, self.flags)


def _running_mean(values, samples):
    values = np.asarray(values, dtype=float)
    samples = int(max(1, min(samples, values.size)))
    if values.size == 0:
        return values
    return np.convolve(values, np.ones(samples) / samples, mode='valid')


def height_above_array(x, y, z, ground_mics=None):
    """Height (ft) of track points above the ground under them, and what that ground was.

    The ground under a point is the height of the ground board nearest it in plan
    (``ground_mics``, (n, 3) in the track frame); without boards, the frame's z = 0.
    """
    x, y, z = (np.asarray(v, dtype=float) for v in (x, y, z))
    if ground_mics is None:
        return z.copy(), 'frame z = 0'
    mics = np.asarray(ground_mics, dtype=float).reshape(-1, 3)
    nearest = np.argmin((x[:, None] - mics[None, :, 0]) ** 2 + (y[:, None] - mics[None, :, 1]) ** 2, axis=1)
    return z - mics[nearest, 2], 'nearest of {} ground boards'.format(mics.shape[0])


def check_track(track, index_start, index_stop, *, ground_mics=None, ref_elips_ft=None, card_fpa_deg=None,
                min_height_ft=MIN_HEIGHT_ABOVE_ARRAY_FT, max_altitude_mismatch_ft=MAX_ALTITUDE_MISMATCH_FT,
                deceleration_flag_ft_s2=DECELERATION_FLAG_FT_S2,
                level_off_deceleration_ft_s2=LEVEL_OFF_DECELERATION_FT_S2,
                level_off_fpa_rise_deg=LEVEL_OFF_FPA_RISE_DEG, level_off_lookahead_s=LEVEL_OFF_LOOKAHEAD_S,
                card_fpa_flag_deg=CARD_FPA_FLAG_DEG, averaging_s=TRACK_CHECK_AVERAGING_S, motion_flags=True,
                max_roll_deg=MAX_ROLL_DEG, sibling_heights=None, max_sibling_height_ft=MAX_SIBLING_HEIGHT_FT,
                sibling_height_flag_ft=SIBLING_HEIGHT_FLAG_FT,
                effective_angle_flag_deg=EFFECTIVE_ANGLE_FLAG_DEG, path_change_flag_deg=PATH_CHANGE_FLAG_DEG,
                flight_path_angle_reference='effective'):
    """Sanity of a loaded track (:func:`load_track`) over the window ``[index_start, index_stop)``
    it is to be depropagated from.

    Refusals, each a reason the run's depropagation geometry cannot be right:

    * the aircraft comes within ``min_height_ft`` of the ground under it, or goes below it,
      anywhere in the window.  The ground under each sample is the height of the nearest
      ground board in plan (``ground_mics``, (n, 3) in the track frame, from
      :func:`ground_microphone_positions`), which follows a sloping array (Eglin's boards
      span 25 ft); without them it is the frame's z = 0, the reference point's height,
      which on the Amedee lakebed is within 2 ft of every board.  None turns the test off.
      Known case: B407 run 285236 (card D19), whose steady window reaches 66 ft below the
      nearest boards where its twin 285235 stays 40 ft above them: the tracking altitude, not the frame,
      is wrong (its z follows its alt exactly).
    * z does not follow the track's own altitude: ``|alt - ref_elips_ft - z|`` exceeds
      ``max_altitude_mismatch_ft`` (needs ``alt`` in the track and ``ref_elips_ft``; None
      turns the test off), or the altitude is not finite.  A caller that corrects a track's
      height (the R66's altitude reads about 30 ft low) must shift ``alt`` with ``z``, or
      this refuses it.
    * z is not finite somewhere in the window.
    * the roll passes ``max_roll_deg`` in the window (not for a hover; None turns it off).
    * the pass flies more than ``max_sibling_height_ft`` above or below its siblings:
      ``sibling_heights`` is ``(departure_ft, n)`` from :func:`sibling_height_departure`, None
      without siblings.  Beyond ``sibling_height_flag_ft`` it is a flag.

    Flags (``motion_flags``; off for a hover, whose window is the whole record):

    * along-track deceleration (d|v_h|/dt, averaged over ``averaging_s``) beyond
      ``deceleration_flag_ft_s2`` inside the window;
    * the window ends at a decelerating level-off: within ``level_off_lookahead_s`` after
      it, deceleration beyond ``level_off_deceleration_ft_s2`` together with a flight path
      angle more than ``level_off_fpa_rise_deg`` above the window's mean.  The sphere holds
      only the window's emission points, so this is no fault in the sphere; it says the
      condition was left in a maneuver right after, as a descent's flare usually is.
    * the window's mean flight path angle is more than ``card_fpa_flag_deg`` from the
      card's ``card_fpa_deg``;
    * its mean acceleration puts the effective flight path angle (:func:`effective_path_angle`)
      more than ``effective_angle_flag_deg`` from the mean flight path angle.  The flag says
      which of the two the sphere is filed at (``flight_path_angle_reference``,
      :func:`build_sphere`'s);
    * the flight path angle changes by more than ``path_change_flag_deg`` through the window.

    Acceleration is not refused: :func:`steady_window` holds speed within a few knots of
    the window's median, which bounds any sustained acceleration inside it, though not below
    what turns the effective angle by a degree or two.

    Returns a :class:`TrackCheck`.
    """
    refusals, flags = [], []
    window = slice(int(index_start), int(index_stop))
    time = np.asarray(track['time'], dtype=float)
    t0 = float(time[0])
    x = np.asarray(track['x'], dtype=float)[window]
    y = np.asarray(track['y'], dtype=float)[window]
    z = np.asarray(track['z'], dtype=float)[window]
    t = time[window]
    metrics = dict(min_height_above_array_ft=float('nan'), mean_height_above_array_ft=float('nan'),
                   max_altitude_mismatch_ft=float('nan'), min_along_track_acceleration_ft_s2=float('nan'),
                   plane='frame z = 0', max_roll_deg=float('nan'), sibling_height_departure_ft=float('nan'),
                   effective_path_angle_deg=float('nan'), path_angle_change_deg=float('nan'))
    if z.size == 0:
        return TrackCheck(['the window is empty'], [], metrics)
    if not np.all(np.isfinite(z) & np.isfinite(x) & np.isfinite(y)):
        refusals.append('its position is not finite in the window')
        return TrackCheck(refusals, flags, metrics)

    height, metrics['plane'] = height_above_array(x, y, z, ground_mics)
    lowest = int(np.argmin(height))
    metrics['min_height_above_array_ft'] = float(height[lowest])
    metrics['mean_height_above_array_ft'] = float(np.mean(height))
    if min_height_ft is not None and height[lowest] < float(min_height_ft):
        where = 't = {:.1f} s, x = {:.0f} ft'.format(t[lowest] - t0, x[lowest])
        if height[lowest] < 0.0:
            refusals.append('the aircraft goes {:.0f} ft below the microphones at {} ({})'.format(
                -height[lowest], where, metrics['plane']))
        else:
            refusals.append('the aircraft comes within {:.1f} ft of the microphones at {}, under the {:g} ft '
                            'minimum ({})'.format(height[lowest], where, float(min_height_ft), metrics['plane']))

    elips = float('nan') if ref_elips_ft is None else float(ref_elips_ft)
    if 'alt' in track and np.isfinite(elips):
        mismatch = np.abs(np.asarray(track['alt'], dtype=float)[window] - elips - z)
        worst = float(np.max(mismatch))
        metrics['max_altitude_mismatch_ft'] = worst
        if max_altitude_mismatch_ft is not None:
            if not np.isfinite(worst):
                refusals.append('its altitude is not finite in the window, so z cannot be checked against it')
            elif worst > float(max_altitude_mismatch_ft):
                refusals.append('its z departs from its altitude less ref_elips_ft by up to {:.1f} ft (at most '
                                '{:g}; a caller that corrects z must correct alt by the same amount)'.format(
                                    worst, float(max_altitude_mismatch_ft)))

    if motion_flags and 'roll' in track:
        roll = np.abs(np.asarray(track['roll'], dtype=float)[window])
        if np.isfinite(roll).any():
            metrics['max_roll_deg'] = float(np.nanmax(roll))
            if max_roll_deg is not None and metrics['max_roll_deg'] > float(max_roll_deg):
                refusals.append('its roll reaches {:.0f} deg in the window (at most {:g}): a turn, or a noisy '
                                'track'.format(metrics['max_roll_deg'], float(max_roll_deg)))

    if sibling_heights is not None:
        departure, siblings = float(sibling_heights[0]), int(sibling_heights[1])
        metrics['sibling_height_departure_ft'] = departure
        said = 'it flies {:.0f} ft {} the median of the {} other passes at its card\'s flight path angle'.format(
            abs(departure), 'above' if departure > 0.0 else 'below', siblings)
        if max_sibling_height_ft is not None and abs(departure) > float(max_sibling_height_ft):
            refusals.append('{} (at most {:g} ft): its tracked height is wrong, or it was not flown as '
                            'carded'.format(said, float(max_sibling_height_ft)))
        elif sibling_height_flag_ft is not None and abs(departure) > float(sibling_height_flag_ft):
            flags.append(said)

    if motion_flags and 'vx' in track and 'vy' in track and time.size > 2:
        step = float(np.median(np.diff(time)))
        samples = max(1, int(round(float(averaging_s) / step))) if step > 0 else 1
        speed = np.hypot(np.asarray(track['vx'], dtype=float), np.asarray(track['vy'], dtype=float))
        along = np.gradient(speed, time)
        inside = _running_mean(along[window], samples)
        if inside.size:
            metrics['min_along_track_acceleration_ft_s2'] = float(np.min(inside))
            if deceleration_flag_ft_s2 is not None and np.min(inside) < -float(deceleration_flag_ft_s2):
                flags.append('it decelerates at {:.1f} ft/s^2 inside the window'.format(-np.min(inside)))
        stop = int(index_stop)
        after = slice(stop, int(np.searchsorted(time, time[stop - 1] + float(level_off_lookahead_s), side='right')))
        if (level_off_deceleration_ft_s2 is not None and level_off_fpa_rise_deg is not None
                and 'fpa_deg' in track and after.stop - after.start >= samples):
            fpa = np.asarray(track['fpa_deg'], dtype=float)
            deceleration = -float(np.min(_running_mean(along[after], samples)))
            rise = float(np.max(_running_mean(fpa[after], samples)) - np.mean(fpa[window]))
            if deceleration > float(level_off_deceleration_ft_s2) and rise > float(level_off_fpa_rise_deg):
                flags.append('the window ends at a decelerating level-off: within {:g} s of its end the '
                             'aircraft decelerates at {:.1f} ft/s^2 and its flight path angle rises {:.1f} deg'
                             .format(float(level_off_lookahead_s), deceleration, rise))
        card = float('nan') if card_fpa_deg is None else float(card_fpa_deg)
        if card_fpa_flag_deg is not None and np.isfinite(card) and 'fpa_deg' in track:
            flown = float(np.mean(np.asarray(track['fpa_deg'], dtype=float)[window]))
            if abs(flown - card) > float(card_fpa_flag_deg):
                flags.append('its window is flown at {:+.1f} deg, not the card\'s {:+g} deg'.format(flown, card))
        if 'fpa_deg' in track and 'vz_up' in track and t.size > 2 and t[-1] > t[0]:
            fpa = np.asarray(track['fpa_deg'], dtype=float)[window]
            path = float(np.mean(fpa))
            effective = effective_path_angle(track, index_start, index_stop)
            metrics['effective_path_angle_deg'] = effective
            if effective_angle_flag_deg is not None and abs(effective - path) > float(effective_angle_flag_deg):
                said = ('its sphere is filed at an effective flight path angle of {:+.1f} deg, not its path\'s {:+.1f} '
                        'deg' if flight_path_angle_reference == 'effective' else
                        'its rotor works at an effective flight path angle of {:+.1f} deg, not the {:+.1f} deg its '
                        'sphere is filed at')
                flags.append('it {} through the window, so {}'.format(
                    'accelerates' if effective > path else 'decelerates', said.format(effective, path)))
            if np.isfinite(fpa).all():
                change = float(np.polyfit(t - t[0], fpa, 1)[0] * (t[-1] - t[0]))
                metrics['path_angle_change_deg'] = change
                if path_change_flag_deg is not None and abs(change) > float(path_change_flag_deg):
                    flags.append('its flight path angle changes by {:+.1f} deg through the window'.format(change))
    return TrackCheck(refusals, flags, metrics)


def _window_velocity(track, index_start, index_stop):
    """``(time (n,) s, velocity (3, n) ft/s)`` of a window, z up in the track frame."""
    window = slice(int(index_start), int(index_stop))
    return (np.asarray(track['time'], dtype=float)[window],
            np.array([np.asarray(track[k], dtype=float)[window] for k in ('vx', 'vy', 'vz_up')]))


def window_force(track, index_start, index_stop):
    """(3,) force per unit mass a window's rotor carries, ft/s^2, z up in the track frame: the
    mean acceleration, the slope of a line fitted to each velocity component, plus gravity's
    reaction.  Drag is left out, and its direction is taken as the tip-path plane's normal.
    NaN for fewer than 3 samples or a velocity that is not finite.
    """
    time, velocity = _window_velocity(track, index_start, index_stop)
    if time.size < 3 or not np.isfinite(velocity).all():
        return np.full(3, np.nan)
    return np.polyfit(time - time[0], velocity.T, 1)[0] + [0.0, 0.0, STANDARD_GRAVITY / 0.3048]


def effective_path_angle(track, index_start, index_stop):
    """The effective flight path angle (deg) of a window: the mean velocity's angle above the
    plane normal to :func:`window_force`, which is the tip-path plane when drag is left out
    (quasi-static).  Without acceleration it is the flight path angle; speeding up raises it by
    about a/g and slowing down lowers it."""
    force = window_force(track, index_start, index_stop)
    if not np.isfinite(force).all():
        return float('nan')
    mean = _window_velocity(track, index_start, index_stop)[1].mean(axis=1)
    size = np.linalg.norm(mean) * np.linalg.norm(force)
    return float(np.degrees(np.arcsin(np.clip(mean @ force / size, -1.0, 1.0)))) if size > 0.0 else float('nan')


def _height_profile(track):
    """A pass's height (ft) at every 250 ft of :data:`SIBLING_X_FT`, NaN where it was not flown."""
    grid = np.arange(SIBLING_X_FT[0], SIBLING_X_FT[1] + 1.0, 250.0)
    moving = np.hypot(track['vx'], track['vy']) > 20.0                          # ft/s
    x, z = np.asarray(track['x'])[moving], np.asarray(track['z'])[moving]
    if x.size < 2:
        return np.full(grid.size, np.nan)
    order = np.argsort(x, kind='stable')
    return np.interp(grid, x[order], z[order], left=np.nan, right=np.nan)


def sibling_height_departure(test, run, track):
    """``(departure_ft, n)``: how far the pass flies above (+) or below the median height of its
    ``n`` siblings, or None without at least :data:`MIN_SIBLINGS`.

    Siblings are the other runs of the same card family (its first letter), card flight path
    angle and layout.  Only descents and climbs with a numeric, nonzero angle have any: they
    are flown to or from one point, while level passes are flown at heights of their own.  The
    departure is the signed median over :data:`SIBLING_X_FT` where both are known.  Each
    sibling's track is read once per dataset object.
    """
    def key(row):
        angle = _float_or_nan(row.get('fpa'))
        return ((row.get('test_cond') or '').strip()[:1], angle, row.get('layout')), angle
    own, angle = key(test.by_run.get(run) or {})
    if not np.isfinite(angle) or angle == 0.0:
        return None
    profiles = test.__dict__.setdefault('_height_profiles', {})
    heights = []
    for other in test.runs():
        if other == run or key(test.by_run[other])[0] != own:
            continue
        if other not in profiles:
            try:
                profiles[other] = _height_profile(test.load_track(other))
            except (OSError, ValueError, KeyError):
                profiles[other] = None
        if profiles[other] is not None and np.isfinite(profiles[other]).any():
            heights.append(profiles[other])
    if len(heights) < MIN_SIBLINGS:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)                         # columns no sibling reaches
        departure = _height_profile(track) - np.nanmedian(heights, axis=0)
    departure = departure[np.isfinite(departure)]
    return (float(np.median(departure)), len(heights)) if departure.size else None


def run_track_check(test, run, track, index_start, index_stop, hover=False, **thresholds):
    """:func:`check_track` for one run of ``test``, with the run's reference-list row
    (``ref_elips_ft``, the card's ``fpa``) and its layout's ground boards
    (:func:`ground_microphone_positions`); the frame's z = 0 stands in for them, with a
    warning, when the microphone list cannot be read.  A hover's motion flags are off."""
    row = test.by_run.get(run) or {}
    mics, reason = ground_microphone_positions(test, run)
    if mics is None:
        logging.warning('Run %s: checking heights against the frame\'s z = 0, not the ground boards: %s',
                        run, reason)
    return check_track(track, index_start, index_stop, ground_mics=mics,
                       ref_elips_ft=_float_or_nan(row.get('ref_elips_ft')),
                       card_fpa_deg=None if hover else _float_or_nan(row.get('fpa')),
                       motion_flags=not hover,
                       sibling_heights=None if hover else sibling_height_departure(test, run, track),
                       **thresholds)


def run_undersampling(test, run, track, *, max_range_ft=2000.0, min_elevation_deg=2.0, gate_ambient=True,
                      flight_path_angle_reference='effective'):
    """The ``undersampled`` function of one run for :func:`steady_window`: a stretch's
    :func:`window_undersampled_share` over the ground boards that recorded the run, and its
    ambient run too when ``gate_ambient`` (:func:`_usable_mics`); None, with a warning, when
    their positions cannot be read (the longest stretch is then taken wherever it lies)."""
    mics, reason = ground_microphone_positions(test, run, set(_usable_mics(test, run, gate_ambient)))
    if mics is None:
        logging.warning('Run %s: taking its longest steady stretch, over the array or not: %s', run, reason)
        return None

    def share(index_start, index_stop):
        return window_undersampled_share(track, index_start, index_stop, mics,
                                         max_range_ft=np.inf if max_range_ft is None else max_range_ft,
                                         min_elevation_deg=min_elevation_deg,
                                         flight_path_angle_reference=flight_path_angle_reference)
    return share


# --------------------------------------------------------------------------
# Run metadata
# --------------------------------------------------------------------------

#: Specific gas constant of dry air, J/(kg K), and standard gravity, m/s^2.
DRY_AIR_GAS_CONSTANT = 287.058
STANDARD_GRAVITY = 9.80665


def run_gross_weight_lb(row):
    """The run's gross weight from its reference-list row (``gross_weight``, pounds), or NaN.

    The B407's read 3173-3824 lb, against the 2250 kg (4960 lb) its vehicle file's nominal
    C_T is taken at."""
    weight = _float_or_nan((row or {}).get('gross_weight'))
    return weight if np.isfinite(weight) and weight > 0.0 else float('nan')


def air_density_kg_m3(atmosphere, height_ft=0.0):
    """Moist-air density (kg/m^3) at ``height_ft`` above where ``atmosphere`` was measured.

    rho = (p - 0.378 e) / (R_d T), e the vapor pressure from the relative humidity and
    ISO 9613-1's saturation pressure (the one absorption uses), carried up hydrostatically
    at the measured temperature: p(h) = p exp(-g h / (R_d T_v)).  Over the few hundred feet
    of these runs the temperature's lapse moves it by well under 0.1 %; the height itself
    by about 3 % per 1000 ft, which is why it is applied.
    """
    temperature = float(atmosphere.temperature)
    pressure_pa = 1000.0 * float(atmosphere.pressure)
    if not (temperature > 0.0 and pressure_pa > 0.0):
        return float('nan')
    vapor_pa = 1000.0 * float(atmosphere.relative_humidity) / 100.0 * float(atmosphere.saturation_pressure)
    if not 0.0 <= vapor_pa < pressure_pa:
        return float('nan')
    virtual_temperature = temperature / (1.0 - 0.378 * vapor_pa / pressure_pa)
    scale = np.exp(-STANDARD_GRAVITY * float(height_ft) * 0.3048 / (DRY_AIR_GAS_CONSTANT * virtual_temperature))
    return float(scale * (pressure_pa - 0.378 * vapor_pa) / (DRY_AIR_GAS_CONSTANT * temperature))


def normalize_wind(wind):
    """A caller's wind at the aircraft, as ``dict(east, north, units, source)``: the
    components it blows toward, in the units declared.

    ``wind`` gives either ``east`` and ``north`` (the direction the air moves toward), or
    ``speed`` and ``direction_from_deg`` (meteorological: the compass direction, true north,
    it blows from), plus ``units`` (one of :data:`flight_acoustics.WIND_SPEED_UNITS`) and
    ``source`` (:data:`flight_acoustics.WIND_SOURCES`, '+'-joined for a combination).
    Nothing is assumed: the units are the caller's, and a magnetic direction must be turned
    to true north before it is given.
    """
    if not isinstance(wind, dict):
        raise ValueError('wind must be a dict, not {!r}'.format(type(wind).__name__))
    units = str(wind.get('units', '')).strip()
    if units not in fa.WIND_SPEED_UNITS:
        raise ValueError('wind units must be declared, one of {}, not {!r}'.format(
            sorted(fa.WIND_SPEED_UNITS), wind.get('units')))
    source = fa.normalize_wind_source(wind.get('source', ''))
    if source == 'none':
        raise ValueError("a wind with source 'none' is no wind; pass wind=None")
    vector = {'east', 'north'} <= set(wind)
    polar = {'speed', 'direction_from_deg'} <= set(wind)
    if vector == polar:
        raise ValueError('give the wind as east and north, or as speed and direction_from_deg, '
                         'not {}'.format('both' if vector else 'neither'))
    if vector:
        east, north = float(wind['east']), float(wind['north'])
    else:
        speed, direction = float(wind['speed']), np.radians(float(wind['direction_from_deg']))
        if speed < 0.0:
            raise ValueError('wind speed must not be negative, got {}'.format(speed))
        # Blowing from a bearing is moving toward the opposite one.
        east, north = -speed * np.sin(direction), -speed * np.cos(direction)
    if not (np.isfinite(east) and np.isfinite(north)):
        raise ValueError('wind components must be finite')
    return dict(east=float(east), north=float(north), units=units, source=source)


def wind_components(wind, reference_east_north, ground_velocity_east_north_ft_s):
    """Along- and cross-reference components of a :func:`normalize_wind` wind, in its own
    units, and the mean horizontal airspeed (knots).

    ``reference_east_north`` is the direction the components are taken along (the mean
    ground track, or the heading for a hover); along is positive toward it (a tailwind),
    cross positive toward its starboard side.  ``ground_velocity_east_north_ft_s`` is the
    (n, 2) horizontal ground velocity over the window; the airspeed is the mean of
    |v_ground - wind|, as the sphere's SPEED is the mean of |v_ground|.
    """
    reference = np.asarray(reference_east_north, dtype=float)
    reference = reference / np.hypot(*reference)
    starboard = np.array([reference[1], -reference[0]])
    w = np.array([wind['east'], wind['north']])
    along, cross = float(w @ reference), float(w @ starboard)
    w_ft_s = w * fa.WIND_SPEED_UNITS[wind['units']] / 0.3048
    ground = np.asarray(ground_velocity_east_north_ft_s, dtype=float).reshape(-1, 2)
    airspeed_knots = float(np.mean(np.hypot(*(ground - w_ft_s).T))) * 0.3048 / fa.KNOT_MPS
    return along, cross, airspeed_knots


def wind_in_frame_ft_s(wind, bearing_deg):
    """A :func:`normalize_wind` wind as (Wx, Wy, 0) in ft/s in the track frame of
    :func:`east_north_to_frame` (+x along compass ``bearing_deg``, deg): the air's horizontal
    velocity, for :func:`refracted_rays.uniform_wind_ray_model`."""
    scale = fa.WIND_SPEED_UNITS[wind['units']] / 0.3048
    x, y = east_north_to_frame(bearing_deg, wind['east'] * scale, wind['north'] * scale)
    return np.array([float(x), float(y), 0.0])


# --------------------------------------------------------------------------
# Acoustic loading
# --------------------------------------------------------------------------

def _signal_header(handle):
    """``(sample_rate, start_time, location)`` of one open channel."""
    return (float(handle.sample_rate), float(handle.start_time),
            np.array([float(handle.X), float(handle.Y), float(handle.Z)]))


def _read_window(handle, time_range=None, scale=1.0):
    """Read an open channel, optionally trimming to an absolute time range."""
    sample_rate, start_time, location = _signal_header(handle)
    n_samples = handle.variables['pressure'].shape[0]
    if time_range is None:
        first, last = 0, n_samples
    else:
        first = int(np.floor((float(time_range[0]) - start_time) * sample_rate))
        last = int(np.ceil((float(time_range[1]) - start_time) * sample_rate)) + 1
        first = max(first, 0)
        last = min(max(last, first + 2), n_samples)
    pressure = handle.variables['pressure'][first:last].astype(float).ravel()
    time = start_time + (first + np.arange(pressure.size, dtype=float)) / sample_rate
    return pressure * float(scale), time, location, sample_rate


def _read_signal(path, time_range=None, scale=1.0):
    """Read one channel, optionally trimming to an absolute time range."""
    with Dataset(path, mode='r') as handle:
        return _read_window(handle, time_range, scale)


def load_run_channels(test, run, mics, time_range=None, ground_board_scale=0.5):
    """Load one run's microphone channels.

    ``ground_board_scale`` accounts for pressure doubling at the ground board;
    the demo scripts apply the same 0.5 factor.

    ``time_range`` may also be a function of the channels' locations (an
    (n, 3) array, in ``mics`` order, of those that could be opened) returning
    the range, for a range that depends on where the microphones are: each
    file is then still opened only once.
    """
    with contextlib.ExitStack() as stack:
        opened = []
        for mic_number in mics:
            path = test.acoustic_files[run][mic_number]
            try:
                handle = stack.enter_context(Dataset(path, mode='r'))
                location = _signal_header(handle)[2]
                if hasattr(test, 'note_recording_year'):
                    test.note_recording_year(handle)
            except Exception as error:                  # noqa: BLE001 - one bad channel must not kill the run
                warnings.warn('Run {}: could not read mic {} ({}); skipping it'
                              .format(run, mic_number, error))
                continue
            opened.append((mic_number, handle, location))
        if callable(time_range):
            time_range = (time_range(np.array([location for _, _, location in opened]))
                          if opened else None)

        locations, pressures, times, kept = [], [], [], []
        for mic_number, handle, location in opened:
            try:
                pressure, time, _, _ = _read_window(handle, time_range, ground_board_scale)
            except Exception as error:                  # noqa: BLE001 - one bad channel must not kill the run
                warnings.warn('Run {}: could not read mic {} ({}); skipping it'
                              .format(run, mic_number, error))
                continue
            if pressure.size < 2:
                continue
            locations.append(location)
            pressures.append(pressure)
            times.append(time)
            kept.append(mic_number)
    if not kept:
        raise ValueError('Run {}: no usable microphone channels'.format(run))
    return np.array(locations), pressures, times, kept


def load_ambient_channels(test, ambient_run, mics, max_duration_s=30.0,
                          ground_board_scale=0.5):
    """Load the ambient recording for ``mics``, in that order.

    Every requested microphone must appear in the ambient run: gating a channel
    against a different channel's noise floor compares two positions, and
    silently dropping one would misalign the ambient list against the pressure
    list that :func:`flight_acoustics.depropagate_hemisphere` pairs it with.
    Callers filter ``mics`` to the channels both runs have.

    A median PSD converges well inside ``max_duration_s``, so only that much of
    the recording is read.
    """
    available = test.acoustic_files.get(ambient_run, {})
    missing = [m for m in mics if m not in available]
    if missing:
        raise ValueError('Ambient run {} has no recording for mics {}'
                         .format(ambient_run, missing))
    pressures, times = [], []
    for mic_number in mics:
        with Dataset(available[mic_number], mode='r') as handle:
            start_time = _signal_header(handle)[1]
            pressure, time, _, _ = _read_window(
                handle, (start_time, start_time + float(max_duration_s)), ground_board_scale)
        pressures.append(pressure)
        times.append(time)
    return pressures, times, list(mics)


# --------------------------------------------------------------------------
# Ground-plate response
# --------------------------------------------------------------------------

_PLATE_TABLES = {}


def default_plate_table_directory():
    """Where computed plate tables are kept between runs."""
    return os.path.join(os.path.expanduser('~'), '.cache', 'panam', 'plate_tables')


def resolve_plate_table_directory(directory=None):
    """``directory`` as an absolute path, '~' expanded; None gives
    :func:`default_plate_table_directory`."""
    return os.path.abspath(os.path.expanduser(directory or default_plate_table_directory()))


def _plate_table_speed(sound_speed_ft_s):
    """The sound speed (ft/s) a plate table is computed at: ``sound_speed_ft_s``
    rounded to a step of :data:`PLATE_TABLE_SOUND_SPEED_STEP`."""
    step = np.log1p(PLATE_TABLE_SOUND_SPEED_STEP)
    return float(np.exp(np.round(np.log(sound_speed_ft_s) / step) * step))


def plate_table(instrument, sound_speed_ft_s, bands, ground=None, directory=None, **options):
    """The axisymmetric BEM table (:func:`axisymmetric_bem.table`) for one board type.

    ``sound_speed_ft_s`` in ft/s, ``bands`` the band center frequencies in Hz.
    Computed at the sound speed rounded to :data:`PLATE_TABLE_SOUND_SPEED_STEP`
    and cached in memory and in ``directory`` (default
    :func:`default_plate_table_directory`); a table takes 15-45 s.
    ``options`` (mesh, quadrature, directions; see
    :func:`axisymmetric_bem.table_settings`) go to :func:`axisymmetric_bem.table`.

    The cache key holds :data:`axisymmetric_bem.PLATE_TABLE_VERSION`, the
    microphone height, the ground, the rounded sound speed, every band and
    every setting of :func:`axisymmetric_bem.table_settings`.  Each table is an
    .npz file (no pickle) that stores its key; one whose key differs, or that
    cannot be read, is recomputed and replaced.  Files from before the version
    (.pkl) are ignored.
    """
    from panam import axisymmetric_bem as ab
    import hashlib
    import json
    ground = dict(SITE_GROUND if ground is None else ground)
    speed = _plate_table_speed(sound_speed_ft_s)
    bands = np.asarray(bands, dtype=float)
    mic_height = BOARD_MIC_HEIGHT_FT[instrument]
    # Keyed on what the table depends on, not the instrument's name.
    key = json.dumps(dict(version=ab.PLATE_TABLE_VERSION, ground=ground, sound_speed_ft_s=speed,
                          bands=bands.tolist(), settings=ab.table_settings(**options, mic_height=mic_height)),
                     sort_keys=True, default=lambda value: value.tolist())     # numpy values
    table = _PLATE_TABLES.get(key)
    if table is not None:
        return table
    # The name is for people; the hash makes it unique and the stored key decides.
    ground_name = '_'.join('{}{}'.format(k, ground[k]) for k in sorted(ground))
    name = 'h{:.2f}mm_{}_c{:.2f}_b{}-{:g}-{:g}_v{}_{}.npz'.format(
        mic_height * 304.8, ground_name, speed, bands.size, bands[0], bands[-1], ab.PLATE_TABLE_VERSION,
        hashlib.sha256(key.encode()).hexdigest()[:12])
    directory = resolve_plate_table_directory(directory)
    path = os.path.join(directory, name)
    table = None
    if os.path.exists(path):
        try:
            table, stored_key = ab.read_table_npz(path)
        except (OSError, ValueError) as error:
            logging.warning('Ignoring the unreadable plate table %s: %s', path, error)
            stored_key = None
        if stored_key != key:
            table = None
    if table is None:
        logging.info('Computing the plate table %s', name)
        flow = ground.get('sigma', ground.get('sigma_e'))
        table = ab.table(bands, speed, flow_resistance=flow, ground=ground, mic_height=mic_height, **options)
        os.makedirs(directory, exist_ok=True)
        # Parallel builds may race; either copy is right.
        with fa._atomic_output(path) as temporary, open(temporary, 'wb') as handle:
            ab.write_table_npz(handle, table, key)
    _PLATE_TABLES[key] = table
    return table


def plate_table_cache(directory=None):
    """The files in the plate-table cache ``directory`` (default
    :func:`default_plate_table_directory`): one dict per file, sorted by name,
    with ``path``, ``size`` (bytes) and ``status``: 'current' (an .npz of
    this :data:`axisymmetric_bem.PLATE_TABLE_VERSION`), 'old version N',
    'old format' (a .pkl from before versioning) or 'unreadable'."""
    from panam import axisymmetric_bem as ab
    import json
    directory = resolve_plate_table_directory(directory)
    records = []
    for path in sorted(glob.glob(os.path.join(directory, '*.npz')) + glob.glob(os.path.join(directory, '*.pkl'))):
        if path.endswith('.pkl'):
            status = 'old format'
        else:
            try:
                version = json.loads(ab.read_table_key(path))['version']
                status = 'current' if version == ab.PLATE_TABLE_VERSION else 'old version {}'.format(version)
            except (OSError, ValueError, KeyError, TypeError):
                status = 'unreadable'
        records.append(dict(path=path, size=os.path.getsize(path), status=status))
    return records


def clear_plate_table_cache(directory=None):
    """Delete the plate tables (.npz, old .pkl and leftover .tmp files) in
    ``directory`` (default :func:`default_plate_table_directory`), but not the
    directory or any other file.  Returns the number of files deleted."""
    directory = resolve_plate_table_directory(directory)
    paths = [path for pattern in ('*.npz', '*.pkl', '.*.npz.*.tmp', '*.npz.*.tmp', '*.pkl.*.tmp')
             for path in glob.glob(os.path.join(directory, pattern))]
    for path in paths:
        os.remove(path)
    return len(paths)


def plate_response(tables, mirror, sound_speed_ft_s):
    """A ``receiver_response_db`` for :func:`flight_acoustics.depropagate_hemisphere`.

    ``tables[im]`` is microphone ``im``'s plate table and ``mirror[im]`` puts
    its offset on -y (outboard for a microphone on the -y side of the track).
    """
    from panam import axisymmetric_bem as ab

    def response(im, bands, offset):
        offset = np.asarray(offset, dtype=float)
        return ab.board_level(bands, offset[:, 2], np.hypot(offset[:, 0], offset[:, 1]),
                              sound_speed_ft_s, tables[im], source_dx=offset[:, 0],
                              source_dy=offset[:, 1], mirror_y=bool(mirror[im]))
    return response


# --------------------------------------------------------------------------
# Atmosphere
# --------------------------------------------------------------------------

def sound_speed_ft_s(atmosphere):
    """``atmosphere``'s speed of sound in ft/s, the dataset's length unit."""
    return float(fa.unit_conversion.len_conv(atmosphere.soundspeed, from_units='m', to_units='ft'))


def _weather_station_files(test, run):
    """The ground weather station files of ``run``'s day, sorted (see :func:`run_atmosphere`)."""
    return sorted(glob.glob(os.path.join(test.base, test.aircraft + '_Weather',
                                         test.aircraft + '_Ground[_ ]Stations',
                                         '{}_{}_*.csv'.format(test.aircraft, run[:3]))))


def _whole_test_station_file(test):
    """``<aircraft>_all_SWS_weather.csv`` beside the reference list, the 2019 test's only station
    record, when the test has no ``<aircraft>_Weather`` folder; else None (2017's tests keep
    their per-day station files, and their copy of the whole-test file goes unread)."""
    if os.path.isdir(os.path.join(test.base, test.aircraft + '_Weather')):
        return None
    path = os.path.join(test.base, test.aircraft + '_all_SWS_weather.csv')
    return path if os.path.exists(path) else None


def _whole_test_station_samples(path, run):
    """(airtemp F, humidity %, pressure kPa) per station for ``run`` in a whole-test station
    file: one row per run (``comb``), each station ``WSnn`` giving ``avgt``, ``avghumid`` and
    ``avgpress``.  A blank or dead (-1000) station is left out."""
    with _open_csv(path) as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            row = {(k or '').strip(): (v or '').strip() for k, v in row.items()}
            if row.get('comb') != str(run):
                continue
            stations = sorted({k.split()[0] for k in row if k.endswith(' avgt')})
            samples = []
            for station in stations:
                values = [_float_or_nan(row.get('{} {}'.format(station, name)))
                          for name in ('avgt', 'avghumid', 'avgpress')]
                if all(np.isfinite(values)) and values[0] > -100 and values[1] >= 0 and values[2] > 0:
                    samples.append(tuple(values))
            return samples
    return []


def run_atmosphere(test, run, fallback=None):
    """Atmosphere measured by the ground weather stations at the time of ``run``.

    Depropagation *undoes* absorption, so the atmosphere used here sets how much
    the high-frequency bands get multiplied by.  Assuming a dry standard day
    when the test day was humid would inflate them: at 20 C absorption at
    3.15 kHz is about 49 dB/km at 20 % relative humidity but roughly a third of
    that at 70 %, and that difference is applied over kilometers of slant range.

    The stations report ``airtemp`` in degrees Fahrenheit, pressure in kPa and
    humidity in percent.  The file does not say so; the balloon sondes, which
    use the same columns, also log air density, and p / (R rho) reproduces
    their airtemp as Fahrenheit (e.g. AS350B3 day 289: 18.1 against 18.7 F)
    for every aircraft in the dataset.

    The stations folder is ``<aircraft>_Ground_Stations`` for every aircraft
    but EC130B4, whose folder is ``EC130B4_Ground Stations``; both spellings
    are read.  The 2019 test has no such folder: its stations' per-run means are
    the whole-test ``<aircraft>_all_SWS_weather.csv`` (:func:`_whole_test_station_file`),
    in the same units, averaged over its stations the same way.
    """
    run_seconds = reference_seconds(test.by_run.get(run))
    run_seconds = run_seconds if np.isfinite(run_seconds) else None

    samples = []
    for path in _weather_station_files(test, run):
        try:
            data = np.genfromtxt(path, delimiter=',', names=True)
        except Exception:                               # noqa: BLE001
            continue
        if data.size < 1:
            continue
        names = data.dtype.names
        if not {'utcsec', 'airtemp', 'humidity', 'pressure'} <= set(names):
            continue
        seconds = np.atleast_1d(data['utcsec']).astype(float)
        index = (int(np.argmin(np.abs(seconds - run_seconds)))
                 if run_seconds is not None else seconds.size // 2)
        temperature = float(np.atleast_1d(data['airtemp'])[index])
        humidity = float(np.atleast_1d(data['humidity'])[index])
        pressure = float(np.atleast_1d(data['pressure'])[index])
        # Stations report -1000 for a dead channel.
        if temperature < -100 or humidity < 0 or pressure <= 0:
            continue
        samples.append((temperature, humidity, pressure))

    whole_test = _whole_test_station_file(test)
    if not samples and whole_test is not None:
        samples = _whole_test_station_samples(whole_test, run)

    if not samples:
        if fallback is not None:
            return fallback
        raise ValueError('No usable ground weather for run ' + str(run))

    temperature, humidity, pressure = np.mean(np.array(samples, dtype=float), axis=0)
    return fa.Atmosphere(temperature=(temperature - 32.0) / 1.8 + 273.15,
                         pressure=pressure,
                         relative_humidity=humidity)


# --------------------------------------------------------------------------
# Sphere generation
# --------------------------------------------------------------------------

def sphere_title(sphere_prefix, run_number, day_of_year, year=TEST_YEAR):
    """Reproduce the legacy spheres' title, padding included.

    They read ``'Be407  Run 220 10/12/2017 Noise Abatement Flight Test 1/3
    Octave Band'`` blank padded to 77 characters -- the shape a Fortran
    CHARACTER write leaves behind.  Run ids in this dataset carry the day of
    year (285 -> 12 October), not the date.
    """
    import datetime
    date = datetime.date(int(year), 1, 1) + datetime.timedelta(days=int(day_of_year) - 1)
    text = '{}  Run {} {} Noise Abatement Flight Test 1/3 Octave Band'.format(
        sphere_prefix, run_number, date.strftime('%m/%d/%Y'))
    return text.ljust(AAM_TITLE_WIDTH)


def legacy_sphere_grid(path):
    """PHI/THETA/FREQUENCY grids and radius from an existing sphere, if present."""
    if not path or not os.path.exists(path):
        return None
    with Dataset(path, mode='r') as handle:
        return dict(phi_deg=np.array(handle['PHI'][:], dtype=float),
                    theta_deg=np.array(handle['THETA'][:], dtype=float),
                    band_centers_hz=np.array(handle['FREQUENCY'][:], dtype=float),
                    radius_ft=float(np.ravel(handle['RADIUS'][:])[0]))


def _sphere_grid(reference):
    """(band centers Hz, PHI deg, THETA deg) of a build: a :func:`legacy_sphere_grid`
    ``reference``'s, or :data:`LEGACY_BAND_CENTERS_HZ` and None, None (the writer's
    default grid) without one."""
    if reference is None:
        return LEGACY_BAND_CENTERS_HZ, None, None
    return reference['band_centers_hz'], reference['phi_deg'], reference['theta_deg']


def _run_atmosphere_or_standard_day(test, run):
    """(atmosphere, error): :func:`run_atmosphere` and None, or, without usable
    ground weather, :data:`STANDARD_DAY` and the ValueError that said so."""
    try:
        return run_atmosphere(test, run), None
    except ValueError as error:
        return fa.Atmosphere(**STANDARD_DAY), error


def _usable_mics(test, run, gate_ambient=True):
    """The run's ground-board microphones; with ``gate_ambient``, those that recorded its
    ambient run too, where it has one: the sphere is built from no others."""
    mics = test.ground_board_mics(run)
    ambient_run = test.ambient_run(run) if gate_ambient else None
    return mics if ambient_run is None else [m for m in mics if m in test.acoustic_files.get(ambient_run, {})]


def tone_split_paths(output_path):
    """Where ``build_sphere(tone_split=True)`` writes the parts of the sphere at ``output_path``:
    ``{'tonal': <dir>/tonal/<stem>_tonal.nc, 'broadband': <dir>/broadband/<stem>_broadband.nc}``."""
    directory, name = os.path.split(os.path.abspath(output_path))
    stem, extension = os.path.splitext(name)
    return {part: os.path.join(directory, part, '{}_{}{}'.format(stem, part, extension))
            for part in ('tonal', 'broadband')}


def norah2_file_name(sphere_prefix, speed_knots, fpa_deg, run_number):
    """``[type]_[procedure]_[IAS]kts_[gamma]deg_[run].hem``, as NORAH2 names its files.

    The run number is added because a NORAH2 file is one merged condition and
    these are single runs, several of which share a nominal condition.
    """
    if fpa_deg < -fa.LEVEL_FLIGHT_TOLERANCE:
        procedure = 'Approach'
    elif fpa_deg > fa.LEVEL_FLIGHT_TOLERANCE:
        procedure = 'Takeoff'
    else:
        procedure = 'Flyover'
    return '{}_{}_{:.0f}kts_{:g}deg_{}.hem'.format(
        sphere_prefix, procedure, speed_knots, round(abs(fpa_deg), 1), run_number)


#: build_sphere settings copied, as given, into its record and the manifest; the
#: rest are summarized there already (interpolation, rim_range, board_correction,
#: min_elevation_deg, max_array_range_ft, azimuth_reference) or are in the sphere's
#: provenance stamp only.
RECORDED_SETTINGS = (
    'band_snr_gate_db', 'gate_ambient', 'ambient_fallback_percentile',
    'max_absorption_correction_db', 'max_response_correction_db', 'third_octave_method',
    'tone_aware', 'remove_doppler', 'point_stride', 'r_ref_ft', 'window_time', 'window_overlap',
    'azi_step', 'elv_step', 'rmax', 'apply_absorption_deprop', 'max_propagation_range_ft',
    'min_steady_duration_s', 'nose_from_heading', 'flip_y_for_geometry', 'track_check',
    'steady_tolerances', 'max_undersampled_share', 'transient_rise_db',
)


def resolve_path_angle_reference(reference, sphere_frame='level'):
    """What :func:`build_sphere` files a sphere by, one of :data:`sphere_io.PATH_ANGLE_REFERENCES`.

    None is 'effective', but 'geometric' in the flight-path ``sphere_frame``: AAM pitches a
    sphere by its track's geometric angle, so asking for 'effective' there is refused.
    """
    if reference is None:
        return 'geometric' if sphere_frame == 'flight_path' else 'effective'
    if reference not in PATH_ANGLE_REFERENCES:
        raise ValueError('flight_path_angle_reference must be one of {}, not {!r}'.format(
            PATH_ANGLE_REFERENCES, reference))
    if reference == 'effective' and sphere_frame == 'flight_path':
        raise ValueError("flight_path_angle_reference 'effective' files a 'level' sphere; AAM's flight_path "
                         "frame is pitched by the geometric angle")
    return reference


def _sphere_settings(arguments):
    """The provenance settings and inputs of a :func:`build_sphere` call.

    ``arguments`` maps every parameter of :func:`build_sphere` to its value,
    defaults included (its ``locals()`` on entry, or a bound signature).
    Returns ``(settings, inputs)`` for :func:`provenance.build_provenance`:
    the processing arguments, and what identifies the sphere, with paths
    reduced to file names.
    """
    settings = dict(arguments)
    test, run = settings.pop('test'), settings.pop('run')
    # The node statistics add diagnostic variables and change no level: left off, they stay
    # out of the settings so that a default build keeps the hash it had before the option.
    if not settings.get('node_statistics', False):
        settings.pop('node_statistics', None)
    # Likewise the steady-window fallback, which changes only runs that had no window.
    if not settings.get('steady_fallback', False):
        settings.pop('steady_fallback', None)
    # A geometric build is the one every build was before the effective angle.
    settings['flight_path_angle_reference'] = resolve_path_angle_reference(
        settings['flight_path_angle_reference'], settings['sphere_frame'])
    if settings['flight_path_angle_reference'] == 'geometric':
        settings.pop('flight_path_angle_reference')
    # Whether an existing file may be replaced changes no level: a resumed build with
    # overwrite=False must still match the sphere a default build wrote.
    settings.pop('overwrite', None)
    inputs = dict(test=test.aircraft, run=str(run))
    for name in ('output_path', 'reference_sphere', 'norah2_directory', 'plate_table_directory',
                 'samples_path'):
        value = settings.pop(name)
        inputs[name] = None if value is None else provenance.path_name(value)
    # A reference sphere sets the grid and bands, so whether one was given is a setting.
    settings['reference_sphere_given'] = arguments['reference_sphere'] is not None
    return settings, inputs


def build_sphere(test, run, output_path, *, reference_sphere=None,
                 band_snr_gate_db=10.0, gate_ambient=True,
                 max_absorption_correction_db=30.0, max_response_correction_db=None,
                 ambient_fallback_percentile=None,
                 r_ref_ft=DEFAULT_R_REF_FT, window_time=0.5, window_overlap=0.5,
                 azi_step=10.0, elv_step=10.0, rmax=25.0, point_stride=1,
                 min_elevation_deg=10.0, max_array_range_ft=None,
                 max_propagation_range_ft=2000.0, min_steady_duration_s=8.0,
                 steady_fallback=False, flip_y_for_geometry=False,
                 atmosphere=None, speed_of_sound_ft_s=None,
                 apply_absorption_deprop=True, overwrite=True, norah2_directory=None,
                 third_octave_method='fft', board_correction='plate_bem', ground=None,
                 plate_table_directory=None, ray_model=None, interpolation=None,
                 rim_elevation_deg=None, max_rim_range_ft=None, remove_doppler=False,
                 nose_from_heading=False, samples_path=None, tone_aware=False, tone_split=False,
                 azimuth_reference=None, wind=None, track_check=True,
                 min_height_above_array_ft=MIN_HEIGHT_ABOVE_ARRAY_FT, air_relative_doppler=False,
                 absorption_profile=None, absorption_band_method='center', node_statistics=False,
                 sphere_frame='level', steady_tolerances=None,
                 max_undersampled_share=MAX_UNDERSAMPLED_SHARE, transient_rise_db=10.0,
                 flight_path_angle_reference=None):
    """Depropagate one run into an AAM-style source sphere.

    The window is the longest steady stretch over the array (:func:`steady_window`), judged by
    the geometry before any audio is read; ``steady_tolerances`` widens or narrows its bands
    (:func:`find_steady_window`).

    ``max_undersampled_share`` (default :data:`MAX_UNDERSAMPLED_SHARE`) refuses, with
    :class:`SphereUndersampled`, a sphere whose samples, after the range, elevation and
    transient tests, leave more than that share of the window that sets a pass's exposure
    farther than 30 deg from any of them (:func:`gridding.undersampled_share`): its levels
    there are carried over from other directions.  None, or a hover (heard only near the
    horizon), builds it whatever the share.  The share is recorded either way
    (``undersampled_share``), and every sphere carries ``SAMPLE_DISTANCE``, the angle (deg)
    from each cell to the nearest sample holding its band, from which the database takes its
    coverage.

    ``transient_rise_db`` (default 10) leaves out samples that stand that far out of their own
    microphone's line across the spectrum (:func:`gridding.transient_samples`): steps and
    knocks on a channel, which otherwise grid into isolated loud cells.  None keeps them.
    ``transient_samples`` counts them, and ``isolated_cells`` the cells of the finished sphere
    still more than 10 dBA over their neighbors (:func:`sphere_statistics.isolated_cells`).

    ``track_check`` (default True) refuses, with :class:`TrackRefused` and the reason, a run
    whose track :func:`check_track` finds impossible over the window: within
    ``min_height_above_array_ft`` of the ground boards or below them (None turns that test
    off), or with a z that does not follow its altitude.  Its flags (a deceleration, a
    window ending at a decelerating level-off, a window flown away from the card's flight
    path angle) are logged and returned as ``track_flags``.

    ``azimuth_reference`` is what the sphere's azimuth is measured from: ``'track'``, the
    ground-velocity direction (the default for flight, as every sphere before), or
    ``'heading'``, the tracking file's INS heading put into the track frame by the run's
    :func:`frame_bearing_deg`.  Doppler, the convective Mach number, spreading and every
    other part of the depropagation still follow the ground velocity; only the filing
    azimuth turns.  On windy day 284 the B407 crabbed 10.6 deg (median) against 4.2 on
    calm day 286, so a track-filed sphere carries that day's crab in its azimuths.  A hover
    (``nose_from_heading``) is always heading-filed, and None picks 'heading' for it;
    'track' with ``nose_from_heading`` is refused.  Written to the sphere as the attribute
    ``azimuth_reference``, which ``build_empirical_database`` carries to the database.

    ``sphere_frame`` (:data:`geometry.SPHERE_FRAMES`) is the frame the sphere is filed in:
    'level' (default), PANAM's and the database's own, so the database is built from it
    without a second resampling; or 'flight_path', AAM's, pitched by the run's flight path
    angle, for a sphere handed to AAM with a deck flown at AOA 0.  The builder reads either.

    ``flight_path_angle_reference`` (:data:`sphere_io.PATH_ANGLE_REFERENCES`) is what the
    sphere is filed by.  'effective' (the default of a 'level' sphere) corrects for a window that
    speeds up, slows down or turns: the directions are taken in axes whose vertical is the
    window's :func:`window_force` (:func:`geometry.tilt_directions`), which stay fixed to the
    tip-path plane, and a database files the sphere at its :func:`effective_path_angle`, as
    NICEOPS then reads it at each state's own.  'geometric' leaves the axes level and the angle
    the track's, bit for bit as before; it is what AAM and NORAH2 read, so it is the
    'flight_path' ``sphere_frame``'s, and a NORAH2 file is made from a depropagation of its own.
    ``FLIGHT_PATH_ANGLE`` is the track's angle either way.  A hover (``nose_from_heading``)
    has no path: its axes stay level and its effective angle is 0.

    ``wind``, if given, is the wind at the aircraft over the window, as
    :func:`normalize_wind` takes it: components or speed and direction, with the ``units``
    and ``source`` the caller declares (nothing is assumed about either).  The sphere then
    records its along- and cross-track components (along the heading for a hover) in those
    units, and the run's horizontal airspeed.  Every sphere also records the run's gross
    weight (reference list) and its air density at the aircraft (the ground stations'
    T, p and RH, :func:`air_density_kg_m3`), NaN when unknown; see
    :func:`flight_acoustics.write_aam_hemisphere_netcdf`'s ``run_metadata``.

    ``remove_doppler`` files band power at the emitted frequency, not the received one
    (:func:`flight_acoustics.depropagate_hemisphere`), and sets the sphere's
    DOPPLER_SHIFT_REMOVED.  For a sphere a hover is synthesized from
    (``build_empirical_database(hover_source=)``), never for one NICEOPS reads as flight.

    ``nose_from_heading`` orients the sphere by the tracked heading instead of the velocity:
    for a hover, whose velocity is a few tenths of a knot of drift in any direction.  The
    velocity handed to depropagation is then the heading's unit vector at 1e-3 ft/s, which
    sets the azimuth reference and leaves no Doppler or convective term.  The heading is put
    into the track frame by the run's own frame bearing (:func:`frame_bearing_deg`), not by
    the flight layout's 270 deg this once assumed: the hover layouts' frames run along
    279 deg (Amedee) and 92.3 deg (Eglin), so hovers built before 2026-10-05 have their
    azimuths turned by 9 deg (Amedee) or 178 deg (Eglin).

    ``tone_aware`` files each tone whole in the band of its own frequency
    (:func:`flight_acoustics.tone_aware_band_power`) instead of summing whole FFT bins.

    ``tone_split`` (needs ``tone_aware``) also writes the run's tonal and broadband parts
    (:func:`flight_acoustics.depropagate_hemisphere`'s ``decompose_tonal``) as spheres of their
    own, ``<name>_tonal.nc`` in a ``tonal`` directory and ``<name>_broadband.nc`` in a
    ``broadband`` directory beside ``output_path``.  They sum to the total sphere in energy.  They
    go in directories of their own because a database is built from every ``.nc`` in a
    directory, and the parts beside the total would count the run three times.  The returned
    dict names them under ``tonal_output`` and ``broadband_output``; ``samples_path`` then also
    holds ``tonal_db`` and ``broadband_db``.

    ``samples_path``, if given, also saves the scattered samples (before gridding) to that
    .npz: azimuth and elevation (deg, panam's convention: 180 ahead, elevation positive
    below the horizon, in the sphere's own axes), band centers, band levels (dB at ``r_ref_ft``, bands x samples),
    microphone, slant range and source height (ft).

    ``ray_model`` (see :mod:`refracted_rays`) depropagates along refracted rays
    through the run's atmosphere instead of straight lines in uniform air: the
    samples are filed at the rays' launch angles, spreading is undone over the
    ray tubes and absorption over the arcs, and the plate correction is taken at
    the rays' arrival angles.  ``min_elevation_deg`` then bounds the launch
    angle.  Default None: straight lines, as before.  ``ray_model='wind'`` depropagates
    along straight rays carried by the run's ``wind`` (required), uniform over the whole
    path, in the run's uniform atmosphere (:func:`refracted_rays.uniform_wind_ray_model`):
    a downwind sample travels faster and spreads over a shorter range, and a crosswind
    turns the direction it is filed at.  ``air_relative_doppler`` (with ``remove_doppler``
    and ``ray_model='wind'``) also takes the Doppler factor in the moving air; default False.

    ``max_rim_range_ft`` with ``rim_elevation_deg`` lets samples filed shallower than
    that come from as far as that range instead of ``max_propagation_range_ft``
    (:func:`flight_acoustics.depropagate_hemisphere`'s ``rim_range``), so that every
    pass contributes to the rim, not only the low ones.

    ``interpolation`` grids the samples with a radius chosen per node (see
    :func:`flight_acoustics.adaptive_idw_weights`): ``{}`` for the defaults,
    or settings to override them.  Default None: the fixed ``rmax``.

    ``board_correction`` removes the ground board's effect: ``'plate_bem'``
    (default) divides each band by the plate's modeled response for that
    frame's geometry -- the axisymmetric BEM of the plate on the site's
    ``ground`` (default :data:`SITE_GROUND`), per instrument type
    (:data:`BOARD_MIC_HEIGHT_FT`), microphone outboard of the track -- and
    ``'flat'`` applies the constant pressure-doubling factor 0.5 (-6 dB) the
    spheres were built with before 2026-09-26.  Against the co-located pole
    microphones the flat factor reads 2-4 dB high at mid frequencies at
    10-40 deg elevation, where the plate's response falls short of +6 dB.

    ``norah2_directory``, if given, also writes the same hemisphere there as a
    NORAH2 ``.hem`` file named by :func:`norah2_file_name` (see
    :func:`flight_acoustics.write_norah2_hemisphere`).  Its ACSPEED is the
    ground speed the AAM sphere is labeled with; the tracking data carries no
    airspeed.

    ``absorption_profile`` undoes each path's absorption through a layered atmosphere instead
    of the uniform ``atmosphere``: a mapping of ``altitude_ft`` (ft, in the track frame's z,
    the same datum as the track and microphone heights), ``temperature_k`` (K),
    ``relative_humidity`` (percent) and ``pressure_kpa`` (kPa), integrated along each straight
    path (:func:`panam.acoustics.atmosphere.layered_attenuation_db`).  The sphere still keeps
    the absorption over ``r_ref_ft`` in ``atmosphere``.  Default None: the uniform atmosphere.

    ``absorption_band_method`` (``'center'``, the default, ``'arp5534'`` or ``'integrated'``)
    forms the filter-bank bands' absorption (``third_octave_method='filter_bank'`` only; see
    :func:`flight_acoustics.depropagate_hemisphere`).

    ``node_statistics`` (default False) also writes, per ART point and band, the samples
    behind the gridded node nearest it (:func:`sphere_statistics.node_statistics_variables`):
    ``N_SAMPLES`` and ``AMPLITUDE_STD`` (dB, the weighted standard deviation of the sample
    levels about the node's energy mean), into every sphere this call writes, the tonal and
    broadband parts each with their own.  AAM and NICEOPS do not read them.

    ``atmosphere``, if not given, is the ground stations' at the time of the run
    (:func:`run_atmosphere`).  A run whose day has no usable station record (AS350B3 day 292,
    R66 day 231) is depropagated in a 20 C, 20 % RH, 101.325 kPa standard day with a logged
    warning, and its sphere records the air density as NaN with source ``'none'``.

    The sphere carries the provenance stamp of :mod:`provenance`: the processing
    arguments of this call as canonical JSON, and what identifies the sphere (the
    aircraft, the run, and the output, reference, NORAH2, plate-table and samples
    paths by file name) in ``panam_inputs``.  Equal processing settings give an
    equal ``settings_sha256`` across runs.

    Returns a dict describing what was processed, so a batch caller can log and
    audit it without re-opening the output.  It includes the settings of
    :data:`RECORDED_SETTINGS` as given, the code version (``panam_version``) and the
    stamp's ``settings_sha256``.
    """
    settings, inputs = _sphere_settings(locals())
    flight_path_angle_reference = resolve_path_angle_reference(flight_path_angle_reference, sphere_frame)
    if rim_elevation_deg is None:
        rim_elevation_deg = DEFAULT_RIM_ELEVATION_DEG
    if tone_split and not tone_aware:
        raise ValueError('tone_split needs tone_aware=True')
    row = test.by_run[run]
    input_signature = provenance.file_signature(run_input_files(test, run, gate_ambient, reference_sphere,
                                                                 ray_model))
    track = test.load_track(run)
    if nose_from_heading:
        # A hover's flight path angle is the direction of its drift, erratic at a few tenths
        # of a knot, so the steady-flight window would reject it: take the whole record.
        index_start, index_stop, steady_reference = 0, int(track['time'].size), 'whole record'
    else:
        index_start, index_stop, steady_reference = find_steady_window(
            track, local_fallback=steady_fallback, min_duration_s=min_steady_duration_s,
            max_array_range=max_array_range_ft, path_sign=card_path_sign(row), tolerances=steady_tolerances,
            undersampled=run_undersampling(test, run, track, max_range_ft=max_propagation_range_ft,
                                           min_elevation_deg=min_elevation_deg, gate_ambient=gate_ambient,
                                           flight_path_angle_reference=flight_path_angle_reference))
    speed_knots, fpa_deg = flight_condition(track, index_start, index_stop)
    normal, effective_fpa_deg = None, 0.0
    if flight_path_angle_reference == 'effective' and not nose_from_heading:
        normal = window_force(track, index_start, index_stop)
        effective_fpa_deg = effective_path_angle(track, index_start, index_stop)
        if not np.isfinite(effective_fpa_deg):
            raise ValueError('Run {}: its velocity is not finite over the window, so it has no effective flight path '
                             "angle (flight_path_angle_reference='geometric' does without)".format(run))

    if azimuth_reference is None:
        azimuth_reference = 'heading' if nose_from_heading else 'track'
    if azimuth_reference not in fa.AZIMUTH_REFERENCES:
        raise ValueError('azimuth_reference must be one of {}, not {!r}'.format(
            fa.AZIMUTH_REFERENCES, azimuth_reference))
    if nose_from_heading and azimuth_reference != 'heading':
        raise ValueError("Run {}: nose_from_heading files a hover by its heading, so azimuth_reference "
                         "'{}' contradicts it".format(run, azimuth_reference))

    check = None
    if track_check:
        check = run_track_check(test, run, track, index_start, index_stop, hover=nose_from_heading,
                                min_height_ft=min_height_above_array_ft,
                                flight_path_angle_reference=flight_path_angle_reference)
        if check.refused:
            raise TrackRefused('Run {} (card {}) refused: {}'.format(run, row.get('test_cond'),
                                                                   '; '.join(check.refusals)))
        for flag in check.flags:
            logging.warning('Run %s (card %s): %s', run, row.get('test_cond'), flag)

    segment = {key: value[index_start:index_stop] for key, value in track.items()
               if isinstance(value, np.ndarray) and value.size == track['time'].size}
    position = np.column_stack((segment['x'], segment['y'], segment['z']))
    velocity = np.column_stack((segment['vx'], segment['vy'], segment['vz_up']))
    bearing = None
    if azimuth_reference == 'heading' or wind is not None:
        try:
            bearing = frame_bearing_deg(row, track)
        except ValueError as error:
            raise ValueError('Run {}: {}'.format(run, error)) from None
    nose = None
    if azimuth_reference == 'heading':
        heading = np.asarray(segment.get('heading', np.full(segment['time'].size, np.nan)), dtype=float)
        if not np.all(np.isfinite(heading)):
            raise ValueError('Run {}: the track carries no finite heading over the window, so the sphere '
                             'cannot be filed by heading'.format(run))
        nose_x, nose_y = heading_to_frame(heading, bearing)
        nose = np.column_stack((nose_x, nose_y, np.zeros_like(nose_x)))
    if nose_from_heading:
        # No Doppler or convective term, and the azimuth along the heading.
        velocity = 1e-3 * nose
        nose = None

    density_source = 'caller'
    if atmosphere is None:
        atmosphere, error = _run_atmosphere_or_standard_day(test, run)
        density_source = 'ground stations'
        if error is not None:
            logging.warning('Run %s: %s; depropagating in a 20 C, 20 %% RH, 101.325 kPa standard day',
                            run, error)
            density_source = 'none'
    if check is not None:
        mean_height_ft = check.metrics['mean_height_above_array_ft']
    else:
        mics, _ = ground_microphone_positions(test, run)
        mean_height_ft = float(np.mean(height_above_array(segment['x'], segment['y'], segment['z'], mics)[0]))
    air_density = (float('nan') if density_source == 'none'
                   else air_density_kg_m3(atmosphere, max(mean_height_ft, 0.0)))

    wind_along = wind_cross = airspeed_knots = float('nan')
    wind_units, wind_source, wind_reference = '', 'none', ''
    if wind is not None:
        try:
            normalized = normalize_wind(wind)
        except ValueError as error:
            raise ValueError('Run {}: {}'.format(run, error)) from None
        ground_east, ground_north = frame_to_east_north(bearing, segment['vx'], segment['vy'])
        if nose_from_heading:
            heading = np.radians(np.asarray(segment['heading'], dtype=float))
            reference = (np.mean(np.sin(heading)), np.mean(np.cos(heading)))
            wind_reference = 'heading'
        else:
            reference = (np.mean(ground_east), np.mean(ground_north))
            wind_reference = 'ground track'
        if not np.hypot(*reference) > 0.0:
            raise ValueError('Run {}: no mean {} to take the wind along'.format(run, wind_reference))
        wind_along, wind_cross, airspeed_knots = wind_components(
            normalized, reference, np.column_stack((ground_east, ground_north)))
        wind_units, wind_source = normalized['units'], normalized['source']
    run_metadata = dict(gross_weight_lb=run_gross_weight_lb(row), air_density_kg_m3=air_density,
                        air_density_source=density_source, wind_along_track=wind_along,
                        wind_cross_track=wind_cross, wind_units=wind_units, wind_source=wind_source,
                        wind_reference_direction=wind_reference, airspeed_knots=airspeed_knots)

    if speed_of_sound_ft_s is None:
        speed_of_sound_ft_s = sound_speed_ft_s(atmosphere)
    if isinstance(ray_model, str):
        if ray_model != 'wind':
            raise ValueError("ray_model must be a ray model, None or 'wind', not {!r}".format(ray_model))
        if wind is None:
            raise ValueError("Run {}: ray_model='wind' needs the run's wind".format(run))
        ray_model = refracted_rays.uniform_wind_ray_model(speed_of_sound_ft_s,
                                                          wind_in_frame_ft_s(normalized, bearing))

    mics = test.ground_board_mics(run)
    if not mics:
        raise ValueError('Run {}: no ground-board microphones'.format(run))

    ambient_run = test.ambient_run(run) if gate_ambient else None
    ambient_source = 'measured'
    if gate_ambient and ambient_run is None:
        if ambient_fallback_percentile is None:
            raise ValueError('Run {}: no ambient run for layout {!r}. Set '
                             'ambient_fallback_percentile to estimate ambient from the run '
                             'itself, or gate_ambient=False only if you accept '
                             'ambient-amplified high-frequency bands'
                             .format(run, row.get('layout')))
        # Checked against B407's measured ambient runs: a 5th-percentile
        # estimate agrees to -0.3 dB in the median, with about +-8 dB of scatter
        # per channel (flight_acoustics.depropagate_hemisphere), so it is a
        # fallback, not an equivalent.  Reported in the manifest.
        ambient_source = 'percentile-{:g}'.format(ambient_fallback_percentile)
    elif not gate_ambient:
        ambient_source = 'none'
    if ambient_run is not None:
        mics = _usable_mics(test, run)
        if not mics:
            raise ValueError('Run {}: no microphone has both run and ambient data'.format(run))

    # Trim the recordings to the observer times that the steady segment can
    # reach.  A full run is ~50 channels x 90 s x 25 kHz; loading only what is
    # used keeps a run inside a few hundred MB instead of a couple of GB.
    # flip_y_for_geometry flips the track and the microphones together, which
    # changes no distance, so the unflipped geometry gives the same range.
    def time_range(locations):
        ranges = np.sqrt(((position[:, None, :] - locations[None, :, :]) ** 2).sum(axis=2))
        return (float(segment['time'][0]),
                float(segment['time'][-1] + ranges.max() / speed_of_sound_ft_s + 2.0 * window_time))

    if board_correction not in ('plate_bem', 'flat'):
        raise ValueError("board_correction must be 'plate_bem' or 'flat'")
    board_scale = 0.5 if board_correction == 'flat' else 1.0
    locations, pressures, times, mics = load_run_channels(test, run, mics, time_range,
                                                          ground_board_scale=board_scale)

    ambient_pressure = None
    ambient_time = None
    ambient_percentile = None
    if ambient_run is not None:
        # Keep the times: depropagate_hemisphere checks the ambient sample rate
        # against the run's from them, and assumes they match without them.
        ambient_pressure, ambient_time, _ = load_ambient_channels(test, ambient_run, mics,
                                                                  ground_board_scale=board_scale)
    elif ambient_source.startswith('percentile'):
        ambient_percentile = float(ambient_fallback_percentile)

    band_centers, phi_deg, theta_deg = _sphere_grid(legacy_sphere_grid(reference_sphere))

    receiver_response = None
    if board_correction == 'plate_bem':
        tables = [plate_table(test.instrument_types[m], speed_of_sound_ft_s, band_centers,
                              ground=ground, directory=plate_table_directory) for m in mics]
        side_y = locations[:, 1] * (-1.0 if flip_y_for_geometry else 1.0)
        receiver_response = plate_response(tables, side_y < 0.0, speed_of_sound_ft_s)

    band_low = float(band_centers.min()) / 2.0 ** (1.0 / 6.0)
    band_high = float(band_centers.max()) * 2.0 ** (1.0 / 6.0)

    depropagation = dict(
        mic_locations=locations,
        pressure=pressures,
        time=times,
        track_time=segment['time'],
        track_position=position,
        track_velocity=velocity,
        speed_of_sound=speed_of_sound_ft_s,
        length_units='ft',
        r_ref=r_ref_ft,
        freq_range=(band_low, band_high),
        window_time=window_time,
        window_overlap=window_overlap,
        point_stride=point_stride,
        azi_step=azi_step,
        elv_step=elv_step,
        rmax=rmax,
        apply_absorption_deprop=apply_absorption_deprop,
        atmosphere=atmosphere,
        flip_y_for_geometry=flip_y_for_geometry,
        third_octave=True,
        third_octave_fmin=float(band_centers.min()),
        third_octave_band_centers_hz=band_centers,
        third_octave_method=third_octave_method,
        min_elevation_deg=min_elevation_deg,
        max_range=max_propagation_range_ft,
        ambient_pressure=ambient_pressure,
        ambient_time=ambient_time,
        ambient_percentile=ambient_percentile,
        band_snr_gate_db=band_snr_gate_db,
        max_absorption_correction_db=max_absorption_correction_db,
        max_response_correction_db=max_response_correction_db,
        receiver_response_db=receiver_response,
        ray_model=ray_model,
        interpolation=interpolation,
        rim_range=(None if max_rim_range_ft is None else
                   (rim_elevation_deg, max_rim_range_ft)),
        remove_doppler=remove_doppler,
        tone_aware=tone_aware,
        decompose_tonal=tone_split,
        return_scattered=True,
        transient_rise_db=transient_rise_db,
        track_nose=nose,
        air_relative_doppler=air_relative_doppler,
        absorption_profile=absorption_profile,
        absorption_band_method=absorption_band_method,
        return_statistics=node_statistics,
    )
    hemisphere = fa.depropagate_hemisphere(track_normal=normal, **depropagation)
    scattered = hemisphere['scattered']
    transients = hemisphere['metadata']['transient_samples']
    if transients:
        logging.warning('Run %s (card %s): %d samples stand out of their microphones\' lines across the spectrum '
                        'and are left out', run, row.get('test_cond'), transients)
    share = undersampled_share(scattered['elv_deg'], scattered['azi_deg'])
    if max_undersampled_share is not None and not nose_from_heading and share > float(max_undersampled_share):
        raise SphereUndersampled(
            'Run {} (card {}) refused: {:.0f}% of the window that sets a pass\'s exposure is more than 30 deg from any '
            'sample (at most {:.0f}%); the boards hear its steady window, x = {:.0f} to {:.0f} ft, from too few '
            'directions'.format(
                run, row.get('test_cond'), 100.0 * share, 100.0 * float(max_undersampled_share),
                segment['x'][0], segment['x'][-1]))
    if samples_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(samples_path)) or '.', exist_ok=True)
        parts = {key: scattered['third_octave'][key] for key in ('tonal_db', 'broadband_db') if tone_split}
        np.savez(samples_path, azimuth_deg=scattered['azi_deg'], elevation_deg=scattered['elv_deg'],
                 band_centers_hz=scattered['third_octave']['band_centers_hz'],
                 bands_db=scattered['third_octave']['bands_db'], mic=scattered['mic'],
                 range_ft=scattered['range'], source_height_ft=scattered['source_height'], run=str(run),
                 **parts)

    # The record, without its paths and stamp: written into each sphere as its build
    # record, so that build_all can list a run it skips as this build listed it.
    details = dict(condition=row.get('test_cond'),
                   layout=row.get('layout'), ambient_run=ambient_run,
                   ambient_source=ambient_source,
                   mics=len(mics), speed_knots=speed_knots, flight_path_angle_deg=fpa_deg,
                   window_s=(float(segment['time'][0] - track['time'][0]),
                             float(segment['time'][-1] - track['time'][0])),
                   window_points=int(index_stop - index_start),
                   min_elevation_deg=min_elevation_deg,
                   max_array_range_ft=max_array_range_ft,
                   temperature_k=atmosphere.temperature,
                   relative_humidity=atmosphere.relative_humidity,
                   pressure_kpa=atmosphere.pressure,
                   speed_of_sound_ft_s=speed_of_sound_ft_s,
                   azimuth_reference=azimuth_reference, steady_reference=steady_reference,
                   track_flags='; '.join(check.flags) if check is not None else 'not checked',
                   min_height_above_array_ft=(check.metrics['min_height_above_array_ft']
                                              if check is not None else float('nan')),
                   flight_path_angle_reference=flight_path_angle_reference,
                   effective_path_angle_deg=(
                       effective_fpa_deg if flight_path_angle_reference == 'effective' else
                       check.metrics['effective_path_angle_deg'] if check is not None else float('nan')),
                   gross_weight_lb=run_metadata['gross_weight_lb'],
                   air_density_kg_m3=air_density, air_density_source=density_source,
                   wind_source=wind_source, wind_units=wind_units, wind_along_track=wind_along,
                   wind_cross_track=wind_cross, airspeed_knots=airspeed_knots,
                   rays='straight' if ray_model is None else getattr(ray_model, 'description', 'custom'),
                   interpolation=('fixed rmax {:g}'.format(rmax) if interpolation is None else
                                  'adaptive ' + ' '.join('{}={}'.format(k, v) for k, v in sorted(
                                      dict(fa.ADAPTIVE_INTERPOLATION, **interpolation).items()))),
                   gaps=(hemisphere.get('interpolation', {}).get('gaps', 0)),
                   undersampled_share=share, transient_samples=transients,
                   isolated_cells=sphere_statistics.isolated_cells(hemisphere, phi_deg, theta_deg),
                   rim_range='' if max_rim_range_ft is None else '{:g} ft below {:g} deg'.format(
                       max_rim_range_ft, rim_elevation_deg),
                   board_correction=board_correction if board_correction == 'flat' else
                   'plate_bem ' + ' '.join('{}={}'.format(k, v) for k, v in
                                            sorted((ground or SITE_GROUND).items())),
                   **{name: settings[name] for name in RECORDED_SETTINGS})

    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or '.', exist_ok=True)
    title = sphere_title(AIRCRAFT_SPHERE_PREFIX.get(test.aircraft, test.aircraft), row.get('run_num', run), run[:3],
                         year=test.year)
    spheres = [(output_path, hemisphere, title, 'bands_db')]
    part_paths = {}
    if tone_split:
        part_paths = tone_split_paths(output_path)
        for part in ('tonal', 'broadband'):
            os.makedirs(os.path.dirname(part_paths[part]), exist_ok=True)
            bands = dict(hemisphere['third_octave'], bands_db=hemisphere['third_octave'][part + '_db'])
            spheres.append((part_paths[part], dict(hemisphere, third_octave=bands), '{} {}'.format(title, part),
                            part + '_db'))
    # A geometric sphere says nothing, as every sphere before the effective angle.
    filed_by = ({} if flight_path_angle_reference == 'geometric' else
                dict(effective_flight_path_angle_deg=effective_fpa_deg,
                     flight_path_angle_reference=flight_path_angle_reference))
    for path, sphere, sphere_name, field in spheres:
        # Each file is stamped with its own name; the settings, and their hash, are shared.
        stamp = provenance.build_provenance(
            'noise_abatement_2017.build_sphere', settings,
            inputs=dict(inputs, output_path=os.path.basename(path)), input_signature=input_signature,
            build_record=details)
        fa.write_aam_hemisphere_netcdf(
            path,
            sphere,
            mode='third_octave',
            phi_deg=phi_deg,
            theta_deg=theta_deg,
            radius_ft=r_ref_ft,
            speed_knots=speed_knots,
            flight_path_angle_deg=fpa_deg,
            **filed_by,
            title=sphere_name,
            overwrite=overwrite,
            doppler_shift_removed=1.0 if remove_doppler else 0.0,
            azimuth_reference=azimuth_reference,
            sphere_frame=sphere_frame,
            run_metadata=run_metadata,
            provenance=stamp,
            extra_variables=dict(
                sphere_statistics.sample_distance_variable(
                    hemisphere, phi_deg, theta_deg, field,
                    pitch_deg=fpa_deg if sphere_frame == 'flight_path' else 0.0),
                **(sphere_statistics.node_statistics_variables(hemisphere, phi_deg, theta_deg, field)
                   if node_statistics else {})),
        )
    norah2_output_path = None
    if norah2_directory is not None:
        norah2_directory = os.path.abspath(os.path.expanduser(norah2_directory))
        os.makedirs(norah2_directory, exist_ok=True)
        norah2_output_path = os.path.join(norah2_directory, norah2_file_name(
            AIRCRAFT_SPHERE_PREFIX.get(test.aircraft, test.aircraft),
            speed_knots, fpa_deg, row.get('run_num', run)))
        # NORAH2 reads its hemispheres level, at the track's flight path angle.
        level = hemisphere if normal is None else fa.depropagate_hemisphere(
            **dict(depropagation, return_scattered=False, return_statistics=False, decompose_tonal=False))
        fa.write_norah2_hemisphere(
            norah2_output_path,
            level,
            speed_knots=speed_knots,
            flight_path_angle_deg=fpa_deg,
            test_point='Run {}'.format(row.get('run_num', run)),
            measurement_atmosphere=atmosphere,
            overwrite=overwrite,
        )

    return dict(run=run, output=output_path, norah2_output=norah2_output_path,
                tonal_output=part_paths.get('tonal'), broadband_output=part_paths.get('broadband'),
                **details, panam_version=stamp['panam_version'],
                settings_sha256=stamp['panam_settings_sha256'], input_signature=input_signature)


#: build_sphere's parameters, for working out the settings of a call without making it.
_BUILD_SPHERE_SIGNATURE = inspect.signature(build_sphere)


# --------------------------------------------------------------------------
# Batch
# --------------------------------------------------------------------------

def _run_file_paths(test, run, gate_ambient=True):
    """Every acoustic file one run needs, its ambient recording included
    unless ``gate_ambient`` is False (:func:`build_sphere` then reads none)."""
    mics = test.ground_board_mics(run)
    paths = [test.acoustic_files[run][m] for m in mics]
    ambient = test.ambient_run(run) if gate_ambient else None
    if ambient:
        paths += [path for mic, path in test.acoustic_files.get(ambient, {}).items()
                  if mic in mics]
    return paths


def _prefetch(paths, workers=PREFETCH_WORKERS):
    """Warm the cloud-storage cache for a run's files.

    When the dataset lives on cloud storage such as OneDrive, files are
    placeholders until read.
    Serial reads run at a few MB/s and dominate the batch -- a run is ~200 MB
    against ~17 s of computation -- so pull the next run's files in parallel
    while the current one is processed.
    """
    def touch(path):
        try:
            with open(path, 'rb') as handle:
                while handle.read(1 << 22):
                    pass
        except OSError as error:
            logging.debug('prefetch skipped %s (%s)', path, error)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(touch, paths))


def _prefetch_run(test, run, gate_ambient=True, done=None):
    """:func:`_prefetch` one run's files, off the main thread.

    A run whose files can't be listed (an unknown run number, say) is skipped
    here: :func:`build_sphere` meets the same error and reports the run as failed.
    Paths in the set ``done`` are skipped, and the rest added to it: an
    ambient run serves every run on its layout and day, and need be pulled
    only once.
    """
    try:
        paths = _run_file_paths(test, run, gate_ambient)
    except Exception as error:                          # noqa: BLE001
        logging.debug('prefetch skipped run %s (%s)', run, error)
        return
    if done is not None:
        paths = [path for path in paths if path not in done]
        done.update(paths)
    _prefetch(paths)


def run_input_files(test, run, gate_ambient=True, reference_sphere=None, ray_model=None):
    """Every file :func:`build_sphere` reads for ``run``, sorted: the track, the
    run's and its ambient run's recordings (:func:`_run_file_paths`), the reference
    and microphone lists, the day's weather station files, ``reference_sphere`` and
    the files ``ray_model`` names in its ``source_files`` (the atmospheric profile of
    :func:`refracted_rays.external_ray_model`).
    :func:`provenance.file_signature` of them is the sphere's input signature."""
    paths = [test.track_path(run)] + _run_file_paths(test, run, gate_ambient)
    for pattern in ('*FullRefList.csv', '*MicFullList.csv', '*StaticList.csv'):
        paths += glob.glob(os.path.join(test.base, pattern))
    paths += _weather_station_files(test, run)
    whole_test = _whole_test_station_file(test)
    if whole_test is not None:
        paths.append(whole_test)
    if reference_sphere is not None:
        paths.append(os.fspath(reference_sphere))
    paths += [os.fspath(path) for path in getattr(ray_model, 'source_files', ())]
    return sorted(set(paths))


def _per_run(source, run):
    """``source(run)`` for a callable, ``source.get(run)`` for a mapping, None for None."""
    if source is None:
        return None
    return source(run) if callable(source) else source.get(run)


def _build_run(test, run, output_path, reference, norah2_directory, ray_models, winds, kwargs):
    """:func:`build_sphere` for one run of :func:`build_all`: ``(record, None)``,
    or ``(None, error text)`` if it fails."""
    try:
        record = build_sphere(test, run, output_path, reference_sphere=reference,
                              norah2_directory=norah2_directory, ray_model=_per_run(ray_models, run),
                              wind=_per_run(winds, run), **kwargs)
    except Exception as error:                          # noqa: BLE001
        return None, str(error)
    return record, None


def _norah2_output(test, run, norah2_directory, details):
    """The NORAH2 .hem file the build that wrote ``details`` (its record: speed and
    flight path angle) wrote for ``run`` in ``norah2_directory``, or None if it is not there.

    The name is worked out with :func:`norah2_file_name`, not searched for: a run
    rebuilt at another speed label leaves its older .hem beside the new one.
    """
    prefix = AIRCRAFT_SPHERE_PREFIX.get(test.aircraft, test.aircraft)
    number = test.by_run.get(run, {}).get('run_num', run)
    path = os.path.join(os.path.abspath(os.path.expanduser(norah2_directory)), norah2_file_name(
        prefix, details['speed_knots'], details['flight_path_angle_deg'], number))
    return path if os.path.exists(path) else None


def _sphere_record(test, run, output_path):
    """``(stamp, details)`` of the sphere at ``output_path``: its global attributes, and
    the record its build wrote (``panam_build_record``).

    A sphere without a build record gives only the run's identity, its speed and
    flight path angle from the sphere's float32 ``SPEED`` and ``FLIGHT_PATH_ANGLE``,
    and ``track_flags`` :data:`UNKNOWN_TRACK_FLAGS`, so that a run whose flags are
    not known is never taken as unflagged.
    """
    row = test.by_run.get(run, {})
    with Dataset(output_path) as sphere:
        stamp = {name: sphere.getncattr(name) for name in sphere.ncattrs()}
        if provenance.BUILD_RECORD_ATTRIBUTE in stamp:
            details = provenance.read_record_json(stamp[provenance.BUILD_RECORD_ATTRIBUTE])
        else:
            details = dict(condition=row.get('test_cond'), layout=row.get('layout'),
                           speed_knots=fa._read_scalar(sphere, 'SPEED'),
                           flight_path_angle_deg=fa._read_scalar(sphere, 'FLIGHT_PATH_ANGLE'),
                           track_flags=UNKNOWN_TRACK_FLAGS)
    return stamp, details


def _skip_reason(test, run, output_path, call, skip_existing, skip_unchanged, ray_models):
    """Why :func:`build_all` need not build ``run`` ('exists', 'unchanged' or None),
    and the sphere's :func:`_sphere_record` (None when it was not read).

    A run counts as built only when every file its build writes exists: the
    sphere, its NORAH2 file when ``call`` has a ``norah2_directory`` and its
    parts when it asks for ``tone_split``.  'unchanged' also needs the sphere's
    ``panam_settings_sha256`` to equal this call's and its
    ``panam_input_signature`` to equal :func:`run_input_files`' signature now.
    """
    if not (skip_existing or skip_unchanged):
        return None, None
    outputs = [output_path]
    if call.get('tone_split'):
        outputs += list(tone_split_paths(output_path).values())
    if not all(os.path.exists(path) for path in outputs):
        return None, None
    try:
        stamp, details = _sphere_record(test, run, output_path)
    except (OSError, KeyError, IndexError, ValueError):
        return None, None
    if call.get('norah2_directory') is not None and _norah2_output(
            test, run, call['norah2_directory'], details) is None:
        return None, (stamp, details)
    if skip_existing:
        return 'exists', (stamp, details)
    arguments = dict(call, ray_model=_per_run(ray_models, run))
    bound = _BUILD_SPHERE_SIGNATURE.bind(test, run, output_path, **arguments)
    bound.apply_defaults()
    settings, _ = _sphere_settings(bound.arguments)
    signature = provenance.file_signature(run_input_files(
        test, run, arguments.get('gate_ambient', True), arguments.get('reference_sphere'),
        arguments['ray_model']))
    if (stamp.get('panam_settings_sha256') == provenance.settings_sha256(settings)
            and stamp.get(provenance.INPUT_SIGNATURE_ATTRIBUTE) == signature):
        return 'unchanged', (stamp, details)
    return None, (stamp, details)


#: track_flags of a skipped run whose sphere has no build record (written before
#: build records were): not blank, so select_from_manifest(skip_flagged=True) leaves it out.
UNKNOWN_TRACK_FLAGS = 'unknown: the sphere has no build record'


def _skipped_record(test, run, output_path, norah2_directory, reason, sphere_record=None):
    """The record of a run :func:`build_all` skipped, read from its existing sphere.

    The sphere's build record (``panam_build_record``, the record
    :func:`build_sphere` returned, without its paths and stamp) gives every
    manifest column as the original build wrote it, the float64 speed and flight
    path angle among them, so the manifest row and the NORAH2 triangulation are
    those of a full build.  The paths are this build's, the stamp columns come
    from the sphere's provenance attributes, and ``skipped`` is ``reason``.

    A sphere without a build record gives only the run's identity, its speed and
    flight path angle from the sphere's float32 ``SPEED`` and ``FLIGHT_PATH_ANGLE``,
    and ``track_flags`` :data:`UNKNOWN_TRACK_FLAGS`, so that a run whose flags are
    not known is never taken as unflagged.  ``sphere_record``, the sphere's
    :func:`_sphere_record` when already read, saves reading it again.
    """
    stamp, details = sphere_record or _sphere_record(test, run, output_path)
    if provenance.BUILD_RECORD_ATTRIBUTE not in stamp:
        logging.warning('run %s: %s has no build record; its manifest row has no track flags',
                        run, os.path.basename(output_path))
    parts = tone_split_paths(output_path)
    return dict(run=run, output=output_path,
                norah2_output=None if norah2_directory is None else _norah2_output(test, run, norah2_directory,
                                                                                    details),
                tonal_output=parts['tonal'] if os.path.exists(parts['tonal']) else None,
                broadband_output=parts['broadband'] if os.path.exists(parts['broadband']) else None,
                **details,
                panam_version=stamp.get('panam_version', ''),
                settings_sha256=stamp.get('panam_settings_sha256', ''),
                input_signature=stamp.get(provenance.INPUT_SIGNATURE_ATTRIBUTE, ''),
                skipped=reason)


def _plate_table_jobs(test, plans, kwargs):
    """The distinct :func:`plate_table` arguments the runs of ``plans`` need.

    Picks the sound speed, the bands and the microphones as :func:`build_sphere`
    does.  A run whose tables cannot be worked out here is left out: its build
    meets the same problem and reports it.  Returns a list of
    ``(instrument, sound_speed_ft_s, bands, ground, directory)``.
    """
    if kwargs.get('board_correction', 'plate_bem') != 'plate_bem':
        return []
    bands_of = {}
    jobs = {}
    for plan in plans:
        run = plan['run']
        try:
            speed = kwargs.get('speed_of_sound_ft_s')
            if speed is None:
                atmosphere = kwargs.get('atmosphere')
                if atmosphere is None:
                    atmosphere, _ = _run_atmosphere_or_standard_day(test, run)
                speed = sound_speed_ft_s(atmosphere)
            if plan['reference'] not in bands_of:
                bands_of[plan['reference']] = _sphere_grid(legacy_sphere_grid(plan['reference']))[0]
            bands = bands_of[plan['reference']]
            mics = _usable_mics(test, run, kwargs.get('gate_ambient', True))
            for instrument in sorted({test.instrument_types[m] for m in mics}):
                key = (instrument, _plate_table_speed(speed), tuple(np.asarray(bands, dtype=float)))
                jobs.setdefault(key, (instrument, speed, bands, kwargs.get('ground'),
                                      kwargs.get('plate_table_directory')))
        except Exception as error:                      # noqa: BLE001
            logging.debug('no plate tables warmed for run %s (%s)', run, error)
    return list(jobs.values())


def _warm_plate_tables(test, plans, kwargs):
    """Compute, in this process, the plate tables the runs of ``plans`` need
    (:func:`_plate_table_jobs`), so that parallel workers read them from the cache
    rather than each computing them.  A table that fails here is left to its builds."""
    for instrument, speed, bands, ground, directory in _plate_table_jobs(test, plans, kwargs):
        try:
            plate_table(instrument, speed, bands, ground=ground, directory=directory)
        except Exception as error:                      # noqa: BLE001
            logging.debug('plate table for %s not warmed (%s)', instrument, error)


#: State of a build_all worker process, set once by _start_worker.
_WORKER = {}


@functools.lru_cache(maxsize=None)
def _open_test(aircraft, root, track_datum='track'):
    """The :class:`NoiseAbatementTest` of ``aircraft`` at ``root``, opened once per
    process: a :func:`build_all` worker and the ray models it unpickles share it."""
    return NoiseAbatementTest(aircraft, root=root, track_datum=track_datum)


def _start_worker(aircraft, root, track_datum, norah2_directory, ray_models, winds, kwargs, log_level, log_files):
    """Initialize a :func:`build_all` worker process: its logging and its own
    :class:`NoiseAbatementTest`."""
    configure_logging(log_level=log_level)
    for path in log_files:
        _add_log_file(path)
    _WORKER.update(test=_open_test(aircraft, root, track_datum), norah2_directory=norah2_directory,
                   ray_models=ray_models, winds=winds, kwargs=kwargs)


def _worker_build(run, output_path, reference):
    """:func:`_build_run` in a worker process."""
    return _build_run(_WORKER['test'], run, output_path, reference, _WORKER['norah2_directory'],
                      _WORKER['ray_models'], _WORKER['winds'], _WORKER['kwargs'])


def _check_picklable(jobs, **values):
    """Refuse, before anything is built, a value a worker process cannot receive."""
    for name, value in values.items():
        try:
            pickle.dumps(value)
        except Exception as error:                      # noqa: BLE001
            raise TypeError('build_all(jobs={}) sends {} to worker processes, so it must be None, a dict '
                            'or a module-level function, and every build_sphere argument must be '
                            'picklable: {}'.format(jobs, name, error)) from None


def build_all(aircraft, output_directory, *, root=None, runs=None,
              steady_only=True, reference_directory=None, sphere_prefix=None,
              manifest_path=None, prefetch=True, norah2_directory=None, ray_models=None, winds=None,
              ray_profiles=None, skip_existing=False, skip_unchanged=False, jobs=1, track_datum='track', **kwargs):
    """Rebuild every usable run for one aircraft.

    ``track_datum`` (:data:`TRACK_DATUMS`) is what the tracks' z is measured from
    (:meth:`NoiseAbatementTest.load_track`): 'track' (default), the file's z; 'reference',
    altitude less ``ref_elips_ft``, the microphones' datum, for a test whose tracks disagree
    with it (Coyle Field, 2019).

    ``winds``, if given, is called with each run id and returns that run's ``wind`` for
    :func:`build_sphere` (see :func:`normalize_wind`), or None where the wind at the
    aircraft is unknown; a mapping of run id to wind works too (:func:`read_winds` reads
    one from a CSV file).

    A run whose track :func:`check_track` refuses fails like any other, with the reason
    in its failure record; pass ``track_check=False`` to build it anyway.

    ``ray_models``, if given, is called with each run id and returns that run's
    ``ray_model`` for :func:`build_sphere` (its own atmosphere, or ``'wind'`` for its
    wind from ``winds``), or None to build that run along straight lines; a mapping
    of run id to ray model works too.  The manifest's ``rays`` column says which.

    ``ray_profiles``, if given, is a directory of per-run NICEOPS ``--atmosphere`` CSV
    files (heights in ft) named by run id, ``<run>.csv``: :func:`profile_ray_models` turns
    it into ``ray_models``.  A run with a profile is depropagated along refracted rays
    through it, and a run without one along straight lines.  Give ``ray_models`` or
    ``ray_profiles``, not both.

    ``norah2_directory``, if given, also receives each sphere as a NORAH2
    ``.hem`` file and, once the batch is done, the ``[prefix]_Triangulation.int``
    NORAH2 needs to interpolate between them.

    A run that fails is logged and skipped rather than aborting the batch --
    across 1400 runs there are always a few with a truncated tracking file or a
    missing ambient layout, and they should not cost the other 1399.

    ``steady_only`` (default True, ignored when ``runs`` is given explicitly)
    selects only non-maneuvering passes via :func:`is_steady_flight_card` --
    see there for what that means and how it was checked.  A sphere built
    through a turn or an accelerating approach smears directivity across
    azimuth in a way depropagation does not correct for, so this is what the
    legacy Be407 database restricts to as well, though nothing there enforced
    it explicitly.

    ``skip_existing`` (default False) does not rebuild a run whose outputs all
    exist: its sphere, and its NORAH2 file and tonal and broadband parts when
    asked for.  ``skip_unchanged`` (default False) does not rebuild one whose
    outputs exist and whose sphere's ``panam_settings_sha256`` and
    ``panam_input_signature`` (:func:`run_input_files`) match this build's; the
    code version is not compared, so rebuild without it after updating PANAM.  A
    skipped run keeps its files; its record, rebuilt from the sphere's build
    record (:func:`_skipped_record`), is the one its original build returned
    (track flags, rays, window and settings included) plus ``skipped`` ('exists'
    or 'unchanged'), and goes into the manifest and the NORAH2 triangulation like
    a built one.

    ``jobs`` (default 1) builds that many runs at once, in worker processes
    started with the spawn method.  Each worker opens the dataset itself.  The
    plate tables are computed first, in this process, so the workers read them
    from the cache.  ``ray_models``, ``winds`` and every :func:`build_sphere`
    argument go to the workers, so they must be picklable: None, a dict or a
    module-level function, not a lambda or a nested function (TypeError
    otherwise).  The records come back in run order, so the manifest and the
    triangulation are the same as with ``jobs=1``.  This process prefetches each
    run before it hands it to a worker.

    Returns ``(records, failures)``, each in run order.
    """
    jobs = int(jobs)
    if jobs < 1:
        raise ValueError('jobs must be at least 1, not {}'.format(jobs))
    if jobs > 1:
        _check_picklable(jobs, ray_models=ray_models, winds=winds, kwargs=kwargs)
    test = NoiseAbatementTest(aircraft, root=root, track_datum=track_datum)
    if ray_profiles is not None:
        if ray_models is not None:
            raise ValueError('give ray_models or ray_profiles, not both')
        ray_models = profile_ray_models(test, ray_profiles)
    if runs is None:
        runs = test.runs(steady_only=steady_only)
    prefix = sphere_prefix or AIRCRAFT_SPHERE_PREFIX.get(aircraft, aircraft)
    output_directory = os.path.abspath(os.path.expanduser(output_directory))
    os.makedirs(output_directory, exist_ok=True)

    # Each run: (record, None) once built or skipped, (None, error) once failed.
    outcomes = {}
    plans = []
    for number, run in enumerate(runs, start=1):
        row = test.by_run.get(run, {})
        name = '{}{}.nc'.format(prefix, row.get('run_num', run))
        reference = None
        if reference_directory:
            candidate = os.path.join(os.path.expanduser(reference_directory), name)
            reference = candidate if os.path.exists(candidate) else None
        plan = dict(number=number, run=run, name=name, output=os.path.join(output_directory, name),
                    reference=reference)
        if skip_existing or skip_unchanged:
            try:
                call = dict(kwargs, reference_sphere=reference, norah2_directory=norah2_directory,
                            wind=_per_run(winds, run))
                reason, sphere_record = _skip_reason(test, run, plan['output'], call, skip_existing,
                                                     skip_unchanged, ray_models)
                if reason is not None:
                    outcomes[number] = (_skipped_record(test, run, plan['output'], norah2_directory,
                                                        reason, sphere_record), None)
                    logging.info('[%d/%d] %s skipped: %s %s', number, len(runs), run, name, reason)
                    continue
            except Exception as error:                  # noqa: BLE001
                logging.debug('run %s: not skipped (%s)', run, error)
        plans.append(plan)

    def report(plan, outcome):
        outcomes[plan['number']] = outcome
        record, error = outcome
        if record is None:
            logging.warning('[%d/%d] %s failed: %s', plan['number'], len(runs), plan['run'], error)
        else:
            logging.info('[%d/%d] %s -> %s  %.1f kt  %+.1f deg  %d mics  ambient %s',
                         plan['number'], len(runs), plan['run'], plan['name'], record['speed_knots'],
                         record['flight_path_angle_deg'], record['mics'], record['ambient_run'])

    gate_ambient = kwargs.get('gate_ambient', True)
    prefetched = set()
    if jobs == 1:
        pool = ThreadPoolExecutor(max_workers=1) if prefetch and plans else None

        def prefetch_next(index):
            return (pool.submit(_prefetch_run, test, plans[index]['run'], gate_ambient, prefetched)
                    if index < len(plans) else None)

        try:
            pending = prefetch_next(0) if pool else None
            for index, plan in enumerate(plans, start=1):
                if pending is not None:
                    pending.result()
                    pending = prefetch_next(index)
                report(plan, _build_run(test, plan['run'], plan['output'], plan['reference'],
                                        norah2_directory, ray_models, winds, kwargs))
        finally:
            if pool is not None:
                pool.shutdown(cancel_futures=True)
    elif plans:
        _warm_plate_tables(test, plans, kwargs)
        log_files = [handler.baseFilename for handler in logging.getLogger().handlers
                     if isinstance(handler, logging.FileHandler)]
        # test.root, resolved, so that a worker and the ray models it unpickles share
        # one NoiseAbatementTest (_open_test).
        executor = ProcessPoolExecutor(
            max_workers=min(jobs, len(plans)), mp_context=multiprocessing.get_context('spawn'),
            initializer=_start_worker,
            initargs=(aircraft, test.root, test.track_datum, norah2_directory, ray_models, winds, kwargs,
                      logging.getLogger().getEffectiveLevel(), log_files))
        pool = ThreadPoolExecutor(max_workers=1) if prefetch else None
        try:
            futures = {executor.submit(_worker_build, plan['run'], plan['output'], plan['reference']): plan
                       for plan in plans}
            # Pulled in plan order, ahead of the workers, without holding them back.
            if pool is not None:
                for plan in plans:
                    pool.submit(_prefetch_run, test, plan['run'], gate_ambient, prefetched)
            for future in as_completed(futures):
                report(futures[future], future.result())
        finally:
            if pool is not None:
                pool.shutdown(cancel_futures=True)
            executor.shutdown(cancel_futures=True)

    records = [outcomes[n][0] for n in sorted(outcomes) if outcomes[n][0] is not None]
    failures = []
    for number in sorted(outcomes):
        if outcomes[number][0] is None:
            run = runs[number - 1]
            row = test.by_run.get(run, {})
            failures.append(dict(run=run, error=outcomes[number][1], condition=row.get('test_cond'),
                                 layout=row.get('layout')))
    if norah2_directory is not None and len(records) >= 3:
        triangulation = os.path.join(os.path.abspath(os.path.expanduser(norah2_directory)),
                                     '{}_Triangulation.int'.format(prefix))
        try:
            fa.write_norah2_triangulation(
                triangulation,
                [(os.path.basename(r['norah2_output']), r['speed_knots'], r['flight_path_angle_deg'])
                 for r in records])
            logging.info('Wrote NORAH2 triangulation %s', triangulation)
        except ValueError as error:
            logging.warning('No NORAH2 triangulation written: %s', error)
    if manifest_path:
        write_manifest(manifest_path, records, failures)
    return records, failures


def profile_ray_models(test, directory, executable=None):
    """``build_all``'s ``ray_models`` from a directory of per-run atmospheric profiles.

    ``directory`` holds NICEOPS ``--atmosphere`` CSV files (heights in ft, above the
    ground boards) named by run id, ``<run>.csv``.  The returned callable gives, for a
    run with a profile, :func:`refracted_rays.external_ray_model` through it: stratified
    refraction, flush plate receivers, and the run's own :func:`frame_bearing_deg` to place
    the profile's winds.  For a run without one it gives None, straight lines.
    ``executable`` is NICEOPS's ``niceops_ray_geometry`` (default: the
    ``niceops_ray_geometry`` entry of :mod:`local_paths`), looked up only when a run has a
    profile.  The callable pickles, so that ``build_all(jobs=N)`` can send it to its
    worker processes: it carries the dataset's aircraft and root, and a worker opens
    the dataset again (or uses its own) on its first call.
    """
    directory = os.path.abspath(os.path.expanduser(directory))
    if not os.path.isdir(directory):
        raise FileNotFoundError('ray profile directory {} does not exist'.format(directory))
    return _ProfileRayModels(test, directory, executable)


class _ProfileRayModels:
    """The callable :func:`profile_ray_models` returns; module-level, so it pickles."""

    def __init__(self, test, directory, executable):
        self.test = test
        self.directory = directory
        self.executable = executable

    def __getstate__(self):
        state = dict(self.__dict__)
        test = state.pop('test')
        state['dataset'] = (test.aircraft, test.root, test.track_datum)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.test = None

    def _dataset(self):
        if self.test is None:
            self.test = _open_test(*self.dataset)
        return self.test

    def __call__(self, run):
        path = os.path.join(self.directory, '{}.csv'.format(run))
        if not os.path.isfile(path):
            return None
        tracer = local_paths.data_path('niceops_ray_geometry', self.executable)
        test = self._dataset()
        bearing = frame_bearing_deg(test.by_run[run], test.load_track(run))
        return refracted_rays.external_ray_model(tracer, path, frame_bearing_deg=bearing,
                                                 refraction='stratified', receiver='plate',
                                                 length_units='ft')


def write_manifest(path, records, failures):
    """Record what went into the spheres, so a database can be audited later.

    A ``skipped`` column, added when a record has one (``build_all(skip_existing=True)``
    or ``skip_unchanged=True``), says which spheres were kept from an earlier build."""
    path = os.path.abspath(os.path.expanduser(path))
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    fields = ['run', 'output', 'norah2_output', 'condition', 'layout', 'ambient_run',
              'ambient_source', 'mics',
              'speed_knots', 'flight_path_angle_deg', 'window_s', 'window_points',
              'min_elevation_deg', 'max_array_range_ft', 'temperature_k',
              'relative_humidity', 'pressure_kpa', 'speed_of_sound_ft_s', 'board_correction',
              'rays', 'interpolation', 'gaps', 'rim_range', 'azimuth_reference', 'steady_reference',
              'track_flags', 'undersampled_share', 'transient_samples', 'isolated_cells',
              'min_height_above_array_ft', 'flight_path_angle_reference', 'effective_path_angle_deg', 'gross_weight_lb', 'air_density_kg_m3',
              'air_density_source', 'wind_source', 'wind_units', 'wind_along_track', 'wind_cross_track', 'airspeed_knots',
              *RECORDED_SETTINGS, 'panam_version', 'settings_sha256', 'error']
    if any(record.get('skipped') for record in records):
        fields.insert(fields.index('error'), 'skipped')
    with open(path, 'w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for record in records:
            writer.writerow(record)
        for failure in failures:
            writer.writerow(failure)


def select_from_manifest(manifest_path, *, skip_flagged=False, conditions=None):
    """The sphere file names a build manifest (:func:`write_manifest`) lists as built.

    Returns the file names (no directory), in manifest order, of every run that
    produced a sphere; failed runs are left out.  The result is meant for
    ``flight_acoustics.build_empirical_database(spheres=)``, which takes each
    name relative to the sphere directory, so the database is built from what
    this build wrote and from nothing else left in the directory.

    skip_flagged leaves out runs whose track check raised a flag (a non-empty
    ``track_flags`` other than ``not checked``).  conditions, when given, keeps
    only runs whose ``condition`` (the test card) is in it.  By default every
    built sphere is returned.
    """
    path = os.path.abspath(os.path.expanduser(manifest_path))
    names = []
    with open(path, encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        if 'output' not in (reader.fieldnames or []):
            raise ValueError('{}: a build manifest needs an output column'.format(manifest_path))
        wanted = None if conditions is None else {str(c) for c in conditions}
        for entry in reader:
            entry = {k: (v or '').strip() for k, v in entry.items() if k is not None}
            if not entry['output'] or entry.get('error'):
                continue
            if skip_flagged and entry.get('track_flags', '') not in ('', 'not checked'):
                continue
            if wanted is not None and entry.get('condition', '') not in wanted:
                continue
            # Basename on either separator: the manifest may come from another machine.
            name = entry['output'].replace('\\', '/').rsplit('/', 1)[-1]
            if name not in names:
                names.append(name)
    return names


def read_winds(path):
    """Per-run winds at the aircraft from a CSV file, as ``{run: wind}`` for :func:`build_all`.

    Columns: ``run``, ``units`` and ``source``, and either ``east`` and ``north`` or
    ``speed`` and ``direction_from_deg`` (see :func:`normalize_wind`).  A row whose wind
    cells are blank is a run with no known wind and is left out.  Every row is checked as
    it is read, so a bad unit or source fails before any sphere is built.
    """
    winds = {}
    with open(os.path.abspath(os.path.expanduser(path)), encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or [])
        if not {'run', 'units', 'source'} <= fields:
            raise ValueError('{}: a winds file needs run, units and source columns'.format(path))
        for line, entry in enumerate(reader, start=2):
            entry = {k: (v or '').strip() for k, v in entry.items() if k is not None}
            run = entry['run']
            values = {k: entry[k] for k in ('east', 'north', 'speed', 'direction_from_deg') if entry.get(k)}
            if not run or not values:
                continue
            if run in winds:
                raise ValueError('{}: run {} appears twice'.format(path, run))
            try:
                winds[run] = normalize_wind(dict({k: float(v) for k, v in values.items()},
                                                 units=entry['units'], source=entry['source']))
            except ValueError as error:
                raise ValueError('{} line {}: {}'.format(path, line, error)) from None
    return winds


def check_tracks(aircraft, *, root=None, runs=None, steady_only=True, hovers=False,
                 max_array_range_ft=None, min_steady_duration_s=8.0, track_datum='track',
                 steady_fallback=False, steady_tolerances=None, max_propagation_range_ft=2000.0,
                 min_elevation_deg=2.0, flight_path_angle_reference=None, **thresholds):
    """Run :func:`check_track` over one aircraft's tracks without building anything.

    A dry pass: every run with a tracking file whose card is steady (:func:`is_steady_flight_card`,
    unless ``steady_only`` is False) or, with ``hovers``, a hover card, takes the window
    :func:`build_sphere` would (the steady window, or a hover's whole record) and is checked
    as the build would check it, for the ``flight_path_angle_reference`` it would have.
    Acoustic data are not needed.  ``thresholds`` go to
    :func:`check_track`.

    Returns one dict per run: run, condition, status ('refused', 'flagged', 'ok', or
    'no window' when :func:`steady_window` finds none), reasons (refusals, or the window's
    error), flags, and the check's metrics.
    """
    flight_path_angle_reference = resolve_path_angle_reference(flight_path_angle_reference)
    test = NoiseAbatementTest(aircraft, root=root, track_datum=track_datum)
    out = []
    for row in test.reference:
        run = row['combined']
        condition = (row.get('test_cond') or '').strip()
        hover = condition.startswith('H')
        if runs is not None:
            if run not in runs:
                continue
        elif condition == 'AMB' or (hover and not hovers) or (
                not hover and steady_only and not is_steady_flight_card(row)):
            continue
        path = test.track_path(run)
        if not os.path.exists(path):
            continue
        record = dict(run=run, condition=condition, status='ok', reasons='', flags='')
        undersampled = None
        try:
            track = test.load_track(run)
            if hover:
                index_start, index_stop = 0, int(track['time'].size)
            else:
                undersampled = run_undersampling(test, run, track, max_range_ft=max_propagation_range_ft,
                                                 min_elevation_deg=min_elevation_deg,
                                                 flight_path_angle_reference=flight_path_angle_reference)
                index_start, index_stop, _ = find_steady_window(
                    track, local_fallback=steady_fallback, min_duration_s=min_steady_duration_s,
                    max_array_range=max_array_range_ft, path_sign=card_path_sign(row), tolerances=steady_tolerances,
                    undersampled=undersampled)
        except ValueError as error:
            record.update(status='no window', reasons=str(error))
            out.append(record)
            continue
        check = run_track_check(test, run, track, index_start, index_stop, hover=hover,
                                flight_path_angle_reference=flight_path_angle_reference, **thresholds)
        if undersampled is not None:
            check.metrics['undersampled_share'] = share = undersampled(index_start, index_stop)
            if share > MAX_UNDERSAMPLED_SHARE:
                check.refusals.append('no steady stretch passes over enough of the array: {:.0f}% of the window that '
                                      'sets a pass\'s exposure is more than 30 deg from any sample'.format(100.0 * share))
        record.update(check.metrics)
        record.update(reasons='; '.join(check.refusals), flags='; '.join(check.flags),
                      window_s='{:.1f}-{:.1f}'.format(track['time'][index_start] - track['time'][0],
                                                      track['time'][index_stop - 1] - track['time'][0]))
        if check.refused:
            record['status'] = 'refused'
        elif check.flags:
            record['status'] = 'flagged'
        out.append(record)
    return out


def write_track_checks(path, records):
    """Write :func:`check_tracks` records as CSV."""
    path = os.path.abspath(os.path.expanduser(path))
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    fields = ['aircraft', 'run', 'condition', 'status', 'window_s', 'min_height_above_array_ft',
              'mean_height_above_array_ft', 'max_altitude_mismatch_ft', 'min_along_track_acceleration_ft_s2',
              'max_roll_deg', 'sibling_height_departure_ft', 'effective_path_angle_deg', 'path_angle_change_deg',
              'undersampled_share', 'plane', 'reasons', 'flags']
    with open(path, 'w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for record in records:
            writer.writerow(record)


def configure_logging(verbosity=0, log_file=None, log_level=None):
    """Set up logging for the command line and return the file handler it adds, or None.

    The level is INFO, one step quieter per unit of negative ``verbosity``
    (WARNING, ERROR, CRITICAL) and DEBUG for a positive one; ``log_level``, if
    given, sets it instead.  Messages go to stderr (unless the root logger
    already has a handler) and, with ``log_file``, are appended to that file too.
    """
    if log_level is None:
        log_level = min(max(logging.INFO - 10 * int(verbosity), logging.DEBUG), logging.CRITICAL)
    logging.basicConfig(format=LOG_FORMAT)
    root = logging.getLogger()
    root.setLevel(log_level)
    if not log_file:
        return None
    path = os.path.abspath(os.path.expanduser(log_file))
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    return _add_log_file(path)


def _add_log_file(path):
    """Append the root logger's messages to the file ``path`` in :data:`LOG_FORMAT`;
    returns the handler."""
    handler = logging.FileHandler(path, encoding='utf-8')
    handler.setFormatter(logging.Formatter(LOG_FORMAT))
    logging.getLogger().addHandler(handler)
    return handler


def wind_ray_models(run):
    """``ray_models`` that sends every run along its wind's rays (``ray_model='wind'``),
    as ``--ray-model wind`` does.  Module-level, so that ``--jobs`` can send it to
    worker processes."""
    return 'wind'
