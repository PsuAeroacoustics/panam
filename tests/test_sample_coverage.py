"""What a sphere's samples cover: the steady stretch chosen, the refusals, the transient
samples left out, and the coverage a database records."""

import numpy as np
import pytest
from netCDF4 import Dataset

from panam import database
from panam import flight_acoustics as fa
from panam import gridding
from panam import noise_abatement_2017 as na
from panam import sphere_statistics as ss
from sphere_helpers import minimal_hemisphere, tone_flyover, write_sphere_directory

KNOT_FT_S = 1.68781
RATE = 50.0

#: Boards across and along the track, as a 2017 layout: 4,000 ft along, 2,000 ft across.
BOARDS = np.array([(x, y, 0.0) for x in (-2000.0, -1000.0, 0.0, 1000.0, 2000.0)
                   for y in (-1000.0, -500.0, -150.0, 150.0, 500.0, 1000.0)])


def _two_legs(first_s=40.0, second_s=20.0, height=400.0, first_end_ft=-6500.0, roll=None):
    """A level run at 80 kt with two steady legs, the first ending at ``first_end_ft``, parted
    by a 5 s turn at 20 deg of roll; the second starts 675 ft on."""
    n = int((first_s + 5.0 + second_s) * RATE)
    time = np.arange(n) / RATE
    speed = 80.0 * KNOT_FT_S
    x = first_end_ft + speed * (time - first_s)
    bank = np.where((time >= first_s) & (time < first_s + 5.0), 20.0, 0.0)
    zero = np.zeros(n)
    return dict(time=time, x=x, y=zero.copy(), z=np.full(n, height), vx=np.full(n, speed), vy=zero.copy(),
                vz_up=zero.copy(), fpa_deg=zero.copy(), ground_speed_knots=np.full(n, 80.0),
                heading=np.full(n, 270.0), roll=bank if roll is None else np.full(n, roll))


def _share(track):
    return lambda start, stop: na.window_undersampled_share(track, start, stop, BOARDS)


# --- which stretch is depropagated ----------------------------------------------------

def test_a_long_run_in_far_out_gives_way_to_the_stretch_over_the_array():
    track = _two_legs(second_s=40.0 - 1.0)
    share = _share(track)
    longest = na.steady_window(track)
    assert track['time'][longest[1] - 1] < 41.0 and share(*longest) > 0.9     # the run-in, heard ahead only
    start, stop = na.steady_window(track, undersampled=share)
    assert track['time'][start] >= 45.0 - 1.0 / RATE and share(start, stop) == 0.0


def test_the_longest_stretch_stays_when_the_array_hears_it_all_round():
    """A shorter stretch nearer the origin is not preferred for being nearer."""
    track = _two_legs(first_s=60.0, second_s=30.0, first_end_ft=1500.0)
    assert na.steady_window(track, undersampled=_share(track)) == na.steady_window(track)


def test_with_no_stretch_over_the_array_the_best_heard_one_is_taken():
    track = _two_legs(first_s=40.0, second_s=20.0, first_end_ft=-9000.0)
    share = {True: 0.9, False: 0.6}
    start, _ = na.steady_window(track, undersampled=lambda a, b: share[track['time'][a] < 1.0])
    assert track['time'][start] > 40.0
    # A stretch too short to use is never judged, however well it is heard.
    start, _ = na.steady_window(track, min_duration_s=30.0, undersampled=lambda a, b: share[track['time'][a] < 1.0])
    assert track['time'][start] < 1.0


def test_a_tolerance_reaches_the_window_search_and_an_unknown_one_is_refused():
    track = _two_legs()
    start, stop, reference = na.find_steady_window(track, tolerances=dict(roll_tolerance_deg=25.0))
    assert (start, stop, reference) == (0, track['time'].size, 'near half')
    with pytest.raises(ValueError, match='unknown steady tolerances bank'):
        na.find_steady_window(track, tolerances=dict(bank=3.0))


def test_the_dry_check_takes_the_same_stretch_and_says_what_it_leaves_out(monkeypatch):
    track = _two_legs(second_s=39.0)

    class Dataset2017:
        def __init__(self, *args, **kwargs):
            self.reference = [dict(combined='1', test_cond='L1', layout='A', bank_ang='0', accel_rate='0')]
            self.by_run = {'1': self.reference[0]}

        def track_path(self, run):
            return __file__

        def load_track(self, run):
            return track
    monkeypatch.setattr(na, 'NoiseAbatementTest', Dataset2017)
    monkeypatch.setattr(na, '_usable_mics', lambda test, run, gate_ambient: [1])
    monkeypatch.setattr(na, 'ground_microphone_positions', lambda test, run, numbers=None: (BOARDS, None))
    record, = na.check_tracks('any')
    assert record['window_s'].startswith('45.0') and record['status'] == 'ok'
    assert record['undersampled_share'] == 0.0
    monkeypatch.setattr(na, 'ground_microphone_positions', lambda test, run, numbers=None: (BOARDS + [9000.0, 0.0, 0.0], None))
    record, = na.check_tracks('any')
    assert record['status'] == 'refused' and 'more than 30 deg from any sample' in record['reasons']


def test_a_stretch_is_judged_by_the_boards_the_sphere_is_built_from(monkeypatch, tmp_path):
    """Board 4 of the archive has no ambient recording: ambient gating leaves it out."""
    from test_noise_abatement_2017 import _archive
    _archive(tmp_path)
    test = na.NoiseAbatementTest('AS350B3', root=str(tmp_path))
    asked = []
    monkeypatch.setattr(na, 'ground_microphone_positions',
                        lambda test, run, numbers=None: asked.append(numbers) or (BOARDS, None))
    na.run_undersampling(test, '289108', _two_legs())
    na.run_undersampling(test, '289108', _two_legs(), gate_ambient=False)
    assert asked[1] - asked[0] == {4} and asked[0]


# --- what is refused ------------------------------------------------------------------

def test_a_roll_no_steady_pass_has_is_refused():
    calm, banked = _two_legs(roll=14.0), _two_legs(roll=-16.0)
    assert not na.check_track(calm, 0, 500).refused
    check = na.check_track(banked, 0, 500)
    assert check.refused and 'roll reaches 16 deg' in check.refusals[0]
    assert not na.check_track(banked, 0, 500, max_roll_deg=None).refused
    assert not na.check_track(banked, 0, 500, motion_flags=False).refused       # a hover


class _Card:
    """Runs of one descent card, each flown to a height of its own over the origin."""

    def __init__(self, heights, fpa='-6'):
        self.heights = heights
        self.by_run = {run: dict(test_cond='D14', fpa=fpa, layout='A') for run in heights}

    def runs(self):
        return list(self.by_run)

    def load_track(self, run):
        x = np.arange(-6000.0, 1000.0, 50.0)
        return dict(x=x, z=self.heights[run] - 0.105 * x, vx=np.full(x.size, 130.0), vy=np.zeros(x.size))


@pytest.mark.parametrize('height,refused,flagged', [
    (60.0, False, False), (190.0, False, True), (600.0, True, False), (-300.0, True, False)])
def test_a_descent_far_from_its_siblings_height_is_refused(height, refused, flagged):
    test = _Card({'1': height, '2': 40.0, '3': 60.0, '4': 75.0, '5': 55.0})
    departure, n = na.sibling_height_departure(test, '1', test.load_track('1'))
    assert n == 4 and departure == pytest.approx(height - 57.5)
    track = _two_legs()
    check = na.check_track(track, 0, 500, sibling_heights=(departure, n))
    assert check.refused is refused
    assert bool([flag for flag in check.flags if 'other passes' in flag]) is flagged


def test_a_level_pass_or_a_card_with_few_runs_has_no_siblings():
    level = _Card({str(i): 100.0 * i for i in range(6)}, fpa='0')
    assert na.sibling_height_departure(level, '1', level.load_track('1')) is None
    few = _Card({'1': 60.0, '2': 40.0, '3': 900.0})
    assert na.sibling_height_departure(few, '1', few.load_track('1')) is None


def test_the_build_refuses_a_sphere_heard_from_too_few_directions(tmp_path):
    from test_track_check import _archive_with_track
    _archive_with_track(tmp_path, 12.0)
    options = dict(root=str(tmp_path), prefetch=False, board_correction='flat')
    records, failures = na.build_all('AS350B3', str(tmp_path / 'a'), **options)
    assert records == [] and 'more than 30 deg from any' in failures[0]['error']
    records, failures = na.build_all('AS350B3', str(tmp_path / 'b'), max_undersampled_share=None, **options)
    assert failures == [] and records[0]['undersampled_share'] > 0.25


# --- how far a level was carried ------------------------------------------------------

def test_the_distance_to_the_nearest_sample_is_the_angle_on_the_sphere():
    distance = gridding.nearest_sample_distance_deg([0.0, 0.0, 90.0, 60.0], [90.0, 359.0, 0.0, 180.0],
                                                    [0.0, np.nan], [1.0, 90.0])
    np.testing.assert_allclose(distance, [89.0, 2.0, 90.0, 120.0 - 0.0076], atol=0.01)
    assert np.all(gridding.nearest_sample_distance_deg([[0.0, 9.0]], [[0.0, 9.0]], [], []) == 180.0)


def _flyover():
    return fa.depropagate_hemisphere(
        **tone_flyover((-300.0, 0.0, 300.0, 600.0), seed=4), speed_of_sound=1135.0, r_ref=100.0,
        freq_range=(50.0, 1500.0), window_time=0.25, window_overlap=0.5, point_stride=2, azi_step=10.0,
        elv_step=10.0, rmax=25.0, third_octave=True, third_octave_fmin=100.0, return_scattered=True)


def test_a_sphere_file_says_how_far_each_band_was_carried():
    out = _flyover()
    scattered = out['scattered']
    scattered['third_octave']['bands_db'][-1, scattered['elv_deg'] > 30.0] = np.nan      # gated from below
    distance, unit = ss.sample_distance_variable(out)['SAMPLE_DISTANCE']
    assert unit == 'DEGREE' and distance.shape == (19, 37, out['third_octave']['band_centers_hz'].size)
    below = (9, 18)                                      # phi 0, theta 90
    assert distance[below][0] < 10.0 and distance[below][-1] > 55.0
    # A flight-path file's cell is the level direction it is pitched to.
    pitched = ss.sample_distance_variable(out, [0.0], [90.0], pitch_deg=8.0)['SAMPLE_DISTANCE'][0][0, 0]
    level = ss.sample_distance_variable(out, [0.0], [82.0, 98.0])['SAMPLE_DISTANCE'][0][0]
    assert any(np.allclose(pitched, row) for row in level)


def _with_distance(path, distance):
    with Dataset(str(path), 'a') as sphere:
        shape = sphere['AMPLITUDE'].shape
        sphere.createVariable('SAMPLE_DISTANCE', 'f4', ('PHI', 'THETA', 'FREQUENCY'))[:] = np.broadcast_to(distance, shape)


def test_the_database_counts_only_cells_near_a_sample(tmp_path):
    import glob
    write_sphere_directory(tmp_path, [(minimal_hemisphere(), 60.0, 0.0)])
    path, = glob.glob(str(tmp_path / '*.nc'))
    options = dict(load_factors=None, atmosphere=fa.Atmosphere(temperature=293.15, pressure=101.325,
                                                              relative_humidity=20.0))

    def build(name, **more):
        fa.build_empirical_database(str(tmp_path), str(tmp_path / name), **options, **more)
        with Dataset(str(tmp_path / name)) as nod:
            groups = {name: (np.array(group['coverage'][:]), np.array(group['dBA'][:]))
                      for name, group in nod.groups.items() if 'coverage' in group.variables}
        return groups
    plain = build('plain.nod')
    with Dataset(path) as sphere:
        theta = np.array(sphere['THETA'][:])
        phi = np.array(sphere['PHI'][:])
    far = np.where(theta < 60.0, 25.0, 5.0)[None, :, None]
    _with_distance(path, far)
    near = build('near.nod')
    for name, (coverage, level) in near.items():
        np.testing.assert_array_equal(level, plain[name][1])                     # no level moves
        assert 0 < coverage.sum() < plain[name][0].sum()
    first = near['sphere0'][0]
    assert first.shape[1] == theta.size and phi.size < first.shape[0]
    assert first[:, theta < 60.0].sum() == 0
    np.testing.assert_array_equal(first[:, theta >= 60.0], plain['sphere0'][0][:, theta >= 60.0])
    np.testing.assert_array_equal(build('all.nod', coverage_reach_deg=None)['sphere0'][0], plain['sphere0'][0])
    np.testing.assert_array_equal(build('wide.nod', coverage_reach_deg=30.0)['sphere0'][0], plain['sphere0'][0])


def test_a_merged_cell_is_measured_where_any_repeat_heard_it(tmp_path):
    paths = []
    for name, near in (('a', 0), ('b', -1)):
        write_sphere_directory(tmp_path / name, [(minimal_hemisphere(), 60.0, 0.0)])
        path, = (tmp_path / name).glob('*.nc')
        with Dataset(str(path)) as sphere:
            distance = np.full(sphere['AMPLITUDE'].shape, 90.0)
        distance[near] = 0.0
        _with_distance(path, distance)
        paths.append(str(path))
    measured = database._extract_condition_SPL(tuple(paths), None, 1000, fa.Atmosphere(
        temperature=293.15, pressure=101.325, relative_humidity=20.0), 'center')[-1]
    assert measured[0].any() and measured[-1].any() and not measured[1:-1].any()


# --- samples that are not sound -------------------------------------------------------

def _line(n=60, bands=20):
    """One microphone's samples: a spectrum whose directivity falls 25 dB along the line."""
    return (90.0 - np.arange(bands))[:, None] - np.linspace(0.0, 25.0, n)[None, :]


def test_a_step_on_a_channel_is_flagged_and_a_directivity_is_not():
    line = _line()
    assert not gridding.transient_samples(line).any()
    line[:, 30:33] += 18.0
    np.testing.assert_array_equal(np.flatnonzero(gridding.transient_samples(line)), [30, 31, 32])
    assert not gridding.transient_samples(line, rise_db=20.0).any()
    # The windows that hold part of the knock go with it; the same rise alone does not.
    line[:, [29, 33]] += 7.0
    line[:, 50] += 7.0
    np.testing.assert_array_equal(np.flatnonzero(gridding.transient_samples(line)), [29, 30, 31, 32, 33])


def test_a_tone_or_an_ambient_gate_is_no_transient():
    line = _line()
    line[3, 30] += 30.0                                  # one band
    line[8:, :25] = np.nan                               # the gate took the high bands of a stretch
    line[:, 40] = np.nan
    assert not gridding.transient_samples(line).any()


def test_transient_samples_are_left_out_before_the_gridding():
    flight = tone_flyover((-300.0, 0.0, 300.0, 600.0), seed=4)
    options = dict(speed_of_sound=1135.0, r_ref=100.0, freq_range=(50.0, 1500.0), window_time=0.25,
                   window_overlap=0.5, point_stride=2, azi_step=10.0, elv_step=10.0, rmax=25.0, third_octave=True,
                   third_octave_fmin=100.0, narrowband=True, narrowband_stride=20, return_scattered=True)
    clean = fa.depropagate_hemisphere(**flight, **options, transient_rise_db=10.0)
    assert clean['metadata']['transient_samples'] == 0
    plain = fa.depropagate_hemisphere(**flight, **options)
    np.testing.assert_array_equal(clean['third_octave']['bands_db'], plain['third_octave']['bands_db'])
    pressure = [np.array(p, dtype=float) for p in flight['pressure']]
    middle = pressure[0].size // 2
    rng = np.random.default_rng(1)
    pressure[0][middle:middle + 200] += 200.0 * np.max(np.abs(pressure[0])) * rng.standard_normal(200)
    knocked = dict(flight, pressure=pressure)
    loud = fa.depropagate_hemisphere(**knocked, **options)
    kept = fa.depropagate_hemisphere(**knocked, **options, transient_rise_db=10.0)
    assert kept['metadata']['transient_samples'] > 0
    n = loud['scattered']['azi_deg'].size - kept['metadata']['transient_samples']
    assert kept['scattered']['azi_deg'].size == n == kept['scattered']['third_octave']['bands_db'].shape[1]
    assert np.nanmax(loud['spl_a_db']) > np.nanmax(plain['spl_a_db']) + 10.0
    assert np.nanmax(kept['spl_a_db']) < np.nanmax(plain['spl_a_db']) + 1.0
    with pytest.raises(ValueError, match='transient_rise_db needs third_octave'):
        fa.depropagate_hemisphere(**flight, speed_of_sound=1135.0, r_ref=100.0, freq_range=(50.0, 1500.0),
                                  transient_rise_db=10.0)


def test_isolated_cells_counts_a_lone_loud_cell():
    out = _flyover()
    before = ss.isolated_cells(out)
    e = int(np.argmin(np.abs(np.ravel(out['elv_grid_deg']) - 60.0)))
    a = int(np.argmin(np.abs(np.ravel(out['azi_grid_deg']) - 90.0)))
    out['third_octave']['bands_db'][:, e, a] += 25.0
    assert ss.isolated_cells(out) > before
