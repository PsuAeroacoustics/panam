"""depropagate_hemisphere's ray_model: the straight-ray model reproduces the default,
and a refracted model refiles, respreads and skips samples as it says."""
import os

import numpy as np
import pytest

from panam import refracted_rays as rr
from panam.flight_acoustics import depropagate_hemisphere
from sphere_helpers import executable, tone_flyover

SPEED = 1135.0


def _hemisphere(ray_model=None, **extra):
    return depropagate_hemisphere(**tone_flyover(), speed_of_sound=SPEED, length_units='ft', r_ref=100.0,
                                  freq_range=(50.0, 1500.0), window_time=0.25, window_overlap=0.5,
                                  point_stride=4, azi_step=20.0, elv_step=10.0, rmax=30.0,
                                  third_octave=True, third_octave_fmin=100.0, return_scattered=True,
                                  ray_model=ray_model, **extra)


def _response(im, bands, offset):
    # A response that depends on the arrival elevation, so the offset is exercised.
    elevation = np.degrees(np.arctan2(offset[:, 2], np.hypot(offset[:, 0], offset[:, 1])))
    return np.broadcast_to(3.0 + 0.05 * elevation, (len(bands), offset.shape[0])).copy()


def test_straight_ray_model_reproduces_the_default():
    for extra in ({}, dict(apply_absorption_deprop=True, receiver_response_db=_response, min_elevation_deg=10.0)):
        plain = _hemisphere(**extra)['scattered']
        rayed = _hemisphere(rr.straight_ray_model(SPEED), **extra)['scattered']
        assert np.allclose(plain['elv_deg'], rayed['elv_deg'], rtol=0.0, atol=1e-9)
        assert np.allclose(plain['azi_deg'], rayed['azi_deg'], rtol=0.0, atol=1e-9)
        assert np.allclose(plain['third_octave']['bands_db'], rayed['third_octave']['bands_db'],
                           rtol=0.0, atol=1e-9, equal_nan=True)


def test_a_refracted_model_refiles_respreads_and_skips():
    straight = rr.straight_ray_model(SPEED)

    def bent(source, mics):
        out = straight(source, mics)
        out['depression_deg'] = out['depression_deg'] - 2.0        # launched 2 deg shallower
        out['spreading_range'] = out['spreading_range'] * 2.0      # a ray tube twice as wide: +6 dB
        out['valid'] = out['valid'].copy()
        out['valid'][:, 0] = False                                  # mic 0 in a shadow
        return out

    plain = _hemisphere()['scattered']
    rayed = _hemisphere(bent)['scattered']
    # Mic 0's samples are gone; the rest are filed 2 deg shallower and 6 dB louder.
    n_plain, n_rayed = plain['elv_deg'].size, rayed['elv_deg'].size
    assert n_rayed == pytest.approx(n_plain * 2 / 3, abs=2)
    keep = slice(n_plain - n_rayed, None)                           # mics are appended in order
    assert np.allclose(rayed['elv_deg'], plain['elv_deg'][keep] - 2.0, atol=1e-9)
    gain = rayed['third_octave']['bands_db'] - plain['third_octave']['bands_db'][:, keep]
    finite = np.isfinite(gain)
    assert finite.any()
    assert np.allclose(gain[finite], 20.0 * np.log10(2.0), atol=1e-9)


def test_ray_model_shapes_are_checked():
    def wrong(source, mics):
        out = rr.straight_ray_model(SPEED)(source, mics)
        out['travel_time'] = out['travel_time'][:, :1]
        return out
    with pytest.raises(ValueError, match='travel_time'):
        _hemisphere(wrong)


def test_uniform_wind_model_without_wind_is_the_straight_model():
    flight = tone_flyover()
    source, mics = flight['track_position'], flight['mic_locations']
    want = rr.straight_ray_model(SPEED)(source, mics)
    for wind in ((0.0, 0.0), (0.0, 0.0, 0.0)):
        got = rr.uniform_wind_ray_model(SPEED, wind)(source, mics)
        for key, value in want.items():
            np.testing.assert_array_equal(got[key], value, err_msg=key)
        assert np.allclose(got['emission_direction'], -want['offset'] / want['spreading_range'][..., None],
                           rtol=0.0, atol=1e-15)
        np.testing.assert_array_equal(got['doppler_speed'], SPEED)


def test_uniform_wind_model_downwind_upwind_and_crosswind():
    """A microphone 1000 ft along +x from the source, in a 50 ft/s wind: downwind the sound
    arrives after L / (c + W), upwind after L / (c - W), across after L / sqrt(c^2 - W^2),
    leaving upwind of the line by asin(W / c)."""
    c, w, length = SPEED, 50.0, 1000.0
    source, mic = np.array([[-length, 0.0, 0.0]]), np.zeros((1, 3))
    for wind, tau in (((w, 0.0), length / (c + w)), ((-w, 0.0), length / (c - w)),
                      ((0.0, w), length / np.sqrt(c ** 2 - w ** 2))):
        got = rr.uniform_wind_ray_model(c, wind)(source, mic)
        assert got['travel_time'][0, 0] == pytest.approx(tau, rel=1e-14)
        assert got['spreading_range'][0, 0] == pytest.approx(c * tau, rel=1e-14)
        assert got['path_length'][0, 0] == pytest.approx(c * tau, rel=1e-14)
        assert got['depression_deg'][0, 0] == pytest.approx(0.0, abs=1e-12)
        n = got['emission_direction'][0, 0]
        assert np.linalg.norm(n) == pytest.approx(1.0, rel=1e-14)
        assert got['doppler_speed'][0, 0] == pytest.approx(c + n[:2] @ np.asarray(wind), rel=1e-14)
    assert np.degrees(np.arctan2(n[1], n[0])) == pytest.approx(-np.degrees(np.arcsin(w / c)), rel=1e-12)
    # Straight down 1000 ft through a horizontal wind: launched upwind of the vertical,
    # at depression acos(W / c).
    got = rr.uniform_wind_ray_model(c, (w, 0.0))(np.array([[0.0, 0.0, length]]), mic)
    assert got['travel_time'][0, 0] == pytest.approx(length / np.sqrt(c ** 2 - w ** 2), rel=1e-14)
    assert got['depression_deg'][0, 0] == pytest.approx(np.degrees(np.arccos(w / c)), rel=1e-12)
    assert got['emission_direction'][0, 0, 0] == pytest.approx(-w / c, rel=1e-12)
    np.testing.assert_allclose(got['offset'][0, 0], -c * got['travel_time'][0, 0] * got['emission_direction'][0, 0],
                               rtol=1e-14, atol=1e-12)


def test_uniform_wind_model_refuses_a_wind_it_cannot_carry():
    with pytest.raises(ValueError, match='slower than the speed of sound'):
        rr.uniform_wind_ray_model(SPEED, (SPEED, 0.0))
    with pytest.raises(ValueError, match='Wx, Wy'):
        rr.uniform_wind_ray_model(SPEED, (1.0,))


@pytest.mark.parametrize('flip', [False, True])
def test_a_crosswind_turns_the_filing_azimuth(flip):
    """Each sample's azimuth turns from the straight line's by the horizontal angle from it
    to the wavefront normal the sound left along; the elevation is the normal's."""
    wind = (0.0, 60.0, 0.0)
    model = rr.uniform_wind_ray_model(SPEED, wind)
    plain = _hemisphere(flip_y_for_geometry=flip)['scattered']
    rayed = _hemisphere(model, flip_y_for_geometry=flip)['scattered']
    flight = tone_flyover()
    tidx = np.arange(0, flight['track_time'].size, 4)
    rays = model(flight['track_position'][tidx], flight['mic_locations'])
    toward = flight['mic_locations'][None, :, :] - flight['track_position'][tidx][:, None, :]
    n = rays['emission_direction']
    turn = np.degrees(np.arctan2(n[..., 1], n[..., 0]) - np.arctan2(toward[..., 1], toward[..., 0]))
    turn = turn * (-1.0 if flip else 1.0)
    assert plain['azi_deg'].size == rayed['azi_deg'].size == turn.size     # mics appended in order
    got = (rayed['azi_deg'] - plain['azi_deg'] + 180.0) % 360.0 - 180.0
    want = (turn.T.ravel() + 180.0) % 360.0 - 180.0
    assert np.abs(want).max() > 3.0
    np.testing.assert_allclose(got, want, atol=1e-9)
    np.testing.assert_allclose(rayed['elv_deg'], rays['depression_deg'].T.ravel(), atol=1e-12)


@pytest.mark.parametrize('flip, abeam', [(False, 270.0), (True, 90.0)])
def test_a_tailwind_files_the_abeam_sample_aft(flip, abeam):
    """Track along +x at 250 ft, mic on +y 300 ft to the side, a 60 ft/s tailwind along +x.
    At closest approach the wind is perpendicular to r, so tau = |r| / sqrt(c^2 - W^2) and the
    sound leaves aft of abeam: the normal's horizontal part is (-W, r_y / tau) / c, a turn of
    atan(W |r| / (r_y sqrt(c^2 - W^2))) toward the tail (asin(W / c) for a mic level with the
    source). In UMAPR (180 ahead) aft is 0/360, so the filed azimuth moves from 270 toward 360,
    or from 90 toward 0 with flip_y_for_geometry. The elevation is the normal's depression,
    asin(h sqrt(c^2 - W^2) / (c |r|))."""
    c, w, side, height = SPEED, 60.0, 300.0, 250.0
    flight = tone_flyover()
    nt = 121                                                    # sample 60 is at x = 0, abeam
    flight['track_time'] = np.linspace(0.0, 6.0, nt)
    flight['track_position'] = np.column_stack([800.0 * flight['track_time'] / 6.0 - 400.0,
                                                np.zeros(nt), np.full(nt, height)])
    flight['track_velocity'] = np.tile([800.0 / 6.0, 0.0, 0.0], (nt, 1))

    def scattered(model):
        return depropagate_hemisphere(**flight, speed_of_sound=c, length_units='ft', r_ref=100.0,
                                      freq_range=(50.0, 1500.0), window_time=0.25, window_overlap=0.5,
                                      point_stride=4, azi_step=20.0, elv_step=10.0, rmax=30.0,
                                      return_scattered=True, ray_model=model,
                                      flip_y_for_geometry=flip)['scattered']
    plain = scattered(None)
    rayed = scattered(rr.uniform_wind_ray_model(c, (w, 0.0)))
    per_mic = len(range(0, nt, 4))
    assert plain['azi_deg'].size == rayed['azi_deg'].size == 3 * per_mic
    k = 2 * per_mic + 60 // 4                                   # mic on +y, the abeam sample
    distance = np.hypot(side, height)
    turn = np.degrees(np.arctan(w * distance / (side * np.sqrt(c ** 2 - w ** 2))))
    assert turn == pytest.approx(3.942, abs=1e-3)
    assert plain['azi_deg'][k] == pytest.approx(abeam, abs=1e-9)
    toward_tail = 1.0 if abeam == 270.0 else -1.0
    assert rayed['azi_deg'][k] == pytest.approx(abeam + toward_tail * turn, abs=1e-9)
    depression = np.degrees(np.arcsin(height * np.sqrt(c ** 2 - w ** 2) / (c * distance)))
    assert rayed['elv_deg'][k] == pytest.approx(depression, abs=1e-9)


def test_air_relative_doppler_is_a_separate_opt_in():
    calm = rr.uniform_wind_ray_model(SPEED, (0.0, 0.0))
    windy = rr.uniform_wind_ray_model(SPEED, (100.0, 0.0))
    with pytest.raises(ValueError, match='remove_doppler'):
        _hemisphere(windy, air_relative_doppler=True)
    with pytest.raises(ValueError, match='emission_direction'):
        _hemisphere(rr.straight_ray_model(SPEED), remove_doppler=True, air_relative_doppler=True)
    with pytest.raises(ValueError, match='emission_direction'):
        _hemisphere(remove_doppler=True, air_relative_doppler=True)

    def bands(model, **extra):
        return _hemisphere(model, remove_doppler=True, **extra)['scattered']['third_octave']['bands_db']
    # In still air the moving air's factor is the straight line's.
    np.testing.assert_allclose(bands(calm, air_relative_doppler=True), bands(calm), atol=1e-9)
    # In a wind it is off by default, and changes the bands when asked for.
    np.testing.assert_array_equal(bands(windy), bands(windy, air_relative_doppler=False))
    assert not np.allclose(bands(windy, air_relative_doppler=True), bands(windy), atol=1e-6, equal_nan=True)


RAYS = executable('niceops_ray_geometry')


@pytest.mark.skipif(RAYS is None, reason='niceops_ray_geometry not configured (local_paths: niceops_ray_geometry)')
def test_external_model_in_uniform_air_is_straight(tmp_path):
    atmosphere = tmp_path / 'uniform.csv'
    atmosphere.write_text('z_ft,T_C,RH\n0,15,50\n')
    model = rr.external_ray_model(RAYS, str(atmosphere))
    flight = tone_flyover()
    source, mics = flight['track_position'][::10], flight['mic_locations']
    got, want = model(source, mics), rr.straight_ray_model(340.294 / 0.3048)(source, mics)
    assert got['valid'].all()
    for key in ('depression_deg', 'spreading_range', 'path_length'):
        assert np.allclose(got[key], want[key], rtol=1e-9, atol=1e-9), key
    assert np.allclose(got['offset'], want['offset'], rtol=1e-9, atol=1e-6)
    # Its sound speed is the profile's (15 C), within the reference's rounding.
    assert np.allclose(got['travel_time'], want['travel_time'], rtol=1e-4)


@pytest.mark.skipif(RAYS is None, reason='niceops_ray_geometry not configured (local_paths: niceops_ray_geometry)')
def test_external_model_under_an_inversion_launches_shallower(tmp_path):
    atmosphere = tmp_path / 'inversion.csv'
    atmosphere.write_text('z_ft,T_C,RH\n0,0,50\n150,8,50\n2000,8,50\n')
    model = rr.external_ray_model(RAYS, str(atmosphere))
    # Inside the reach of the rays the 150 ft cap turns back (about 2,800 ft from
    # a 100 ft source); beyond it ray theory has a gap until the bounced rays.
    source = np.array([[-1000.0, 0.0, 100.0], [-1500.0, 0.0, 100.0], [-2500.0, 0.0, 100.0]])
    got = model(source, np.zeros((1, 3)))
    straight = rr.straight_ray_model(SPEED)(source, np.zeros((1, 3)))
    assert got['valid'].all()
    # Bent down by the inversion: it leaves shallower and arrives steeper.
    assert (got['depression_deg'] < straight['depression_deg']).all()
    arrival = np.degrees(np.arctan2(got['offset'][..., 2], np.hypot(got['offset'][..., 0], got['offset'][..., 1])))
    assert (arrival > straight['depression_deg']).all()


def test_rim_range_admits_far_samples_only_at_the_rim():
    # A long, high pass: within the 600 ft cap it never files below ~24 deg; with the
    # rim range the shallow directions come in from further out, and nothing steeper
    # changes.
    flight = tone_flyover()
    flight['track_position'] = flight['track_position'] * np.array([3.0, 1.0, 1.0])
    flight['track_velocity'] = flight['track_velocity'] * 3.0
    common = dict(**flight, speed_of_sound=SPEED, length_units='ft', r_ref=100.0, freq_range=(50.0, 1500.0),
                  window_time=0.25, window_overlap=0.5, point_stride=2, azi_step=20.0, elv_step=10.0,
                  rmax=30.0, third_octave=True, third_octave_fmin=100.0, return_scattered=True,
                  max_range=600.0)
    plain = depropagate_hemisphere(**common)['scattered']
    rim = depropagate_hemisphere(**common, rim_range=(25.0, 1300.0))['scattered']
    assert rim['elv_deg'].size > plain['elv_deg'].size
    # Every extra sample is filed below the rim elevation.
    steep_plain = np.sort(plain['elv_deg'][plain['elv_deg'] >= 25.0])
    steep_rim = np.sort(rim['elv_deg'][rim['elv_deg'] >= 25.0])
    assert np.allclose(steep_plain, steep_rim)
    assert (rim['elv_deg'] < 25.0).sum() > (plain['elv_deg'] < 25.0).sum()


# A stand-in for niceops_ray_geometry: straight lines at FAKE_SPEED, its rows in
# reverse order, the pair with id FAKE_DARK_ID unlit, and exit 1 with FAKE_FAIL set.
FAKE_TRACER = r'''#!{python}
import argparse, csv, math, os, sys
parser = argparse.ArgumentParser()
for option in ('--atmosphere', '--paths', '--frame_bearing', '--refraction', '--ground', '--units', '-j'):
    parser.add_argument(option)
args = parser.parse_args()
if os.environ.get('FAKE_FAIL'):
    sys.stderr.write('fake tracer: profile rejected\n')
    sys.exit(1)
assert os.path.isfile(args.atmosphere)
with open(args.paths) as handle:
    rows = list(csv.DictReader(handle))
print('id,lit,launch_deg,arrival_deg,spreading_db,shadow,boundary,from_fit,bounces,extras,extra_db,'
      'source_height,ground_distance,range,path_length,travel_time')
for row in reversed(rows):
    dx, dy, hs, hr = (float(row[k]) for k in ('dx', 'dy', 'source_height', 'receiver_height'))
    ground = math.hypot(dx, dy)
    r = math.hypot(ground, hs - hr)
    launch = -math.degrees(math.atan2(hs - hr, ground))
    lit = 0 if row['id'] == os.environ.get('FAKE_DARK_ID') else 1
    print(','.join(str(v) for v in (row['id'], lit, repr(launch), repr(launch), 0, 1 - lit, 'inf', 0, 0, 0, '-inf',
                                    repr(hs), repr(ground), repr(r), repr(r), repr(r / {speed!r}))))
'''


def _fake_tracer(directory):
    import sys
    path = directory / 'fake_ray_geometry'
    path.write_text(FAKE_TRACER.format(python=sys.executable, speed=SPEED))
    path.chmod(0o755)
    return path


def test_external_model_parses_a_tracer_and_rebuilds_the_geometry(tmp_path, monkeypatch):
    """The CSV round trip, the id reordering, the scaling to ground_distance,
    the 'point' receiver height and the lit mask, against straight lines."""
    tracer = _fake_tracer(tmp_path)
    atmosphere = tmp_path / 'profile.csv'
    atmosphere.write_text('z_ft,T_C,RH\n0,15,50\n')
    monkeypatch.setenv('FAKE_DARK_ID', '4')                      # source 1, mic 1
    flight = tone_flyover()
    source, mics = flight['track_position'][::30], flight['mic_locations']
    model = rr.external_ray_model(str(tracer), str(atmosphere), receiver='point',
                                  receiver_heights=np.array([5.0, 1.0, 0.0]))
    got, want = model(source, mics), rr.straight_ray_model(SPEED)(source, mics)
    expected_valid = np.ones((source.shape[0], mics.shape[0]), dtype=bool)
    expected_valid[1, 1] = False
    assert np.array_equal(got['valid'], expected_valid)
    for key in ('depression_deg', 'travel_time', 'spreading_range', 'path_length'):
        np.testing.assert_allclose(got[key], want[key], rtol=1e-12, atol=1e-9, err_msg=key)
    np.testing.assert_allclose(got['offset'], want['offset'], rtol=1e-12, atol=1e-9)
    assert model.description == 'niceops_ray_geometry stratified point profile.csv'


def test_a_ray_tube_without_limit_is_held_to_ten_decibels(tmp_path):
    """Where a profile's gradient jumps, a tube's spreading range has no limit."""
    tracer = _fake_tracer(tmp_path)
    script = tracer.read_text()
    # The tracer's range column: twice the path for the nearer source, twenty times for the other.
    tracer.write_text(script.replace("repr(ground), repr(r), repr(r),", "repr(ground), repr(r * (2 if ground < 700 else 20)), repr(r),"))
    assert tracer.read_text() != script
    (tmp_path / 'profile.csv').write_text('z_ft,T_C,RH\n0,15,50\n')
    got = rr.external_ray_model(str(tracer), str(tmp_path / 'profile.csv'))(
        np.array([[-500.0, 0.0, 300.0], [-900.0, 0.0, 300.0]]), np.zeros((1, 3)))
    np.testing.assert_allclose(20.0 * np.log10(got['spreading_range'] / got['path_length'])[:, 0],
                               [20.0 * np.log10(2.0), rr.MAX_DEFOCUSING_DB])
    assert got['valid'].all()


def test_external_model_runs_a_tracer_given_by_relative_path(tmp_path, monkeypatch):
    """The tracer runs in a scratch directory, so a relative path to it must
    not be resolved from there."""
    (tmp_path / 'bin').mkdir()
    _fake_tracer(tmp_path / 'bin')
    (tmp_path / 'profile.csv').write_text('z_ft,T_C,RH\n0,15,50\n')
    monkeypatch.chdir(tmp_path)
    model = rr.external_ray_model(os.path.join('bin', 'fake_ray_geometry'), 'profile.csv')
    got = model(np.array([[-500.0, 0.0, 300.0]]), np.zeros((1, 3)))
    assert got['valid'].all()


def test_external_model_reports_a_failed_tracer(tmp_path, monkeypatch):
    tracer = _fake_tracer(tmp_path)
    atmosphere = tmp_path / 'profile.csv'
    atmosphere.write_text('z_ft,T_C,RH\n0,15,50\n')
    monkeypatch.setenv('FAKE_FAIL', '1')
    model = rr.external_ray_model(str(tracer), str(atmosphere))
    with pytest.raises(RuntimeError, match=r'fake_ray_geometry failed \(1\): fake tracer: profile rejected'):
        model(np.array([[-500.0, 0.0, 300.0]]), np.zeros((1, 3)))
