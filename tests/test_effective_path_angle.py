"""Filing a sphere by the effective flight path angle, in axes tilted with the force on the rotor.

A window that speeds up, slows down or turns has its rotor working at another flight path
angle than its track's, in a tip-path plane that is not level.  build_sphere's
flight_path_angle_reference='effective' (the default) takes the emission directions in axes
that follow the force and files the sphere at the effective angle, as NICEOPS reads it;
'geometric' is the level sphere at the track's angle, as every sphere before.
"""


import numpy as np
import pytest

from panam import flight_acoustics as fa
from panam import geometry
from panam import synthesis

G = 9.80665 / 0.3048                    # ft/s^2


# --- the tilted axes ----------------------------------------------------------------------

def _random_directions(seed=0, times=6, mics=40):
    rng = np.random.default_rng(seed)
    azimuth = rng.uniform(0.0, 360.0, (times, mics))
    elevation = rng.uniform(-80.0, 89.0, (times, mics))
    velocity = np.column_stack((rng.uniform(-200.0, 200.0, (times, 2)), rng.uniform(-40.0, 40.0, times)))
    return azimuth, elevation, velocity


def _angle_between(azimuth, elevation, azimuth2, elevation2):
    return fa.geodist(elevation, azimuth, elevation2, azimuth2)


def _world_direction(azimuth, elevation, course):
    """Unit vectors (Nt, M, 3) in the z-up frame of UMAPR angles about ``course`` (Nt, 2)."""
    azimuth, elevation = np.radians(azimuth), np.radians(elevation)
    ahead, right = -np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth)
    return np.stack((ahead * course[:, :1] + right * course[:, 1:], ahead * course[:, 1:] - right * course[:, :1],
                     -np.sin(elevation)), axis=-1)


def test_a_vertical_normal_gives_the_level_angles_to_round_off():
    azimuth, elevation, velocity = _random_directions()
    nose = np.column_stack((velocity[:, 1], velocity[:, 0], np.zeros(6)))
    for options in (dict(), dict(nose=nose)):
        azimuth2, elevation2 = geometry.tilt_directions(azimuth, elevation, (0.0, 0.0, 3.0), velocity, **options)
        np.testing.assert_allclose(elevation2, elevation, rtol=0.0, atol=1e-11)
        np.testing.assert_allclose((azimuth2 - azimuth + 180.0) % 360.0 - 180.0, 0.0, atol=1e-11)


def test_the_tilted_axes_are_niceops_s():
    """NICEOPS: up along n, the nose along v - (v.n) n, starboard = nose x n; ART theta from
    the nose, phi from below, positive to starboard."""
    azimuth, elevation, velocity = _random_directions(1)
    normal = np.array([[3.0, -8.0, 30.0]]) + np.random.default_rng(2).uniform(-4.0, 4.0, (6, 3))
    course = velocity[:, :2] / np.linalg.norm(velocity[:, :2], axis=1, keepdims=True)
    direction = _world_direction(azimuth, elevation, course)
    up = normal / np.linalg.norm(normal, axis=1, keepdims=True)
    nose = velocity - np.sum(velocity * up, axis=1, keepdims=True) * up
    nose /= np.linalg.norm(nose, axis=1, keepdims=True)
    starboard = np.cross(nose, up)
    theta = np.arccos(np.einsum('tmk,tk->tm', direction, nose))
    phi = np.arctan2(np.einsum('tmk,tk->tm', direction, starboard), -np.einsum('tmk,tk->tm', direction, up))
    expected = np.degrees(geometry.art2umapr(phi, theta))
    got = geometry.tilt_directions(azimuth, elevation, normal, velocity)
    assert np.max(_angle_between(*expected, *got)) < 1e-5


def test_the_sign_of_the_tilt():
    """Flying +x: speeding up leans the disk nose down, so the ground below lies ahead of its
    axis; a turn to starboard (toward -y) banks it, so the ground below lies to starboard."""
    velocity, below = np.array([[150.0, 0.0, 0.0]]), (np.array([[180.0]]), np.array([[90.0]]))
    lean = np.tan(np.radians(10.0)) * G
    for force, azimuth in (((lean, 0.0, G), 180.0), ((-lean, 0.0, G), 0.0), ((0.0, -lean, G), 90.0),
                           ((0.0, lean, G), 270.0)):
        got = geometry.tilt_directions(*below, force, velocity)
        assert got[0][0, 0] == pytest.approx(azimuth, abs=1e-9) and got[1][0, 0] == pytest.approx(80.0, abs=1e-9)
    # The horizon to starboard of a starboard bank is above the disk: a negative elevation.
    assert geometry.tilt_directions([[90.0]], [[0.0]], (0.0, -lean, G), velocity)[1][0, 0] == pytest.approx(-10.0)


def test_a_heading_nose_climbs_with_the_velocity():
    """With a heading, the nose is the heading's direction climbing at the velocity's angle."""
    velocity = np.array([[100.0, 0.0, -20.0]])
    turn = np.radians(25.0)
    nose = np.array([[np.cos(turn), np.sin(turn), 0.0]])
    force = np.array([4.0, 2.0, G])
    along = np.array([[100.0 * np.cos(turn), 100.0 * np.sin(turn), -20.0]])
    azimuth, elevation = np.array([[20.0, 130.0, 260.0]]), np.array([[10.0, 40.0, 75.0]])
    np.testing.assert_allclose(geometry.tilt_directions(azimuth, elevation, force, velocity, nose=nose),
                               geometry.tilt_directions(azimuth, elevation, force, along), atol=1e-9)


def test_tilted_axes_need_a_normal_and_a_direction():
    level = (np.array([[180.0]]), np.array([[45.0]]))
    with pytest.raises(ValueError, match='finite, nonzero normal'):
        geometry.tilt_directions(*level, (0.0, 0.0, 0.0), np.array([[1.0, 0.0, 0.0]]))
    with np.errstate(invalid='ignore', divide='ignore'), pytest.raises(ValueError, match='horizontal velocity'):
        geometry.tilt_directions(*level, (0.0, 0.0, 1.0), np.array([[0.0, 0.0, 1.0]]))


# --- depropagation ------------------------------------------------------------------------

LINE = np.column_stack([np.zeros(9), np.linspace(-800.0, 800.0, 9), np.zeros(9)])


def _directivity_db(azimuth_deg, elevation_deg):
    """8 dB fore to aft, 4 dB side to side: a tilt of the axes shows in both."""
    azimuth, elevation = np.radians(azimuth_deg), np.radians(elevation_deg)
    return -8.0 * np.cos(elevation) * np.cos(azimuth) + 4.0 * np.cos(elevation) * np.sin(azimuth)


def _accelerating_pass(acceleration, duration=8.0, speed=160.0, height=400.0):
    """A pass over LINE at a constant ``acceleration`` (3,) ft/s^2 of a white-noise source whose
    directivity is fixed to the axes tilted with acceleration plus gravity; the arguments of
    depropagate_hemisphere, and the force."""
    rng = np.random.default_rng(3)
    c, half = 1125.0, duration / 2.0
    acceleration, start = np.asarray(acceleration, dtype=float), np.array([speed, 0.0, 0.0])
    force = acceleration + [0.0, 0.0, G]

    def position(t):
        s = (np.asarray(t, dtype=float) - half)[:, None]
        return [0.0, 0.0, height] + start * s + 0.5 * acceleration * s ** 2

    def velocity(t):
        return start + acceleration * (np.asarray(t, dtype=float) - half)[:, None]
    fs = 4000.0
    t = np.arange(0.0, duration + 2.0, 1.0 / fs)
    pressure = []
    for mic in LINE:
        emitted = t.copy()
        for _ in range(30):
            emitted = t - np.linalg.norm(position(emitted) - mic, axis=1) / c
        at, moving = position(emitted), velocity(emitted)
        up = force / np.linalg.norm(force)
        nose = moving - (moving @ up)[:, None] * up
        nose /= np.linalg.norm(nose, axis=1, keepdims=True)
        line = mic - at
        r = np.linalg.norm(line, axis=1)
        ahead, right = np.sum(line * nose, axis=1) / r, np.sum(line * np.cross(nose, up), axis=1) / r
        level = 8.0 * ahead + 4.0 * right
        pressure.append(rng.standard_normal(t.size) * 10.0 ** (level / 20.0) / r)
    track_time = np.linspace(0.0, duration, 400)
    return dict(mic_locations=LINE, pressure=np.array(pressure), time=t, track_time=track_time,
                track_position=position(track_time), track_velocity=velocity(track_time)), force


DEPROPAGATION = dict(speed_of_sound=1125.0, r_ref=100.0, freq_range=(20.0, 1900.0), window_time=0.25, point_stride=2,
                     azi_step=15.0, elv_step=10.0, rmax=12.0, min_elevation_deg=8.0)


@pytest.mark.parametrize('acceleration', [(7.0, 0.0, 0.0), (-7.0, 0.0, 0.0), (0.0, -9.0, 0.0), (0.0, 9.0, 0.0)])
def test_a_directivity_fixed_to_the_tilted_axes_is_recovered_in_them_only(acceleration):
    """The source's 8 dB fore-aft and 4 dB side pattern comes back in the tilted axes, for
    speeding up, slowing down and a turn either way; filed level, it is turned by the 12 to
    16 deg of the tilt."""
    scenario, force = _accelerating_pass(acceleration)
    # 1 Pa rms at 1 ft over 0 to 2000 Hz, of which freq_range keeps 1880 Hz, at 100 ft.
    omnidirectional = 20.0 * np.log10(0.01 / fa.P_REF) + 10.0 * np.log10(1880.0 / 2000.0)
    errors = {}
    for name, normal in (('effective', force), ('geometric', None)):
        sphere = fa.depropagate_hemisphere(**scenario, **DEPROPAGATION, track_normal=normal, return_scattered=True)
        samples = sphere['scattered']
        level = 10.0 * np.log10(samples['oaspl_power'])
        difference = level - omnidirectional - _directivity_db(samples['azi_deg'], samples['elv_deg'])
        errors[name] = np.sqrt(np.mean(difference ** 2))
        assert sphere['metadata']['elevation_from'] == ('horizontal' if normal is None else 'normal')
    print(acceleration, errors)
    assert errors['effective'] < 0.3          # the scatter of a 0.25 s spectrum
    assert errors['geometric'] > 3.0 * errors['effective']


def test_an_upright_normal_gives_the_level_hemisphere():
    scenario, _ = _accelerating_pass((0.0, 0.0, 0.0))
    level, upright = (fa.depropagate_hemisphere(**scenario, **DEPROPAGATION, return_scattered=True, track_normal=normal)
                      for normal in (None, (0.0, 0.0, G)))
    np.testing.assert_allclose(upright['oaspl_db'], level['oaspl_db'], rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(upright['scattered']['elv_deg'], level['scattered']['elv_deg'], atol=1e-11)


def test_the_elevation_limit_stays_level_and_the_flip_takes_the_normal():
    """The limits bound the path to the microphone, so the same samples are kept in either axes;
    a mirrored geometry is filed in mirrored axes."""
    scenario, force = _accelerating_pass((3.0, -9.0, 0.0))
    level, tilted = (fa.depropagate_hemisphere(**scenario, **DEPROPAGATION, return_scattered=True, track_normal=normal)
                     for normal in (None, force))
    np.testing.assert_array_equal(tilted['scattered']['oaspl_power'], level['scattered']['oaspl_power'])
    assert level['scattered']['elv_deg'].min() >= 8.0 > tilted['scattered']['elv_deg'].min()
    flipped = fa.depropagate_hemisphere(**scenario, **DEPROPAGATION, return_scattered=True, track_normal=force,
                                        flip_y_for_geometry=True)
    np.testing.assert_allclose((flipped['scattered']['azi_deg'] + tilted['scattered']['azi_deg']) % 360.0 % 359.999999,
                               0.0, atol=2e-6)
    np.testing.assert_allclose(flipped['scattered']['elv_deg'], tilted['scattered']['elv_deg'], atol=1e-9)
    with pytest.raises(ValueError, match='track_normal must be shape'):
        fa.depropagate_hemisphere(**scenario, **DEPROPAGATION, track_normal=np.ones((3, 3)))


def test_synthesis_reads_a_tilted_hemisphere_in_its_own_axes():
    """The microphones' levels come back from a tilted hemisphere read with the track's normal, held
    out or not; read as if it were level they are off, and without a normal it is refused."""
    scenario, force = _accelerating_pass((7.0, 0.0, 0.0))
    options = dict(DEPROPAGATION, third_octave_fmin=200.0)
    folds = synthesis.leave_mics_out(**scenario, held_out=[[2], [6]], track_normal=force, **options)
    assert abs(folds['overall']['median_db']) < 0.3 and folds['overall']['rms_db'] < 1.6
    sphere = fa.depropagate_hemisphere(**scenario, **options, third_octave=True, track_normal=force)
    with pytest.raises(ValueError, match='give the track a track_normal'):
        synthesis.synthesize_band_histories(sphere, scenario, LINE[:1])
    right, wrong = (synthesis.synthesize_band_histories(sphere, dict(scenario, track_normal=normal), LINE[4:5],
                                                        speed_of_sound=1125.0) for normal in (force, (0.0, 0.0, 1.0)))
    np.testing.assert_allclose(right['path_elevation_deg'], wrong['elevation_deg'], atol=1e-9)
    off = (right['bands_db'] - wrong['bands_db'])[0][:, np.nanargmax(right['path_elevation_deg'][0])]
    # Below, the tilted axes are read 12 deg ahead: 8 sin 12 = 1.7 dB louder.
    assert np.mean(off) == pytest.approx(8.0 * np.sin(np.arctan(7.0 / G)), abs=0.5)
