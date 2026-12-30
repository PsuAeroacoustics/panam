"""Filing a sphere by the effective flight path angle, in axes tilted with the force on the rotor.

A window that speeds up, slows down or turns has its rotor working at another flight path
angle than its track's, in a tip-path plane that is not level.  build_sphere's
flight_path_angle_reference='effective' (the default) takes the emission directions in axes
that follow the force and files the sphere at the effective angle, as NICEOPS reads it;
'geometric' is the level sphere at the track's angle, as every sphere before.
"""

import os
import subprocess
import warnings

import numpy as np
import pytest
from netCDF4 import Dataset

from panam import flight_acoustics as fa
from panam import geometry
from panam import noise_abatement_2017 as na
from panam import sphere_io
from panam import sphere_statistics
from panam import synthesis
from panam.gridding import undersampled_share
import sphere_helpers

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


# --- the window -----------------------------------------------------------------------------

def _maneuver(along=0.0, across=0.0, climb_deg=0.0, speed_kt=90.0, duration=10.0, rate=50.0):
    """A loaded track along +x with constant accelerations (ft/s^2) along and to port of it."""
    time = np.arange(int(duration * rate)) / rate
    s = time - time.mean()
    speed = speed_kt * fa.KNOT_MPS / 0.3048
    vx, vy = speed + along * s, across * s
    vz = np.full(time.size, speed * np.tan(np.radians(climb_deg)))
    x, y, z = (np.cumsum(v) / rate for v in (vx, vy, vz))
    return dict(time=time, x=x - x.mean(), y=y - y.mean(), z=500.0 + z - z.mean(), vx=vx, vy=vy, vz_up=vz,
                fpa_deg=np.degrees(np.arctan2(vz, np.hypot(vx, vy))), ground_speed_knots=np.hypot(vx, vy) / speed * speed_kt,
                heading=np.full(time.size, 270.0), roll=np.zeros(time.size))


def test_speeding_up_raises_the_effective_angle_and_slowing_down_lowers_it():
    for along in (1.3, -1.3):
        track = _maneuver(along, climb_deg=-6.0)
        force = na.window_force(track, 0, track['time'].size)
        np.testing.assert_allclose(force, [along, 0.0, G], atol=1e-9)
        expected = np.degrees(np.arcsin(np.dot([np.cos(np.radians(-6.0)), 0.0, np.sin(np.radians(-6.0))],
                                               force / np.linalg.norm(force))))
        effective = na.effective_path_angle(track, 0, track['time'].size)
        assert effective == pytest.approx(expected, abs=1e-9)
        assert np.sign(effective + 6.0) == np.sign(along)


def test_the_undersampled_share_is_judged_in_the_same_axes():
    """The share of the window comes from the directions as the sphere files them."""
    track = _maneuver(1.0, across=6.0)
    mics = np.column_stack((np.zeros(5), np.linspace(-300.0, 300.0, 5), np.zeros(5)))
    window = (0, track['time'].size)
    source = np.column_stack([track[k][::10] for k in ('x', 'y', 'z')])
    velocity = np.column_stack([track[k][::10] for k in ('vx', 'vy', 'vz_up')])
    azimuth, elevation, distance, _, _ = geometry.hemigen(track['time'][::10], source, velocity, mics, 1100.0)
    kept = (distance <= 2000.0) & (elevation >= 2.0)
    tilted = geometry.tilt_directions(azimuth, elevation, na.window_force(track, *window), velocity)
    share = na.window_undersampled_share(track, *window, mics)
    assert share == undersampled_share(tilted[1][kept], tilted[0][kept])
    level = na.window_undersampled_share(track, *window, mics, flight_path_angle_reference='geometric')
    assert level == undersampled_share(elevation[kept], azimuth[kept])
    assert share != level


# --- the sphere build -------------------------------------------------------------------------

def _archive(root, along=1.3, across=0.0):
    """The synthetic archive, its pass accelerating by ``along`` and ``across`` (to port), ft/s^2."""
    from test_noise_abatement_2017 import _archive as archive, _write_csv
    archive(root)
    base = root / 'AS350B3'
    s = np.arange(500) / 50.0 - 5.0
    vx, vy = 150.0 + along * s, across * s
    _write_csv(base / 'AS350B3_AC_Data' / '289108AC.csv',
               ['utcsec', 'x', 'y', 'z', 'vx', 'vy', 'vz', 'VGk', 'roll', 'heading'],
               [[105.0 + s[i], 150.0 * s[i] + 0.5 * along * s[i] ** 2, 0.5 * across * s[i] ** 2, 300.0, vx[i], vy[i], 0.0,
                 np.hypot(vx[i], vy[i]) * 0.3048 / fa.KNOT_MPS, 0.0, 90.0] for i in range(500)])
    return na.NoiseAbatementTest('AS350B3', root=str(root))


def _build(test, path, reference=None, **options):
    return na.build_sphere(test, '289108', str(path), board_correction='flat', flight_path_angle_reference=reference,
                           samples_path=str(path) + '.npz', **options)


@pytest.fixture(scope='module')
def builds(tmp_path_factory):
    root = tmp_path_factory.mktemp('accelerating')
    test = _archive(root)
    records = {name: _build(test, root / (name + '.nc'), name, **options)
               for name, options in (('effective', dict(norah2_directory=str(root / 'hem_effective'))),
                                     ('geometric', dict(norah2_directory=str(root / 'hem_geometric'))))}
    return test, root, records


def test_a_sphere_carries_both_angles_and_says_which_files_it(builds):
    _, root, records = builds
    expected = np.degrees(np.arctan(1.3 / G))
    record = records['effective']
    assert record['flight_path_angle_reference'] == 'effective'
    assert record['effective_path_angle_deg'] == pytest.approx(expected, abs=1e-6)
    assert record['flight_path_angle_deg'] == pytest.approx(0.0, abs=1e-9)
    path = record['output']
    assert sphere_io.read_path_angle_reference(path) == 'effective'
    assert sphere_io.read_filed_path_angle(path) == record['effective_path_angle_deg']
    assert float(np.ravel(fa.load_nc_sphere(path)[6])[0]) == pytest.approx(0.0, abs=1e-6)
    # Everything AAM reads comes first, in its order.
    with Dataset(path) as handle:
        names = list(handle.variables)
    assert tuple(names[:len(sphere_io.AAM_VARIABLE_ORDER)]) == sphere_io.AAM_VARIABLE_ORDER
    assert 'its sphere is filed at an effective' in record['track_flags']


def test_the_samples_are_filed_in_the_tilted_axes(builds):
    test, root, _ = builds
    effective, geometric = (np.load(str(root / (name + '.nc.npz'))) for name in ('effective', 'geometric'))
    np.testing.assert_array_equal(effective['bands_db'], geometric['bands_db'])
    tilt = np.degrees(np.arctan(1.3 / G))
    # Straight below in the level axes, the tilt's angle ahead of below in the tilted ones.
    lowest = np.argmax(geometric['elevation_deg'])
    assert geometric['elevation_deg'][lowest] > 89.0
    moved = _angle_between(effective['azimuth_deg'][lowest], effective['elevation_deg'][lowest],
                           geometric['azimuth_deg'][lowest], geometric['elevation_deg'][lowest])
    assert float(moved) == pytest.approx(tilt, abs=0.05)
    assert abs(effective['azimuth_deg'][lowest] - 180.0) < 30.0


def test_a_geometric_build_is_the_one_before(builds, monkeypatch, tmp_path):
    """No normal goes to the depropagation, the file says nothing new and the settings are those
    of a build before the option, so --skip-unchanged keeps its spheres."""
    test, _, records = builds
    path = records['geometric']['output']
    with Dataset(path) as handle:
        assert 'flight_path_angle_reference' not in handle.ncattrs()
        assert 'EFFECTIVE_FLIGHT_PATH_ANGLE' not in handle.variables
        assert 'flight_path_angle_reference' not in handle.getncattr('panam_settings')
    assert sphere_io.read_path_angle_reference(path) == 'geometric'
    assert records['geometric']['settings_sha256'] != records['effective']['settings_sha256']
    seen = []

    def capture(**kwargs):
        seen.append(kwargs['track_normal'])
        raise RuntimeError('captured')
    monkeypatch.setattr(na.fa, 'depropagate_hemisphere', capture)
    for options in (dict(reference='geometric'), dict(sphere_frame='flight_path'), dict(nose_from_heading=True),
                    dict()):
        with pytest.raises((RuntimeError, ValueError), match='captured|true_heading'):
            _build(test, tmp_path / 'x.nc', **options)
    assert seen[:2] == [None, None]
    np.testing.assert_allclose(seen[-1], [1.3, 0.0, G], atol=1e-6)


def test_the_norah2_file_is_level_whatever_the_sphere_is_filed_by(builds):
    _, _, records = builds
    effective, geometric = (open(records[name]['norah2_output']).read() for name in ('effective', 'geometric'))
    assert effective == geometric


def test_an_effective_sphere_is_level_framed_only(builds, tmp_path):
    test = builds[0]
    for options, message in ((dict(reference='effective', sphere_frame='flight_path'), "AAM's flight_path"),
                             (dict(reference='airspeed'), 'must be one of')):
        with pytest.raises(ValueError, match=message):
            _build(test, tmp_path / 'x.nc', **options)
    hemisphere = sphere_helpers.minimal_hemisphere()
    common = dict(mode='third_octave', radius_ft=100.0, flight_path_angle_reference='effective')
    with pytest.raises(ValueError, match='needs a finite'):
        fa.write_aam_hemisphere_netcdf(str(tmp_path / 'x.nc'), hemisphere, sphere_frame='level', **common)
    with pytest.raises(ValueError, match="'level' sphere_frame"):
        fa.write_aam_hemisphere_netcdf(str(tmp_path / 'x.nc'), hemisphere, effective_flight_path_angle_deg=1.0, **common)


def test_the_level_frame_s_tools_refuse_a_tilted_sphere(builds, tmp_path):
    from tools import aam_sphere_set
    from tools.sphere_to_norah2 import sphere_to_norah2
    _, _, records = builds
    path = records['effective']['output']
    with pytest.raises(ValueError, match='filed at its effective flight path angle'):
        sphere_to_norah2(path, str(tmp_path / 'x.hem'), measurement_atmosphere=fa.Atmosphere())
    for name, rules in (('effective', {'tilted'}), ('geometric', set())):
        folder = tmp_path / name
        folder.mkdir()
        (folder / 'RO-44001.nc').write_bytes(open(records[name]['output'], 'rb').read())
        findings = aam_sphere_set.check_set(aam_sphere_set.read_set([folder]))
        assert {f.rule for f in findings if f.severity == 'error'} == rules


# --- the database ---------------------------------------------------------------------------------

def _folder(directory, spheres):
    """Uniform spheres of (kt, geometric deg, effective deg or None, dB) beside a vehicle.cfg."""
    directory.mkdir()
    (directory / 'vehicle.cfg').write_text(sphere_helpers.VEHICLE_CFG)
    for i, (speed, angle, effective, level) in enumerate(spheres):
        hemisphere = sphere_helpers.minimal_hemisphere()
        hemisphere['third_octave']['bands_db'] += level
        filed = {} if effective is None else dict(effective_flight_path_angle_deg=effective,
                                                  flight_path_angle_reference='effective')
        fa.write_aam_hemisphere_netcdf(str(directory / f'X{101 + i}.nc'), hemisphere, mode='third_octave',
                                       radius_ft=100.0, speed_knots=speed, flight_path_angle_deg=angle, title='t',
                                       sphere_frame='level', azimuth_reference='track', **filed)
    return directory


def _database(directory, path, **options):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        fa.build_empirical_database(str(directory), str(path), load_factors=None, **options)
    with Dataset(str(path)) as handle:
        return (handle.flight_path_angle_reference,
                {(str(g.source_sphere), str(g.condition_origin), round(float(g['flight_path_angle'][0]), 6))
                 for g in handle.groups.values()})


def test_the_database_files_at_the_effective_angle(tmp_path):
    """The condition, the hover source and the level conditions repeated at the extended angles all
    go by the filed angle: X101 is level by its track and 4 deg by its force, X102 the reverse."""
    spheres = [(40.0, 0.5, 4.0, 0.0), (60.0, -4.0, 0.25, 3.0), (90.0, -6.0, -6.0, 6.0)]
    reference, groups = _database(_folder(tmp_path / 'e', spheres), tmp_path / 'e.nod',
                                  extended_flight_path_angles=[-20.0, 20.0])
    assert reference == 'effective'
    assert {g for g in groups if g[1] == 'measured'} == {
        ('X101.nc', 'measured', 4.0), ('X102.nc', 'measured', 0.25), ('X103.nc', 'measured', -6.0)}
    assert {g[0] for g in groups if g[1] != 'measured'} == {'X102.nc'}
    reference, groups = _database(_folder(tmp_path / 'g', [(s, a, None, d) for s, a, _, d in spheres]), tmp_path / 'g.nod',
                                  extended_flight_path_angles=[-20.0, 20.0])
    assert reference == 'geometric' and ('X101.nc', 'measured', 0.5) in groups
    assert {g[0] for g in groups if g[1] != 'measured'} == {'X101.nc'}


def test_repeats_are_repeats_at_the_filed_angle(tmp_path):
    same_track = [(60.0, -3.0, -3.0, 0.0), (60.0, -3.0, -1.0, 3.0)]
    _, groups = _database(_folder(tmp_path / 'a', same_track), tmp_path / 'a.nod')
    assert {g[2] for g in groups if g[1] == 'measured'} == {-3.0, -1.0}
    same_filed = _folder(tmp_path / 'b', [(60.0, -3.0, -1.0, 0.0), (60.0, -1.5, -1.0, 3.0)])
    with pytest.raises(ValueError, match='same flight condition'):
        _database(same_filed, tmp_path / 'b.nod')
    _, groups = _database(same_filed, tmp_path / 'b.nod', merge_repeats=True)
    assert {g for g in groups if g[1] == 'measured'} == {('X101.nc\nX102.nc', 'measured', -1.0)}
    paths = [str(same_filed / name) for name in ('X101.nc', 'X102.nc')]
    average = sphere_statistics.average_spheres(paths)
    sphere_statistics.write_averaged_sphere(str(tmp_path / 'mean.nc'), average)
    assert sphere_io.read_filed_path_angle(str(tmp_path / 'mean.nc')) == -1.0
    assert float(fa.load_nc_sphere(str(tmp_path / 'mean.nc'))[6]) == -2.25
    with pytest.raises(ValueError, match='flight_path_angle_reference differs'):
        sphere_statistics.average_spheres([paths[0], str(_folder(tmp_path / 'c', [(60.0, -1.0, None, 0.0)]) / 'X101.nc')])


def test_a_mix_of_references_is_refused_but_a_hover_has_neither(tmp_path):
    with pytest.raises(ValueError, match='flight_path_angle_reference differs between the sources'):
        _database(_folder(tmp_path / 'mixed', [(60.0, 0.0, 1.0, 0.0), (80.0, -3.0, None, 0.0)]), tmp_path / 'm.nod')
    assert not (tmp_path / 'm.nod').exists()
    reference, _ = _database(_folder(tmp_path / 'hover', [(0.0, 0.0, None, 0.0), (80.0, -3.0, -2.0, 0.0)]),
                             tmp_path / 'h.nod')
    assert reference == 'effective'
    with pytest.raises(ValueError, match="make a 'level' database"):
        _database(tmp_path / 'hover', tmp_path / 'f.nod', database_frame='flight_path')


# --- NICEOPS ------------------------------------------------------------------------------------------

NICEOPS, NICEOPS_SKIP = sphere_helpers.niceops()


@pytest.mark.skipif(NICEOPS is None, reason=NICEOPS_SKIP)
@pytest.mark.parametrize('along, across, climb', [(1.2, 0.0, 0.0), (-1.2, 0.0, -6.0), (0.5, 5.0, 4.0)])
def test_niceops_states_agree_on_the_effective_angle(tmp_path, along, across, climb):
    """The window's angle, axes and all, is what NICEOPS gives the same track: the mean of its
    states' effective angle (fpa_e) and its states' normal."""
    track = _maneuver(along, across, climb)
    window = slice(0, track['time'].size)
    header = ('utcsec,time,lat,lon,alt,x,y,z,heading,pitch,roll,vx,vxk,vy,vyk,vz,vzk,V,VG,Vk,VGk,ax,ay,az,'
              'Uatt,Upos,Uvel')
    rows = []
    for i in range(0, track['time'].size, 5):
        t, x, y, z, vx, vy, vz = (track[k][i] for k in ('time', 'x', 'y', 'z', 'vx', 'vy', 'vz_up'))
        rows.append([t, t, np.nan, np.nan, np.nan, x, y, z, 90.0, 0.0, 0.0, vx, 0.0, vy, 0.0, vz, 0.0, vx, vx, 0.0, 0.0,
                     along, across, 0.0, 0.0, 0.0, 0.0])
    (tmp_path / 'track.csv').write_text(header + '\n' + ''.join(','.join('{:.9f}'.format(v) for v in row) + '\n'
                                                               for row in rows))
    _database(_folder(tmp_path / 's', [(60.0, 0.0, 0.0, 0.0), (90.0, -6.0, -6.0, 0.0)]), tmp_path / 'd.nod')
    result = subprocess.run([NICEOPS, '-d', str(tmp_path / 'd.nod'), '-t', str(tmp_path / 'track.csv'), '-o',
                             str(tmp_path / 'out.csv'), '-S', str(tmp_path / 'state.csv'), '--speed_reference', 'ground',
                             '--no-ground_effect', '--humidity', '70', '-l', 'run.log'],
                            cwd=tmp_path, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, (tmp_path / 'run.log').read_text()[-2000:] + result.stderr
    states = np.genfromtxt(str(tmp_path / 'state.csv'), delimiter=',', names=True)
    # In a turn the mean of the states' angles is 0.04 deg from the angle of the mean velocity.
    assert np.mean(states['fpa_e']) == pytest.approx(na.effective_path_angle(track, 0, window.stop), abs=0.05)
    assert np.mean(states['fpa']) == pytest.approx(np.mean(track['fpa_deg']), abs=0.02)
    force = na.window_force(track, 0, window.stop)
    np.testing.assert_allclose([np.mean(states[k]) for k in ('nx', 'ny', 'nz')], force / np.linalg.norm(force), atol=1e-4)


def test_the_command_line_takes_the_reference(tmp_path, capsys):
    from tools import noise_abatement_2017 as cli
    parser = cli.make_parser()
    for argv, expected in (([], None), (['--flight-path-angle-reference', 'geometric'], 'geometric')):
        options = cli.build_options(parser.parse_args(['AS350B3', str(tmp_path / 'out'), *argv]))
        assert options['flight_path_angle_reference'] == expected
    assert na.resolve_path_angle_reference(None) == 'effective'
    assert na.resolve_path_angle_reference(None, 'flight_path') == 'geometric'
    assert not os.path.exists(tmp_path / 'out')
