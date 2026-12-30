"""Emission geometry and angle frames.

:func:`hemigen` gives the direction each emission point is heard in from a
microphone and :func:`dedopplerize` resamples a pressure onto emission time
(``docs/THEORY.md`` sections 3 and 10).  The angle frames: ART/AAM (sphere
files, ``.nod``, NORAH2) has phi 0 below, positive to starboard, and theta 0 at
the nose; UMAPR (hemisphere dicts) has azimuth 180 ahead, 90 starboard, and
elevation positive below the horizon.  :func:`art2umapr` and :func:`norah2umapr`
convert.  ART spheres are filed in one of :data:`SPHERE_FRAMES`, and
:func:`pitch_art_directions` turns directions between them; :func:`tilt_directions`
turns level UMAPR directions into axes whose vertical follows the force on the rotor.
:func:`lambert_ea` and :func:`lambert_lon` place directions on the Lambert
equal-area page, and :func:`geodist` is the great-circle arc between two directions.
:func:`finite_difference_velocity` differentiates a sampled track.
Lengths are in the caller's units, speeds in those units per second.  hemigen and
geodist work in degrees; the frame conversions and the Lambert functions in radians.
"""

import numpy as np


def dedopplerize(time, pressure, speed_of_sound, track_time, position, observers,
                 radius=None, output_sample_rate=None):
    """
    Time domain de-Dopplerization of an acoustic signal
    Args:
        time: observers x time points matrix of observer times
        pressure: observers x time point matrix of acoustic pressures
        speed_of_sound: speed of sound
        track_time: array of source times
        position: track times x 3 matrix of source positions
        observers: observers x 3 matrix of observer positions
        radius: optional virtual observer radius
        output_sample_rate: optional source time sample rate

    Returns: tuple (emission_times, dpres)
    WHERE
    emission_times is an array emission times
    dpres is an observer x emission times matrix of de-Dopplerized acoustic pressures,
    NaN where the emission would be received outside that observer's record
    """
    # If not set, infer sample rate from measured data
    if output_sample_rate is None:
        output_sample_rate = 1 / (time[0, 1] - time[0, 0])
    # Generate emission time array
    emission_times = np.arange(track_time[0], track_time[-1], 1 / output_sample_rate)
    number_of_microphones = observers.shape[0]
    number_of_times = emission_times.shape[0]
    dpres = np.zeros((number_of_microphones, number_of_times))
    # For each observer, de-Dopplerize
    for index, observer in enumerate(observers):
        rx = observer[0] - position[:, 0]
        ry = observer[1] - position[:, 1]
        rz = observer[2] - position[:, 2]
        r = np.interp(emission_times, track_time, np.sqrt(rx ** 2 + ry ** 2 + rz ** 2))
        dpres[index, :] = np.interp(emission_times + r / speed_of_sound, time[index, :], pressure[index, :],
                                    left=np.nan, right=np.nan)
        # Apply spherical spreading when radius is known
        if radius is not None:
            dpres[index, :] = r / radius * dpres[index, :]
    # Adjust time of emission to virtual observer observation time when radius is known
    if radius is not None:
        emission_times = emission_times + radius / speed_of_sound
    return emission_times, dpres


def hemigen(time, source, velocity, observers, speed_of_sound, nose=None):
    """
    Compute the time of emission observer angles for a moving source
    Args:
        time: Array of source times
        source: time x 3 matrix of source positions
        velocity: time x 3 matrix of source velocities
        observers: number of mics x 3 matrix of observer positions
        speed_of_sound: speed of sound
        nose: optional time x 3 (or time x 2) matrix of directions the azimuth is
            measured from, e.g. the airframe's heading.  Only its horizontal
            direction is used.  Default None: the velocity's, as before.  The
            Mach number is the velocity's either way.

    Returns: tuple (azimuth, elevation, r, t_observer, mach_r)
    WHERE
    azimuth are the azimuth angles on the sphere for each emission time
    elevation are the elevation angles on the sphere for each emission time
    r are the propagation distances for each emission time
    t_observer are the observer times associated with each emission time
    mach_r is the Mach number of the source in the propagation direction
    """
    # Rows are emission times, columns microphones
    t = time[:, None]
    sx, sy, sz = (source[:, i, None] for i in range(3))
    vx, vy, vz = (velocity[:, i, None] for i in range(3))
    ox, oy, oz = (observers[None, :, i] for i in range(3))
    # Propagation vectors
    rx = ox - sx
    ry = oy - sy
    rz = oz - sz
    r = np.sqrt(rx ** 2 + ry ** 2 + rz ** 2)
    # Observation time
    t_observer = t + r / speed_of_sound
    # Mach number along the radiation direction
    mach_r = (vx * rx / r + vy * ry / r + vz * rz / r) / speed_of_sound
    # Compute elevation relative to horizon; ground_range >= 0 keeps it in
    # [-90, 90], so it never runs over the pole
    ground_range = np.sqrt(rx ** 2 + ry ** 2)
    height = -rz
    elevation = np.degrees(np.arctan2(height, ground_range))
    # Compute azimuth as difference between aircraft heading and observer bearing
    bearing = np.degrees(np.arctan2(ry, rx))
    if nose is None:
        heading = np.degrees(np.arctan2(vy, vx))
    else:
        nose = np.asarray(nose, dtype=float)
        if nose.ndim != 2 or nose.shape[0] != np.size(time) or nose.shape[1] not in (2, 3):
            raise ValueError('nose must be shaped (Nt, 2) or (Nt, 3) to match time, not {}'
                             .format(nose.shape))
        if not np.all(np.isfinite(nose[:, :2])) or np.any(np.hypot(nose[:, 0], nose[:, 1]) == 0.0):
            raise ValueError('nose must give a finite, nonzero horizontal direction at every time')
        heading = np.degrees(np.arctan2(nose[:, 1, None], nose[:, 0, None]))
    azimuth = np.remainder(bearing - (heading + 180), 360)
    return azimuth, elevation, r, t_observer, mach_r


def finite_difference_velocity(time, position):
    """Velocity (Nt, 3), length units per second, of a sampled track: central
    differences of ``position`` (Nt, 3) over ``time`` (Nt,) s (one-sided at the
    ends), as ``depropagate_hemisphere`` takes it when none is given."""
    return np.gradient(position, axis=0) / np.gradient(time)[:, None]


#: The frames an ART sphere's directions are filed in.  ``'level'``: theta from the
#: ground track (or heading) in the horizontal plane, phi from straight down; PANAM's
#: measured spheres, NICEOPS's databases and NORAH2's hemispheres.  ``'flight_path'``:
#: the same axes pitched nose-up by the sphere's flight path angle, so theta 0 is along
#: the velocity; AAM's body frame with the deck's angle of attack 0, in which AAM pitches
#: a sphere by the track's flight path angle (AAM TR section 2.4).
SPHERE_FRAMES = ('level', 'flight_path')


def pitch_art_directions(phi_deg, theta_deg, pitch_deg):
    """ART directions given in a frame pitched nose-up by ``pitch_deg``, in the unpitched frame.

    The pitched frame's forward axis is (cos p, 0, -sin p) in the unpitched
    (forward, starboard, down) axes and its down axis (sin p, 0, cos p); starboard
    is shared.  A flight-path sphere at flight path angle gamma is the level frame
    pitched by gamma, so ``pitch_art_directions(phi, theta, gamma)`` gives a
    flight-path direction's level angles, and ``-gamma`` the reverse.

    Args:
        phi_deg, theta_deg: ART angles in the pitched frame, deg, any matching shapes.
        pitch_deg: the pitch, deg, positive nose up.

    Returns: (phi_deg, theta_deg) in the unpitched frame, phi in (-180, 180].
    """
    phi = np.radians(np.asarray(phi_deg, dtype=float))
    theta = np.radians(np.asarray(theta_deg, dtype=float))
    pitch = np.radians(float(pitch_deg))
    forward = np.cos(theta)
    starboard = np.sin(theta) * np.sin(phi)
    down = np.sin(theta) * np.cos(phi)
    level_forward = np.cos(pitch) * forward + np.sin(pitch) * down
    level_down = -np.sin(pitch) * forward + np.cos(pitch) * down
    return (np.degrees(np.arctan2(starboard, level_down)),
            np.degrees(np.arccos(np.clip(level_forward, -1.0, 1.0))))


def tilt_directions(azimuth_deg, elevation_deg, normal, velocity, nose=None):
    """Level UMAPR directions seen in axes whose upward axis is ``normal`` instead of the vertical.

    The tilted axes are NICEOPS's: the unit ``normal`` n, up; the nose, the velocity (climb
    included) less its component along n; and starboard, nose x n.  With a vertical normal they
    are the level axes and the angles come back to round-off.  With the force a rotor carries,
    acceleration plus gravity's reaction, as the normal, they follow its tip-path plane
    (``docs/THEORY.md`` section 3.2).

    Args:
        azimuth_deg, elevation_deg: (Nt, M) directions, deg, as :func:`hemigen` gives them:
            azimuth 180 along the horizontal direction of ``nose`` (default: of ``velocity``),
            90 starboard; elevation positive below the horizontal plane.
        normal: (3,) or (Nt, 3) upward axis, any positive length, in the z-up frame of ``velocity``.
        velocity: (Nt, 3) velocity, any speed units.
        nose: optional (Nt, 3) heading, whose horizontal direction is used, climbing at the
            velocity's angle.

    Returns: (azimuth_deg, elevation_deg), (Nt, M), azimuth in [0, 360).  A direction above the
    plane normal to n has a negative elevation.
    """
    velocity = np.asarray(velocity, dtype=float)
    normal = np.broadcast_to(np.asarray(normal, dtype=float), velocity.shape)
    along = velocity if nose is None else np.asarray(nose, dtype=float)
    course = along[:, :2] / np.linalg.norm(along[:, :2], axis=1, keepdims=True)
    climb = velocity[:, 2] / np.linalg.norm(velocity[:, :2], axis=1)
    # Every vector in the level (forward, starboard, up) axes of its own time.
    up = np.column_stack((np.sum(normal[:, :2] * course, axis=1),
                          normal[:, 0] * course[:, 1] - normal[:, 1] * course[:, 0], normal[:, 2]))
    up = up / np.linalg.norm(up, axis=1, keepdims=True)
    forward = np.column_stack((np.ones(climb.size), np.zeros(climb.size), climb))
    forward = forward - np.sum(forward * up, axis=1, keepdims=True) * up
    forward = forward / np.linalg.norm(forward, axis=1, keepdims=True)
    if not (np.isfinite(up).all() and np.isfinite(forward).all()):
        raise ValueError('the tilted axes need a finite, nonzero normal and a horizontal velocity or nose')
    # (forward, starboard, up) is left-handed, so nose x normal has the opposite order here.
    starboard = np.cross(up, forward)
    azimuth, elevation = np.radians(azimuth_deg), np.radians(elevation_deg)
    direction = np.stack((-np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth),
                          -np.sin(elevation)), axis=-1)
    ahead, right, above = (np.einsum('tmk,tk->tm', direction, axis) for axis in (forward, starboard, up))
    return (np.remainder(np.degrees(np.arctan2(right, -ahead)), 360.0),
            np.degrees(np.arctan2(-above, np.hypot(ahead, right))))


def art2umapr(phi, theta):
    """
    Convert between ART (AAM/RNM/ANOPP) coordinates and UMAPR coordinates

    ART follows the AAM Technical Reference (v3, sec. 2.4.1 and 2.5): theta is
    0 at the nose and 180 at the tail, phi is 0 directly below, positive to
    starboard and negative to port.  UMAPR azimuth is 180 ahead, 90 starboard.
    Before 2026-09-24 this used x = -sin(theta) sin(phi), putting phi = +90 to
    port; ``flip_y_for_geometry=True`` compensated for it in the AAM export,
    at the cost of mirroring every UMAPR hemisphere built that way.

    Args:
        phi: array of phi angles (radians)
        theta: array of theta angles (radians)

    Returns: tuple (azimuth, elevation) angles (radians)

    """
    x = np.sin(theta) * np.sin(phi)
    y = np.cos(theta)
    z = -np.sin(theta) * np.cos(phi)
    elv = -np.arctan2(z, np.sqrt(np.square(x) + np.square(y)))
    azi = np.arctan2(x, -y)
    azi[azi < 0.0] = azi[azi < 0.0] + 2.0 * np.pi
    return azi, elv


def _umapr2art(azimuth, elevation):
    """Inverse of :func:`art2umapr`: UMAPR (azimuth, elevation) to ART (phi, theta), radians."""
    azimuth = np.asarray(azimuth, dtype=float)
    elevation = np.asarray(elevation, dtype=float)
    cos_elevation = np.cos(elevation)
    x = cos_elevation * np.sin(azimuth)
    y = -cos_elevation * np.cos(azimuth)
    z = -np.sin(elevation)
    theta = np.arccos(np.clip(y, -1.0, 1.0))
    phi = np.arctan2(x, -z)
    return phi, theta


def norah2umapr(phi, theta):
    """Convert NORAH2 (azimuth phi, polar theta) directions to UMAPR (azimuth, elevation).

    NORAH2 defines emission angles in the body axes (x forward, y starboard,
    z down) as x = cos(theta), y = sin(theta) sin(phi), z = sin(theta) cos(phi).
    This is the same convention as ART (see :func:`art2umapr`), so the two
    agree direction for direction.

    Args:
        phi: NORAH2 azimuth angles (radians), positive to starboard.
        theta: NORAH2 polar angles (radians), 0 at the nose.

    Returns: tuple (azimuth, elevation) angles (radians)
    """
    phi = np.asarray(phi, dtype=float)
    theta = np.asarray(theta, dtype=float)
    forward = np.cos(theta)
    starboard = np.sin(theta) * np.sin(phi)
    down = np.sin(theta) * np.cos(phi)
    elv = np.arctan2(down, np.hypot(forward, starboard))
    azi = np.mod(np.arctan2(starboard, -forward), 2.0 * np.pi)
    return azi, elv


def lambert_ea(lat, lon):
    """
    Lambert equal-area projection of spherical angles
    Args:
        lat: array of lateral angles, radians
        lon: array of longitudinal angles, radians

    Returns: tuple, (x, y)

    """
    q = 2.0 * np.sin((np.pi / 2.0 - lat) / 2.0)
    x = q * np.sin(lon)
    y = q * np.cos(lon)
    return x, y


def lambert_lon(azimuth):
    """Page longitude for a UMAPR azimuth (radians in, radians out).

    The hemisphere is drawn as a VIEW FROM ABOVE, so it reads like the
    ground footprints and any other plan view:

        azimuth 180 (ahead)     -> top of the page
        azimuth  90 (starboard) -> RIGHT
        azimuth 270 (port)      -> left
        azimuth   0 (behind)    -> bottom

    i.e. azimuth increases counter-clockwise on the page, as
    :func:`panam.lambert_plots.lambert_ea_points` documents. Route every azimuth
    through here rather than open-coding the shift: before 2026-08-19 the data used
    ``lon = azimuth - pi`` (which mirrors the lateral axis, putting
    starboard on the LEFT) while the meridian labels printed
    ``360 - meridian``, so the rim numbers disagreed with the field.
    """
    return np.pi - np.asarray(azimuth, dtype=float)


def _lambert_xy_to_umapr(x, y):
    """Inverse of ``lambert_ea(elevation, lambert_lon(azimuth))``: page (x, y) to UMAPR
    (azimuth, elevation), radians."""
    azimuth = np.mod(np.pi / 2.0 - np.arctan2(-y, x), 2.0 * np.pi)
    q = np.sqrt(np.square(x) + np.square(y))
    elevation = np.pi / 2.0 - 2.0 * np.arcsin(np.clip(q / 2.0, 0.0, 1.0))
    return azimuth, elevation


def geodist(elv1, azi1, elv2, azi2):
    """
    Compute geodesic arc length (degrees) on a sphere

    Args:
        elv1, azi1, elv2, azi2: Scalars or array-like angles in degrees.

    Returns:
        numpy.ndarray (or scalar) of arc length in degrees.
    """
    elv1 = np.asarray(elv1, dtype=float)
    elv2 = np.asarray(elv2, dtype=float)
    azi1 = np.asarray(azi1, dtype=float)
    azi2 = np.asarray(azi2, dtype=float)

    # Convert degrees to radians
    r_elv1 = np.deg2rad(elv1)
    r_elv2 = np.deg2rad(elv2)
    r_azi1 = np.deg2rad(azi1)
    r_azi2 = np.deg2rad(azi2)

    # Spherical law of cosines
    arcs = np.sin(r_elv1) * np.sin(r_elv2) + np.cos(r_elv1) * np.cos(r_elv2) * np.cos(r_azi2 - r_azi1)

    # Clamp for numerical safety
    arcs = np.clip(arcs, -1.0, 1.0)

    # Arc length in degrees
    arclength = np.degrees(np.arccos(arcs))
    return arclength
