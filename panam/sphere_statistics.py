"""Energy-average repeat runs into one sphere, and compare two spheres band by band.

Both work on AAM sphere netCDF files (``docs/file_formats.md``) on one ART grid.
Levels are averaged in energy, never in dB.  A cell's level is in one of three
states, as in the gridded hemisphere: finite dB (measured), -inf (measured, no
energy) or NaN (no data).

A sphere file stores -999 both for a band that was measured with no energy and
for a direction that was not measured, so the file cannot tell them apart
(``docs/file_formats.md#how-a-bins-state-travels``).  Reading one, ``missing``
says which to take it as: ``'no_data'`` (the default) leaves that run out of the
cell's average, ``'no_energy'`` counts it as a run with zero power.  A NaN on
disk is always no data.

:func:`node_statistics` describes the samples behind each node of a gridded
hemisphere (:func:`depropagation.depropagate_hemisphere` with
``return_statistics=True``), and :func:`node_statistics_variables` puts them on an
ART grid for a sphere file.
"""

import os

import numpy as np
import scipy.sparse as sparse
from netCDF4 import Dataset

from panam import provenance
from panam.acoustics.plotting import acoustic_plot_style
from panam.geometry import art2umapr, pitch_art_directions
from panam.gridding import _sample_hemisphere_levels, nearest_sample_distance_deg
from panam.sphere_io import (AAM_DEFAULT_PHI_DEG, AAM_DEFAULT_THETA_DEG, band_index, missing_level_sentinel,
                             write_aam_hemisphere_netcdf, _azimuth_reference_of, _doppler_shift_removed_of,
                             _read_scalar, _sphere_frame_of, _sphere_type_of, _run_metadata_of,
                             _path_angle_reference_of,
                             RUN_METADATA_VARIABLES)
from panam.lambert_plots import plot_lambert_ea
from panam.spectra import dBAw, power_to_db

#: How a sphere file's -999 (or >1e34) cell is read: left out, or zero power.
MISSING_MEANINGS = ('no_data', 'no_energy')


def _read_handle(handle, name, missing):
    def read(variable):
        return np.ma.filled(np.ma.asarray(variable[...], dtype=float), np.nan)

    variables = handle.variables
    with np.errstate(invalid='ignore'):
        levels = read(variables['AMPLITUDE'])
        sentinel = missing_level_sentinel(levels)
    levels[sentinel] = np.nan if missing == 'no_data' else -np.inf

    def scalar(variable_name, default):
        return _read_scalar(handle, variable_name, default)

    doppler = _doppler_shift_removed_of(handle, name)
    reference = _azimuth_reference_of(handle, name)
    frame = _sphere_frame_of(handle, name)
    kind = _sphere_type_of(handle, name)
    run = _run_metadata_of(handle)
    weight = sum(scalar(n, 0.0) for n in ('EMPTY_WEIGHT', 'FUEL_WEIGHT', 'LOAD_WEIGHT'))
    return dict(
        name=name,
        phi_deg=read(variables['PHI']).ravel(),
        theta_deg=read(variables['THETA']).ravel(),
        frequency_hz=read(variables['FREQUENCY']).ravel(),
        levels_db=levels,
        radius_ft=scalar('RADIUS', float('nan')),
        speed_knots=scalar('SPEED', float('nan')),
        flight_path_angle_deg=scalar('FLIGHT_PATH_ANGLE', float('nan')),
        effective_flight_path_angle_deg=scalar('EFFECTIVE_FLIGHT_PATH_ANGLE', float('nan')),
        flight_path_angle_reference=_path_angle_reference_of(handle, name),
        weight_lb=weight,
        doppler_shift_removed=doppler,
        azimuth_reference=reference,
        sphere_frame=frame,
        sphere_type=kind,
        run_metadata=run,
    )


def read_sphere(source, missing='no_data'):
    """Read an AAM sphere into a dict of plain arrays.

    Args:
        source: a sphere file path, an open ``netCDF4.Dataset``, or a dict this
            function or :func:`average_spheres` returned (passed through).
        missing: how a -999 (or >1e34) cell is read, one of
            :data:`MISSING_MEANINGS`: ``'no_data'`` gives NaN, ``'no_energy'`` -inf.
            NaN on disk (and anything netCDF4 masks) is always NaN.

    Returns:
        dict with ``phi_deg``, ``theta_deg`` (deg, ART), ``frequency_hz`` (Hz),
        ``levels_db`` (dB, shaped (phi, theta, frequency)), ``radius_ft`` (ft),
        ``speed_knots`` (kt), ``flight_path_angle_deg`` and ``effective_flight_path_angle_deg``
        (deg, the latter NaN when absent), ``flight_path_angle_reference`` (one of
        :data:`sphere_io.PATH_ANGLE_REFERENCES`), ``weight_lb`` (lb, the
        sum of EMPTY_WEIGHT, FUEL_WEIGHT and LOAD_WEIGHT), ``doppler_shift_removed``
        (0, 1, or None when absent), ``azimuth_reference`` and ``sphere_frame`` (str, or
        None when absent) and ``name``.
    """
    if missing not in MISSING_MEANINGS:
        raise ValueError('missing must be one of {}, not {!r}'.format(MISSING_MEANINGS, missing))
    if isinstance(source, dict):
        return source
    if isinstance(source, Dataset):
        return _read_handle(source, getattr(source, 'filepath', lambda: 'dataset')(), missing)
    with Dataset(os.fspath(source), mode='r') as handle:
        return _read_handle(handle, os.fspath(source), missing)


def _check_same_grid(spheres):
    first = spheres[0]
    for sphere in spheres[1:]:
        for key in ('phi_deg', 'theta_deg', 'frequency_hz'):
            if not np.array_equal(first[key], sphere[key]):
                raise ValueError('{} and {} have different {}'.format(first['name'], sphere['name'], key))


def _check_spread(spheres, key, tolerance, label, units):
    """Refuse spheres whose ``key`` values spread (max - min) by more than ``tolerance``."""
    tolerance = float(tolerance)
    if len(spheres) < 2 or tolerance == np.inf:
        return
    values = np.array([s[key] for s in spheres], dtype=float)
    if not np.ptp(values) <= tolerance:    # NaN (a missing value) is refused
        raise ValueError('{} differs by more than {} {} between the spheres: {}'.format(
            label, tolerance, units,
            ', '.join('{} ({} {})'.format(s['name'], s[key], units) for s in spheres)))


def filed_path_angle(sphere):
    """The flight path angle (deg) a :func:`read_sphere` dict is filed at: its effective angle
    when its ``flight_path_angle_reference`` is 'effective', else its geometric one."""
    if sphere.get('flight_path_angle_reference', 'geometric') == 'effective':
        return sphere['effective_flight_path_angle_deg']
    return sphere['flight_path_angle_deg']


def average_spheres(paths_or_datasets, min_runs=1, missing='no_data', speed_tolerance_knots=0.0,
                    flight_path_angle_tolerance_deg=np.inf):
    """Energy-average AAM spheres of repeat runs, cell by cell.

    Each cell (direction and band) is averaged over the runs that cover it, those
    whose level there is not NaN: P = mean(10^(L/10)), L = 10 lg P.  A cell is -inf
    only when every covering run is -inf, and NaN when no run covers it or fewer than
    ``min_runs`` do.

    Every file must share PHI, THETA, FREQUENCY, RADIUS, the azimuth reference (a
    file without one is 'track') and DOPPLER_SHIFT_REMOVED (a file without it is 0).
    The SPEED values may spread (largest minus smallest) by ``speed_tolerance_knots``,
    and the flight path angles they are filed at (:func:`filed_path_angle`) by
    ``flight_path_angle_tolerance_deg``; one ``flight_path_angle_reference`` is required.  A
    file without SPEED, or without the angle when that tolerance is finite, is
    refused when there are several.  The result carries the mean SPEED, FLIGHT_PATH_ANGLE and weight of the
    runs.

    Args:
        paths_or_datasets: sphere file paths, open ``netCDF4.Dataset`` objects, or
            :func:`read_sphere` dicts.  An averaged sphere given again counts as one run.
        min_runs: fewest covering runs a cell needs to get a level (default 1).
        missing: how a -999 cell reads; see :func:`read_sphere` (default 'no_data').
        speed_tolerance_knots: largest spread of SPEED between the files, kt
            (default 0: the same to float32).
        flight_path_angle_tolerance_deg: largest spread of the filed angle between
            the files, deg (default inf: not checked).

    Returns:
        A :func:`read_sphere`-style dict with the averaged ``levels_db`` (dB), plus
        ``n_runs`` (int, shaped as ``levels_db``: the runs covering each cell),
        ``amplitude_sd_db`` (dB: the sample standard deviation, ddof 1, of the
        finite levels of a cell; NaN where fewer than two are finite),
        ``sources`` (the input names) and ``settings`` (``min_runs``, ``missing``
        and the two tolerances, for the provenance stamp of
        :func:`write_averaged_sphere`).
    """
    min_runs = int(min_runs)
    if min_runs < 1:
        raise ValueError('min_runs must be at least 1, not {}'.format(min_runs))
    spheres = [read_sphere(source, missing) for source in paths_or_datasets]
    if not spheres:
        raise ValueError('no spheres to average')
    _check_same_grid(spheres)
    first = spheres[0]
    for sphere in spheres[1:]:
        if sphere['radius_ft'] != first['radius_ft']:
            raise ValueError('{} has RADIUS {} ft, {} has {} ft'.format(
                sphere['name'], sphere['radius_ft'], first['name'], first['radius_ft']))
    _check_spread(spheres, 'speed_knots', speed_tolerance_knots, 'SPEED', 'kt')
    path_references = [s.get('flight_path_angle_reference', 'geometric') for s in spheres]
    if len(set(path_references)) > 1:
        raise ValueError('flight_path_angle_reference differs between the spheres: {}'.format(
            ', '.join('{} ({})'.format(s['name'], r) for s, r in zip(spheres, path_references))))
    _check_spread([dict(s, filed=filed_path_angle(s)) for s in spheres], 'filed',
                  flight_path_angle_tolerance_deg,
                  'EFFECTIVE_FLIGHT_PATH_ANGLE' if path_references[0] == 'effective' else 'FLIGHT_PATH_ANGLE', 'deg')
    references = [s['azimuth_reference'] for s in spheres]
    if len({'track' if r is None else r for r in references}) > 1:
        raise ValueError('azimuth_reference differs between the spheres: {}'.format(
            ', '.join('{} ({})'.format(s['name'], s['azimuth_reference']) for s in spheres)))
    frames = [s.get('sphere_frame') for s in spheres]
    if len({'level' if f is None else f for f in frames}) > 1:
        raise ValueError('sphere_frame differs between the spheres: {}'.format(
            ', '.join('{} ({})'.format(s['name'], s.get('sphere_frame')) for s in spheres)))
    kinds = {s.get('sphere_type', 'BB') for s in spheres}
    if len(kinds) > 1:
        raise ValueError('sphere_type differs between the spheres: {}'.format(
            ', '.join('{} ({})'.format(s['name'], s.get('sphere_type', 'BB')) for s in spheres)))
    if kinds == {'PT'}:
        # A PT sphere's tones carry phases (PHASE), which an energy average neither
        # keeps nor can form: its result would be a PT sphere without them.
        raise ValueError('{} are PT spheres, whose tone phases an energy average does not keep; '
                         'average band spheres only'.format(', '.join(s['name'] for s in spheres)))
    dopplers = [s['doppler_shift_removed'] for s in spheres]
    if len({0 if d is None else d for d in dopplers}) > 1:
        raise ValueError('DOPPLER_SHIFT_REMOVED differs between the spheres: {}'.format(
            ', '.join('{} ({})'.format(s['name'], s['doppler_shift_removed']) for s in spheres)))

    levels = np.stack([s['levels_db'] for s in spheres])
    covering = ~np.isnan(levels)
    n_runs = covering.sum(axis=0)
    total = np.power(10.0, np.where(covering, levels, -np.inf) / 10.0).sum(axis=0)
    has_level = n_runs >= min_runs
    mean_power = np.divide(total, n_runs, out=np.zeros_like(total), where=has_level)
    averaged = np.full(total.shape, np.nan)
    averaged[has_level] = -np.inf
    positive = has_level & (mean_power > 0.0)
    averaged[positive] = 10.0 * np.log10(mean_power[positive])

    finite = np.isfinite(levels)
    n_finite = finite.sum(axis=0)
    finite_levels = np.where(finite, levels, 0.0)
    mean_db = np.divide(finite_levels.sum(axis=0), n_finite, out=np.zeros(total.shape),
                        where=n_finite > 0)
    squares = np.where(finite, np.square(finite_levels - mean_db), 0.0).sum(axis=0)
    spread = np.full(total.shape, np.nan)
    several = n_finite >= 2
    spread[several] = np.sqrt(squares[several] / (n_finite[several] - 1))

    labeled = [r for r in references if r is not None]
    flags = [d for d in dopplers if d is not None]
    return dict(
        name='average of {} spheres'.format(len(spheres)),
        phi_deg=first['phi_deg'], theta_deg=first['theta_deg'], frequency_hz=first['frequency_hz'],
        levels_db=averaged, n_runs=n_runs, amplitude_sd_db=spread,
        radius_ft=first['radius_ft'],
        speed_knots=float(np.mean([s['speed_knots'] for s in spheres])),
        flight_path_angle_deg=float(np.mean([s['flight_path_angle_deg'] for s in spheres])),
        effective_flight_path_angle_deg=float(np.mean([s.get('effective_flight_path_angle_deg', np.nan)
                                                       for s in spheres])),
        flight_path_angle_reference=path_references[0],
        weight_lb=float(np.mean([s['weight_lb'] for s in spheres])),
        doppler_shift_removed=flags[0] if flags else None,
        azimuth_reference=labeled[0] if labeled else None,
        sphere_frame=next((f for f in frames if f is not None), None),
        sphere_type=kinds.pop(),
        run_metadata=_mean_run_metadata([s['run_metadata'] for s in spheres if s.get('run_metadata')]),
        sources=[s['name'] for s in spheres],
        settings=dict(min_runs=min_runs, missing=missing,
                      speed_tolerance_knots=float(speed_tolerance_knots),
                      flight_path_angle_tolerance_deg=float(flight_path_angle_tolerance_deg)),
    )


def _mean_run_metadata(runs):
    """The runs' metadata as one: the mean of each number (NaN if any run's is, and for
    the winds if the runs declare different wind units or reference directions, as
    database._merged_run_metadata), the first run's text; None for no runs."""
    if not runs:
        return None
    out = dict(runs[0])
    out.pop('azimuth_reference', None)          # written as its own attribute
    for _, _, key in RUN_METADATA_VARIABLES:
        out[key] = float(np.mean([run[key] for run in runs]))
    if any(len({run.get(key, '') for run in runs}) > 1 for key in ('wind_units', 'wind_reference_direction')):
        out.update(wind_along_track=float('nan'), wind_cross_track=float('nan'))
    return out


def _path_angle_keywords(average):
    """The writer's effective angle and reference for an average, none where its runs had none."""
    effective = average.get('effective_flight_path_angle_deg', float('nan'))
    reference = average.get('flight_path_angle_reference', 'geometric')
    return dict(effective_flight_path_angle_deg=effective if np.isfinite(effective) else None,
                flight_path_angle_reference=reference if reference == 'effective' else None)


def write_averaged_sphere(filename, average, title=None, overwrite=True):
    """Write an :func:`average_spheres` result as an AAM sphere file.

    Through :func:`write_aam_hemisphere_netcdf` (``art_levels``): the
    levels are written as they are, -999 where missing or below -100 dB, with the
    runs' mean weight as EMPTY_WEIGHT.  Two extra variables follow, which AAM and
    NICEOPS do not read: ``N_RUNS`` (i4, the runs covering each cell) and
    ``AMPLITUDE_SD_DB`` (f4, dB, -999 where undefined).  The provenance stamp names
    ``sphere_statistics.write_averaged_sphere`` as the tool, hashes the averaging
    settings (``average['settings']``) and lists the averaged runs by file name in
    ``panam_inputs``.

    Args:
        filename: output path.
        average: dict from :func:`average_spheres`.
        title: the file's title (default names the source count).
        overwrite: if False, refuse an existing file.
    """
    write_aam_hemisphere_netcdf(
        filename, None,
        art_levels=(average['frequency_hz'], average['levels_db']),
        phi_deg=average['phi_deg'], theta_deg=average['theta_deg'],
        radius_ft=average['radius_ft'], speed_knots=average['speed_knots'],
        flight_path_angle_deg=average['flight_path_angle_deg'],
        **_path_angle_keywords(average),
        empty_weight_lb=average['weight_lb'], fuel_weight_lb=0.0, load_weight_lb=0.0,
        doppler_shift_removed=average['doppler_shift_removed'] or 0,
        azimuth_reference=average['azimuth_reference'],
        # Averaged in the frame the runs were filed in; unlabeled runs are PANAM's, level.
        sphere_frame=average.get('sphere_frame') or 'level',
        sphere_type=average.get('sphere_type'),
        BB=float(average.get('sphere_type', 'BB') == 'BB'),
        NB=float(average.get('sphere_type') in ('NB', 'OB12')),
        PT=float(average.get('sphere_type') == 'PT'),
        run_metadata=average.get('run_metadata'),
        title=title if title is not None else 'Energy average of {} spheres'.format(
            len(average.get('sources', []))),
        overwrite=overwrite,
        provenance=provenance.build_provenance(
            'sphere_statistics.write_averaged_sphere', dict(average.get('settings', {})),
            inputs=dict(filename=provenance.path_name(filename),
                        sources=[provenance.path_name(name) for name in average.get('sources', [])])),
        extra_variables={'N_RUNS': (np.asarray(average['n_runs'], dtype=np.int32), ''),
                         'AMPLITUDE_SD_DB': (average['amplitude_sd_db'], 'DECIBEL')})


def idw_weight_matrix(neighbors, n_points):
    """The neighbor list of :func:`gridding.shepIDW_weights` as a sparse matrix.

    Args:
        neighbors: the second element of what :func:`gridding.shepIDW_weights`
            returns: per node (flattened), the sample indices and their weights.
        n_points: number of samples.

    Returns:
        scipy.sparse CSR matrix (nodes x samples) of the weights, zero where a sample
        does not reach a node.
    """
    rows = [np.full(near.size, i) for i, (near, _) in enumerate(neighbors)]
    cols = [np.asarray(near, dtype=int) for near, _ in neighbors]
    values = [np.asarray(w, dtype=float) for _, w in neighbors]
    if not rows:
        return sparse.csr_matrix((0, int(n_points)))
    return sparse.csr_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(len(neighbors), int(n_points)))


def node_statistics(weights, power, mic):
    """Sample statistics of the interpolation at each node of a gridded field.

    A node's samples are those with a positive weight whose power is not NaN.  Their
    weights w_i are renormalized over them, as the gridding renormalizes them
    (:func:`depropagation.depropagate_hemisphere`), and the node's value is the
    weighted energy mean P = sum w_i p_i / sum w_i, at level L = 10 lg P.

    * ``n_samples``: the number of the node's samples.
    * ``n_mics``: the number of distinct microphones among them.
    * ``n_eff``: the effective number of samples, (sum w_i)^2 / sum w_i^2, which is
      ``n_samples`` for equal weights and near 1 when one weight dominates; 0 with no
      samples.
    * ``sd_db``: the weighted standard deviation of the sample levels L_i = 10 lg p_i
      about L, sqrt(sum' w_i (L_i - L)^2 / sum' w_i), in dB.  The sums sum' run over
      the samples with positive power, since a sample measured with no energy has no
      finite level; with no zero-power sample their weights are those of P.  It is NaN
      where no sample has positive power.  The deviations are taken about the energy
      mean, not the mean of the levels, so the SD is the scatter about the value the
      node reports.  It describes the samples; it is not a confidence interval.

    Args:
        weights: (nodes, samples) nonnegative interpolation weights, a scipy.sparse
            matrix or an array; a zero weight leaves the sample out of the node.
        power: sample powers (linear, any mean-square unit), shaped (samples,) or
            (fields, samples); NaN where missing, 0 where measured with no energy.
        mic: (samples,) microphone index of each sample.

    Returns:
        dict with ``n_samples``, ``n_mics`` (int), ``n_eff`` (float) and ``sd_db``
        (dB), each shaped (nodes,), or (fields, nodes) for a 2-D ``power``.
    """
    W = sparse.csr_matrix(weights, dtype=float)
    W.eliminate_zeros()
    p = np.asarray(power, dtype=float)
    single = p.ndim == 1
    p = np.atleast_2d(p)
    mic = np.asarray(mic).ravel()
    if W.shape[1] != p.shape[1] or mic.size != p.shape[1]:
        raise ValueError('weights, power and mic must have the same number of samples')
    n_fields, n_nodes = p.shape[0], W.shape[0]
    n_samples = np.zeros((n_fields, n_nodes), dtype=int)
    n_mics = np.zeros((n_fields, n_nodes), dtype=int)
    n_eff = np.zeros((n_fields, n_nodes))
    sd_db = np.full((n_fields, n_nodes), np.nan)
    with np.errstate(divide='ignore', invalid='ignore'):
        level = 10.0 * np.log10(p)
        for node in range(n_nodes):
            span = slice(W.indptr[node], W.indptr[node + 1])
            cols, w = W.indices[span], W.data[span]
            if cols.size == 0:
                continue
            pp = p[:, cols]
            kept = ~np.isnan(pp)
            wk = np.where(kept, w, 0.0)
            s1, s2 = wk.sum(axis=1), np.square(wk).sum(axis=1)
            n_samples[:, node] = kept.sum(axis=1)
            n_eff[:, node] = np.where(s2 > 0.0, s1 * s1 / s2, 0.0)
            node_mics = mic[cols]
            for m in np.unique(node_mics):
                n_mics[:, node] += kept[:, node_mics == m].any(axis=1)
            mean = np.where(s1 > 0.0, (wk * np.where(kept, pp, 0.0)).sum(axis=1) / s1, np.nan)
            positive = kept & (pp > 0.0)
            wp = np.where(positive, w, 0.0)
            sp = wp.sum(axis=1)
            ok = (sp > 0.0) & (mean > 0.0)
            deviation = np.where(positive, level[:, cols] - 10.0 * np.log10(mean)[:, None], 0.0)
            sd_db[ok, node] = np.sqrt((wp * np.square(deviation)).sum(axis=1)[ok] / sp[ok])
    out = dict(n_samples=n_samples, n_mics=n_mics, n_eff=n_eff, sd_db=sd_db)
    return {key: value[0] for key, value in out.items()} if single else out


def node_statistics_variables(hemisphere, phi_deg=None, theta_deg=None, field='bands_db'):
    """``N_SAMPLES`` and ``AMPLITUDE_STD`` of a hemisphere on an ART grid.

    For :func:`write_aam_hemisphere_netcdf`'s ``extra_variables``.
    Each ART point takes the statistics of the gridded node nearest it in azimuth and
    in elevation: the band levels are interpolated between nodes, their statistics are
    not.

    Args:
        hemisphere: a :func:`depropagation.depropagate_hemisphere` result made with
            ``third_octave=True`` and ``return_statistics=True``.
        phi_deg, theta_deg: the ART grid, deg; default the writer's
            (:data:`AAM_DEFAULT_PHI_DEG`, ``AAM_DEFAULT_THETA_DEG``).
        field: the third-octave field, 'bands_db' (default), 'tonal_db' or 'broadband_db'.

    Returns:
        ``{'N_SAMPLES': (int32 array, ''), 'AMPLITUDE_STD': (array, 'DECIBEL')}``,
        each shaped (phi, theta, band), AMPLITUDE_STD in dB and NaN where undefined.
    """
    if 'statistics' not in hemisphere:
        raise ValueError('the hemisphere has no statistics; build it with return_statistics=True')
    stats = hemisphere['statistics']['third_octave'][field]
    phi = np.asarray(AAM_DEFAULT_PHI_DEG if phi_deg is None else phi_deg, dtype=float).ravel()
    theta = np.asarray(AAM_DEFAULT_THETA_DEG if theta_deg is None else theta_deg, dtype=float).ravel()
    TH, PH = np.meshgrid(theta, phi)
    azi, elv = art2umapr(np.radians(PH), np.radians(TH))
    azi, elv = np.degrees(azi), np.degrees(elv)
    azi_grid = np.asarray(hemisphere['azi_grid_deg'], dtype=float)
    elv_grid = np.asarray(hemisphere['elv_grid_deg'], dtype=float)
    turn = (azi[..., None] - azi_grid + 180.0) % 360.0 - 180.0
    ia = np.argmin(np.abs(turn), axis=-1)
    ie = np.argmin(np.abs(elv[..., None] - elv_grid), axis=-1)

    def sample(values):
        return np.moveaxis(np.asarray(values)[:, ie, ia], 0, -1)

    return {'N_SAMPLES': (sample(stats['n_samples']).astype(np.int32), ''),
            'AMPLITUDE_STD': (sample(stats['sd_db']), 'DECIBEL')}


def cell_solid_angles(phi_deg, theta_deg):
    """Solid angle (sr) each ART grid point stands for, shaped (phi, theta).

    Each point owns the cell between the midpoints to its neighbors, clipped at
    the grid's ends: (cos theta_lo - cos theta_hi) times its phi width in radians.
    """
    def edges(values):
        values = np.asarray(values, dtype=float)
        middle = 0.5 * (values[1:] + values[:-1])
        return np.concatenate(([values[0]], middle, [values[-1]]))

    phi_edges = np.radians(edges(phi_deg))
    theta_edges = np.radians(edges(theta_deg))
    return np.outer(np.diff(phi_edges), -np.diff(np.cos(theta_edges)))


def _difference_statistics(difference, valid, weights):
    d = difference[valid]
    w = weights[valid]
    if d.size == 0:
        nan = float('nan')
        return dict(n_cells=0, mean_db=nan, rms_db=nan, p5_db=nan, p95_db=nan, area_weighted_mean_db=nan)
    return dict(n_cells=int(d.size), mean_db=float(d.mean()), rms_db=float(np.sqrt(np.mean(d * d))),
                p5_db=float(np.percentile(d, 5.0)), p95_db=float(np.percentile(d, 95.0)),
                area_weighted_mean_db=float(np.sum(w * d) / np.sum(w)) if np.sum(w) > 0 else float('nan'))


def compare_spheres(a, b, bands=None, missing='no_data'):
    """Band-by-band statistics of the level difference B - A between two spheres.

    Only cells finite in both files enter the statistics.  A cell finite in one file
    and -inf or NaN in the other is counted (``n_only_a``, ``n_only_b``), not
    differenced.  The area-weighted mean weights each cell by its solid angle
    (:func:`cell_solid_angles`), so that the crowded ART grid points near the nose
    and tail do not dominate it.  The overall difference of a cell sums, in energy,
    the selected bands finite in both files.

    Args:
        a, b: spheres as :func:`read_sphere` takes them, on the same PHI, THETA and
            FREQUENCY grid.
        bands: band centers to compare (Hz, matched to 0.1%); default every band.
        missing: how a -999 cell reads; see :func:`read_sphere`.

    Returns:
        dict with ``frequency_hz`` (Hz, the selected bands); per band, arrays
        ``n_cells``, ``mean_db``, ``rms_db`` (root mean square), ``p5_db``, ``p95_db``,
        ``area_weighted_mean_db`` (dB, NaN where no cell compares), ``n_only_a`` and
        ``n_only_b``; ``overall``, a dict of the same statistics for the overall level;
        ``difference_db`` (dB, (phi, theta, band), NaN where not compared),
        ``overall_difference_db`` (dB, (phi, theta)), ``phi_deg``, ``theta_deg`` and
        the two ``names``.
    """
    a = read_sphere(a, missing)
    b = read_sphere(b, missing)
    _check_same_grid([a, b])
    frequency = a['frequency_hz']
    if bands is None:
        index = np.arange(frequency.size)
    else:
        index = []
        for band in np.atleast_1d(np.asarray(bands, dtype=float)):
            match = band_index(frequency, band)
            if match is None:
                raise ValueError('no {} Hz band in the spheres'.format(band))
            index.append(match)
        index = np.asarray(index)
    level_a = a['levels_db'][:, :, index]
    level_b = b['levels_db'][:, :, index]
    finite_a = np.isfinite(level_a)
    finite_b = np.isfinite(level_b)
    both = finite_a & finite_b
    difference = np.where(both, np.where(both, level_b, 0.0) - np.where(both, level_a, 0.0), np.nan)
    weights = cell_solid_angles(a['phi_deg'], a['theta_deg'])

    keys = ('n_cells', 'mean_db', 'rms_db', 'p5_db', 'p95_db', 'area_weighted_mean_db')
    rows = [_difference_statistics(difference[:, :, k], both[:, :, k], weights) for k in range(index.size)]
    result = {key: np.array([row[key] for row in rows]) for key in keys}
    result['n_only_a'] = np.sum(finite_a & ~finite_b, axis=(0, 1))
    result['n_only_b'] = np.sum(finite_b & ~finite_a, axis=(0, 1))

    def overall_power(levels):
        return np.where(both, np.power(10.0, np.where(both, levels, 0.0) / 10.0), 0.0).sum(axis=2)

    power_a, power_b = overall_power(level_a), overall_power(level_b)
    compared = both.any(axis=2) & (power_a > 0.0) & (power_b > 0.0)
    overall = np.full(compared.shape, np.nan)
    overall[compared] = 10.0 * np.log10(power_b[compared] / power_a[compared])
    result['overall'] = _difference_statistics(overall, compared, weights)
    result['overall']['n_only_a'] = int(np.sum(finite_a.any(axis=2) & ~finite_b.any(axis=2)))
    result['overall']['n_only_b'] = int(np.sum(finite_b.any(axis=2) & ~finite_a.any(axis=2)))
    result.update(frequency_hz=frequency[index], difference_db=difference, overall_difference_db=overall,
                  phi_deg=a['phi_deg'], theta_deg=a['theta_deg'], names=(a['name'], b['name']))
    return result


def format_comparison(result):
    """A text table of a :func:`compare_spheres` result, one row per band and an overall row."""
    header = '{:>10} {:>6} {:>8} {:>7} {:>7} {:>7} {:>8} {:>7} {:>7}'.format(
        'band Hz', 'cells', 'mean dB', 'rms dB', 'p5 dB', 'p95 dB', 'area dB', 'only A', 'only B')
    lines = ['B - A, B = {}, A = {}'.format(result['names'][1], result['names'][0]), header]
    row = '{:>10} {:>6d} {:>8.2f} {:>7.2f} {:>7.2f} {:>7.2f} {:>8.2f} {:>7d} {:>7d}'
    for k, frequency in enumerate(result['frequency_hz']):
        lines.append(row.format('{:g}'.format(frequency), int(result['n_cells'][k]), result['mean_db'][k],
                                result['rms_db'][k], result['p5_db'][k], result['p95_db'][k],
                                result['area_weighted_mean_db'][k], int(result['n_only_a'][k]),
                                int(result['n_only_b'][k])))
    o = result['overall']
    lines.append(row.format('overall', o['n_cells'], o['mean_db'], o['rms_db'], o['p5_db'], o['p95_db'],
                            o['area_weighted_mean_db'], o['n_only_a'], o['n_only_b']))
    return '\n'.join(lines)


@acoustic_plot_style
def plot_sphere_difference(result, band=None, level_range=None, grid_convention='art'):
    """Map a :func:`compare_spheres` difference on a Lambert equal-area projection.

    Args:
        result: dict from :func:`compare_spheres`.
        band: band center to map (Hz); default the overall difference.
        level_range: (low, high) color range, dB; default symmetric about 0 over
            the largest finite difference.
        grid_convention: grid lines, as :func:`plot_lambert_ea`
            (default 'art').

    Returns:
        matplotlib Figure, drawn with a diverging colormap, red where B is louder.
    """
    if band is None:
        field = result['overall_difference_db']
        label = 'Overall level difference B - A, dB'
    else:
        match = band_index(result['frequency_hz'], band)
        if match is None:
            raise ValueError('no {} Hz band in the comparison'.format(band))
        field = result['difference_db'][:, :, match]
        label = '{:g} Hz level difference B - A, dB'.format(result['frequency_hz'][match])
    if not np.any(np.isfinite(field)):
        raise ValueError('no cell is finite in both spheres')
    if level_range is None:
        largest = float(np.nanmax(np.abs(field)))
        largest = max(np.ceil(largest), 1.0)
        level_range = (-largest, largest)
    theta, phi = np.meshgrid(result['theta_deg'], result['phi_deg'])
    azi, elv = art2umapr(np.radians(phi), np.radians(theta))
    fig, _, _ = plot_lambert_ea(azi, elv, field, level_range, grid_convention=grid_convention,
                                cmap='RdBu_r', colorbar_label=label)
    return fig


def _art_grid(phi_deg, theta_deg):
    """``(phi, theta)`` axes, deg, as given or the AAM writer's defaults."""
    return (np.asarray(AAM_DEFAULT_PHI_DEG if phi_deg is None else phi_deg, dtype=float).ravel(),
            np.asarray(AAM_DEFAULT_THETA_DEG if theta_deg is None else theta_deg, dtype=float).ravel())


def sample_distance_variable(hemisphere, phi_deg=None, theta_deg=None, field='bands_db', pitch_deg=0.0):
    """``SAMPLE_DISTANCE`` of a hemisphere on an ART grid: how far each level was carried.

    For :func:`write_aam_hemisphere_netcdf`'s ``extra_variables``.  The angle on the sphere
    (:func:`gridding.nearest_sample_distance_deg`) from each cell to the nearest sample that
    holds the cell's band: one the ambient gate or a cap took out of a band does not count
    there.  A gridded cell is filled from samples up to 60 deg away in elevation and several
    times that in azimuth, so a finite level does not say it was measured.

    Args:
        hemisphere: a :func:`depropagation.depropagate_hemisphere` result made with
            ``third_octave=True`` and ``return_scattered=True``.
        phi_deg, theta_deg: the ART grid, deg; default the writer's.
        field: the third-octave field, as :func:`node_statistics_variables` takes it.
        pitch_deg: the nose-up pitch, deg, of the frame the grid is in: the flight path
            angle for a sphere filed in the flight-path frame.

    Returns:
        ``{'SAMPLE_DISTANCE': (array, 'DEGREE')}`` shaped (phi, theta, band); 180 for a band
        no sample holds.
    """
    phi, theta = _art_grid(phi_deg, theta_deg)
    TH, PH = np.meshgrid(theta, phi)
    if pitch_deg != 0.0:
        PH, TH = pitch_art_directions(PH, TH, pitch_deg)
    azi, elv = (np.degrees(v) for v in art2umapr(np.radians(PH), np.radians(TH)))
    scattered = hemisphere['scattered']
    held = ~np.isnan(np.asarray(scattered['third_octave'][field], dtype=float))
    distance = np.empty(PH.shape + (held.shape[0],))
    # Most bands hold the same samples; each distinct set is searched once.
    masks, which = np.unique(held, axis=0, return_inverse=True)
    for k, mask in enumerate(masks):
        found = nearest_sample_distance_deg(elv, azi, scattered['elv_deg'][mask], scattered['azi_deg'][mask])
        distance[:, :, np.ravel(which) == k] = found[:, :, None]
    return {'SAMPLE_DISTANCE': (distance, 'DEGREE')}


def isolated_cells(hemisphere, phi_deg=None, theta_deg=None, rise_db=10.0):
    """How many cells of the lower hemisphere stand more than ``rise_db`` dBA over the median of
    their eight neighbors on the ART grid (phi, theta, deg; default the AAM writer's).

    Directivity is smooth on that scale, so such cells are contaminated samples that
    :func:`gridding.transient_samples` did not catch, or a coverage edge.  The rows within
    10 deg of the poles, where one theta step crosses many phi, are left out.
    """
    phi, theta = _art_grid(phi_deg, theta_deg)
    TH, PH = np.meshgrid(theta, phi)
    azi, elv = (np.degrees(v) for v in art2umapr(np.radians(PH), np.radians(TH)))
    frequency, levels = _sample_hemisphere_levels(hemisphere, 'third_octave', azi, np.abs(elv), -np.inf)
    total = power_to_db(np.sum(np.power(10.0, (levels + dBAw(frequency)) / 10.0), axis=-1))
    total[~np.isfinite(total)] = np.nan
    padded = np.pad(total, 1, constant_values=np.nan)
    around = np.stack([padded[1 + i:1 + i + total.shape[0], 1 + j:1 + j + total.shape[1]]
                       for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j])
    judged = (np.isfinite(total) & (np.isfinite(around).sum(axis=0) >= 3)
              & (np.abs(PH) <= 90.0) & (TH >= 10.0) & (TH <= 170.0))
    return int(np.sum(total[judged] - np.nanmedian(around[:, judged], axis=0) > float(rise_db)))
