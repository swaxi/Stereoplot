# -*- coding: utf-8 -*-
"""Structural analysis of orientation data, independent of Qt/QGIS.

Orientations are handled as unit vectors in mplstereonet's Cartesian frame
(sph2cart of the stereonet longitude/latitude), in which +x is vertical
down: a vector with x >= 0 points into the lower hemisphere. Planes are
represented by their poles. All statistics are axial (a line and its
opposite are the same orientation) unless stated otherwise.
"""

import math

import numpy as np

from .mplstereonet import stereonet_math as smath


# --------------------------------------------------------------------------
# Conversions
# --------------------------------------------------------------------------

def to_vectors(kind, values1, values2):
    """(n, 3) unit vectors of poles ('planes': strikes, dips) or lines
    ('lines': plunges, bearings)."""
    convert = smath.pole if kind == 'planes' else smath.line
    lon, lat = convert(np.asarray(values1, dtype=float), np.asarray(values2, dtype=float))
    return np.column_stack(smath.sph2cart(np.ravel(lon), np.ravel(lat)))


def lower(vector):
    """The same axis, pointing into the lower hemisphere (x >= 0)."""
    vector = np.asarray(vector, dtype=float)
    return -vector if vector[0] < 0 else vector


def as_line(vector):
    """(plunge, trend) of an axis."""
    plunge, trend = smath.geographic2plunge_bearing(*smath.cart2sph(*lower(vector)))
    return float(plunge[0]), float(trend[0]) % 360.0


def as_plane(pole):
    """(strike, dip) (right-hand rule) of the plane with this pole."""
    strike, dip = smath.geographic2pole(*smath.cart2sph(*lower(pole)))
    return float(strike[0]) % 360.0, float(dip[0])


def axial_angle(a, b):
    """Angle in degrees (0-90) between two axes."""
    cosine = abs(float(np.dot(a, b))) / (np.linalg.norm(a) * np.linalg.norm(b))
    return math.degrees(math.acos(min(1.0, cosine)))


def format_line(vector):
    plunge, trend = as_line(vector)
    return f"{plunge:02.0f}→{trend:03.0f}"


def format_plane(pole):
    strike, dip = as_plane(pole)
    return f"{strike:03.0f}/{dip:02.0f}"


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------

def orientation_tensor(vectors):
    """Eigenvalues (descending, summing to 1) and matching eigenvectors
    (columns) of the orientation tensor."""
    vectors = np.asarray(vectors, dtype=float)
    values, axes = np.linalg.eigh(vectors.T @ vectors / len(vectors))
    order = values.argsort()[::-1]
    values = np.clip(values[order], 0.0, None)
    return values / values.sum(), axes[:, order]


def fisher(vectors, confidence=95.0):
    """Axial Fisher statistics: (mean axis, R/n, kappa, alpha95 in degrees).
    The vectors are first flipped towards the principal axis so that
    opposite ends of the same axis don't cancel out. kappa and alpha95 are
    None for fewer than two measurements (alpha95 also when undefined)."""
    vectors = np.asarray(vectors, dtype=float)
    n = len(vectors)
    principal = orientation_tensor(vectors)[1][:, 0]
    aligned = vectors * np.where(vectors @ principal < 0, -1.0, 1.0)[:, None]
    resultant = aligned.sum(axis=0)
    r = float(np.linalg.norm(resultant))
    mean = resultant / r if r > 0 else principal
    if n < 2 or n - r <= 1e-12:
        return mean, r / n, None, (0.0 if n >= 2 else None)
    kappa = (n - 1.0) / (n - r)
    p = (100.0 - confidence) / 100.0
    cosine = 1.0 - (n - r) / r * ((1.0 / p) ** (1.0 / (n - 1.0)) - 1.0)
    alpha95 = math.degrees(math.acos(cosine)) if -1.0 <= cosine <= 1.0 else None
    return mean, r / n, kappa, alpha95


def fabric_shape(eigenvalues):
    """Woodcock (1977) K and C, and Vollmer (1990) P, G, R of normalised
    eigenvalues S1 >= S2 >= S3. K is inf for a perfect cluster (S2 = S3)."""
    s1, s2, s3 = (max(float(v), 1e-12) for v in eigenvalues)
    log12, log23 = math.log(s1 / s2), math.log(s2 / s3)
    k = log12 / log23 if log23 > 1e-12 else math.inf
    return {'K': k, 'C': math.log(s1 / s3), 'P': s1 - s2, 'G': 2.0 * (s2 - s3), 'R': 3.0 * s3,
            'ln(S1/S2)': log12, 'ln(S2/S3)': log23}


def fabric_type(k):
    return 'cluster' if k > 1.1 else 'girdle' if k < 0.9 else 'transitional'


def category_statistics(kind, values1, values2):
    """Summary statistics of one set of planes or lines (see fisher(),
    orientation_tensor(), fabric_shape()). None without data."""
    if len(values1) == 0:
        return None
    vectors = to_vectors(kind, values1, values2)
    mean, r_bar, kappa, alpha95 = fisher(vectors)
    eigenvalues, axes = orientation_tensor(vectors)
    stats = {'n': len(vectors), 'mean': mean, 'R_bar': r_bar, 'kappa': kappa, 'alpha95': alpha95,
             'eigenvalues': eigenvalues, 'axes': axes}
    stats.update(fabric_shape(eigenvalues) if len(vectors) >= 3 else {})
    return stats


# --------------------------------------------------------------------------
# Sets (spherical k-means)
# --------------------------------------------------------------------------

def _principal_axis(vectors):
    return orientation_tensor(vectors)[1][:, 0]


def _kmeans_once(vectors, centers, max_iterations=100):
    labels = None
    for _ in range(max_iterations):
        new_labels = np.abs(vectors @ centers.T).argmax(axis=1)
        if labels is not None and np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for i in range(len(centers)):
            members = vectors[labels == i]
            if len(members):
                centers[i] = _principal_axis(members)
    cost = float(np.sum(1.0 - np.abs(vectors @ centers.T).max(axis=1)))
    return centers, labels, cost


def find_sets(kind, values1, values2, count, restarts=12, seed=0):
    """Split orientations into `count` sets by axial spherical k-means
    (k-means++ starts, best of `restarts`; deterministic).

    Returns (centres as an array of axes, set index per measurement), sets
    numbered by decreasing size."""
    vectors = to_vectors(kind, values1, values2)
    count = max(1, min(int(count), len(vectors)))
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(restarts):
        centers = [vectors[rng.integers(len(vectors))]]
        while len(centers) < count:
            distance = np.clip(1.0 - np.abs(vectors @ np.array(centers).T).max(axis=1), 0.0, None)
            weights = distance / distance.sum() if distance.sum() > 0 else None
            centers.append(vectors[rng.choice(len(vectors), p=weights)])
        result = _kmeans_once(vectors, np.array(centers, dtype=float))
        if best is None or result[2] < best[2]:
            best = result
    centers, labels, _cost = best
    order = np.argsort([-np.sum(labels == i) for i in range(count)], kind='stable')
    rank = np.empty(count, dtype=int)
    rank[order] = np.arange(count)
    return centers[order], rank[labels]


# --------------------------------------------------------------------------
# Fold analysis
# --------------------------------------------------------------------------

FLEUTY_INTERLIMB = ((120, 'gentle'), (70, 'open'), (30, 'close'), (5, 'tight'), (-1, 'isoclinal'))
FLEUTY_PLUNGE = ((80, 'vertical'), (60, 'steeply plunging'), (30, 'moderately plunging'),
                 (10, 'gently plunging'), (-1, 'sub-horizontal'))
FLEUTY_AXIAL_DIP = ((80, 'upright'), (60, 'steeply inclined'), (30, 'moderately inclined'),
                    (10, 'gently inclined'), (-1, 'recumbent'))


def fleuty(value, classes):
    return next(name for threshold, name in classes if value >= threshold)


def fold_analysis(strikes, dips, bootstrap=300, seed=0):
    """Cylindrical fold analysis of folded planes (Ramsay, 1967; Fleuty, 1964).

    - fold axis: pole to the best-fit (pi) girdle of the poles, i.e. the
      smallest eigenvector, with a 95% confidence cone from bootstrapping;
    - limbs: the poles split in two sets (find_sets); mean limb planes;
    - interlimb angle: 180 - the angle between the limb poles, both taken
      in the lower hemisphere (upright to inclined folds);
    - axial plane: the plane containing the fold axis and bisecting the
      limbs (the steeper bisector for upright folds).
    Returns a dict, or None with fewer than 4 planes."""
    if len(strikes) < 4:
        return None
    poles = to_vectors('planes', strikes, dips)
    eigenvalues, axes = orientation_tensor(poles)
    axis = lower(axes[:, 2])
    rng = np.random.default_rng(seed)
    spread = [axial_angle(axis, orientation_tensor(poles[rng.integers(0, len(poles), len(poles))])[1][:, 2])
              for _ in range(bootstrap)]
    cone = float(np.percentile(spread, 95))

    centres, labels = find_sets('planes', strikes, dips, 2)
    limb1, limb2 = (lower(c) for c in centres)
    between = math.degrees(math.acos(float(np.clip(limb1 @ limb2, -1.0, 1.0))))
    interlimb = 180.0 - between
    bisector = limb1 - limb2
    bisector -= (bisector @ axis) * axis  # keep the fold axis in the axial plane
    axial_pole = bisector / np.linalg.norm(bisector) if np.linalg.norm(bisector) > 1e-9 else None

    plunge, _trend = as_line(axis)
    result = {
        'n': len(poles), 'axis': axis, 'axis_cone': cone, 'girdle_pole': axis,
        'eigenvalues': eigenvalues, 'limbs': (limb1, limb2),
        'limb_counts': (int(np.sum(labels == 0)), int(np.sum(labels == 1))),
        'interlimb': interlimb, 'interlimb_class': fleuty(interlimb, FLEUTY_INTERLIMB),
        'plunge_class': fleuty(plunge, FLEUTY_PLUNGE), 'axial_pole': axial_pole,
    }
    if axial_pole is not None:
        result['axial_class'] = fleuty(as_plane(axial_pole)[1], FLEUTY_AXIAL_DIP)
    result.update(fabric_shape(eigenvalues))
    return result


def describe_fold(fold):
    """Multi-line text summary of fold_analysis()."""
    lines = [
        f"Fold axis (π-axis): {format_line(fold['axis'])} ± {fold['axis_cone']:.0f}° (95%), "
        f"{fold['plunge_class']}",
        f"Best-fit girdle: {format_plane(fold['girdle_pole'])}  "
        f"(K = {fold['K']:.2f}, {fabric_type(fold['K'])}; C = {fold['C']:.2f})",
        f"Limbs: {format_plane(fold['limbs'][0])} (n = {fold['limb_counts'][0]}), "
        f"{format_plane(fold['limbs'][1])} (n = {fold['limb_counts'][1]})",
        f"Interlimb angle: {fold['interlimb']:.0f}° ({fold['interlimb_class']})",
    ]
    if fold['axial_pole'] is not None:
        lines.append(f"Axial plane: {format_plane(fold['axial_pole'])} ({fold['axial_class']})")
    lines.append(f"n = {fold['n']} planes")
    return '\n'.join(lines)


# --------------------------------------------------------------------------
# Intersections and angles
# --------------------------------------------------------------------------

def compare(kind_a, vector_a, kind_b, vector_b):
    """Relationship between two orientations ('plane' given by its pole,
    or 'line'). Returns (text, drawable) where drawable is ('line', axis)
    or ('plane', pole) or None."""
    if kind_a == 'plane' and kind_b == 'plane':
        intersection = np.cross(vector_a, vector_b)
        if np.linalg.norm(intersection) < 1e-9:
            return "The two planes are parallel.", None
        angle = axial_angle(vector_a, vector_b)
        return (f"Intersection lineation: {format_line(intersection)}\n"
                f"Angle between the planes: {angle:.1f}° (and {180 - angle:.1f}°)"), ('line', intersection)
    if kind_a == 'line' and kind_b == 'line':
        angle = axial_angle(vector_a, vector_b)
        normal = np.cross(vector_a, vector_b)
        if np.linalg.norm(normal) < 1e-9:
            return "The two lines are parallel.", None
        return (f"Angle between the lines: {angle:.1f}°\n"
                f"Plane containing both: {format_plane(normal)}"), ('plane', normal)
    line, pole = (vector_a, vector_b) if kind_a == 'line' else (vector_b, vector_a)
    angle = 90.0 - axial_angle(line, pole)
    projection = line - (line @ pole) * pole / (pole @ pole)
    if np.linalg.norm(projection) < 1e-9:
        return "The line is perpendicular to the plane (parallel to its pole).", None
    strike, _dip = as_plane(pole)
    strike_vector = to_vectors('lines', [0.0], [strike])[0]
    projection = lower(projection / np.linalg.norm(projection))
    rake = math.degrees(math.acos(float(np.clip(projection @ strike_vector, -1.0, 1.0))))
    return (f"Angle between the line and the plane: {angle:.1f}°\n"
            f"Projection of the line onto the plane: {format_line(projection)} "
            f"(rake {rake:.0f}° from the strike)"), ('line', projection)


# --------------------------------------------------------------------------
# Data quality
# --------------------------------------------------------------------------

def quality_issues(record, tolerance=10.0):
    """Problems of one feature's measurements.

    `record` holds 'raw' {label: value} for the range checks ('kind' of
    each label: 'azimuth' or 'inclination', given as 'raw_kinds'), and the
    lineation ('line': (plunge, trend)) with the plane it lies on
    ('plane': (strike, dip)) when both exist."""
    issues = []
    for label, value in record.get('raw', {}).items():
        if record['raw_kinds'][label] == 'inclination' and not 0.0 <= value <= 90.0:
            issues.append(f"{label} {value:g} outside 0-90°")
        elif record['raw_kinds'][label] == 'azimuth' and not 0.0 <= value <= 360.0:
            issues.append(f"{label} {value:g} outside 0-360°")
    line, plane = record.get('line'), record.get('plane')
    if line and plane and 0 <= line[0] <= 90 and 0 <= plane[1] <= 90:
        if line[0] > plane[1] + 0.5:
            issues.append(f"plunge {line[0]:g}° > dip {plane[1]:g}° of its plane")
        misfit = 90.0 - axial_angle(to_vectors('lines', [line[0]], [line[1]])[0],
                                    to_vectors('planes', [plane[0]], [plane[1]])[0])
        if misfit > tolerance:
            issues.append(f"lineation {misfit:.1f}° off its plane")
    return issues
