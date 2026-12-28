"""Measure a cup's opening, a tube's axis and a standing vessel from whole silhouettes.

A few surface keypoints do not give either: a point on the far rim often reads
the depth of the table behind it, and a point near a tube's end lies short of
that end and one radius off its axis. The image outlines are sharp, so they fix
the shapes, and depth is only read where it is reliable.
"""
from collections import deque

import cv2
import numpy as np

RADIUS_RANGE_M = (.02, .07)
# Rim silhouette to inner edge. Mug walls are about 3-5 mm, paper cups thinner.
WALL_M = .004
BASE_M = .005
OUTLINE_TOLERANCE_M = .003
MINIMUM_ARC_DEG = 110.
BELOW_RIM_M = .006
# D405 depth on a dark mug wall is off by up to about 5 mm.
WALL_TOLERANCE_M = .008
_TRIALS = 600
_SLICE_PX = 4.
_SPOUT_PX = 6.
# A vessel's directions are kept as points this far from its spout.
VESSEL_AXIS_M = .1


def _rays(columns, rows, intrinsic, pose):
    optical = np.column_stack(((columns-intrinsic[0, 2])/intrinsic[0, 0],
                               (rows-intrinsic[1, 2])/intrinsic[1, 1], np.ones(len(columns))))
    return optical @ pose[:3, :3].T


def _on_plane(rays, eye, height):
    return eye[:2]+rays[:, :2]*((height-eye[2])/rays[:, 2])[:, None]


def _pixels(points, intrinsic, pose):
    optical = (points-pose[:3, 3]) @ pose[:3, :3]
    return np.column_stack((intrinsic[0, 0]*optical[:, 0]/optical[:, 2]+intrinsic[0, 2],
                            intrinsic[1, 1]*optical[:, 1]/optical[:, 2]+intrinsic[1, 2]))


def _circle_points(center, radius, angles, height):
    return np.column_stack((center[0]+radius*np.cos(angles), center[1]+radius*np.sin(angles),
                            np.full(len(angles), height)))


def _fit_circles(points):
    """Least-squares circles for one point set (n, 2) or a batch (m, n, 2)."""
    system = np.concatenate((2.*points, np.ones((*points.shape[:-1], 1))), axis=-1)
    solution = np.linalg.pinv(system) @ np.sum(points**2, axis=-1)[..., None]
    center = solution[..., :2, 0]
    return center, np.sqrt(np.maximum(solution[..., 2, 0]+np.sum(center**2, axis=-1), 0.))


def _far_arcs(points, centers, radii, away):
    """Which outline points lie on each circle's far side, and the arc they cover."""
    offset = points[None]-centers[:, None]
    depth = offset @ away
    on = ((np.abs(np.linalg.norm(offset, axis=2)-radii[:, None]) < OUTLINE_TOLERANCE_M)
          & (depth > -.35*radii[:, None]))
    sector = np.floor(np.degrees(np.arctan2(offset @ [-away[1], away[0]], depth))/10.).astype(int)+18
    covered = np.zeros((len(centers), 37), dtype=bool)
    row, column = np.nonzero(on)
    covered[row, sector[row, column]] = True
    return on, 10.*covered.sum(axis=1)


def _fit_rim(outline, inside, wall, eye, height, rng):
    """Circle at one height with the longest far arc on the outline.

    The near wall just below the rim has to lie on the circle too, which rejects
    the lower outline and the edge of an occluder. Each millimeter by which it
    misses counts as much as 5 degrees of arc.
    """
    points = _on_plane(outline, eye, height)
    away = points.mean(axis=0)-eye[:2]
    away /= np.linalg.norm(away)
    band = wall[(wall[:, 2] > height-.018) & (wall[:, 2] < height-.003)]

    def wall_gap(center, radius):
        offset = band[:, :2]-center
        near = offset @ -away > .6*np.linalg.norm(offset, axis=1)
        if np.count_nonzero(near) < 30:
            return np.inf
        return abs(np.median(np.linalg.norm(offset[near], axis=1))-radius)

    trials = points[rng.integers(len(points), size=(_TRIALS, 3))]
    centers, radii = _fit_circles(trials)
    keep = (radii > RADIUS_RANGE_M[0]) & (radii < RADIUS_RANGE_M[1])
    centers, radii = centers[keep], radii[keep]
    arcs = _far_arcs(points, centers, radii, away)[1]
    long = np.flatnonzero(arcs >= MINIMUM_ARC_DEG)
    score = np.array([arcs[i]-5000.*wall_gap(centers[i], radii[i]) for i in long])
    for index in long[np.argsort(-score, kind='stable')]:
        center, radius = centers[index], radii[index]
        if not inside(center, radius, height):
            continue
        for _ in range(4):
            on, arc = _far_arcs(points, center[None], np.array([radius]), away)
            center, radius = _fit_circles(points[on[0]])
        on, arc = _far_arcs(points, center[None], np.array([radius]), away)
        if arc[0] < MINIMUM_ARC_DEG:
            continue
        residual = np.linalg.norm(points[on[0]]-center, axis=1)-radius
        return (center, float(radius), float(arc[0]), float(np.sqrt(np.mean(residual**2))), away,
                float(wall_gap(center, radius)))
    raise ValueError('Not enough of a round rim is visible')


def measure_opening(mask, depth, intrinsic, camera_pose):
    """Return center, inner radius and floor height of one cup, in the base frame.

    ``mask`` is the whole silhouette, including pixels without depth.

    Raises ValueError when the view does not show enough of a round rim, for
    example while the arm covers it; callers keep their previous measurement.
    """
    mask, depth = np.asarray(mask, dtype=bool), np.asarray(depth, dtype=float)
    intrinsic, pose = np.asarray(intrinsic, dtype=float), np.asarray(camera_pose, dtype=float)
    if mask.shape != depth.shape or np.count_nonzero(mask) < 200:
        raise ValueError('Cup is not visible enough to measure its opening')
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    left, top, width, height_px = stats[1+np.argmax(stats[1:count, cv2.CC_STAT_AREA])][:4]
    pad = 8
    top, left = max(0, top-pad), max(0, left-pad)
    window = np.s_[top:top+height_px+2*pad, left:left+width+2*pad]
    corner = np.array([left, top], dtype=float)
    solid = cv2.morphologyEx(mask[window].astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(solid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea)
    solid = cv2.drawContours(np.zeros_like(solid), [contour], -1, 1, cv2.FILLED)
    outline = _rays(*(contour[:, 0].astype(float)+corner).T, intrinsic, pose)
    allowed = cv2.dilate(solid, np.ones((5, 5), np.uint8)).astype(bool)

    local = depth[window]
    usable = cv2.erode(solid, np.ones((3, 3), np.uint8)).astype(bool) & np.isfinite(local) & (local > 0.)
    rows, columns = np.nonzero(usable)
    if len(rows) < 100:
        raise ValueError('Cup is not visible enough to measure its opening')
    surface = np.full((*local.shape, 3), np.nan)
    surface[rows, columns] = (pose[:3, 3]+_rays(columns+corner[0], rows+corner[1], intrinsic, pose)
                              * local[rows, columns, None])

    wall = surface[usable]

    def inside(center, radius, height):
        ring = _circle_points(center, radius, np.linspace(0., 2.*np.pi, 48, endpoint=False), height)
        pixel = np.rint(_pixels(ring, intrinsic, pose)-corner).astype(int)
        valid = np.all((pixel >= 0) & (pixel < allowed.shape[::-1]), axis=1)
        return valid.all() and allowed[pixel[:, 1], pixel[:, 0]].mean() > .95

    def wall_height(center, away, radius, height):
        """Depth reading of the wall seen just below the near rim; its pixel does not depend on height."""
        bearing = np.arctan2(-away[1], -away[0])+np.radians(np.linspace(-50., 50., 21))
        pixel = np.rint(_pixels(_circle_points(center, radius, bearing, height-BELOW_RIM_M),
                                intrinsic, pose)-corner).astype(int)
        near = np.array([surface[np.clip(pixel[:, 1]+dy, 0, local.shape[0]-1),
                                 np.clip(pixel[:, 0]+dx, 0, local.shape[1]-1), 2]
                         for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
        if np.count_nonzero(np.isfinite(near)) < 40:
            raise ValueError('Cup wall depth is missing')
        return float(np.nanmedian(near))

    rng = np.random.default_rng(0)
    top_height = float(np.percentile(wall[:, 2], 95))
    height = top_height
    for _ in range(4):
        center, radius, arc, residual, away, gap = _fit_rim(outline, inside, wall, pose[:3, 3], height, rng)
        change = wall_height(center, away, radius, height)+BELOW_RIM_M-height
        height += change
        if abs(change) < 5e-4:
            break
    if abs(change) > .002 or abs(height-top_height) > .012 or gap > WALL_TOLERANCE_M:
        raise ValueError('Rim does not agree with the measured cup wall')
    # The front wall reaches down to the support; the inner floor lies one base above it.
    offset = wall[:, :2]-center
    distance = np.linalg.norm(offset, axis=1)
    front_wall = (offset @ -away > .7*distance) & (distance > .4*radius) & (distance < 1.2*radius)
    if np.count_nonzero(front_wall) < 50:
        raise ValueError('Cup wall depth is missing')
    floor = float(np.percentile(wall[front_wall, 2], 1))+BASE_M
    if height-floor < .02 or radius <= WALL_M:
        raise ValueError('Measured rim and floor do not form a cup')
    span = np.linalg.norm(pose[:3, 3]-[*center, height])
    return dict(center=np.r_[center, height], radius_m=radius-WALL_M, outer_radius_m=radius, floor_z=floor,
                rim_arc_deg=arc, outline_rms_m=residual,
                area_m2=float(np.count_nonzero(solid)*span**2/(intrinsic[0, 0]*intrinsic[1, 1])))


def measure_tube(mask, depth, intrinsic, camera_pose, tip, top):
    """Ends, axis and radius of a straight tube; ``tip`` and ``top`` only orient it.

    The mask gives the middle line, both ends and the width. Depth along the
    middle gives the distance; its inverse is linear along a straight line.
    """
    pose = np.asarray(camera_pose, dtype=float)
    rows, columns = np.nonzero(mask)
    if len(rows) < 100:
        raise ValueError('Tube is not visible enough to measure')
    pixels = np.column_stack((columns, rows)).astype(float)
    start, end = _pixels(np.array([tip, top], dtype=float), intrinsic, pose)
    origin, along = start, end-start
    if not np.isfinite(along).all() or np.linalg.norm(along) < 20.:
        raise ValueError('Tube is seen end-on')
    for _ in range(4):
        along = along/np.linalg.norm(along)
        across = np.array([-along[1], along[0]])
        s, w = (pixels-origin) @ along, (pixels-origin) @ across
        bins = np.floor(s/_SLICE_PX).astype(int)
        bins -= bins.min()
        low, high = np.full(bins.max()+1, np.inf), np.full(bins.max()+1, -np.inf)
        np.minimum.at(low, bins, w)
        np.maximum.at(high, bins, w)
        center = np.array([np.nan if not np.isfinite(l) else (l+h)/2. for l, h in zip(low, high)])
        width = high-low+1.
        seen = np.isfinite(center)
        typical = np.median(width[seen])
        good = seen & (np.abs(width-typical) < .3*typical)
        place_of_slice = (np.arange(len(center))+.5)*_SLICE_PX+np.floor(s.min()/_SLICE_PX)*_SLICE_PX
        if np.count_nonzero(good) < 8:
            raise ValueError('Tube silhouette is not a straight band')
        slope, offset = _robust_line(place_of_slice[good], center[good], 1.5)
        origin = origin+offset*across
        along = along+slope*across
    middle = np.abs(w) < max(1., typical/4.)
    first, last = s[middle].min(), s[middle].max()
    on_line = middle & np.isfinite(depth[rows, columns]) & (depth[rows, columns] > 0.)
    if np.count_nonzero(on_line) < 40:
        raise ValueError('Tube depth is missing')
    inverse_slope, inverse = _robust_line(s[on_line], 1./depth[rows, columns][on_line], .02)
    place = np.array([first, last])
    ends = origin+place[:, None]*along
    distance = 1./(inverse+inverse_slope*place)
    rays = _rays(ends[:, 0], ends[:, 1], intrinsic, pose)
    surface = pose[:3, 3]+rays*distance[:, None]
    axis = surface[1]-surface[0]
    length = np.linalg.norm(axis)
    axis /= length
    scale = distance/(intrinsic[0, 0]+intrinsic[1, 1])
    radius = float(typical*scale.mean())
    # A cap can be wider than the shaft; the part that enters the cup counts.
    entering = seen & (place_of_slice-first < .05/length*(last-first))
    tip_radius = float(np.percentile(width[entering], 80)*scale[0])
    # The camera sees the near side; the axis lies one radius behind it.
    behind = rays.mean(axis=0)-(rays.mean(axis=0) @ axis)*axis
    surface += radius*behind/np.linalg.norm(behind)
    return dict(tip=surface[0], top=surface[1], radius_m=radius, tip_radius_m=tip_radius, length_m=float(length))


def measure_vessel(mask, depth, intrinsic, camera_pose, spout, back, grip):
    """Spout, pouring direction and height of a vessel that stands on the table.

    ``spout`` and ``back`` are keypoints on its spout and handle, ``grip`` is where
    it will be held. Standing makes its up direction vertical. The spout's distance
    is the median around it, because one pixel at an edge can read the table behind.
    ``length_m`` is the height of the spout above the lowest visible point.
    """
    pose = np.asarray(camera_pose, dtype=float)
    spout, back, grip = (np.asarray(value, dtype=float) for value in (spout, back, grip))
    rows, columns = np.nonzero(mask)
    pixel = _pixels(spout[None], intrinsic, pose)[0]
    read = depth[rows, columns]
    valid = np.isfinite(read) & (read > 0.)
    near = valid & (np.hypot(columns-pixel[0], rows-pixel[1]) < _SPOUT_PX)
    if np.count_nonzero(valid) < 100 or np.count_nonzero(near) < 10:
        raise ValueError('Vessel or its spout is not visible enough to measure')
    spout = pose[:3, 3]+_rays(pixel[:1], pixel[1:], intrinsic, pose)[0]*np.median(read[near])
    surface = pose[:3, 3]+_rays(columns[valid], rows[valid], intrinsic, pose)*read[valid, None]
    height = float(spout[2]-np.percentile(surface[:, 2], 1))
    forward = (spout-back)*[1., 1., 0.]
    reach = np.linalg.norm(forward)
    if height < .02 or reach < .03:
        raise ValueError('Spout and handle do not give a pouring direction')
    return dict(tip=spout, top=spout+[0., 0., VESSEL_AXIS_M], ahead=spout+forward/reach*VESSEL_AXIS_M,
                grip=grip, length_m=height)


def _robust_line(x, y, tolerance):
    """Slope and intercept through most points; the rest are dropped."""
    keep = np.ones(len(x), dtype=bool)
    for scale in (np.inf, 8., 4., 2., 1., 1.):
        keep = np.abs(y-np.median(y) if scale == np.inf else y-slope*x-offset) <= (
            np.inf if scale == np.inf else max(scale*tolerance, 1e-12))
        if np.count_nonzero(keep) < 6:
            raise ValueError('Tube measurement is not consistent')
        slope, offset = np.polyfit(x[keep], y[keep], 1)
    return slope, offset


class OpeningTrack:
    """The opening of one standing cup, measured while the view is clear.

    Something in front of the cup can leave a plausible wrong circle in every
    frame. It also hides part of the silhouette, so after the first measurement
    only a view of the same whole cup can move it, in five agreeing frames.
    """
    FRAMES, SPREAD_M, MOVED_M = 5, .006, .008
    RADIUS_M, HEIGHT_M, AREA_SHARE = .005, .010, .04

    def __init__(self):
        self.value = None
        self.recent = deque(maxlen=self.FRAMES)

    def _same_cup(self, opening):
        value = self.value
        return (abs(opening['outer_radius_m']-value['outer_radius_m']) <= self.RADIUS_M
                and abs(opening['center'][2]-value['center'][2]) <= self.HEIGHT_M
                and abs(opening['area_m2']/value['area_m2']-1.) <= self.AREA_SHARE)

    def add(self, opening):
        """Take one measurement; return True when the accepted opening changed."""
        if self.value is not None and not self._same_cup(opening):
            return False
        self.recent.append(opening)
        if len(self.recent) < self.FRAMES:
            return False
        centers = np.array([item['center'] for item in self.recent], dtype=float)
        center = np.median(centers, axis=0)
        if (np.linalg.norm(centers-center, axis=1).max() > self.SPREAD_M
                or np.ptp([item['outer_radius_m'] for item in self.recent]) > self.RADIUS_M):
            return False
        if self.value is not None and np.linalg.norm(center-self.value['center']) <= self.MOVED_M:
            return False
        self.value = dict(center=center, **{key: float(np.median([item[key] for item in self.recent]))
                                            for key in ('radius_m', 'outer_radius_m', 'floor_z', 'area_m2')})
        return True
