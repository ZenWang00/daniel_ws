"""Project experiment geometry into the rectified D405 image."""
import colorsys
import numpy as np


def project(points_base, intrinsic, T_base_camera):
    points = np.asarray(points_base, dtype=float).reshape(-1, 3)
    t = np.asarray(T_base_camera)
    optical = (points-t[:3, 3]) @ t[:3, :3]
    valid = np.isfinite(optical).all(axis=1) & (optical[:, 2] > .001)
    pixels = np.full((len(points), 2), np.nan)
    projected = optical[valid] @ np.asarray(intrinsic).T
    pixels[valid] = projected[:, :2]/projected[:, 2, None]
    return pixels, valid


def input_mapping(T_base_camera):
    right = np.asarray(T_base_camera)[:2, 0]
    if np.linalg.norm(right) < 1e-6:
        raise ValueError('Camera right has no valid base-plane projection')
    right = right/np.linalg.norm(right)
    return np.column_stack((right, [-right[1], right[0]]))


def input_axis_pixels(intrinsic, T_base_camera, mapping):
    # At the optical center perspective introduces no translation-dependent skew.
    directions_base = np.vstack((mapping, np.zeros(2)))
    directions_camera = np.asarray(T_base_camera)[:3, :3].T @ directions_base
    return np.asarray(intrinsic)[:2, :2] @ directions_camera[:2]


def color(slot):
    rgb = colorsys.hsv_to_rgb((.52 + slot*.381966) % 1., .8, 1.)
    return tuple(int(255*x) for x in rgb[::-1])


def grasp_segments(grasp):
    r = np.asarray(grasp['rotation_world'])
    axis, lateral = r[:, 0], r[:, 1]
    tip = np.asarray(grasp['center_world']) + grasp['depth_m']*axis
    heel, half = tip-.06*axis, lateral*grasp['width_m']/2
    return [(heel-half, tip-half), (heel+half, tip+half), (heel-half, heel+half),
            (heel, heel-.03*axis),
            (np.asarray(grasp['pregrasp_pose_world'])[:3], np.asarray(grasp['close_pose_world'])[:3])]


def render(frame, *, ids=(), points=None, grasps=(), confidence=None, selected=None,
           locked=None, phase='initializing', live=False, enabled=False, status='',
           tracking_age=None, mapping=None, markers=(), outlines=(),
           controls='Stick move | A capture | B refresh grasps | Q/Esc exit'):
    import cv2
    arrays = frame['arrays']
    image = cv2.cvtColor(arrays['rgb'], cv2.COLOR_RGB2BGR)
    h, w = image.shape[:2]
    k, t = arrays['intrinsic'], arrays['T_base_camera']

    def pixel(point):
        uv, valid = project([point], k, t)
        if not valid[0] or np.any(np.abs(uv[0]) > 1e7):
            return None
        return tuple(np.round(uv[0]).astype(int))

    def line(a, b, c, thickness=2):
        pa, pb = pixel(a), pixel(b)
        if pa is not None and pb is not None:
            ok, pa, pb = cv2.clipLine((0, 0, w, h), pa, pb)
            if ok:
                cv2.line(image, pa, pb, c, thickness, cv2.LINE_AA)

    def text(value, xy, c=(255, 255, 255), scale=.5):
        cv2.putText(image, str(value), xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(image, str(value), xy, cv2.FONT_HERSHEY_SIMPLEX, scale, c, 1, cv2.LINE_AA)

    points = np.full((len(ids), 3), np.nan) if points is None else np.asarray(points)
    if points.shape != (len(ids), 3) or len(grasps) not in (0, len(ids)):
        raise ValueError('Display identities and geometry do not match')
    for i, identifier in enumerate(ids):
        c = color(i)
        if locked is not None and locked != i:
            c = tuple(v//2 for v in c)
        if grasps:
            for a, b in grasp_segments(grasps[i]):
                line(a, b, c, 3 if i == selected else 1)
            for field, label in [('pregrasp_pose_world', 'pre'), ('close_pose_world', 'grasp')]:
                xy = pixel(np.asarray(grasps[i][field])[:3])
                if xy is not None and 0 <= xy[0] < w and 0 <= xy[1] < h:
                    cv2.drawMarker(image, xy, c, cv2.MARKER_CROSS, 12, 2)
                    offset = -25 if label == 'pre' else 23
                    text(f'{label} #{identifier}', (xy[0]+10, xy[1]+offset), c, .4)
        xy = pixel(points[i])
        if xy is not None and 0 <= xy[0] < w and 0 <= xy[1] < h:
            cv2.circle(image, xy, 6, c, -1, cv2.LINE_AA)
            text(f'#{identifier}', (xy[0]+8, xy[1]-8), c)
    for outline in outlines:
        # One OpenCV call per outline: each call can wait for a busy Python thread.
        uv, valid = project(outline, k, t)
        if valid.all() and np.all(np.abs(uv) < 1e5):
            cv2.polylines(image, [np.round(uv).astype(np.int32)], False, (255, 220, 80), 2, cv2.LINE_AA)
    for label, point in markers:
        xy = pixel(point)
        if xy is not None and 0 <= xy[0] < w and 0 <= xy[1] < h:
            cv2.drawMarker(image, xy, (255, 220, 80), cv2.MARKER_CROSS, 10, 1)
            text(label, (xy[0]+7, xy[1]+14), (255, 220, 80), .35)
    input_status = 'ready' if enabled else 'center stick'
    text(('LIVE' if live else 'PREVIEW - no commands') + f' | {phase} | input: {input_status}', (12, 24))
    text(status[:155], (12, 48), (150, 240, 255), .45)
    if tracking_age is not None:
        text(f'keypoint observation age {tracking_age:.2f}s', (12, 70), scale=.4)
    columns = max(1, w//180)
    for i, identifier in enumerate(ids):
        value = '' if confidence is None else f'{confidence[i]:.1%}'
        lost = ' lost' if not np.isfinite(points[i]).all() else ''
        text(f'#{identifier} intent {value}{lost}', (12+(i % columns)*180, 95+(i//columns)*23), color(i), .45)
    mapping = input_mapping(t) if mapping is None else mapping
    vectors = input_axis_pixels(k, t, mapping)
    origin = np.array([90, h-80])
    cv2.rectangle(image, (0, h-155), (210, h), (30, 30, 30), -1)
    for i, label in enumerate(('stick +X', 'stick +Y')):
        direction = vectors[:, i]
        norm = np.linalg.norm(direction)
        if norm < 1e-6:
            text(label+' edge-on', (12, h-130+i*20), scale=.35)
            continue
        end = np.round(origin+45*direction/norm).astype(int)
        c = (70, 90, 255) if i == 0 else (90, 255, 90)
        cv2.arrowedLine(image, tuple(origin), tuple(end), c, 2, cv2.LINE_AA, tipLength=.2)
        text(label, tuple(end+[5, -6]), c, .38)
    text(controls, (12, h-12), scale=.43)
    return image
