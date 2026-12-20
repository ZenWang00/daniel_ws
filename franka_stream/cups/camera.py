"""One D405 owner, producing calibrated, rectified RGB-D snapshots."""
from collections import deque
import hashlib
import json
from pathlib import Path
import threading
import time

import numpy as np


class StartupStability:
    """Check temporal settling, not whether a scene is correctly exposed.

    Observe captured frames in the camera thread, never UI polling calls. A
    window range catches slow exposure drift that adjacent-frame tests miss.
    """
    def __init__(self):
        self.minimum_frames = 30
        self.minimum_seconds = 2.
        self.window = deque(maxlen=15)
        self.first_at = None
        self.last_id = None
        self.frames = 0

    def observe(self, frame_id, captured_at, rgb, depth, sensor_metadata):
        if self.last_id is not None and frame_id <= self.last_id:
            raise ValueError('Camera stability requires new, increasing frame IDs')
        self.last_id = frame_id
        self.frames += 1
        if self.first_at is None:
            self.first_at = captured_at
        # A fixed sampling grid keeps this inexpensive at 1280x720. Include
        # channel means and brightness percentiles, not a brightness ceiling.
        sample = rgb[::8, ::8].astype(np.float32)
        means = sample.mean(axis=(0, 1))
        brightness = sample.mean(axis=2)
        features = np.r_[means, np.percentile(brightness, [10, 50, 90])]
        valid_depth = float(np.mean(np.isfinite(depth) & (depth > 0)))
        exposure = {f'{stream}.{name}': values[name]
                    for stream, values in sensor_metadata.items()
                    for name in ('actual_exposure', 'gain_level', 'auto_exposure') if name in values}
        if (not valid_depth or (self.window and
                (exposure.keys() != self.window[-1][2].keys()
                 or captured_at - self.window[-1][3] > .5))):
            self.window.clear()
        if valid_depth:
            self.window.append((features, valid_depth, exposure, captured_at))
        image_range = (float(np.ptp(np.stack([x[0] for x in self.window]), axis=0).max())
                       if self.window else None)
        depth_range = float(np.ptp([x[1] for x in self.window])) if self.window else None
        metadata_stable = True
        for key in exposure:
            values = np.array([x[2][key] for x in self.window], dtype=float)
            if not len(values):
                metadata_stable = False
            elif key.endswith('.auto_exposure'):
                metadata_stable &= bool(np.ptp(values) == 0)
            else:
                metadata_stable &= bool(np.ptp(values) <= max(1., abs(np.median(values))*.05))
        elapsed = captured_at - self.first_at
        ready = (self.frames >= self.minimum_frames and elapsed >= self.minimum_seconds
                 and len(self.window) == self.window.maxlen and image_range <= 4.
                 and depth_range <= .03 and metadata_stable)
        return dict(ready=bool(ready), frames_observed=self.frames, elapsed_seconds=elapsed,
                    window_frames=len(self.window), required_window_frames=self.window.maxlen,
                    minimum_frames=self.minimum_frames, minimum_seconds=self.minimum_seconds,
                    brightness_range=image_range, brightness_range_limit=4.,
                    mean_rgb=means.tolist(), valid_depth_fraction=valid_depth,
                    depth_fraction_range=depth_range, depth_fraction_range_limit=.03,
                    metadata_fields=sorted(exposure), metadata_stable=bool(metadata_stable),
                    metadata_relative_range_limit=.05,
                    basis='image_depth_and_metadata' if exposure else 'image_and_depth_only')


def sensor_metadata(frame):
    """Read optional per-frame metadata without changing camera settings."""
    import pyrealsense2 as rs
    result = dict(frame_number=int(frame.get_frame_number()), timestamp_ms=float(frame.get_timestamp()))
    for name in ('actual_exposure', 'gain_level', 'auto_exposure'):
        key = getattr(rs.frame_metadata_value, name)
        try:
            if frame.supports_frame_metadata(key):
                result[name] = int(frame.get_frame_metadata(key))
        except RuntimeError:
            # Metadata is not available on every host/backend; the temporal
            # image/depth checks still apply and the saved record names them.
            pass
    return result


def rectification_map(intrinsics):
    """Ideal pinhole pixels -> native color pixels, matching librealsense 2.59.2.

    The D405 reports inverse_brown_conrady. OpenCV's standard Brown model
    differs in its tangential terms; use the SDK projection convention here.
    https://github.com/realsenseai/librealsense/blob/v2.59.2/src/rs.cpp
    """
    i = intrinsics
    model = i['distortion_model'].split('.')[-1]
    if model not in ('none', 'brown_conrady', 'inverse_brown_conrady', 'modified_brown_conrady'):
        raise ValueError(f'Unsupported color distortion model: {model}')
    v, u = np.indices((i['height'], i['width']), dtype=np.float32)
    x, y = (u-i['ppx'])/i['fx'], (v-i['ppy'])/i['fy']
    if model != 'none':
        k1, k2, p1, p2, k3 = i['coeffs']
        r2 = x*x+y*y
        f = 1+k1*r2+k2*r2*r2+k3*r2*r2*r2
        xf, yf = x*f, y*f
        if model in ('inverse_brown_conrady', 'modified_brown_conrady'):
            x, y = xf, yf
        dx = xf + 2*p1*x*y + p2*(r2+2*x*x)
        dy = yf + 2*p2*x*y + p1*(r2+2*y*y)
        x, y = dx, dy
    return (x*i['fx']+i['ppx']).astype('float32'), (y*i['fy']+i['ppy']).astype('float32')


def raster_depth(points_color, intrinsic, shape):
    """Z-buffer measured native depth onto a virtual pinhole color image.

    No interpolated/fabricated depth is used for keypoints or grasp seeds.
    """
    h, w = shape
    points = np.asarray(points_color)
    valid = np.isfinite(points).all(axis=1) & (points[:, 2] > 0)
    xyz = points[valid]
    uv = xyz[:, :2] / xyz[:, 2, None]
    uv = uv * [intrinsic[0, 0], intrinsic[1, 1]] + intrinsic[:2, 2]
    pixels = np.floor(uv + .5).astype(np.int64)
    inside = (pixels[:, 0] >= 0) & (pixels[:, 0] < w) & (pixels[:, 1] >= 0) & (pixels[:, 1] < h)
    pixels, xyz = pixels[inside], xyz[inside]
    depth = np.full(h*w, np.inf, dtype=np.float32)
    np.minimum.at(depth, pixels[:, 1]*w+pixels[:, 0], xyz[:, 2])
    depth[~np.isfinite(depth)] = 0
    return depth.reshape(h, w)


def load_calibration(path):
    from pencil_mugs_capture import validate_camera
    payload = Path(path).read_bytes()
    calibration = json.loads(payload)
    # Existing validation verifies the actual rigid transform and units.
    validate_camera(calibration, calibration['camera']['serial'], calibration['camera']['intrinsics'])
    if calibration['frames']['base'] not in ('base', 'fr3_link0'):
        raise ValueError('Cup runtime expects calibration in the Franka base frame')
    if calibration['frames']['camera'] != 'color_optical':
        raise ValueError('Calibration must be in the D405 color optical frame')
    return calibration, hashlib.sha256(payload).hexdigest()


class D405:
    def __init__(self, calibration_path):
        self.calibration, self.calibration_sha256 = load_calibration(calibration_path)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._latest = self._error = None
        self._thread = self._pipeline = None
        self.manifest = dict(calibration_sha256=self.calibration_sha256,
                             baseline_id=self.calibration.get('baseline_id'),
                             calibration_status=self.calibration.get('status'),
                             physical_accuracy_verified=self.calibration.get('physical_accuracy_verified', False),
                             rectified_color=True, depth_source='native_depth_to_color_optical_z_buffer')

    def start(self):
        import pyrealsense2 as rs
        from pencil_mugs_capture import intrinsics_record, validate_camera
        ci = self.calibration['camera']['intrinsics']
        serial = self.calibration['camera']['serial']
        found = [d.get_info(rs.camera_info.serial_number) for d in rs.context().query_devices()]
        if serial not in found:
            raise RuntimeError(f'Calibration camera {serial} is not connected; found {found}. '
                               'Use the calibration for this physical camera and mount.')
        self._pipeline = rs.pipeline()
        config = rs.config()
        config.enable_device(serial)
        config.enable_stream(rs.stream.color, ci['width'], ci['height'], rs.format.bgr8, 30)
        config.enable_stream(rs.stream.depth, ci['width'], ci['height'], rs.format.z16, 30)
        try:
            profile = self._pipeline.start(config)
            color = profile.get_stream(rs.stream.color)
            depth = profile.get_stream(rs.stream.depth)
            actual = intrinsics_record(color)
            validate_camera(self.calibration, serial, actual)
            self._map = rectification_map(actual)
            self._intrinsic = np.array([[actual['fx'], 0, actual['ppx']],
                                       [0, actual['fy'], actual['ppy']], [0, 0, 1.]])
            ext = depth.get_extrinsics_to(color)
            self._depth_rotation = np.asarray(ext.rotation).reshape(3, 3, order='F')
            self._depth_translation = np.asarray(ext.translation)
            self._pointcloud = rs.pointcloud()
            self.manifest.update(serial=serial, native_color_intrinsics=actual)
            self._thread = threading.Thread(target=self._loop, name='cup-d405', daemon=True)
            self._thread.start()
            return self
        except BaseException:
            self.close()
            raise

    def _loop(self):
        import cv2
        try:
            sequence = 0
            stability = StartupStability()
            last_numbers = None
            while not self._stop.is_set():
                frames = self._pipeline.wait_for_frames(1000)
                color, depth = frames.get_color_frame(), frames.get_depth_frame()
                if not color or not depth:
                    continue
                if color.get_frame_timestamp_domain() != depth.get_frame_timestamp_domain():
                    raise RuntimeError('D405 RGB and depth timestamp domains differ')
                if abs(color.get_timestamp()-depth.get_timestamp()) > 20:
                    raise RuntimeError('D405 RGB/depth skew exceeds 20 ms')
                numbers = (color.get_frame_number(), depth.get_frame_number())
                if last_numbers is not None and any(n <= old for n, old in zip(numbers, last_numbers)):
                    continue
                last_numbers = numbers
                captured_at = time.monotonic()
                cloud = self._pointcloud.calculate(depth)
                native = np.asanyarray(cloud.get_vertices()).view(np.float32).reshape(-1, 3)
                xyz = native @ self._depth_rotation.T + self._depth_translation
                xyz[native[:, 2] <= 0] = np.nan
                rgb = cv2.cvtColor(np.asanyarray(color.get_data()), cv2.COLOR_BGR2RGB)
                rgb = cv2.remap(rgb, *self._map, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                arrays = dict(rgb=rgb, depth=raster_depth(xyz, self._intrinsic, rgb.shape[:2]),
                              intrinsic=self._intrinsic.copy(),
                              T_base_camera=np.asarray(self.calibration['T_base_camera']))
                for a in arrays.values():
                    a.setflags(write=False)
                sequence += 1
                metadata = dict(color=sensor_metadata(color), depth=sensor_metadata(depth))
                settled = stability.observe(sequence, captured_at, rgb, arrays['depth'], metadata)
                frame = dict(frame_id=sequence, captured_at=captured_at, arrays=arrays,
                             sensor_metadata=metadata, startup_stability=settled)
                with self._lock:
                    self._latest = frame
        except Exception as exc:
            if not self._stop.is_set():
                with self._lock:
                    self._error = exc

    def latest(self):
        with self._lock:
            if self._error is not None:
                raise self._error
            return self._latest

    def latest_stable(self):
        frame = self.latest()
        if (frame is not None and frame['startup_stability']['ready']
                and time.monotonic() - frame['captured_at'] <= .5):
            return frame
        return None

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.)
        if self._pipeline is not None:
            try:
                self._pipeline.stop()
            except RuntimeError:
                pass
            self._pipeline = None
