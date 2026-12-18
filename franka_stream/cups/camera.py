"""One D405 owner, producing calibrated, rectified RGB-D snapshots."""
import hashlib
import json
from pathlib import Path
import threading
import time

import numpy as np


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
            while not self._stop.is_set():
                frames = self._pipeline.wait_for_frames(1000)
                color, depth = frames.get_color_frame(), frames.get_depth_frame()
                if not color or not depth:
                    continue
                if color.get_frame_timestamp_domain() != depth.get_frame_timestamp_domain():
                    raise RuntimeError('D405 RGB and depth timestamp domains differ')
                if abs(color.get_timestamp()-depth.get_timestamp()) > 20:
                    raise RuntimeError('D405 RGB/depth skew exceeds 20 ms')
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
                frame = dict(frame_id=sequence, captured_at=captured_at, arrays=arrays)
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
