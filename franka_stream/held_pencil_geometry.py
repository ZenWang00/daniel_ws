"""Measured held-object geometry for the real FR3 preparation path.

Pure mathematics, no ROS imports or motion commands. Unlike the inherited
cross-product upright cost, this distinguishes tip-down from tip-up. The local
pencil endpoints must come from a paired static capture, never from a presumed
Franka tool axis or an unmodified simulation transform.
"""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


def vector(value):
    value = np.asarray(value, dtype=float)
    if value.shape != (3,) or not np.isfinite(value).all():
        raise ValueError('Expected finite XYZ in metres')
    return value


def pose(value):
    value = np.asarray(value, dtype=float)
    if (value.shape != (7,) or not np.isfinite(value).all()
            or abs(np.linalg.norm(value[3:]) - 1.) > 1e-6):
        raise ValueError('Expected XYZ metres and unit XYZW quaternion')
    return value


def rotation_between(source, destination):
    source, destination = vector(source), vector(destination)
    if min(np.linalg.norm(source), np.linalg.norm(destination)) < 1e-9:
        raise ValueError('Cannot align a zero axis')
    source, destination = source / np.linalg.norm(source), destination / np.linalg.norm(destination)
    cross = np.cross(source, destination)
    sine, cosine = np.linalg.norm(cross), float(np.clip(source @ destination, -1., 1.))
    if sine < 1e-10:
        if cosine > 0:
            return Rotation.identity()
        helper = np.eye(3)[np.argmin(np.abs(source))]
        axis = np.cross(source, helper)
        return Rotation.from_rotvec(np.pi * axis / np.linalg.norm(axis))
    return Rotation.from_rotvec(cross / sine * np.arctan2(sine, cosine))


@dataclass(frozen=True)
class HeldPencil:
    tip_in_ee: tuple
    tail_in_ee: tuple

    def __post_init__(self):
        tip, tail = vector(self.tip_in_ee), vector(self.tail_in_ee)
        if not .03 <= np.linalg.norm(tail - tip) <= .35:
            raise ValueError('Observed pencil length must be in 0.03-0.35 m')
        if max(np.linalg.norm(tip), np.linalg.norm(tail)) > .5:
            raise ValueError('Pencil endpoints are too far from the measured EE')
        object.__setattr__(self, 'tip_in_ee', tuple(tip.tolist()))
        object.__setattr__(self, 'tail_in_ee', tuple(tail.tolist()))

    @classmethod
    def from_observation(cls, tcp_pose, tip_base, tail_base):
        tcp_pose = pose(tcp_pose)
        inverse = Rotation.from_quat(tcp_pose[3:]).inv()
        return cls(tuple(inverse.apply(vector(tip_base) - tcp_pose[:3])),
                   tuple(inverse.apply(vector(tail_base) - tcp_pose[:3])))

    def endpoints(self, tcp_pose):
        tcp_pose = pose(tcp_pose)
        return Rotation.from_quat(tcp_pose[3:]).apply([self.tip_in_ee, self.tail_in_ee]) + tcp_pose[:3]

    def upright_quaternion(self, tcp_pose):
        tcp_pose = pose(tcp_pose)
        tip, tail = self.endpoints(tcp_pose)
        turn = rotation_between(tail - tip, [0., 0., 1.])
        return (turn * Rotation.from_quat(tcp_pose[3:])).as_quat()

    def tcp_for_tip(self, tip_base, quaternion):
        pose(np.r_[vector(tip_base), quaternion])
        return np.r_[vector(tip_base) - Rotation.from_quat(quaternion).apply(self.tip_in_ee), quaternion]

    def alignment_preview(self, tcp_pose, *, clearance_plane_z, clearance_m=.03, angular_step_deg=2.):
        """Lift then turn at a fixed wrist position; return a geometric preview.

        The envelope covers the pencil only. It does NOT prove arm/gripper
        collision clearance, reachability or tracking, and cannot authorize
        execution. The caller must inspect those before supplying any live path.
        """
        tcp_pose = pose(tcp_pose)
        if (not np.isfinite([clearance_plane_z, clearance_m, angular_step_deg]).all()
                or clearance_m <= 0 or not 0 < angular_step_deg <= 5):
            raise ValueError('Invalid clearance or sampling interval')
        radius = max(np.linalg.norm(self.tip_in_ee), np.linalg.norm(self.tail_in_ee))
        lifted = tcp_pose.copy()
        lifted[2] = max(lifted[2], clearance_plane_z + clearance_m + radius)
        initial = Rotation.from_quat(lifted[3:])
        turn = Rotation.from_quat(self.upright_quaternion(lifted)) * initial.inv()
        count = max(1, int(np.ceil(np.degrees(turn.magnitude()) / angular_step_deg)))
        path = [tcp_pose.copy(), lifted.copy()]
        for fraction in np.linspace(0., 1., count + 1)[1:]:
            path.append(np.r_[lifted[:3], (Rotation.from_rotvec(fraction * turn.as_rotvec()) * initial).as_quat()])
        return dict(poses=np.asarray(path), pencil_sweep_radius_m=float(radius),
                    rotation_rad=float(turn.magnitude()), motion_ready=False,
                    notice='Geometric preview only; no arm/gripper collision or reachability validation')
