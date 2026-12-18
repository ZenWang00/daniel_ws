"""Convert model-selected measured rim keypoints into a cup-opening anchor."""
import numpy as np


def circle_from_rim(points):
    points=np.asarray(points,dtype=float)
    if points.ndim!=2 or points.shape[1]!=3 or len(points)<3 or not np.isfinite(points).all():
        raise ValueError('Need at least three finite measured rim points')
    origin=points[:,:2].mean(axis=0)
    xy=points[:,:2]-origin
    if np.linalg.svd(xy,compute_uv=False)[1]<.01 or np.ptp(points[:,2])>.015:
        raise ValueError('Rim points do not span a nearly horizontal opening')
    fit=np.linalg.lstsq(np.c_[2*xy,np.ones(len(xy))],(xy*xy).sum(axis=1),rcond=None)[0]
    center=fit[:2]+origin
    distances=np.linalg.norm(points[:,:2]-center,axis=1)
    radius=float(distances.mean())
    error=float(np.max(np.abs(distances-radius)))
    angles=np.sort(np.arctan2(points[:,1]-center[1],points[:,0]-center[0]))
    coverage=2*np.pi-np.max(np.diff(np.r_[angles,angles[0]+2*np.pi]))
    if not .025<=radius<=.065 or error>.006 or coverage<np.deg2rad(150):
        raise ValueError('Measured rim does not support a well-covered mug-sized circle')
    return dict(center_base_m=[*center,float(np.median(points[:,2]))],radius_m=radius,
                max_residual_m=error,angular_coverage_deg=float(np.degrees(coverage)))
