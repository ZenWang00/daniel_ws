"""Measured RGB-D keypoint updates for the original two-target control interface."""
import json
from pathlib import Path
import threading
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from pencil_mugs_capture import validate_camera, intrinsics_record
from pencil_mugs_geometry import circle_from_rim


class SceneMonitor:
    def __init__(self, scene):
        self.scene=scene
        self.capture=json.loads(Path(scene['capture_file']).read_text())
        self.stop=threading.Event()
        self.lock=threading.Lock()
        self.latest=None
        self.error=None
        self.last_pen_good=None
        self.pipeline=None
        self.point_cache={}

    def __enter__(self):
        import pyrealsense2 as rs
        cv2.setNumThreads(2)
        c=self.capture
        image=cv2.imread(str(Path(self.scene['capture_file']).parent/c['frames'][0]['color_file']))
        self.gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        self.ids=[p['keypoint_id'] for p in self.scene['tracked_keypoints']]
        self.xy=np.array([p['pixel_yx'][::-1] for p in self.scene['tracked_keypoints']],dtype=np.float32).reshape(-1,1,2)
        self.track_valid=np.ones(len(self.ids),dtype=bool)
        self.pipeline=rs.pipeline()
        cfg=rs.config()
        cfg.enable_device(c['camera']['serial'])
        cfg.enable_stream(rs.stream.color,1280,720,rs.format.bgr8,30)
        cfg.enable_stream(rs.stream.depth,1280,720,rs.format.z16,30)
        try:
            profile=self.pipeline.start(cfg)
            cp,dp=profile.get_stream(rs.stream.color),profile.get_stream(rs.stream.depth)
            validate_camera(c['calibration'],profile.get_device().get_info(rs.camera_info.serial_number),intrinsics_record(cp))
            ex=dp.get_extrinsics_to(cp)
            self.depth_rotation=np.asarray(ex.rotation).reshape(3,3,order='F')
            self.depth_translation=np.asarray(ex.translation)
            self.cloud=rs.pointcloud()
            self.base=np.asarray(c['calibration']['T_base_camera'])
            self.thread=threading.Thread(target=self._run,daemon=True)
            self.thread.start()
            until=time.monotonic()+5
            while self.latest is None and self.error is None and time.monotonic()<until:
                time.sleep(.02)
            if self.error or self.latest is None:
                raise RuntimeError(self.error or 'No camera tracking frame')
        except BaseException:
            self.stop.set()
            self.pipeline.stop()
            raise
        return self

    def __exit__(self,*args):
        self.stop.set()
        self.thread.join(timeout=3)
        self.pipeline.stop()

    def _run(self):
        try:
            while not self.stop.is_set():
                frames=self.pipeline.wait_for_frames(2000)
                received=time.monotonic()
                color,depth=frames.get_color_frame(),frames.get_depth_frame()
                if (not color or not depth or color.get_frame_timestamp_domain()!=depth.get_frame_timestamp_domain()
                        or abs(color.get_timestamp()-depth.get_timestamp())>20):
                    continue
                gray=cv2.cvtColor(np.asanyarray(color.get_data()),cv2.COLOR_BGR2GRAY)
                nxt,status,_=cv2.calcOpticalFlowPyrLK(self.gray,gray,self.xy,None,winSize=(21,21),maxLevel=3)
                if nxt is None or status is None or not np.isfinite(nxt).all():
                    raise ValueError('Keypoint optical tracking lost')
                back,rev,_=cv2.calcOpticalFlowPyrLK(gray,self.gray,nxt,None,winSize=(21,21),maxLevel=3)
                if back is None or rev is None or not np.isfinite(back).all():
                    raise ValueError('Keypoint reverse tracking lost')
                valid=self.track_valid&(status.ravel()!=0)&(rev.ravel()!=0)&(np.linalg.norm(back-self.xy,axis=2).ravel()<1.)
                # Do not change the identity of a lost point to a nearby feature.
                self.xy[valid]=nxt[valid]
                self.gray=gray
                pixels=np.rint(self.xy[:,0]).astype(int)
                valid &= (pixels[:,0]>=0)&(pixels[:,0]<1280)&(pixels[:,1]>=0)&(pixels[:,1]<720)
                self.track_valid=valid.copy()
                self.cloud.map_to(color)
                pc=self.cloud.calculate(depth)
                uv=np.asanyarray(pc.get_texture_coordinates()).view(np.float32).reshape(-1,2)
                xyz=np.asanyarray(pc.get_vertices()).view(np.float32).reshape(-1,3)
                native=np.floor(uv*[1280,720]+.5).astype(int)
                flat=native[:,1]*1280+native[:,0]
                wanted=pixels[:,1]*1280+pixels[:,0]
                mask=(xyz[:,2]>0)&(native[:,0]>=0)&(native[:,0]<1280)&(native[:,1]>=0)&(native[:,1]<720)&np.isin(flat,wanted[valid])
                subset=xyz[mask]@self.depth_rotation.T+self.depth_translation
                indices=flat[mask]
                observed={}
                for i,identifier in enumerate(self.ids):
                    if not valid[i]:
                        continue
                    points=subset[indices==wanted[i]]
                    if not len(points):
                        continue
                    point=points[np.argmin(points[:,2])]
                    observed[identifier]=self.base[:3,:3]@point+self.base[:3,3]
                    self.point_cache[identifier]=(received,pixels[i].copy(),observed[identifier])
                # Bridge isolated native-depth holes only while the same visual
                # keypoint stays at the same pixel. Moving cups invalidate it.
                for i,identifier in enumerate(self.ids):
                    cached=self.point_cache.get(identifier)
                    if (identifier not in observed and valid[i] and cached is not None
                            and received-cached[0]<=.15 and np.linalg.norm(pixels[i]-cached[1])<=1.5):
                        observed[identifier]=cached[2]
                with self.lock:
                    self.latest=(received,observed)
        except Exception as exc:
            self.error=str(exc)

    def observe(self,measured):
        with self.lock:
            latest=self.latest
        result=dict(valid=False,status='waiting for RGB-D',mouths=self.scene['mouths'],bases=self.scene['bases'])
        now=time.monotonic()
        if self.error or latest is None or now-latest[0]>.5:
            result['status']=self.error or 'RGB-D frame expired'
            return result
        stamp,points=latest
        mouths=[]
        try:
            for ids in self.scene['rim_keypoint_ids']:
                current=[points[i] for i in ids if i in points]
                if len(current)<3:
                    raise ValueError('cup rim temporarily unobserved')
                mouths.append(circle_from_rim(current)['center_base_m'])
        except ValueError as exc:
            result['status']=str(exc)
            return result
        rot=Rotation.from_quat(measured[3:])
        count=0
        for key,local in self.scene['pencil_in_ee_m'].items():
            identifier=int(key)
            if identifier in points and np.linalg.norm(points[identifier]-(rot.apply(local)+measured[:3]))<=.015:
                count+=1
        if count>=2:
            self.last_pen_good=stamp
        if self.last_pen_good is None or now-self.last_pen_good>2.:
            result['status']='held-pencil keypoints not visually confirmed'
            return result
        mouths=np.asarray(mouths)
        bases=mouths-[0,0,self.scene['insertion_target']['reference_depth_below_rim_m']+.022]
        result.update(valid=True,status='RGB-D tracking',mouths=mouths,bases=bases)
        return result
