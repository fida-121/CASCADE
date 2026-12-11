#!/usr/bin/env python3
"""Diagnostic metric surface clouds; no free-space or clearance inference."""
import math
from array import array
import time
import json
import numpy as np


def build_rays(width, height, deproject):
    """One-time SDK deprojection at unit depth, including native distortion."""
    rays = np.empty((height, width, 3), dtype=np.float32)
    for v in range(height):
        for u in range(width):
            rays[v, u] = deproject(u, v)
    if not np.isfinite(rays).all() or not np.allclose(rays[...,2], 1., atol=1e-6):
        raise ValueError('Invalid axial camera rays')
    return rays


def camera_signature(info):
    return (info.header.frame_id, int(info.width), int(info.height),
            str(info.distortion_model), tuple(info.k), tuple(info.d),
            int(info.binning_x), int(info.binning_y),
            (info.roi.x_offset, info.roi.y_offset, info.roi.width, info.roi.height, info.roi.do_rectify))


def sdk_rays(info):
    import pyrealsense2 as rs
    model = str(info.distortion_model)
    models = {'realsense_inverse_brown_conrady':rs.distortion.inverse_brown_conrady,
              'inverse_brown_conrady':rs.distortion.inverse_brown_conrady,
              'realsense_brown_conrady':rs.distortion.brown_conrady,
              'plumb_bob':rs.distortion.brown_conrady,
              'none':rs.distortion.none, 'realsense_none':rs.distortion.none}
    if model not in models:
        raise ValueError(f'Unsupported camera distortion {model!r}; no pinhole fallback')
    if info.binning_x not in (0,1) or info.binning_y not in (0,1) or info.roi.x_offset or info.roi.y_offset or info.roi.width not in (0,info.width) or info.roi.height not in (0,info.height):
        raise ValueError('Cropped/binned CameraInfo unsupported')
    k=np.asarray(info.k,dtype=float); d=np.asarray(info.d,dtype=float)
    if not np.isfinite(k).all() or not np.isfinite(d).all() or k[0]<=0 or k[4]<=0 or len(d)>5 or abs(k[1])>1e-8 or abs(k[3])>1e-8 or not np.allclose(k[6:],[0,0,1]):
        raise ValueError('Unsupported/invalid camera calibration')
    intr=rs.intrinsics(); intr.width=info.width; intr.height=info.height
    intr.fx=float(k[0]); intr.fy=float(k[4]); intr.ppx=float(k[2]); intr.ppy=float(k[5]); intr.model=models[model]
    intr.coeffs=list(d)+[0.]*(5-len(d))
    return build_rays(info.width,info.height,lambda u,v:rs.rs2_deproject_pixel_to_point(intr,[float(u),float(v)],1.0))


def rotation_translation(q, t):
    q=np.asarray(q,dtype=np.float64); t=np.asarray(t,dtype=np.float32)
    if not np.isfinite(q).all() or not np.isfinite(t).all() or abs(np.linalg.norm(q)-1)>1e-3:
        raise ValueError('Invalid TF quaternion/translation')
    x,y,z,w=q/np.linalg.norm(q)
    r=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]],dtype=np.float32)
    return r,t


def reconstruct(depth, labels, ref_valid, rays, near, far, r, t):
    """All measured foreground + ref-invalid or farther-changed surfaces.
    No ROI crop, no interpolation, no thinning. Unknown rays remain unknown.
    """
    if not (depth.shape==labels.shape==ref_valid.shape==rays.shape[:2]) or rays.shape[-1]!=3:
        raise ValueError('Geometry dimensions mismatch')
    valid=np.isfinite(depth)&(depth>=near)&(depth<=far)
    fg=valid&(labels==2)
    ref_unknown=valid&~ref_valid
    farther=valid&(labels==3)
    amber=ref_unknown|farther
    def points(mask):
        # C-contiguous float32 XYZ, explicit components avoid BLAS threads.
        idx=np.flatnonzero(mask)
        p=rays.reshape(-1,3)[idx]*depth.reshape(-1)[idx,None]
        out=np.empty_like(p)
        for i in range(3):
            out[:,i]=p[:,0]*r[i,0]+p[:,1]*r[i,1]+p[:,2]*r[i,2]+t[i]
        if not np.isfinite(out).all(): raise ValueError('Nonfinite reconstructed position')
        return out
    return points(fg), points(amber), {'foreground':int(fg.sum()),'reference_unknown_measured':int(ref_unknown.sum()),'farther_changed':int(farther.sum()),'current_invalid':int(valid.size-valid.sum()),'unchanged':int(np.count_nonzero(valid&(labels==1)))}


def pack_xyz(points):
    """ROS uint8 sequence fast path, preserving little-endian XYZ float32 bytes."""
    packed = array('B')
    packed.frombytes(np.ascontiguousarray(points, dtype='<f4').tobytes())
    return packed


def self_test():
    rays=build_rays(3,2,lambda u,v:[u/2,v/2,1])
    dep=np.array([[.8,1.,np.nan],[.9,1.3,.6]],np.float32)
    lab=np.array([[2,1,0],[0,3,2]],np.uint8)
    ref=np.array([[1,1,1],[0,1,1]],bool)
    r,t=rotation_translation([0,0,math.sqrt(.5),math.sqrt(.5)],[1,2,3])
    red,amber,c=reconstruct(dep,lab,ref,rays,.25,2.,r,t)
    np.testing.assert_allclose(red,[[1,2,3.8],[.7,2.6,3.6]],atol=1e-6)
    np.testing.assert_allclose(amber,[[.55,2,3.9],[.35,2.65,4.3]],atol=1e-6)
    assert c=={'foreground':2,'reference_unknown_measured':1,'farther_changed':1,'current_invalid':1,'unchanged':1}
    empty=np.full_like(dep,np.nan)
    a,b,c=reconstruct(empty,lab,ref,rays,.25,2.,r,t)
    assert a.shape==b.shape==(0,3) and c['current_invalid']==6
    assert pack_xyz(red).typecode == 'B'
    assert pack_xyz(red).tobytes() == np.asarray(red, dtype='<f4').tobytes()
    np.testing.assert_array_equal(np.frombuffer(pack_xyz(red), dtype='<f4').reshape(-1,3), red)
    assert len(pack_xyz(a)) == 0
    assert pack_xyz(red[::-1]).tobytes() == np.ascontiguousarray(red[::-1], dtype='<f4').tobytes()
    print('PASS: typed byte buffer round-trip, empty and noncontiguous input')
    print('PASS: ray cache, XYZ and rigid transform, foreground/ref-invalid/farther categories, invalid exclusion, empty cloud')


class Geometry:
    """Same single-threaded executor as segmentation. Diagnostic status is NOT a safety signal."""
    def __init__(self,node,qos,rate,target,near,far):
        from sensor_msgs.msg import CameraInfo,PointCloud2,PointField
        from std_msgs.msg import String,Header
        from tf2_ros import Buffer,TransformListener
        self.node=node; self.target=target; self.near=near; self.far=far
        self.PointCloud2=PointCloud2; self.PointField=PointField; self.String=String; self.Header=Header
        self.signature=None; self.rays=None; self.info_fault=None; self.last_info=None; self.info_stamp=None
        self.tf_ms=[]; self.reconstruct_ms=[]; self.pack_ms=[]; self.publish_ms=[]; self.last_stamp=None
        self.period=1./rate; self.next=0.; self.last_result=None; self.valid=False; self.ms=[]; self.counts=None; self.reason='waiting for calibration and explicit reference'
        self.tf=Buffer(); self.listener=TransformListener(self.tf,node,spin_thread=False)
        base='/cascade/perception/obstacles/'
        self.fg=node.create_publisher(PointCloud2,base+'foreground_cloud',qos)
        self.unknown=node.create_publisher(PointCloud2,base+'unclassified_cloud',qos)
        self.status=node.create_publisher(String,base+'geometry_status',qos)
        self.sub=node.create_subscription(CameraInfo,'/cascade/camera/color/camera_info',self.on_info,qos)
        self.watch=node.create_timer(.1,self.watchdog)
        self.publish_status(False,'waiting for calibration and explicit reference')

    def on_info(self,msg):
        sig=camera_signature(msg)
        self.last_info=time.monotonic(); self.info_stamp=msg.header.stamp.sec*10**9+msg.header.stamp.nanosec
        if sig==self.signature: return
        changed=self.signature is not None
        self.signature=sig; self.rays=None; self.info_fault=None
        if changed:
            self.node.invalidate(); self.clear('camera calibration changed; recapture reference')
        try:
            start=time.perf_counter(); self.rays=sdk_rays(msg)
            self.node.get_logger().info(f'SDK ray cache ready: {msg.width}x{msg.height} in {time.perf_counter()-start:.2f} s (one-time)')
        except Exception as e:
            self.info_fault=str(e); self.node.get_logger().error(f'Geometry calibration unavailable: {e}')
            self.clear(self.info_fault)

    def publish_status(self,valid,reason,stamp=None,counts=None):
        data={'valid':valid,'reason':reason,'frame_id':self.target,'acquisition_stamp_ns':stamp,'counts':counts,'clearance_valid':False}
        self.status.publish(self.String(data=json.dumps(data)))

    def cloud(self,points,header):
        m=self.PointCloud2(); m.header=header; m.height=1; m.width=len(points)
        m.fields=[self.PointField(name=n,offset=i*4,datatype=self.PointField.FLOAT32,count=1) for i,n in enumerate(('x','y','z'))]
        m.is_bigendian=False; m.point_step=12; m.row_step=12*len(points); m.is_dense=True
        m.data=pack_xyz(points)
        return m

    def clear(self,reason):
        # Empty cloud is a visualization reset, never an observation of free space.
        if self.valid:
            h=self.Header(); h.frame_id=self.target; h.stamp=self.node.get_clock().now().to_msg()
            empty=self.cloud(np.empty((0,3),np.float32),h); self.fg.publish(empty); self.unknown.publish(empty)
        self.valid=False; self.last_result=None; self.last_stamp=None; self.counts=None; self.reason=reason
        self.publish_status(False,reason)

    def is_fresh(self):
        return (self.valid and self.last_stamp is not None and self.last_result is not None
                and time.monotonic()-self.last_result <= .25
                and 0 <= (self.node.get_clock().now().nanoseconds-self.last_stamp)/1e9 <= .25)

    def watchdog(self):
        if self.valid and not self.is_fresh():
            self.clear('stale geometry result')
        elif not self.valid:
            self.publish_status(False,self.info_fault or self.reason)

    def process(self,msg,depth,labels,ref_valid,now):
        if now<self.next-.001: return
        self.next=now+self.period if self.next==0 else self.next+self.period*max(1,math.floor((now-self.next)/self.period)+1)
        from rclpy.time import Time
        try:
            stamp=msg.header.stamp.sec*10**9+msg.header.stamp.nanosec
            age=(self.node.get_clock().now().nanoseconds-stamp)/1e9
            if not 0<=age<=.25: raise ValueError('depth acquisition stale or clock mismatch')
            if self.rays is None or self.signature[:3]!=(msg.header.frame_id,msg.width,msg.height): raise ValueError('camera rays unavailable or mismatched')
            if self.last_info is None or time.monotonic()-self.last_info>.5 or abs(stamp-self.info_stamp)>500_000_000: raise ValueError('camera info stale')
            start=time.perf_counter()
            tf=self.tf.lookup_transform(self.target,msg.header.frame_id,Time.from_msg(msg.header.stamp))
            q=tf.transform.rotation; t=tf.transform.translation
            r,t=rotation_translation([q.x,q.y,q.z,q.w],[t.x,t.y,t.z])
            t_tf=time.perf_counter()
            fg,amber,counts=reconstruct(depth,labels,ref_valid,self.rays,self.near,self.far,r,t)
            t_reconstruct=time.perf_counter()
            if not 0<=(self.node.get_clock().now().nanoseconds-stamp)/1e9<=.25: raise ValueError('reconstruction result too old')
            h=self.Header(); h.frame_id=self.target; h.stamp=msg.header.stamp
            fg_msg=self.cloud(fg,h); amber_msg=self.cloud(amber,h)
            t_pack=time.perf_counter()
            self.tf_ms.append((t_tf-start)*1000); self.reconstruct_ms.append((t_reconstruct-t_tf)*1000); self.pack_ms.append((t_pack-t_reconstruct)*1000)
            if not 0<=(self.node.get_clock().now().nanoseconds-stamp)/1e9<=.25: raise ValueError('packed cloud too old')
            self.fg.publish(fg_msg); self.unknown.publish(amber_msg)
            t_publish=time.perf_counter(); self.publish_ms.append((t_publish-t_pack)*1000)
            # Mark as published so clear() also resets a cloud that became stale during publish.
            self.valid=True; self.last_result=time.monotonic(); self.last_stamp=stamp; self.counts=counts
            if not self.is_fresh(): raise ValueError('published cloud too old')
            self.publish_status(True,'diagnostic measured surfaces only',stamp,counts)
            self.ms.append((time.perf_counter()-start)*1000)
        except Exception as e:
            self.clear(str(e))
            self.node.get_logger().warn(f'Geometry unavailable: {e}',throttle_duration_sec=2.)
