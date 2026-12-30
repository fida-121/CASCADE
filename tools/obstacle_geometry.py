#!/usr/bin/env python3
"""Diagnostic metric surface clouds; no free-space or clearance inference."""
import math
from array import array
import time
import json
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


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


def read_monitoring_pixel_roi(path):
    """Read version-1 ROI coordinates as a half-open image rectangle."""
    import yaml

    if not path:
        raise ValueError("Monitoring pixel crop requires roi_config at startup")
    try:
        with open(path, encoding="utf-8") as stream:
            config = yaml.safe_load(stream)
        if config["version"] != 1:
            raise ValueError("expected version 1")
        width, height, frame = config["width"], config["height"], config["frame_id"]
        x0, y0, x1, y1 = config["monitoring"]
        if (any(type(value) is not int for value in (width, height, x0, y0, x1, y1))
                or not isinstance(frame, str) or not frame
                or not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height)):
            raise ValueError("invalid image dimensions, frame or monitoring rectangle")
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
        raise ValueError(f"Unable to read monitoring pixel ROI: {exc}") from exc
    return frame, width, height, (slice(y0, y1), slice(x0, x1))


def read_table_plane(path):
    """Load a v11 camera-frame plane and convert its offset from millimetres."""
    import json

    if not path:
        raise ValueError("Set table_plane_calibration_path before enabling the table band")
    with open(path, encoding="utf-8") as stream:
        plane = json.load(stream)["plane"]
    if not isinstance(plane, dict):
        raise ValueError("Cube calibration is missing a fitted plane")
    normal = np.asarray(plane["n"], dtype=np.float64)
    offset_mm = float(plane["d"])
    length = float(np.linalg.norm(normal))
    if (normal.shape != (3,) or not np.isfinite(normal).all()
            or not np.isfinite(offset_mm) or not 0.9 <= length <= 1.1):
        raise ValueError("Invalid fitted table plane in cube calibration")
    return normal / length, offset_mm / (1000.0 * length)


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
        node.declare_parameter("monitoring_pixel_crop_enabled", False)
        self.monitoring_roi_path = node.get_parameter("roi_config").value
        self.monitoring_roi_spec = None
        self.PointCloud2=PointCloud2; self.PointField=PointField; self.String=String; self.Header=Header
        self.signature=None; self.rays=None; self.info_fault=None; self.last_info=None; self.info_stamp=None
        self.tf_ms=[]; self.reconstruct_ms=[]; self.pack_ms=[]; self.publish_ms=[]; self.last_stamp=None
        self.period=1./rate; self.next=0.; self.last_result=None; self.valid=False; self.ms=[]; self.counts=None; self.reason='waiting for calibration and explicit reference'
        self.tf=Buffer(); self.listener=TransformListener(self.tf,node,spin_thread=False)
        base='/cascade/perception/obstacles/'
        node.declare_parameter("metric_workspace_enabled", False)
        node.declare_parameter("table_plane_calibration_path", "")
        node.declare_parameter("table_plane_camera_frame", "cascade_camera_color_optical_frame")
        node.declare_parameter("table_plane_reject_band_m", 0.0)
        self.table_plane_cache = None
        node.declare_parameter("metric_workspace_bounds", [0.0] * 6)
        node.declare_parameter("metric_manipulation_bounds", [0.0] * 6)
        node.declare_parameter("spatial_noise_filter_enabled", False)
        node.declare_parameter("spatial_noise_radius_m", 0.025)
        node.declare_parameter("spatial_noise_min_neighbors", 5)
        node.declare_parameter("temporal_noise_filter_enabled", False)
        node.declare_parameter("temporal_noise_strong_neighbors", 15)
        node.declare_parameter("temporal_noise_match_radius_m", 0.025)
        node.declare_parameter("temporal_noise_max_gap_s", 0.35)
        node.declare_parameter("cluster_noise_filter_enabled", False)
        node.declare_parameter("cluster_noise_min_diagonal_m", 0.002)
        node.declare_parameter("cluster_noise_voxel_m", 0.005)
        node.declare_parameter("cluster_noise_min_voxels", 1)
        self.noise_history = None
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
            reason = 'stale geometry result'
            if self.last_stamp is not None and self.last_result is not None:
                age = (self.node.get_clock().now().nanoseconds - self.last_stamp) / 1e9
                since_publish = time.monotonic() - self.last_result
                # Report expired geometry immediately. Allow a short interval
                # for the next cloud before sending a visualization reset.
                if 0 <= age <= .35 and 0 <= since_publish <= .35:
                    self.publish_status(False, reason)
                    return
            self.clear(reason)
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
            crop_enabled = self.node.get_parameter("monitoring_pixel_crop_enabled").value
            if crop_enabled:
                if self.monitoring_roi_spec is None:
                    self.monitoring_roi_spec = read_monitoring_pixel_roi(self.monitoring_roi_path)
                expected_frame, expected_width, expected_height, region = self.monitoring_roi_spec
                if (msg.header.frame_id, msg.width, msg.height) != (
                        expected_frame, expected_width, expected_height):
                    raise ValueError("Monitoring pixel ROI does not match the active depth frame")
                # Slice the original aligned image and rays together. Keep the original
                # calibration and leave the full-frame diagnostics untouched.
                fg, amber, counts = reconstruct(
                    depth[region], labels[region], ref_valid[region], self.rays[region],
                    self.near, self.far, r, t,
                )
            else:
                fg,amber,counts=reconstruct(depth,labels,ref_valid,self.rays,self.near,self.far,r,t)
            counts.update(
                monitoring_pixel_crop_enabled=bool(crop_enabled),
                monitoring_pixel_crop_pixels=int(depth[region].size if crop_enabled else depth.size),
            )
            band = float(self.node.get_parameter("table_plane_reject_band_m").value)
            if not np.isfinite(band) or not 0.0 <= band <= 0.025:
                raise ValueError("Table plane band must be between 0 and 25 mm")
            table_rejected = 0
            if band > 0.0:
                plane_path = self.node.get_parameter("table_plane_calibration_path").value
                plane_frame = self.node.get_parameter("table_plane_camera_frame").value
                if self.target != "panda_link0" or msg.header.frame_id != plane_frame:
                    raise ValueError("Table plane frame does not match active RGB-D geometry")
                if self.table_plane_cache is None or self.table_plane_cache[0] != plane_path:
                    self.table_plane_cache = (plane_path, read_table_plane(plane_path))
                normal, offset_m = self.table_plane_cache[1]
                normal_base = r @ normal
                if abs(normal_base[2]) < 0.8:
                    raise ValueError("Calibrated table plane is not approximately horizontal")
                # x_base = R x_camera + t, so d_base = d_camera - n_base dot t.
                offset_base = offset_m - float(normal_base @ t)
                heights = np.einsum("ij,j->i", fg, normal_base) + offset_base
                if normal_base[2] < 0.0:
                    heights = -heights
                keep_outside_band = heights > band
                table_rejected = len(fg) - int(np.count_nonzero(keep_outside_band))
                fg = fg[keep_outside_band]
            counts.update(table_plane_reject_band_m=band, table_plane_rejected=table_rejected)
            # Metric workspace filtering (Panda base frame, metres).
            if self.node.get_parameter("metric_workspace_enabled").value:
                if self.target != "panda_link0":
                    raise ValueError("Metric workspace bounds require panda_link0")

                monitoring = np.asarray(
                    self.node.get_parameter("metric_workspace_bounds").value,
                    dtype=np.float64,
                )
                manipulation = np.asarray(
                    self.node.get_parameter("metric_manipulation_bounds").value,
                    dtype=np.float64,
                )
                for bounds in (monitoring, manipulation):
                    if bounds.shape != (6,) or not np.isfinite(bounds).all():
                        raise ValueError("Metric workspace requires six finite bounds")
                    if np.any(bounds[:3] >= bounds[3:]):
                        raise ValueError("Each workspace minimum must be below its maximum")
                lower, upper = monitoring[:3], monitoring[3:]
                inner_lower, inner_upper = manipulation[:3], manipulation[3:]
                if np.any(inner_lower < lower) or np.any(inner_upper > upper):
                    raise ValueError("Manipulation workspace must be inside monitoring workspace")

                fg_before, amber_before = len(fg), len(amber)
                fg = fg[np.all((fg >= lower) & (fg <= upper), axis=1)]
                amber = amber[np.all((amber >= lower) & (amber <= upper), axis=1)]
                if isinstance(counts, dict):
                    counts.update(
                        metric_foreground_before=int(fg_before),
                        metric_foreground_after=int(len(fg)),
                        metric_unclassified_before=int(amber_before),
                        metric_unclassified_after=int(len(amber)),
                        metric_foreground_in_manipulation=int(np.count_nonzero(
                            np.all((fg >= inner_lower) & (fg <= inner_upper), axis=1)
                        )),
                        metric_unclassified_in_manipulation=int(np.count_nonzero(
                            np.all((amber >= inner_lower) & (amber <= inner_upper), axis=1)
                        )),
                    )
            # Spatial radius-outlier rejection on measured foreground surfaces.
            # Reduce dense foreground clouds before the neighbor searches.
            if len(fg) > 10_000:
                before = len(fg)
                fg = fg[np.isfinite(fg).all(axis=1)]
                cells = np.floor(fg / 0.005).astype(np.int64)
                _, indices = np.unique(cells, axis=0, return_index=True)
                fg = fg[indices]
                if isinstance(counts, dict):
                    counts["dense_foreground_before"] = before
                    counts["dense_foreground_after"] = len(fg)
            if self.node.get_parameter("spatial_noise_filter_enabled").value:
                noise_start = time.perf_counter()
                radius = float(self.node.get_parameter("spatial_noise_radius_m").value)
                neighbors = int(self.node.get_parameter("spatial_noise_min_neighbors").value)
                if not np.isfinite(radius) or radius <= 0 or neighbors < 1:
                    raise ValueError("Noise radius and minimum neighbor count must be positive")

                noise_before = len(fg)
                fg = fg[np.isfinite(fg).all(axis=1)]
                # The query includes the point itself, so request one extra neighbor.
                k = neighbors + 1
                if len(fg) < k:
                    fg = fg[:0]
                else:
                    tree = cKDTree(fg)
                    distance, _ = tree.query(
                        fg, k=[k], distance_upper_bound=np.nextafter(radius, np.inf),
                        workers=1,
                    )
                    fg = fg[np.isfinite(distance[:, 0])]
                if isinstance(counts, dict):
                    counts.update(
                        noise_foreground_before=int(noise_before),
                        noise_foreground_after=int(len(fg)),
                        noise_foreground_rejected=int(noise_before - len(fg)),
                        noise_filter_ms=round((time.perf_counter() - noise_start) * 1000, 3),
                    )
                # Strong current clusters pass immediately; weak clusters need
                # supporting points in one recent frame. Never publish old points.
                if self.node.get_parameter("temporal_noise_filter_enabled").value and np.any(ref_valid):
                    temporal_start = time.perf_counter()
                    strong_neighbors = int(self.node.get_parameter("temporal_noise_strong_neighbors").value)
                    match_radius = float(self.node.get_parameter("temporal_noise_match_radius_m").value)
                    max_gap = float(self.node.get_parameter("temporal_noise_max_gap_s").value)
                    if strong_neighbors < neighbors or not np.isfinite([match_radius, max_gap]).all():
                        raise ValueError("Invalid temporal noise-filter settings")
                    if match_radius <= 0 or max_gap <= 0:
                        raise ValueError("Temporal match radius and gap must be positive")

                    settings = (radius, neighbors, strong_neighbors, match_radius, max_gap)
                    history = self.noise_history
                    spatial_before_temporal = fg
                    self.noise_history = (stamp, spatial_before_temporal, settings)

                    if len(fg):
                        strong_distance, _ = tree.query(
                            fg, k=[strong_neighbors + 1],
                            distance_upper_bound=np.nextafter(radius, np.inf), workers=1,
                        )
                        keep = np.isfinite(strong_distance[:, 0])
                        weak = ~keep

                        if (np.any(weak) and self.valid and history is not None
                                and 0 < (stamp - history[0]) / 1e9 <= max_gap
                                and history[2] == settings and len(history[1])):
                            previous_tree = cKDTree(history[1])
                            distance, _ = previous_tree.query(
                                fg[weak], k=1,
                                distance_upper_bound=np.nextafter(match_radius, np.inf),
                                workers=1,
                            )
                            keep[weak] = np.isfinite(distance)
                        fg = fg[keep]

                    if isinstance(counts, dict):
                        counts.update(
                            temporal_foreground_before=int(len(spatial_before_temporal)),
                            temporal_foreground_after=int(len(fg)),
                            temporal_foreground_rejected=int(len(spatial_before_temporal) - len(fg)),
                            temporal_filter_ms=round((time.perf_counter() - temporal_start) * 1000, 3),
                        )
                else:
                    self.noise_history = None
            else:
                self.noise_history = None
            # Optional size filtering using 26-connected occupied metric voxels.
            if self.node.get_parameter("cluster_noise_filter_enabled").value:
                cluster_start = time.perf_counter()
                min_diagonal = float(self.node.get_parameter("cluster_noise_min_diagonal_m").value)
                voxel = float(self.node.get_parameter("cluster_noise_voxel_m").value)
                min_voxels = int(self.node.get_parameter("cluster_noise_min_voxels").value)
                if min_voxels < 1:
                    raise ValueError("Cluster minimum voxel count must be at least one")
                if not np.isfinite([min_diagonal, voxel]).all() or min_diagonal <= 0 or voxel <= 0:
                    raise ValueError("Cluster minimum diagonal and voxel size must be finite and positive")

                before_cluster = len(fg)
                fg = fg[np.isfinite(fg).all(axis=1)]
                total_clusters = 0
                rejected_clusters = 0
                rejected_by_voxel_support = 0
                if len(fg):
                    cells, inverse = np.unique(
                        np.floor(fg / voxel).astype(np.int64), axis=0, return_inverse=True,
                    )
                    inverse = inverse.reshape(-1)
                    pairs = cKDTree(cells).query_pairs(np.sqrt(3) + 1e-9, output_type="ndarray")
                    graph = coo_matrix(
                        (np.ones(len(pairs), dtype=np.uint8), (pairs[:, 0], pairs[:, 1])),
                        shape=(len(cells), len(cells)),
                    ).tocsr()
                    total_clusters, labels = connected_components(graph, directed=False)
                    membership = labels[inverse]
                    lo = np.full((total_clusters, 3), np.inf)
                    hi = np.full((total_clusters, 3), -np.inf)
                    np.minimum.at(lo, membership, fg)
                    np.maximum.at(hi, membership, fg)
                    keep = np.linalg.norm(hi - lo, axis=1) >= min_diagonal
                    if min_voxels > 1:
                        voxel_counts = np.bincount(labels, minlength=total_clusters)
                        insufficient = voxel_counts < min_voxels
                        rejected_by_voxel_support = int(np.count_nonzero(keep & insufficient))
                        keep &= ~insufficient
                    rejected_clusters = int(np.count_nonzero(~keep))
                    fg = fg[keep[membership]]
                if isinstance(counts, dict):
                    counts.update(
                        cluster_noise_total=int(total_clusters),
                        cluster_noise_rejected=int(rejected_clusters),
                        cluster_noise_min_voxels=min_voxels,
                        cluster_noise_rejected_by_voxel_support=rejected_by_voxel_support,
                        cluster_noise_foreground_before=int(before_cluster),
                        cluster_noise_foreground_after=int(len(fg)),
                        cluster_noise_filter_ms=round((time.perf_counter() - cluster_start) * 1000, 3),
                    )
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
