#!/usr/bin/env python3
"""CASCADE static depth probe v4.1. Full-resolution classification, decoupled debug.
Diagnostic only. No motion commands, no safety-rated clearance or occupancy claims.
"""
import math
import time
import numpy as np


def valid_depth(depth, near, far):
    return np.isfinite(depth) & (depth >= near) & (depth <= far)


class Reference:
    def __init__(self, shape):
        self.total = np.zeros(shape, np.float32)
        self.count = np.zeros(shape, np.uint16)
        self.low = np.full(shape, np.inf, np.float32)
        self.high = np.full(shape, -np.inf, np.float32)
        self.frames = 0

    def add(self, depth, near, far):
        ok = valid_depth(depth, near, far)
        np.add(self.total, depth, out=self.total, where=ok)
        self.count += ok
        np.minimum(self.low, depth, out=self.low, where=ok)
        np.maximum(self.high, depth, out=self.high, where=ok)
        self.frames += 1

    def finish(self, max_spread):
        ok = (self.count >= math.ceil(.9 * self.frames)) & ((self.high-self.low) <= max_spread)
        ref = np.full(self.total.shape, np.nan, np.float32)
        np.divide(self.total, self.count, out=ref, where=ok)
        return ref


class Classifier:
    """Buffers reused in-place; labels are borrowed until next call."""
    def __init__(self, ref, near, far, threshold):
        self.ref = ref
        self.near, self.far, self.threshold = near, far, threshold
        self.ref_valid = valid_depth(ref, near, far)
        self.delta = np.empty(ref.shape, np.float32)
        self.known = np.empty(ref.shape, bool)
        self.mask = np.empty(ref.shape, bool)
        self.labels = np.empty(ref.shape, np.uint8)

    def run(self, depth):
        # Finite bounds exclude NaN and +/-inf without a separate isfinite pass.
        np.greater_equal(depth, self.near, out=self.known)
        np.less_equal(depth, self.far, out=self.mask)
        np.logical_and(self.known, self.mask, out=self.known)
        np.logical_and(self.known, self.ref_valid, out=self.known)
        self.labels[:] = self.known  # 0 unknown, 1 unchanged
        n_known = np.count_nonzero(self.known)
        # Contiguous subtraction is faster than a masked ufunc on scattered holes.
        # Invalid differences are explicitly masked before either classification.
        with np.errstate(invalid='ignore', over='ignore'):
            np.subtract(self.ref, depth, out=self.delta)
        np.greater_equal(self.delta, self.threshold, out=self.mask)
        np.logical_and(self.mask, self.known, out=self.mask)
        np.copyto(self.labels, np.uint8(2), where=self.mask)
        n_fg = np.count_nonzero(self.mask)
        np.less_equal(self.delta, -self.threshold, out=self.mask)
        np.logical_and(self.mask, self.known, out=self.mask)
        np.copyto(self.labels, np.uint8(3), where=self.mask)
        n_far = np.count_nonzero(self.mask)
        return self.labels, (self.labels.size-n_known, n_known-n_fg-n_far, n_fg, n_far)


# BGR: unknown amber, unchanged grey, foreground red, farther blue.
PALETTE = np.array([[0,190,255],[42,42,42],[40,50,255],[255,130,30]],np.uint8)
# Diagnostic block pooling keeps both unknown and foreground visible in mixed cells.
BIT_LUT = np.array([1,2,4,8],np.uint8)
BLOCK_PALETTE = np.zeros((16,3),np.uint8)
for b in range(16):
    BLOCK_PALETTE[b] = ([255,0,255] if (b & 5)==5 else PALETTE[2] if b&4 else PALETTE[0] if b&1 else PALETTE[3] if b&8 else PALETTE[1])


def debug_image(labels, stride):
    if stride == 1:
        return PALETTE[labels]
    # Pool ALL pixels, including odd image borders. Pad with neutral bit 0.
    h,w=labels.shape
    bits=BIT_LUT[labels]
    if h%stride or w%stride:
        bits=np.pad(bits,((0,(-h)%stride),(0,(-w)%stride)),constant_values=0)
    if stride == 2:
        pooled=bits[::2,::2] | bits[1::2,::2] | bits[::2,1::2] | bits[1::2,1::2]
    else:
        pooled=np.bitwise_or.reduce(np.bitwise_or.reduce(bits.reshape(bits.shape[0]//stride,stride,bits.shape[1]//stride,stride),axis=3),axis=1)
    return BLOCK_PALETTE[pooled]


class Pacer:
    """Phase-based rate limit: avoids resetting the deadline on every frame."""
    def __init__(self, hz):
        self.period=1/hz
        self.next=None
    def ready(self, now):
        if self.next is None:
            self.next=now+self.period
            return True
        if now < self.next-.001:
            return False
        self.next += self.period * max(1, int(math.floor((now-self.next)/self.period))+1)
        return True


# ROI coordinates are half-open pixel rectangles [x0,y0,x1,y1].
# File uses JSON syntax, a YAML 1.2 subset; no extra YAML dependency.
def validate_roi(config):
    if not isinstance(config, dict) or config.get('version') != 1:
        raise ValueError('Expected workspace ROI config version 1')
    w,h=config.get('width'),config.get('height')
    frame=config.get('frame_id')
    if type(w) is not int or type(h) is not int or w<=0 or h<=0 or not isinstance(frame,str) or not frame:
        raise ValueError('Invalid image dimensions or frame_id')
    for name in ('monitoring','manipulation'):
        r=config.get(name)
        if not isinstance(r,list) or len(r)!=4 or any(type(v) is not int for v in r):
            raise ValueError(f'{name}: expected four integer pixel boundaries')
        x0,y0,x1,y1=r
        if not (0<=x0<x1<=w and 0<=y0<y1<=h):
            raise ValueError(f'{name}: empty or out-of-bounds rectangle')
    a,b=config['monitoring'],config['manipulation']
    if not (a[0]<=b[0]<b[2]<=a[2] and a[1]<=b[1]<b[3]<=a[3]):
        raise ValueError('Manipulation ROI must be fully inside monitoring ROI')
    if a==b: raise ValueError('Monitoring ROI must be larger than manipulation ROI')
    return config


def load_roi(path):
    import json
    with open(path,encoding='utf-8') as f: return validate_roi(json.load(f))


def region_counts(labels, current_valid, ref_valid, rect=None):
    if rect is not None:
        x0,y0,x1,y1=rect
        labels=labels[y0:y1,x0:x1]; current_valid=current_valid[y0:y1,x0:x1]; ref_valid=ref_valid[y0:y1,x0:x1]
    counts=np.array([np.count_nonzero(labels==i) for i in range(4)],dtype=np.int64)
    # Three disjoint unknown causes: invalid current only, invalid ref only, both.
    current_bad=np.count_nonzero(~current_valid)
    ref_bad=np.count_nonzero(~ref_valid)
    both=current_bad+ref_bad-int(counts[0])
    return np.concatenate((counts,[current_bad-both,ref_bad-both,both])).astype(np.int64)


def roi_coverage(labels,depth,ref_valid,near,far,config):
    current_valid=valid_depth(depth,near,far)
    full=region_counts(labels,current_valid,ref_valid)
    mon=region_counts(labels,current_valid,ref_valid,config['monitoring'])
    manip=region_counts(labels,current_valid,ref_valid,config['manipulation'])
    return {'full':full,'monitoring':mon,'manipulation':manip,'outside_monitoring':full-mon}


def describe_region(counts):
    n=int(sum(counts[:4]))
    if not n: return 'N/A (empty region)'
    u,b,f,c,cur,ref,both=counts*100./n
    return f'Unknown {u:.1f}% | Unchanged {b:.1f}% | Foreground {f:.1f}% | Farther {c:.1f}% | Unknown causes: current-only {cur:.1f}% / reference-only {ref:.1f}% / both {both:.1f}% | Pixels {n}'


def draw_roi(image,config,stride):
    import cv2
    for key,color in [('monitoring',(255,220,80)),('manipulation',(80,255,80))]:
        x0,y0,x1,y1=config[key]
        p=(x0//stride,y0//stride); q=((x1-1)//stride,(y1-1)//stride)
        cv2.rectangle(image,p,q,color,1)
        cv2.putText(image,key,(p[0]+2,max(12,p[1]-3)),cv2.FONT_HERSHEY_SIMPLEX,.4,color,1,cv2.LINE_AA)
    return image


def roi_self_test():
    import copy
    config={'version':1,'width':6,'height':4,'frame_id':'camera','monitoring':[0,0,5,4],'manipulation':[1,1,4,3]}
    validate_roi(config)
    for key,val in [('monitoring',[0,0,7,4]),('manipulation',[4,0,6,3]),('manipulation',[1,1,1,3]),('manipulation',[0,0,5,4])]:
        bad=copy.deepcopy(config); bad[key]=val
        try: validate_roi(bad)
        except ValueError: pass
        else: raise AssertionError(f'Accepted invalid ROI: {bad}')
    ref=np.ones((4,6),np.float32); ref[0,0]=np.nan; ref[1,1]=np.nan
    dep=ref.copy(); dep[0,0]=.8; dep[0,1]=np.nan; dep[1,2]=.8; dep[2,2]=1.2; dep[2,5]=.7
    c=Classifier(ref,.25,2.,.02); labels,counts=c.run(dep)
    out=roi_coverage(labels,dep,c.ref_valid,.25,2.,config)
    assert out['full'].tolist()==[3,18,2,1,1,1,1]
    assert out['monitoring'].tolist()==[3,15,1,1,1,1,1]
    assert out['manipulation'].tolist()==[1,3,1,1,0,0,1]
    assert np.array_equal(out['monitoring']+out['outside_monitoring'],out['full'])
    assert out['outside_monitoring'][2]==1
    assert all(v[0]==sum(v[4:]) for v in out.values())
    assert tuple(out['full'][:4])==counts
    assert 'N/A' in describe_region(np.zeros(7))
    print('PASS: ROI bounds, nesting, exact counts, unknown causes, outside obstacle retained, empty-region reporting')


def self_test():
    import warnings
    ref=np.array([[1.,1.,np.nan,1.,1.,1.,1.,np.inf]],np.float32)
    depth=np.array([[.8,1.005,.7,np.nan,1.1,0,np.inf,np.inf]],np.float32)
    c=Classifier(ref,.25,2.,.02)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        labels,counts=c.run(depth)
    assert labels.tolist()==[[2,1,0,0,3,0,0,0]] and counts==(5,1,1,1)
    # Reuse must not retain a prior foreground classification.
    labels,counts=c.run(np.ones_like(depth))
    assert labels.tolist()==[[1,1,0,1,1,1,1,0]]
    rng=np.random.default_rng(17)
    ref=rng.uniform(.2,2.1,(73,91)).astype(np.float32); ref[::7,::5]=np.nan
    c=Classifier(ref,.25,2.,.02)
    for _ in range(20):
        d=rng.uniform(.2,2.1,ref.shape).astype(np.float32); d[::3,::8]=np.nan
        known=valid_depth(d,.25,2.) & valid_depth(ref,.25,2.)
        delta=ref-d; expected=known.astype(np.uint8)
        expected[known & (delta>=.02)]=2; expected[known & (delta<=-.02)]=3
        labels,counts=c.run(d)
        assert np.array_equal(labels,expected) and tuple(np.bincount(expected.ravel(),minlength=4))==counts
    acc=Reference((1,3))
    for i in range(15): acc.add(np.array([[1.,.8 if i==0 else 1.,np.nan]],np.float32),.25,2.)
    out=acc.finish(.03); assert np.isclose(out[0,0],1) and np.isnan(out[0,1:]).all()
    labels=np.array([[2,0,1],[1,1,3],[1,1,2]],np.uint8)
    out=debug_image(labels,2)
    assert out.shape==(2,2,3) and np.array_equal(out[0,0],[255,0,255]) and np.array_equal(out[1,1],PALETTE[2])
    p=Pacer(15); assert sum(p.ready(i/30) for i in range(300))==150
    p=Pacer(30); assert sum(p.ready(i/30) for i in range(300))==300
    print('PASS: exact classification parity, invalid values, buffer reuse, counts, reference stability, mixed/edge debug cells, 15/30 Hz pacing')


def main():
    import sys
    if '--self-test' in sys.argv:
        self_test(); roi_self_test(); from obstacle_geometry import self_test as geometry_test; geometry_test(); return
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile,ReliabilityPolicy
    from sensor_msgs.msg import Image
    from std_srvs.srv import Trigger
    from cv_bridge import CvBridge

    class DepthObstacleNode(Node):
        def __init__(self):
            super().__init__('depth_obstacle_node')
            defaults={'threshold_m':.02,'reference_frames':20,'reference_max_spread_m':.04,
                      'min_depth_m':.25,'max_depth_m':2.,'target_fps':30.,'publish_debug_image':True,
                      'debug_fps':5.,'debug_stride':2,'roi_config':'','roi_stats_fps':5.,'cloud_fps':10.,'publish_clouds':True,'target_frame':'panda_link0'}
            for k,v in defaults.items(): self.declare_parameter(k,v)
            p=lambda k:self.get_parameter(k).value
            self.threshold=float(p('threshold_m')); self.n=int(p('reference_frames'))
            self.spread=float(p('reference_max_spread_m')); self.near=float(p('min_depth_m')); self.far=float(p('max_depth_m'))
            self.rate=float(p('target_fps')); self.debug=bool(p('publish_debug_image'))
            self.debug_rate=float(p('debug_fps')); self.stride=int(p('debug_stride'))
            if not (all(math.isfinite(x) for x in (self.threshold,self.spread,self.near,self.far,self.rate,self.debug_rate)) and 0<self.threshold<self.far-self.near and 2<=self.n<=200 and self.spread>0 and 0<self.near<self.far and 0<self.rate<=30 and 0<self.debug_rate<=30 and self.stride in (1,2,4)):
                raise ValueError('Invalid probe parameters')
            self.roi=load_roi(p('roi_config')) if p('roi_config') else None
            roi_rate=float(p('roi_stats_fps'))
            if not math.isfinite(roi_rate) or not 0<roi_rate<=30: raise ValueError('Invalid roi_stats_fps')
            self.roi_pacer=Pacer(roi_rate); self.roi_snapshot=None; self.roi_time=None
            self.bridge=CvBridge(); self.classifier=None; self.acc=None; self.capturing=False; self.signature=None
            self.last_stamp=None; self.last_rx=None; self.last_result=None
            self.pacer=Pacer(self.rate); self.debug_pacer=Pacer(self.debug_rate)
            self.last_report=time.monotonic(); self.coverage=None
            self.reset_stats()
            if self.roi: self.get_logger().info(f'ROI config: {self.roi}; full frame remains processed')
            else: self.get_logger().warn('No ROI config; full-frame diagnostic only')
            qos=QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT)
            self.sub=self.create_subscription(Image,'/cascade/camera/aligned_depth/image_raw',self.on_depth,qos)
            self.pub=self.create_publisher(Image,'/cascade/perception/obstacles/debug_image',qos)
            self.srv=self.create_service(Trigger,'/cascade/perception/obstacles/capture_reference',self.capture)
            self.geometry=None
            if p('publish_clouds'):
                from obstacle_geometry import Geometry
                rate=float(p('cloud_fps'))
                if not math.isfinite(rate) or not 0<rate<=30: raise ValueError('Invalid cloud_fps')
                self.geometry=Geometry(self,qos,rate,p('target_frame'),self.near,self.far)
            self.timer=self.create_timer(5.,self.report)
            self.get_logger().info(f'Diagnostic only; full-resolution segmentation cap={self.rate:g} Hz | debug={self.debug} at {self.debug_rate:g} Hz stride={self.stride}. Waiting for explicit reference capture.')

        def reset_stats(self):
            self.received=0; self.skipped=0; self.fail=0; self.capture_frames=0
            self.roi_ms=[]; self.core_ms=[]; self.total_ms=[]; self.debug_ms=[]; self.age_ms=[]; self.gaps_ms=[]

        def invalidate(self):
            self.classifier=None; self.acc=None; self.capturing=False; self.signature=None; self.coverage=None; self.last_result=None
            self.roi_snapshot=None; self.roi_time=None
            if self.geometry: self.geometry.clear('reference invalidated')

        def capture(self,req,res):
            self.invalidate(); self.capturing=True
            res.success=True; res.message=f'Capture requested: keep scene clear and fixed until {self.n} depth frames collected.'
            self.get_logger().info(res.message); return res

        def on_depth(self,msg):
            now=time.monotonic(); self.last_rx=now; self.received+=1
            try:
                stamp=msg.header.stamp.sec*10**9+msg.header.stamp.nanosec
                if stamp<=0 or (self.last_stamp is not None and stamp<=self.last_stamp):
                    self.last_stamp=stamp
                    raise ValueError('Invalid/nonmonotonic depth stamp; recapture reference explicitly.')
                self.last_stamp=stamp
                if msg.encoding!='32FC1': raise ValueError('Expected 32FC1 depth in metres')
                sig=(msg.header.frame_id,(msg.height,msg.width))
                if not msg.header.frame_id: raise ValueError('Empty depth frame')
                if self.roi and sig!=(self.roi['frame_id'],(self.roi['height'],self.roi['width'])):
                    raise ValueError('ROI image frame or dimensions mismatch; recalibrate ROI')
                if self.signature is not None and self.signature!=sig: raise ValueError('Depth frame/shape changed; recapture explicitly.')
                if not self.pacer.ready(now): self.skipped+=1; return
                start=time.perf_counter()
                depth=self.bridge.imgmsg_to_cv2(msg,desired_encoding='passthrough')
                if depth.ndim!=2 or depth.dtype.kind!='f' or depth.dtype.itemsize!=4 or depth.shape!=sig[1]: raise ValueError('Invalid depth array')
                if self.capturing:
                    if self.acc is None: self.acc=Reference(depth.shape); self.signature=sig
                    self.acc.add(depth,self.near,self.far); self.capture_frames+=1
                    if self.acc.frames>=self.n:
                        ref=self.acc.finish(self.spread); self.acc=None; self.capturing=False
                        self.classifier=Classifier(ref,self.near,self.far,self.threshold)
                        self.get_logger().info(f'Reference ready: {100*self.classifier.ref_valid.mean():.1f}% valid stable pixels. No automatic updates.')
                    return
                wants_debug=self.debug and self.pub.get_subscription_count()>0 and self.debug_pacer.ready(now)
                if self.classifier is None:
                    if wants_debug: self.publish_debug(np.zeros(depth.shape,np.uint8),msg)
                    return
                core_start=time.perf_counter()
                labels,counts=self.classifier.run(depth)
                self.core_ms.append((time.perf_counter()-core_start)*1000)
                self.coverage=np.asarray(counts)*100./labels.size
                if self.roi and self.roi_pacer.ready(now):
                    t=time.perf_counter()
                    self.roi_snapshot=roi_coverage(labels,depth,self.classifier.ref_valid,self.near,self.far,self.roi)
                    self.roi_time=time.monotonic(); self.roi_ms.append((time.perf_counter()-t)*1000)
                if wants_debug:
                    t=time.perf_counter(); self.publish_debug(labels,msg); self.debug_ms.append((time.perf_counter()-t)*1000)
                if self.geometry: self.geometry.process(msg,depth,labels,self.classifier.ref_valid,now)
                finish=time.monotonic()
                if self.last_result is not None: self.gaps_ms.append((finish-self.last_result)*1000)
                self.last_result=finish
                # Header age, not transport-only latency. Meaningful only with synchronized clocks.
                age=(self.get_clock().now().nanoseconds-stamp)/1e6
                if 0<=age<=60000: self.age_ms.append(age)
                self.total_ms.append((time.perf_counter()-start)*1000)
            except Exception as e:
                self.fail+=1; self.invalidate(); self.get_logger().error(str(e))

        def publish_debug(self,labels,msg):
            image=debug_image(labels,self.stride)
            if self.roi: draw_roi(image,self.roi,self.stride)
            output=self.bridge.cv2_to_imgmsg(image,encoding='bgr8'); output.header=msg.header
            self.pub.publish(output)

        def report(self):
            now=time.monotonic(); duration=now-self.last_report; self.last_report=now
            stale=self.last_rx is None or now-self.last_rx>.25 or self.last_result is None or now-self.last_result>.25
            status='REFERENCE CAPTURE' if self.capturing else ('UNKNOWN (input/result stale or no reference)' if stale else 'NO VALID RESULT')
            if not stale and self.coverage is not None:
                u,b,f,c=self.coverage; status=f'Unknown {u:.1f}% | Unchanged {b:.1f}% | Foreground {f:.1f}% | Farther changed {c:.1f}%'
            def stats(a):
                return f'{np.mean(a):.2f}/{np.percentile(a,95):.2f}/{max(a):.2f}' if a else 'N/A'
            self.get_logger().info(f'Depth probe v4.1: RX {self.received/duration:.1f} | Processed {len(self.total_ms)/duration:.1f} FPS | Core avg/p95/max {stats(self.core_ms)} ms | Total avg/p95/max {stats(self.total_ms)} ms | Debug {len(self.debug_ms)/duration:.1f} FPS avg/p95/max {stats(self.debug_ms)} ms | Header age avg/p95/max {stats(self.age_ms)} ms | Result gap avg/p95/max {stats(self.gaps_ms)} ms | {status} | Capture {self.capture_frames} | Skipped {self.skipped} | Failed {self.fail}')
            if self.roi:
                if not stale and self.roi_snapshot is not None and now-self.roi_time<=.5:
                    self.get_logger().info(f'ROI snapshot age {(now-self.roi_time)*1000:.0f} ms | ROI diagnostics avg/p95/max {stats(self.roi_ms)} ms')
                    for name,counts in self.roi_snapshot.items():
                        self.get_logger().info(f'ROI {name}: {describe_region(counts)}')
                else: self.get_logger().warn('ROI coverage UNKNOWN (no fresh classified snapshot)')
            if self.geometry:
                g=self.geometry
                self.get_logger().info(f'Geometry: {len(g.ms)/duration:.1f} FPS | avg/p95/max {stats(g.ms)} ms | fresh {g.is_fresh()} | latest counts {g.counts}')
                self.get_logger().info(f'Geometry stages avg/p95/max: TF {stats(g.tf_ms)} ms | XYZ {stats(g.reconstruct_ms)} ms | Pack {stats(g.pack_ms)} ms | Publish {stats(g.publish_ms)} ms')
                for samples in (g.ms,g.tf_ms,g.reconstruct_ms,g.pack_ms,g.publish_ms): samples.clear()
            self.reset_stats()

    rclpy.init(); node=None
    try:
        node=DepthObstacleNode(); rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally:
        if node is not None: node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()

if __name__=='__main__': main()
