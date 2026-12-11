#!/usr/bin/env python3
"""Optional diagnostic subscriber; not part of normal bringup."""
import argparse
import time
from collections import OrderedDict
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from cascade_interfaces.msg import HandStateArray


def stamp_ns(msg):
    return msg.header.stamp.sec*1_000_000_000 + msg.header.stamp.nanosec


class Benchmark(Node):
    def __init__(self):
        super().__init__('cascade_tracking_benchmark')
        qos=QoSProfile(depth=5,reliability=ReliabilityPolicy.BEST_EFFORT)
        self.arrivals=OrderedDict()
        self.robot_arrivals=[]; self.age=[]; self.hop=[]
        self.valid=0; self.invalid=0; self.bad_age=0
        self.camera_sub=self.create_subscription(HandStateArray,'/cascade/perception/hands/camera_frame',self.camera,qos)
        self.robot_sub=self.create_subscription(HandStateArray,'/cascade/perception/hands/robot_frame',self.robot,qos)
    def camera(self,msg):
        self.arrivals[stamp_ns(msg)]=time.monotonic_ns()
        while len(self.arrivals)>120: self.arrivals.popitem(last=False)
    def robot(self,msg):
        now=time.monotonic_ns()
        if not msg.observation_valid:
            self.invalid+=1; return
        self.valid+=1; self.robot_arrivals.append(now)
        stamp=stamp_ns(msg)
        age=(self.get_clock().now().nanoseconds-stamp)/1e6
        if 0<=age<=5000 and stamp>0: self.age.append(age)
        else: self.bad_age+=1
        prev=self.arrivals.pop(stamp,None)
        if prev is not None and now>=prev: self.hop.append((now-prev)/1e6)
    @staticmethod
    def summary(label,values):
        if not len(values): print(label+': unavailable'); return
        a=np.asarray(values)
        print(f'{label}: n={len(a)} mean={a.mean():.2f} p95={np.percentile(a,95):.2f} p99={np.percentile(a,99):.2f} max={a.max():.2f} ms')
    def results(self,elapsed):
        print(f'Valid output: {self.valid/elapsed:.2f} Hz | valid={self.valid} invalid={self.invalid}')
        self.summary('Header-to-subscriber age (clock-dependent)',self.age)
        self.summary('Matched camera-to-robot topic arrival delta (includes subscriber scheduling)',self.hop)
        self.summary('Robot-frame interarrival interval',np.diff(self.robot_arrivals)/1e6)
        print('Rejected header ages:',self.bad_age)
        print('Not a certified latency or stopping-time measurement; fallback receipt stamps omit acquisition time.')


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--seconds',type=float,default=30.)
    args=parser.parse_args()
    if args.seconds<=0: parser.error('--seconds must be positive')
    rclpy.init(args=[]); node=Benchmark(); start=time.monotonic()
    try:
        while rclpy.ok() and time.monotonic()-start<args.seconds: rclpy.spin_once(node,timeout_sec=.05)
    except KeyboardInterrupt: pass
    finally:
        node.results(max(time.monotonic()-start,.001)); node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()

if __name__=='__main__': main()
