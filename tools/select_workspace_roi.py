#!/usr/bin/env python3
"""Capture one RGB frame, select two nested pixel ROIs and save diagnostic config."""
import argparse
import json
import os
from pathlib import Path
import tempfile
import time
from depth_obstacle_node import validate_roi


def write_config(path,config,overwrite=False):
    validate_roi(config)
    path=Path(path).expanduser()
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and not overwrite: raise FileExistsError(f'{path} exists; use --overwrite after checking it')
    with tempfile.NamedTemporaryFile(mode='w',dir=path.parent,encoding='utf-8',delete=False) as f:
        tmp=Path(f.name)
        json.dump(config,f,indent=2); f.write('\n')
    try:
        if overwrite: os.replace(tmp,path)
        else: os.link(tmp,path)  # atomic no-clobber, same directory
    finally:
        if tmp.exists(): tmp.unlink()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,help='Destination workspace_roi.yaml')
    parser.add_argument('--overwrite',action='store_true')
    parser.add_argument('--timeout',type=float,default=15.)
    args=parser.parse_args()
    if not 0<args.timeout<=120: parser.error('timeout must be in (0,120]')
    if Path(args.output).expanduser().exists() and not args.overwrite: parser.error('Output exists; pass --overwrite to replace')
    import cv2
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile,ReliabilityPolicy
    from sensor_msgs.msg import Image
    from cv_bridge import CvBridge
    rclpy.init(args=[])
    node=Node('cascade_roi_selector'); bridge=CvBridge(); captured={}
    def receive(msg):
        if captured: return
        if not msg.header.frame_id or msg.encoding not in ('bgr8','rgb8'): return
        try:
            frame=bridge.imgmsg_to_cv2(msg,desired_encoding='bgr8')
            if frame.shape!=(msg.height,msg.width,3): return
            # Reject obviously stale or future stamped observations.
            stamp=msg.header.stamp.sec*10**9+msg.header.stamp.nanosec
            age=(node.get_clock().now().nanoseconds-stamp)/1e9
            if stamp<=0 or not -0.05<=age<=1.0: return
            captured.update(image=frame.copy(),frame_id=msg.header.frame_id)
        except Exception as e: node.get_logger().warn(str(e))
    sub=node.create_subscription(Image,'/cascade/camera/color/image_raw',receive,QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT))
    print('Waiting for a fresh RGB image. Keep workspace clear and camera fixed.',flush=True)
    try:
        deadline=time.monotonic()+args.timeout
        while rclpy.ok() and not captured and time.monotonic()<deadline: rclpy.spin_once(node,timeout_sec=.1)
    finally:
        node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()
    if not captured: raise SystemExit('No fresh RGB image received. Check the camera topic and clocks.')
    image=captured['image']; h,w=image.shape[:2]
    print(f'Captured {w}x{h} in {captured["frame_id"]}. The image is now frozen; no continuous subscription.',flush=True)
    def pick(title,canvas):
        cv2.namedWindow(title,cv2.WINDOW_NORMAL)
        cv2.resizeWindow(title,min(w,1100),round(h*min(w,1100)/w))
        try:
            x,y,rw,rh=map(int,cv2.selectROI(title,canvas,showCrosshair=True,fromCenter=False))
        finally: cv2.destroyWindow(title)
        if rw<=0 or rh<=0: raise SystemExit('Selection canceled. No file saved.')
        return [x,y,x+rw,y+rh]
    try:
        print('1: Drag the LARGE monitoring rectangle. ENTER/SPACE confirms; C cancels.',flush=True)
        monitoring=pick('1 - Obstacle monitoring ROI',image)
        canvas=image.copy(); x0,y0,x1,y1=monitoring
        cv2.rectangle(canvas,(x0,y0),(x1-1,y1-1),(255,220,80),2)
        print('2: Drag the SMALL manipulation rectangle within the first. ENTER/SPACE confirms.',flush=True)
        manipulation=pick('2 - Manipulation ROI',canvas)
        config=validate_roi({'version':1,'width':w,'height':h,'frame_id':captured['frame_id'],'monitoring':monitoring,'manipulation':manipulation})
        x0,y0,x1,y1=manipulation; cv2.rectangle(canvas,(x0,y0),(x1-1,y1-1),(80,255,80),2)
        print('Review the preview. Press S to save or Q/Esc to cancel.',flush=True)
        title='Review ROIs - S save / Q cancel'; cv2.namedWindow(title,cv2.WINDOW_NORMAL); cv2.resizeWindow(title,min(w,1100),round(h*min(w,1100)/w)); cv2.imshow(title,canvas)
        while True:
            key=cv2.waitKey(100)&255
            if key==ord('s'):
                write_config(args.output,config,args.overwrite); print('Saved:',args.output); print(json.dumps(config,indent=2)); break
            if key in (ord('q'),27) or cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)<1:
                print('Canceled; no file saved'); break
    finally: cv2.destroyAllWindows()

if __name__=='__main__': main()
