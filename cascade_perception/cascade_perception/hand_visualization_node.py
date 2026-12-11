#!/usr/bin/env python3
"""Measured hand skeletons and explicitly separate occlusion predictions."""
import math
import rclpy
from rclpy.node import Node
from rclpy.duration import Duration
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.executors import ExternalShutdownException
from visualization_msgs.msg import Marker, MarkerArray
from cascade_interfaces.msg import HandStateArray, HandTrackStatus, HandTrackStatusArray

EDGES = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
         (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),
         (13,17),(17,18),(18,19),(19,20),(0,17)]
COLORS = [(0.1,1.,0.3),(0.1,0.7,1.),(0.9,0.3,1.),(1.,0.45,0.15)]


def finite(p):
    return all(math.isfinite(x) for x in (p.x,p.y,p.z))


class HandVisualizationNode(Node):
    def __init__(self):
        super().__init__('hand_visualization_node')
        for k, v in dict(landmark_diameter=.012, line_width=.005, palm_diameter=.025,
                         marker_lifetime=.30, target_frame='panda_link0').items():
            self.declare_parameter(k,v)
        self.p = lambda k: self.get_parameter(k).value
        inp = QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT)
        out = QoSProfile(depth=5,reliability=ReliabilityPolicy.RELIABLE)
        self.pub = self.create_publisher(MarkerArray,'/cascade/perception/hands/markers',out)
        self.sub = self.create_subscription(HandStateArray,'/cascade/perception/hands/robot_frame',self.measured,inp)
        self.status_sub = self.create_subscription(HandTrackStatusArray,'/cascade/perception/hands/tracking_status',self.status,inp)
        self.old = {'cascade_hands':set(), 'cascade_occluded':set()}
        self.get_logger().info('CASCADE visualization: persistent colours, IDs, velocity, amber occlusion predictions')

    def marker(self, header, ns, mid, kind, color, size):
        m = Marker()
        m.header = header
        m.ns, m.id, m.type, m.action = ns, mid, kind, Marker.ADD
        m.pose.orientation.w = 1.
        m.scale.x = m.scale.y = m.scale.z = float(size)
        m.color.r,m.color.g,m.color.b,m.color.a = map(float,color)
        m.lifetime = Duration(seconds=self.p('marker_lifetime')).to_msg()
        return m

    def publish(self, header, ns, markers):
        current = {m.id for m in markers}
        for mid in self.old[ns] - current:
            m = Marker(); m.header = header; m.ns = ns; m.id = mid; m.action = Marker.DELETE
            markers.append(m)
        self.pub.publish(MarkerArray(markers=markers))
        self.old[ns] = current

    def measured(self,msg):
        ns = 'cascade_hands'
        markers = []
        if msg.observation_valid and msg.header.frame_id == self.p('target_frame'):
            for i,h in enumerate(msg.hands):
                if len(h.landmarks)!=21 or len(h.landmark_valid)!=21:
                    continue
                # ID zero = measured but unassociated; grey temporary marker.
                base = 4*h.tracking_id if h.tracking_id else -4*(i+1)
                rgb = COLORS[(h.tracking_id-1)%len(COLORS)] if h.tracking_id else (.6,.6,.6)
                color = (*rgb,1.)
                valid = [bool(v and finite(p)) for v,p in zip(h.landmark_valid,h.landmarks)]
                m = self.marker(msg.header,ns,base,Marker.SPHERE_LIST,color,self.p('landmark_diameter'))
                m.points = [p for p,v in zip(h.landmarks,valid) if v]
                if m.points: markers.append(m)
                m = self.marker(msg.header,ns,base+1,Marker.LINE_LIST,color,self.p('line_width'))
                m.points = [h.landmarks[j] for a,b in EDGES if valid[a] and valid[b] for j in (a,b)]
                if m.points: markers.append(m)
                if h.palm_valid and finite(h.palm_center):
                    m = self.marker(msg.header,ns,base+2,Marker.SPHERE,(1.,.85,0.,1.),self.p('palm_diameter'))
                    m.pose.position = h.palm_center
                    markers.append(m)
                    label = self.marker(msg.header,ns,base+3,Marker.TEXT_VIEW_FACING,(1.,1.,1.,1.),.035)
                    label.pose.position.x = h.palm_center.x
                    label.pose.position.y = h.palm_center.y
                    label.pose.position.z = h.palm_center.z+.04
                    label.text = f'ID {h.tracking_id}' if h.tracking_id else 'Unassociated'
                    if h.velocity_valid and finite(h.palm_velocity):
                        speed = math.sqrt(sum(v*v for v in (h.palm_velocity.x,h.palm_velocity.y,h.palm_velocity.z)))
                        label.text += f' | {speed:.2f} m/s'
                    markers.append(label)
        self.publish(msg.header,ns,markers)

    def status(self,msg):
        ns = 'cascade_occluded'
        markers = []
        if msg.observation_valid and not msg.input_stale and msg.header.frame_id == self.p('target_frame'):
            for t in msg.tracks:
                if t.state != HandTrackStatus.OCCLUDED or not t.prediction_valid or not finite(t.predicted_palm):
                    continue
                m = self.marker(msg.header,ns,2*t.tracking_id,Marker.SPHERE,(1.,.55,.05,.45),.04)
                m.pose.position = t.predicted_palm
                markers.append(m)
                label = self.marker(msg.header,ns,2*t.tracking_id+1,Marker.TEXT_VIEW_FACING,(1.,.65,.1,1.),.035)
                label.pose.position.x = t.predicted_palm.x
                label.pose.position.y = t.predicted_palm.y
                label.pose.position.z = t.predicted_palm.z+.05
                label.text = f'ID {t.tracking_id} PREDICTED'
                markers.append(label)
        self.publish(msg.header,ns,markers)


def main(args=None):
    rclpy.init(args=args)
    node=HandVisualizationNode()
    try: rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException): pass
    finally:
        node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()


if __name__=='__main__': main()
