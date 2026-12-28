#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <string>

#include <octomap/OcTree.h>
#include <octomap_msgs/conversions.h>
#include <octomap_msgs/msg/octomap.hpp>
#include <rclcpp/rclcpp.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

namespace
{
constexpr double resolution = 0.025;
using Marker = visualization_msgs::msg::Marker;
using Map = octomap_msgs::msg::Octomap;

// Occupy every voxel intersecting the sphere so grid discretization cannot shrink it.
void occupy_sphere(octomap::OcTree & tree, const std::array<double, 3> & center, double radius)
{
  std::array<int, 3> first, last;
  for (size_t axis = 0; axis < center.size(); ++axis) {
    first[axis] = static_cast<int>(std::floor((center[axis] - radius) / resolution));
    last[axis] = static_cast<int>(std::floor((center[axis] + radius) / resolution));
  }
  for (int x = first[0]; x <= last[0]; ++x) {
    for (int y = first[1]; y <= last[1]; ++y) {
      for (int z = first[2]; z <= last[2]; ++z) {
        const std::array<double, 3> voxel{(x + 0.5) * resolution, (y + 0.5) * resolution,
                                           (z + 0.5) * resolution};
        double distance_squared = 0;
        for (size_t axis = 0; axis < center.size(); ++axis) {
          const double gap = std::max(0.0, std::abs(center[axis] - voxel[axis]) - resolution / 2);
          distance_squared += gap * gap;
        }
        if (distance_squared <= radius * radius) {
          tree.updateNode(octomap::point3d(voxel[0], voxel[1], voxel[2]), true, true);
        }
      }
    }
  }
}

bool supported_marker(const Marker & marker)
{
  const auto & pose = marker.pose;
  const auto & scale = marker.scale;
  return marker.type == Marker::SPHERE_LIST && marker.action == Marker::ADD &&
         marker.header.frame_id == "panda_link0" &&
         pose.position.x == 0 && pose.position.y == 0 && pose.position.z == 0 &&
         pose.orientation.x == 0 && pose.orientation.y == 0 && pose.orientation.z == 0 &&
         pose.orientation.w == 1 && std::isfinite(scale.x) && scale.x > 0 &&
         scale.x <= 0.15 && scale.x == scale.y && scale.x == scale.z &&
         marker.points.size() <= 2048;
}
}  // namespace

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<rclcpp::Node>("cascade_sphere_octomap");
  const bool legacy_real_mode = node->declare_parameter("real_plan_only", false);
  const bool real_domain = node->declare_parameter("use_real_hardware_domain", legacy_real_mode);
  const std::string expected_domain = real_domain ? "43" : "42";
  const char * domain = std::getenv("ROS_DOMAIN_ID");
  const char * local = std::getenv("ROS_LOCALHOST_ONLY");
  if (!domain || domain != expected_domain || !local || std::string(local) != "1") {
    RCLCPP_ERROR(node->get_logger(), "Sphere mapping requires ROS domain %s and localhost only",
                 expected_domain.c_str());
    rclcpp::shutdown();
    return 1;
  }

  auto publisher = node->create_publisher<Map>("/cascade/replan/sphere_octomap", 5);
  auto subscription = node->create_subscription<visualization_msgs::msg::MarkerArray>(
    "/cascade/perception/obstacles/spheres", rclcpp::QoS(1),
    [&](const visualization_msgs::msg::MarkerArray & batch) {
      const auto marker = std::find_if(batch.markers.begin(), batch.markers.end(),
          [](const Marker & candidate) {
            return candidate.ns == "cascade_obstacle_spheres" && candidate.id == 0;
          });
      if (marker == batch.markers.end() || marker->action != Marker::ADD) {
        return;
      }
      const double age = (node->now() - rclcpp::Time(marker->header.stamp)).seconds();
      if (!(0 <= age && age <= 0.60) || !supported_marker(*marker)) {
        RCLCPP_WARN_THROTTLE(node->get_logger(), *node->get_clock(), 2000,
                            "Rejected stale or unsupported CASCADE sphere snapshot");
        return;
      }
      octomap::OcTree tree(resolution);
      // A free leaf keeps an empty observation serializable. No other free rays are inserted.
      tree.updateNode(octomap::point3d(2.0F, 2.0F, 2.0F), false, true);
      for (const auto & point : marker->points) {
        const std::array<double, 3> center{point.x, point.y, point.z};
        if (!std::all_of(center.begin(), center.end(),
                        [](double value) { return std::isfinite(value) && std::abs(value) <= 10; })) {
          RCLCPP_WARN_THROTTLE(node->get_logger(), *node->get_clock(), 2000,
                              "Rejected snapshot containing an invalid sphere position");
          return;
        }
        occupy_sphere(tree, center, marker->scale.x / 2);
      }
      tree.updateInnerOccupancy();
      Map msg;
      if (octomap_msgs::binaryMapToMsg(tree, msg)) {
        msg.header = marker->header;
        publisher->publish(msg);
      }
    });

  rclcpp::spin(node);
  rclcpp::shutdown();
}
