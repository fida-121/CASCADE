#include <chrono>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <octomap/OcTree.h>
#include <octomap_msgs/conversions.h>
#include <octomap_msgs/msg/octomap.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_srvs/srv/trigger.hpp>

int main(int argc, char ** argv)
{
  const char * domain = std::getenv("ROS_DOMAIN_ID");
  const char * local = std::getenv("ROS_LOCALHOST_ONLY");
  if (!domain || std::string(domain) != "42" || !local || std::string(local) != "1") {
    return 1;
  }
  rclcpp::init(argc, argv);
  auto node = std::make_shared<rclcpp::Node>("cascade_octomap_fixture");
  node->declare_parameter("boxes", std::vector<double>{});
  auto publisher = node->create_publisher<octomap_msgs::msg::Octomap>(
      "/cascade/replan/test_octomap", 10);
  auto clear = node->create_service<std_srvs::srv::Trigger>(
      "~/clear", [&node](std_srvs::srv::Trigger::Request::SharedPtr,
                         std_srvs::srv::Trigger::Response::SharedPtr response) {
        const auto result = node->set_parameter(rclcpp::Parameter("boxes", std::vector<double>{}));
        response->success = result.successful;
        response->message = result.successful ? "Cleared fixture obstacles" : result.reason;
      });
  constexpr double resolution = 0.025;
  auto timer = node->create_wall_timer(std::chrono::milliseconds(200), [&] {
    const auto boxes = node->get_parameter("boxes").as_double_array();
    if (boxes.size() % 6 != 0 || boxes.size() > 60) {
      RCLCPP_ERROR_THROTTLE(node->get_logger(), *node->get_clock(), 2000,
                          "Expected up to ten groups of [cx, cy, cz, dx, dy, dz]");
      return;
    }
    octomap::OcTree tree(resolution);
    // Retain a valid serialized tree when the fixture has no occupied cells.
    tree.updateNode(octomap::point3d(1.5F, 1.5F, 0.1F), false, true);
    for (size_t i = 0; i < boxes.size(); i += 6) {
      for (size_t j = 0; j < 3; ++j) {
        if (!std::isfinite(boxes[i + j]) || std::abs(boxes[i + j]) > 2.0 ||
            !std::isfinite(boxes[i + j + 3]) || boxes[i + j + 3] < resolution ||
            boxes[i + j + 3] > 0.5) {
          RCLCPP_ERROR_THROTTLE(node->get_logger(), *node->get_clock(), 2000,
                               "Invalid fixture box");
          return;
        }
      }
      const auto cell_span = [&boxes, i, resolution](size_t axis) {
        const auto center = boxes[i + axis];
        const auto half_extent = boxes[i + axis + 3] / 2;
        return std::pair<int, int>{static_cast<int>(std::floor((center - half_extent) / resolution)),
                                   static_cast<int>(std::ceil((center + half_extent) / resolution))};
      };
      const auto [xmin, xmax] = cell_span(0);
      const auto [ymin, ymax] = cell_span(1);
      const auto [zmin, zmax] = cell_span(2);
      for (int x = xmin; x < xmax; ++x) {
        for (int y = ymin; y < ymax; ++y) {
          for (int z = zmin; z < zmax; ++z) {
            tree.updateNode(octomap::point3d((x + 0.5) * resolution, (y + 0.5) * resolution,
                                           (z + 0.5) * resolution), true, true);
          }
        }
      }
    }
    tree.updateInnerOccupancy();
    octomap_msgs::msg::Octomap msg;
    if (octomap_msgs::binaryMapToMsg(tree, msg)) {
      msg.header.frame_id = "panda_link0";
      msg.header.stamp = node->now();
      publisher->publish(msg);
    }
  });
  rclcpp::spin(node);
  rclcpp::shutdown();
}
