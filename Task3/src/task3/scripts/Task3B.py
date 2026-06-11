#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from turtlesim.msg import Pose
import math


WAYPOINTS = [
    [5.5, 9.5],
    [7.0, 5.5],
    [10.0, 5.5],
    [7.8, 3.0],
    [9.0, 0.5],
    [5.5, 2.5],
    [2.0, 0.5],
    [3.2, 3.0],
    [1.0, 5.5],
    [4.0, 5.5],
    [5.5, 9.5],
]

GOAL_TOLERANCE = 0.15   # distance threshold to consider waypoint reached
KP_LINEAR = 1.5         # proportional gain for linear velocity
KP_ANGULAR = 6.0        # proportional gain for angular velocity
MAX_LINEAR = 2.0
MAX_ANGULAR = 4.0


class Task3B(Node):
    def __init__(self):
        super().__init__("task3b")

        self.pose = None
        self.wp_index = 0
        self.done = False

        self.sub = self.create_subscription(
            Pose, "/turtle1/pose", self.pose_callback, 10
        )
        self.pub = self.create_publisher(Twist, "/turtle1/cmd_vel", 10)
        self.timer = self.create_timer(0.05, self.control_loop)  # 20 Hz

        self.get_logger().info("Task 3B started: waypoint navigation.")

    def pose_callback(self, msg):
        self.pose = msg

    def control_loop(self):
        if self.pose is None:
            return

        if self.done:
            self.pub.publish(Twist())
            return

        if self.wp_index >= len(WAYPOINTS):
            self.done = True
            self.pub.publish(Twist())
            self.get_logger().info("All waypoints reached. Stopping turtle.")
            return

        goal_x, goal_y = WAYPOINTS[self.wp_index]
        dx = goal_x - self.pose.x
        dy = goal_y - self.pose.y
        distance = math.sqrt(dx * dx + dy * dy)

        if distance < GOAL_TOLERANCE:
            self.get_logger().info(
                f"Reached waypoint {self.wp_index + 1}/{len(WAYPOINTS)}: "
                f"({goal_x}, {goal_y})"
            )
            self.wp_index += 1
            return

        # Heading error
        desired_theta = math.atan2(dy, dx)
        angle_error = desired_theta - self.pose.theta
        # Normalize to [-pi, pi]
        while angle_error > math.pi:
            angle_error -= 2 * math.pi
        while angle_error < -math.pi:
            angle_error += 2 * math.pi

        # Control
        linear_vel = min(KP_LINEAR * distance, MAX_LINEAR)
        angular_vel = KP_ANGULAR * angle_error
        angular_vel = max(-MAX_ANGULAR, min(MAX_ANGULAR, angular_vel))

        # Slow down if not facing the goal yet
        if abs(angle_error) > 0.5:
            linear_vel *= 0.3

        cmd = Twist()
        cmd.linear.x = float(linear_vel)
        cmd.angular.z = float(angular_vel)
        self.pub.publish(cmd)


def main(args=None):
    rclpy.init(args=args)
    node = Task3B()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()