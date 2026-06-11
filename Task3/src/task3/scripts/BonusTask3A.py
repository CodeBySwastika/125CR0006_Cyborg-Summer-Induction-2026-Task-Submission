#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
import math


class BonusTask3A(Node):
    def __init__(self):
        super().__init__("bonus_task3a")
        self.publisher = self.create_publisher(Twist, "/turtle1/cmd_vel", 10)
        self.timer = self.create_timer(0.05, self.control_loop)  # 20 Hz

        # Archimedean spiral: r = a + b*theta
        # Start with a non-zero 'a' so turtle skips the tight center curl
        self.a = 0.8         # initial radius — skips the converging center part
        self.b = 0.15        # ring spacing = 2*pi*0.15 ≈ 0.94 units apart
        self.theta = 0.0
        self.dtheta = 0.04   # constant angular step
        self.dt = 0.05

        self.max_radius = 4.8
        self.done = False
        self.get_logger().info("Bonus Task 3A started: tracing Archimedean spiral...")

    def control_loop(self):
        if self.done:
            self.publisher.publish(Twist())
            return

        r = self.a + self.b * self.theta

        if r >= self.max_radius:
            self.done = True
            self.publisher.publish(Twist())
            self.get_logger().info("Archimedean spiral complete. Stopping turtle.")
            return

        b = self.b
        omega = self.dtheta / self.dt  # constant = 0.8 rad/s

        linear_vel = math.sqrt(r**2 + b**2) * omega
        angular_vel = (r**2 + 2.0 * b**2) / (r**2 + b**2) * omega

        cmd = Twist()
        cmd.linear.x = float(linear_vel)
        cmd.angular.z = float(angular_vel)
        self.publisher.publish(cmd)

        self.theta += self.dtheta


def main(args=None):
    rclpy.init(args=args)
    node = BonusTask3A()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()