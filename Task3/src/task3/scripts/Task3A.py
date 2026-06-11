#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
import math


class Task3A(Node):
    def __init__(self):
        super().__init__("task3a")
        self.publisher = self.create_publisher(Twist, "/turtle1/cmd_vel", 10)
        self.timer = self.create_timer(0.05, self.control_loop)  # 20 Hz

        # Lemniscate of Bernoulli: x = a*sin(t), y = a*sin(t)*cos(t)
        # Parametric velocities derived analytically
        self.a = 2.5       # scale of the figure-8
        self.speed = 0.6   # how fast t advances per second
        self.t = 0.0
        self.dt = 0.05
        self.done = False

        # We need one full period: t goes 0 -> 2*pi
        self.t_end = 2.0 * math.pi

        self.get_logger().info("Task 3A started: tracing infinity path...")

    def control_loop(self):
        if self.done:
            # Stop the turtle
            self.publisher.publish(Twist())
            return

        t = self.t
        a = self.a
        s = self.speed

        # Position on lemniscate
        # x(t) = a * sin(t)
        # y(t) = a * sin(t) * cos(t)
        # dx/dt = a * cos(t)
        # dy/dt = a * (cos^2(t) - sin^2(t)) = a * cos(2t)
        dxdt = a * math.cos(t) * s
        dydt = a * math.cos(2.0 * t) * s

        # Linear speed (world frame)
        linear_speed = math.sqrt(dxdt**2 + dydt**2)

        # Heading at current t
        heading = math.atan2(dydt, dxdt)

        # Heading at next t (for angular velocity)
        t_next = t + self.dt * s
        dxdt_next = a * math.cos(t_next) * s
        dydt_next = a * math.cos(2.0 * t_next) * s
        heading_next = math.atan2(dydt_next, dxdt_next)

        # Angular velocity = change in heading / dt
        dheading = heading_next - heading
        # Wrap to [-pi, pi]
        while dheading > math.pi:
            dheading -= 2 * math.pi
        while dheading < -math.pi:
            dheading += 2 * math.pi

        angular_speed = dheading / self.dt

        cmd = Twist()
        cmd.linear.x = float(linear_speed)
        cmd.angular.z = float(angular_speed)
        self.publisher.publish(cmd)

        self.t += self.dt * s

        if self.t >= self.t_end:
            self.done = True
            self.get_logger().info("Infinity path complete. Stopping turtle.")


def main(args=None):
    rclpy.init(args=args)
    node = Task3A()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()