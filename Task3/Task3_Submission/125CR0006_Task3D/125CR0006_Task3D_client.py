#!/usr/bin/env python3
import sys
import rclpy
from rclpy.node import Node
from task3.srv import PrimeFactors


class Task3DClient(Node):
    def __init__(self):
        super().__init__("task3d_client")
        self.client = self.create_client(PrimeFactors, "prime_factors")

        self.get_logger().info("Waiting for prime_factors service...")
        while not self.client.wait_for_service(timeout_sec=2.0):
            self.get_logger().info("Service not available, waiting...")

    def send_request(self, number: int):
        req = PrimeFactors.Request()
        req.number = number

        future = self.client.call_async(req)
        rclpy.spin_until_future_complete(self, future)

        if future.result() is not None:
            factors = list(future.result().factors)
            self.get_logger().info(
                f"Prime factors of {number}: {factors}"
            )
            print(f"\nPrime factors of {number}: {factors}\n")
        else:
            self.get_logger().error("Service call failed.")


def main(args=None):
    rclpy.init(args=args)
    node = Task3DClient()

    # Accept number from command-line argument, default to 360
    if len(sys.argv) > 1:
        try:
            number = int(sys.argv[1])
        except ValueError:
            print("Usage: ros2 run task3 Task3D_client.py <positive_integer>")
            number = 360
    else:
        number = 360  # default demo value

    node.send_request(number)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()