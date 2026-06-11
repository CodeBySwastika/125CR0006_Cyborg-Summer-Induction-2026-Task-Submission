#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from task3.srv import PrimeFactors


def compute_prime_factors(n):
    """Return list of prime factors of n (with repetition)."""
    factors = []
    d = 2
    while d * d <= n:
        while n % d == 0:
            factors.append(d)
            n //= d
        d += 1
    if n > 1:
        factors.append(n)
    return factors


class Task3DServer(Node):
    def __init__(self):
        super().__init__("task3d_server")
        self.srv = self.create_service(
            PrimeFactors,
            "prime_factors",
            self.handle_request,
        )
        self.get_logger().info("PrimeFactors service server is ready.")

    def handle_request(self, request, response):
        n = request.number
        self.get_logger().info(f"Received request: factorize {n}")

        if n < 2:
            self.get_logger().warn(f"Input {n} is less than 2; returning empty list.")
            response.factors = []
        else:
            response.factors = compute_prime_factors(n)

        self.get_logger().info(f"Prime factors of {n}: {list(response.factors)}")
        return response


def main(args=None):
    rclpy.init(args=args)
    node = Task3DServer()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()