# Script to send the same sequence of steps in the desired
# velocity nu_d every time, so that PI and MRAC are tested with exactly the same
# reference.
#
# Run from ~/master_ws, in a terminal where ROS2 and the venv are sourced, after
# the simulator, the thrust allocation, the observer and the velocity controller:
#   python3 scripts/nu_d_steps.py
#
# It publishes nu_d on /voyager/guidance/nu_d at 10 Hz, and stops by itself at END.
# nu_d_dot is not sent, so the velocity controller uses nu_d_dot = 0.

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist

NS = "/voyager"

# (start time [s], [u_d [m/s], v_d [m/s], r_d [rad/s]]), each held until the next start time
STEPS = [
    (0.0,   [0.0, 0.0, 0.0]),
    (5.0,   [0.1, 0.0, 0.0]),
    (45.0,  [0.0, 0.0, 0.0]),
    (75.0,  [0.0, 0.05, 0.0]),
    (115.0, [0.0, 0.0, 0.0]),
    (145.0, [0.0, 0.0, 0.1]),
    (185.0, [0.0, 0.0, 0.0]),
]
END = 215.0   # [s]


class NuDSteps(Node):

    def __init__(self):
        super().__init__("nu_d_steps")
        self.pub = self.create_publisher(Twist, f"{NS}/guidance/nu_d", 10)
        self.t0 = self.get_clock().now()
        self.current = None
        self.done = False
        self.create_timer(0.1, self.publish)

    def publish(self):
        t = (self.get_clock().now() - self.t0).nanoseconds * 1e-9
        if t > END:
            self.done = True
            return

        # The latest step that has started
        nu_d = [values for start, values in STEPS if start <= t][-1]
        if nu_d != self.current:
            self.get_logger().info(f"t = {t:.1f} s, nu_d = {nu_d}")
            self.current = nu_d

        msg = Twist()
        msg.linear.x = float(nu_d[0])
        msg.linear.y = float(nu_d[1])
        msg.angular.z = float(nu_d[2])
        self.pub.publish(msg)


def main():
    rclpy.init()
    node = NuDSteps()
    while rclpy.ok() and not node.done:
        rclpy.spin_once(node, timeout_sec=0.1)
    node.get_logger().info("done")
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
