import math
import os
import yaml
import rclpy
from rclpy.node import Node
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Wrench
from std_msgs.msg import Float32MultiArray


# Runs in the lab instead of the simulator. Takes the same command as the simulator
# and sends one Wrench per thruster to the thruster drivers on Voyager.
class LabBridge(Node):
    def __init__(self):
        super().__init__("lab_bridge")

        # Message order from the simulator config, so both use the same
        config = os.path.join(get_package_share_directory("master_sim"), "config", "voyager.yaml")
        with open(config) as f:
            params = yaml.safe_load(f)["/**"]["ros__parameters"]
        self.u_order = params["u_order"]
        self.alpha_order = params["alpha_order"]

        self.pubs = {name: self.create_publisher(Wrench, f"thruster/{name}/command", 10) for name in self.u_order}
        sub = self.create_subscription(Float32MultiArray, params["command_topic"], self.command_callback, 10)
        self.get_logger().info(f"Forwarding {sub.topic_name} to thruster/<name>/command for {self.u_order}")

    # [u..., alpha...] -> one Wrench per thruster, clipped like in the simulator
    def command_callback(self, msg):
        n_u = len(self.u_order)
        if len(msg.data) != n_u + len(self.alpha_order):
            self.get_logger().warn(f"Expected {n_u + len(self.alpha_order)} values, got {len(msg.data)}")
            return

        u = dict(zip(self.u_order, msg.data[:n_u]))
        alpha = dict(zip(self.alpha_order, msg.data[n_u:]))
        for name in self.u_order:
            f = Wrench()
            if name in alpha:
                # Azimuth: only positive thrust, the angle gives the direction
                u_i = min(max(u[name], 0.0), 1.0)
                f.force.x = u_i * math.cos(alpha[name])
                f.force.y = u_i * math.sin(alpha[name])
            else:
                # Tunnel: the sign gives the direction
                f.force.x = min(max(u[name], -1.0), 1.0)
            self.pubs[name].publish(f)


def main(args=None):
    rclpy.init(args=args)
    node = LabBridge()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
