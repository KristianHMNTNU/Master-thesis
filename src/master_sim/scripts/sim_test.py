"""Test f: fixed thruster commands to the simulator, without a controller.

Start the simulator first:  ros2 launch master_sim voyager.launch.py
Then run:                   python3 src/master_sim/scripts/sim_test.py <case>
Cases: forward, starboard, turn. Restart the simulator between cases.
Plots are saved to src/master_sim/scripts/plots/.
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Wrench
from nav_msgs.msg import Odometry
from sensor_msgs.msg import JointState
from scipy.spatial.transform import Rotation

NS = "/voyager"
DURATION = 20.0  # [s]
# Fixed commands (force.x, force.y) per thruster, and the expected motion
CASES = {
    "forward": ({"tunnel": (0.0, 0.0), "port": (1.0, 0.0), "starboard": (1.0, 0.0)},
                "u > 0, v = 0, r = 0"),
    "starboard": ({"tunnel": (1.0, 0.0), "port": (0.0, 1.0), "starboard": (0.0, 1.0)},
                  "v > 0"),
    "turn": ({"tunnel": (0.0, 0.0), "port": (1.0, 0.0), "starboard": (-1.0, 0.0)},
             "r > 0"),
}
PLOT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")


class SimTest(Node):
    def __init__(self, commands):
        super().__init__("sim_test")
        self.commands = commands
        self.pubs = {name: self.create_publisher(Wrench, f"{NS}/thruster/{name}/command", 10) for name in commands}
        self.create_subscription(Odometry, f"{NS}/measurement/odom", self.odom_callback, 10)
        self.create_subscription(JointState, f"{NS}/simulator/thrusters", self.thruster_callback, 10)
        self.create_timer(0.1, self.publish_commands)
        self.t0 = self.get_clock().now()
        self.odom = []  # rows: t, x, y, psi, u, v, r
        self.thr = []   # rows: t, alpha..., omega..., f...
        self.names = []

    def t(self):
        return (self.get_clock().now() - self.t0).nanoseconds * 1e-9

    def publish_commands(self, zero=False):
        for name, (u_x, u_y) in self.commands.items():
            msg = Wrench()
            if not zero:
                msg.force.x, msg.force.y = u_x, u_y
            self.pubs[name].publish(msg)

    def odom_callback(self, msg):
        q = msg.pose.pose.orientation
        psi = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_euler("xyz")[2]
        nu = msg.twist.twist
        self.odom.append([self.t(), msg.pose.pose.position.x, msg.pose.pose.position.y, psi,
                          nu.linear.x, nu.linear.y, nu.angular.z])

    def thruster_callback(self, msg):
        self.names = list(msg.name)
        self.thr.append([self.t(), *msg.position, *msg.velocity, *msg.effort])


def main():
    case = sys.argv[1]
    commands, expected = CASES[case]
    rclpy.init()
    node = SimTest(commands)
    while rclpy.ok() and node.t() < DURATION:
        rclpy.spin_once(node, timeout_sec=0.1)
    node.publish_commands(zero=True)
    node.destroy_node()
    rclpy.shutdown()

    odom = np.array(node.odom)
    thr = np.array(node.thr)
    n = len(node.names)

    # Body-frame velocities nu = (u, v, r), mean over the last 5 s
    t, x, y, psi, u, v, r = odom.T
    last = t > t[-1] - 5.0
    print(f"{case}: u = {u[last].mean():.3f} m/s, v = {v[last].mean():.3f} m/s, r = {np.rad2deg(r[last].mean()):.2f} deg/s, "
          f"expected {expected}")

    os.makedirs(PLOT_DIR, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(y, x)
    ax1.plot(y[0], x[0], "o", label="start")
    ax1.set(xlabel="y (east) [m]", ylabel="x (north) [m]", title=f"f) {case}: path", aspect="equal")
    ax1.legend()
    ax2.plot(t, np.rad2deg(np.unwrap(psi)))
    ax2.set(xlabel="t [s]", ylabel="psi [deg]", title=f"f) {case}: heading")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, f"f_{case}_motion.png"))

    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(7, 7))
    for k, (label, scale) in enumerate([("alpha [deg]", np.rad2deg(1.0)), ("omega [rad/s]", 1.0), ("f [N]", 1.0)]):
        for i, name in enumerate(node.names):
            axes[k].plot(thr[:, 0], scale * thr[:, 1 + k * n + i], label=name)
        axes[k].set(ylabel=label)
    axes[0].set(title=f"f) {case}: actual thruster states")
    axes[0].legend()
    axes[-1].set(xlabel="t [s]")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, f"f_{case}_thrusters.png"))
    print(f"   saved plots/f_{case}_motion.png and plots/f_{case}_thrusters.png")


if __name__ == "__main__":
    main()
