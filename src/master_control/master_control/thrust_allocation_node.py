import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from geometry_msgs.msg import Wrench
from std_msgs.msg import Float32MultiArray

import numpy as np

from master_control.thrust_allocator import ThrustAllocator, force_to_command

class ThrustAllocationNode(Node):

    def __init__(self):
        super().__init__("thrust_allocation")

        # Parameters from the yaml file
        self.dt = self.get_param("dt", Parameter.Type.DOUBLE)
        l_x = self.get_param("l_x", Parameter.Type.DOUBLE_ARRAY)
        l_y = self.get_param("l_y", Parameter.Type.DOUBLE_ARRAY)
        tunnel_alpha = self.get_param("tunnel_alpha", Parameter.Type.DOUBLE)
        w = self.get_param("w", Parameter.Type.DOUBLE_ARRAY)
        beta = self.get_param("beta", Parameter.Type.DOUBLE_ARRAY)
        gamma = self.get_param("gamma", Parameter.Type.DOUBLE)
        mu = self.get_param("mu", Parameter.Type.DOUBLE)
        eps = self.get_param("eps", Parameter.Type.DOUBLE)
        Omega_bar = self.get_param("Omega_bar", Parameter.Type.DOUBLE_ARRAY)
        zeta = self.get_param("zeta", Parameter.Type.DOUBLE_ARRAY)
        rho = self.get_param("rho", Parameter.Type.DOUBLE_ARRAY)
        F_max = self.get_param("F_max", Parameter.Type.DOUBLE_ARRAY)
        alpha_ref = self.get_param("alpha_ref", Parameter.Type.DOUBLE_ARRAY)

        # Port and starboard azimuth, then the tunnel thruster
        azimuths = [(l_x[0], l_y[0]), (l_x[1], l_y[1])]
        fixed = [(l_x[2], l_y[2], tunnel_alpha)]

        # W has one weight per element in xi: two for each azimuth, one for the tunnel
        W = np.diag([w[0], w[0], w[1], w[1], w[2]])

        self.allocator = ThrustAllocator(
            azimuths, fixed, W, w=w, beta=beta, gamma=gamma, eps=eps,
            Omega_bar=Omega_bar, zeta=zeta, F_max=F_max, rho=rho, mu=mu,
        )

        # DP mode: reference directions in rad, no preferred sign for the tunnel thruster
        self.allocator.set_reference(np.deg2rad(alpha_ref), [0.0])

        # Needed again when force is converted to u
        self.F_max = F_max

        # Latest commanded force [X, Y, N], zero until the first message
        self.tau_cmd = np.zeros(3)

        self.create_subscription(Wrench, "control/tau_cmd", self.tau_callback, 10)
        self.command_pub = self.create_publisher(Float32MultiArray, "thrusters/command", 10)
        self.create_timer(self.dt, self.step)

    def get_param(self, name, param_type):
        # Declare the parameter and read its value from the yaml file
        return self.declare_parameter(name, param_type).value

    def tau_callback(self, msg):
        # Only store the latest command, the allocator runs in step
        self.tau_cmd = np.array([msg.force.x, msg.force.y, msg.torque.z])

    def step(self):
        # tau_cmd is constant between messages, so tau_cmd_dot = 0 for now
        f, alpha = self.allocator.update(self.tau_cmd, np.zeros(3), self.dt)
        u = force_to_command(f, self.F_max)

        # Allocator order is [port, starboard, tunnel],
        # the simulator wants [u_tunnel, u_port, u_stb, alpha_port, alpha_stb]
        msg = Float32MultiArray()
        msg.data = [float(u[2]), float(u[0]), float(u[1]), float(alpha[0]), float(alpha[1])]
        self.command_pub.publish(msg)


def main():
    rclpy.init()
    node = ThrustAllocationNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()