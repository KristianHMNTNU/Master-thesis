import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from geometry_msgs.msg import Wrench, Twist, Accel
from nav_msgs.msg import Odometry

from master_control.pi_controller import PIController
from master_control.mrac_controller import MRACController


class VelocityControllerNode(Node):

    def __init__(self):
        super().__init__("velocity_controller")

        # Nominal model, from the common part of the yaml file, 3x3 given row by row
        M0 = np.array(self.get_param("M0", Parameter.Type.DOUBLE_ARRAY)).reshape(3, 3)
        D0 = np.array(self.get_param("D0", Parameter.Type.DOUBLE_ARRAY)).reshape(3, 3)

        self.dt = self.get_param("dt", Parameter.Type.DOUBLE)
        controller = self.get_param("controller", Parameter.Type.STRING)

        # LQR weights, given as diagonals
        Q_lqr = np.diag(self.get_param("Q_lqr", Parameter.Type.DOUBLE_ARRAY))
        R_lqr = np.diag(self.get_param("R_lqr", Parameter.Type.DOUBLE_ARRAY))
        Q_xi = np.diag(self.get_param("Q_xi", Parameter.Type.DOUBLE_ARRAY))

        # The chosen velocity controller
        if controller == "pi":
            self.controller = PIController(M0, D0, Q_lqr, Q_xi, R_lqr)
        elif controller == "mrac":
            Q0 = np.diag(self.get_param("Q0", Parameter.Type.DOUBLE_ARRAY))
            eps = self.get_param("eps", Parameter.Type.DOUBLE)
            sigma = self.get_param("sigma", Parameter.Type.INTEGER)
            Gamma_k = np.diag(self.get_param("Gamma_k", Parameter.Type.DOUBLE_ARRAY))
            Gamma_b = np.diag(self.get_param("Gamma_b", Parameter.Type.DOUBLE_ARRAY))
            self.controller = MRACController(M0, D0, Q_lqr, R_lqr, Q0, eps, sigma, Gamma_k, Gamma_b)
        else:
            raise ValueError(f"Unknown controller '{controller}', use 'pi' or 'mrac'")

        # Latest estimated velocity, None until the first message from the observer
        self.nu = None
        # Desired velocity and its derivative, zero until the first messages
        self.nu_d = np.zeros(3)
        self.nu_d_dot = np.zeros(3)

        self.create_subscription(Odometry, "observer/odom", self.odom_callback, 10)
        self.create_subscription(Twist, "guidance/nu_d", self.nu_d_callback, 10)
        self.create_subscription(Accel, "guidance/nu_d_dot", self.nu_d_dot_callback, 10)

        self.tau_pub = self.create_publisher(Wrench, "control/tau_cmd", 10)
        self.create_timer(self.dt, self.step)

    def get_param(self, name, param_type):
        # Declare the parameter and read its value from the yaml file
        return self.declare_parameter(name, param_type).value

    def odom_callback(self, msg):
        # Only the estimated velocity is used, nu_hat = [u, v, r]
        t = msg.twist.twist
        self.nu = np.array([t.linear.x, t.linear.y, t.angular.z])

    def nu_d_callback(self, msg):
        self.nu_d = np.array([msg.linear.x, msg.linear.y, msg.angular.z])

    def nu_d_dot_callback(self, msg):
        self.nu_d_dot = np.array([msg.linear.x, msg.linear.y, msg.angular.z])

    def step(self):
        # Nothing to do before the first estimate from the observer
        if self.nu is None:
            return

        tau = self.controller.update(self.nu, self.nu_d, self.nu_d_dot, self.dt)

        msg = Wrench()
        msg.force.x = float(tau[0])
        msg.force.y = float(tau[1])
        msg.torque.z = float(tau[2])
        self.tau_pub.publish(msg)


def main():
    rclpy.init()
    node = VelocityControllerNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()