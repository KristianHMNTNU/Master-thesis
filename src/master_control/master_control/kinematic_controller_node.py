import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from geometry_msgs.msg import Twist, Accel, Pose2D
from nav_msgs.msg import Odometry
from scipy.spatial.transform import Rotation

from master_control.kinematic_controller import KinematicController


class KinematicControllerNode(Node):

    def __init__(self):
        super().__init__("kinematic_controller")

        self.dt = self.get_param("dt", Parameter.Type.DOUBLE)
        Kp = np.diag(self.get_param("Kp", Parameter.Type.DOUBLE_ARRAY))
        k_psi = self.get_param("k_psi", Parameter.Type.DOUBLE)
        r_max = self.get_param("r_max", Parameter.Type.DOUBLE)
        self.controller = KinematicController(Kp, k_psi, r_max)

        # Latest estimate from the observer, eta = [x, y, psi] and the yaw rate r
        self.eta = None
        self.r = 0.0
        # Target position [x, y] and heading, None until a target is sent
        self.p_t = None
        self.psi_t = None

        self.create_subscription(Odometry, "observer/odom", self.odom_callback, 10)
        self.create_subscription(Pose2D, "guidance/target", self.target_callback, 10)

        self.nu_d_pub = self.create_publisher(Twist, "guidance/nu_d", 10)
        self.nu_d_dot_pub = self.create_publisher(Accel, "guidance/nu_d_dot", 10)
        self.create_timer(self.dt, self.step)

    def get_param(self, name, param_type):
        # Declare the parameter and read its value from the yaml file
        return self.declare_parameter(name, param_type).value

    def odom_callback(self, msg):
        # Estimated position, heading and yaw rate from the observer
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        psi = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_euler("xyz")[2]
        self.eta = np.array([p.x, p.y, psi])
        self.r = msg.twist.twist.angular.z

    def target_callback(self, msg):
        self.p_t = np.array([msg.x, msg.y])
        self.psi_t = msg.theta

    def step(self):
        # Nothing to do before the first estimate and the first target
        if self.eta is None or self.p_t is None:
            return

        nu_d, r_d_dot = self.controller.update(self.eta, self.r, self.p_t, self.psi_t)

        msg = Twist()
        msg.linear.x = float(nu_d[0])
        msg.linear.y = float(nu_d[1])
        msg.angular.z = float(nu_d[2])
        self.nu_d_pub.publish(msg)

        # Only the yaw part of nu_d_dot is known here, the rest is zero
        acc = Accel()
        acc.angular.z = float(r_d_dot)
        self.nu_d_dot_pub.publish(acc)


def main():
    rclpy.init()
    node = KinematicControllerNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()