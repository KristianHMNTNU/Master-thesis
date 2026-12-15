import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from geometry_msgs.msg import Wrench
from nav_msgs.msg import Odometry
from scipy.spatial.transform import Rotation

from master_control.observer import PassiveObserver


class ObserverNode(Node):

    def __init__(self):
        super().__init__("observer")

        # Nominal model, from the common part of the yaml file, 3x3 given row by row
        M0 = np.array(self.get_param("M0", Parameter.Type.DOUBLE_ARRAY)).reshape(3, 3)
        D0 = np.array(self.get_param("D0", Parameter.Type.DOUBLE_ARRAY)).reshape(3, 3)

        # Observer parameters, gains given as diagonals
        self.dt = self.get_param("dt", Parameter.Type.DOUBLE)
        L1 = np.diag(self.get_param("L1", Parameter.Type.DOUBLE_ARRAY))
        L2 = np.diag(self.get_param("L2", Parameter.Type.DOUBLE_ARRAY))
        L3 = np.diag(self.get_param("L3", Parameter.Type.DOUBLE_ARRAY))
        Tb = self.get_param("Tb", Parameter.Type.DOUBLE_ARRAY)

        # The estimate starts at zero, and is moved to the first measurement in step
        self.observer = PassiveObserver(M0, D0, L1, L2, L3, Tb, np.zeros(3))
        self.initialized = False

        # Latest measurement eta = [x, y, psi], None until the first message
        self.eta = None
        # Latest commanded force tau = [X, Y, N], zero until the first message
        self.tau = np.zeros(3)

        self.create_subscription(Odometry, "measurement/odom", self.odom_callback, 10)
        self.create_subscription(Wrench, "control/tau_cmd", self.tau_callback, 10)
        
        self.odom_pub = self.create_publisher(Odometry, "observer/odom", 10)
        self.bias_pub = self.create_publisher(Wrench, "observer/bias", 10)

        self.create_timer(self.dt, self.step)


    def get_param(self, name, param_type):
        # Declare the parameter and read its value from the yaml file
        return self.declare_parameter(name, param_type).value

    def odom_callback(self, msg):
        # Only the measured position and heading are used, not the velocity
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        psi = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_euler("xyz")[2]
        self.eta = np.array([p.x, p.y, psi])

    def tau_callback(self, msg):
        self.tau = np.array([msg.force.x, msg.force.y, msg.torque.z])

    def step(self):
        # Nothing to do before the first measurement
        if self.eta is None:
            return

        # Start the estimate at the first measurement, so it does not jump from zero
        if not self.initialized:
            self.observer.eta_hat = self.eta.copy()
            self.initialized = True

        self.observer.update(self.eta, self.tau, self.dt)
        self.publish_estimate()

    def publish_estimate(self):
        eta_hat = self.observer.eta_hat
        nu_hat = self.observer.nu_hat
        b_hat = self.observer.b_hat

        # eta_hat and nu_hat as Odometry, in the same frames as the simulator
        msg = Odometry()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "world"
        msg.child_frame_id = "base_link_ned"
        msg.pose.pose.position.x = float(eta_hat[0])
        msg.pose.pose.position.y = float(eta_hat[1])
        q = Rotation.from_euler("xyz", [0.0, 0.0, eta_hat[2]]).as_quat()
        msg.pose.pose.orientation.x = float(q[0])
        msg.pose.pose.orientation.y = float(q[1])
        msg.pose.pose.orientation.z = float(q[2])
        msg.pose.pose.orientation.w = float(q[3])
        msg.twist.twist.linear.x = float(nu_hat[0])
        msg.twist.twist.linear.y = float(nu_hat[1])
        msg.twist.twist.angular.z = float(nu_hat[2])
        self.odom_pub.publish(msg)

        # b_hat as a Wrench, force in north and east and moment about z
        bias = Wrench()
        bias.force.x = float(b_hat[0])
        bias.force.y = float(b_hat[1])
        bias.torque.z = float(b_hat[2])
        self.bias_pub.publish(bias)

def main():
    rclpy.init()
    node = ObserverNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()