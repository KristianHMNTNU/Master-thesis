import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.exceptions import ParameterUninitializedException
import numpy as np
from mcsimpy.simulator import CSAD_DP_6DOF, CSADMan3DOF, RVG_DP_6DOF, GunnerusManeuvering3DoF
from master_sim.voyager import Voyager_DP_3DOF
from nav_msgs.msg import Odometry
from scipy.spatial.transform import Rotation
from geometry_msgs.msg import Wrench, WrenchStamped, TransformStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Float32MultiArray
from tf2_ros import TransformBroadcaster
from master_sim.thruster_model import command_to_setpoint, step_dynamics, thrust, thrust_to_tau

# Vessels that can be chosen with the "vessel" parameter
VESSELS = {
    "CSAD_DP_6DOF": CSAD_DP_6DOF,
    "CSADMan3DOF": CSADMan3DOF,
    "RVG_DP_6DOF": RVG_DP_6DOF,
    "GunnerusManeuvering3DoF": GunnerusManeuvering3DoF,
    "Voyager_DP_3DOF": Voyager_DP_3DOF,
}

# Parameters needed for each thruster type (set in the config)
THRUSTER_PARAMS = {
    "tunnel": ["l_x", "l_y", "alpha", "omega_max", "t_omega", "omega_dot_max", "f_max"],
    "azimuth": ["l_x", "l_y", "t_alpha", "alpha_dot_max", "omega_max", "t_omega", "omega_dot_max", "f_max"],
}



class McsimNode(Node):
    def __init__(self):
        super().__init__("mcsim_node")

        # Default values, overwritten by config/<vessel>.yaml
        self.declare_parameter("vessel", "CSAD_DP_6DOF")
        self.declare_parameter("dt", 0.01)
        self.declare_parameter("initial_pose", [0.0, 0.0, 0.0])
        self.declare_parameter("current_speed", 0.0)
        self.declare_parameter("current_direction", 0.0)

        vessel_name = self.get_parameter("vessel").value
        self.dt = self.get_parameter("dt").value
        x0, y0, psi0 = self.get_parameter("initial_pose").value

        # Vessel model and start position
        self.vessel = VESSELS[vessel_name](dt=self.dt, method="RK4")
        self.dof = self.vessel._dof
        if self.dof == 3:
            self.vessel.set_eta(np.array([x0, y0, psi0]))
        else:
            self.vessel.set_eta(np.array([x0, y0, 0.0, 0.0, 0.0, psi0]))

        self.get_logger().info(f"Simulating {vessel_name} ({self.dof} DOF), dt = {self.dt} s")

        self.tau = np.zeros(6)
        self.counter = 0
        self.odom_pub = self.create_publisher(Odometry, "measurement/odom", 10)
        self.tau_pub = self.create_publisher(WrenchStamped, "simulator/tau", 10)
        self.tf_broadcaster = TransformBroadcaster(self)

        # With thrusters in the config: u and alpha. Without: tau directly.
        self.setup_thrusters()
        if self.thrusters:
            self.thruster_pub = self.create_publisher(JointState, "simulator/thrusters", 10)
        else:
            self.wrench_sub = self.create_subscription(Wrench, "control/force/command", self.force_callback, 10)
        self.create_timer(self.dt, self.step)
        self.log_every = round(1.0 / self.dt)

    def setup_thrusters(self):
        self.declare_parameter("thruster_names", Parameter.Type.STRING_ARRAY)
        try:
            names = self.get_parameter("thruster_names").value
        except ParameterUninitializedException:
            names = []  # no thrusters in the config

        self.thrusters = []
        for name in names:
            prefix = f"thrusters.{name}."
            p = {"name": name}
            p["type"] = self.declare_parameter(prefix + "type", Parameter.Type.STRING).value
            for key in THRUSTER_PARAMS[p["type"]]:
                p[key] = self.declare_parameter(prefix + key, Parameter.Type.DOUBLE).value
            self.thrusters.append(p)

        # Thruster states. The tunnel angle is fixed.
        self.alpha = np.array([p.get("alpha", 0.0) for p in self.thrusters])
        self.omega = np.zeros(len(self.thrusters))
        # Latest command per thruster
        self.u = np.zeros(len(self.thrusters))
        self.alpha_cmd = self.alpha.copy()
        self.l_x = np.array([p["l_x"] for p in self.thrusters])
        self.l_y = np.array([p["l_y"] for p in self.thrusters])

        if not self.thrusters:
            return

        # Which thruster each place in the command message belongs to
        topic = self.declare_parameter("command_topic", Parameter.Type.STRING).value
        u_order = self.declare_parameter("u_order", Parameter.Type.STRING_ARRAY).value
        alpha_order = self.declare_parameter("alpha_order", Parameter.Type.STRING_ARRAY).value
        self.u_index = [names.index(n) for n in u_order]
        self.alpha_index = [names.index(n) for n in alpha_order]

        sub = self.create_subscription(Float32MultiArray, topic, self.command_callback, 10)
        self.get_logger().info(f"Listening for u {u_order} and alpha {alpha_order} on {sub.topic_name}")

    # [u..., alpha...], same format as in the lab
    def command_callback(self, msg):
        n_u = len(self.u_index)
        if len(msg.data) != n_u + len(self.alpha_index):
            self.get_logger().warn(f"Expected {n_u + len(self.alpha_index)} values, got {len(msg.data)}")
            return
        self.u[self.u_index] = msg.data[:n_u]
        self.alpha_cmd[self.alpha_index] = msg.data[n_u:]

    def update_thrusters(self):
        # command -> setpoint -> dynamics -> thrust -> tau
        f = np.zeros(len(self.thrusters))
        for i, p in enumerate(self.thrusters):
            alpha_d, omega_d = command_to_setpoint(self.u[i], self.alpha_cmd[i], self.alpha[i], p)
            self.alpha[i], self.omega[i] = step_dynamics(self.alpha[i], self.omega[i], alpha_d, omega_d, p, self.dt)
            f[i] = thrust(self.omega[i], p)
        tau_x, tau_y, tau_psi = thrust_to_tau(self.alpha, f, self.l_x, self.l_y)
        self.tau = np.array([tau_x, tau_y, 0.0, 0.0, 0.0, tau_psi])
        self.publish_thrusters(f)

    def publish_thrusters(self, f):
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = [p["name"] for p in self.thrusters]
        msg.position = self.alpha.tolist()  # actual angle alpha [rad]
        msg.velocity = self.omega.tolist()  # actual propeller speed omega [rad/s]
        msg.effort = f.tolist()             # actual thrust f [N]
        self.thruster_pub.publish(msg)

    def step(self):
        self.counter += 1

        if self.thrusters:
            self.update_thrusters()

        # 3 DOF models only use surge, sway and yaw
        if self.dof == 3:
            tau = self.tau[[0, 1, 5]]
        else:
            tau = self.tau


        Uc = self.get_parameter("current_speed").value
        beta_c = self.get_parameter("current_direction").value
        self.vessel.integrate(Uc, beta_c, tau)

        eta = self.vessel.get_eta()
        nu = self.vessel.get_nu()

        # Back to 6 DOF so the publishing is the same for all vessels
        if self.dof == 3:
            eta = np.array([eta[0], eta[1], 0.0, 0.0, 0.0, eta[2]])
            nu = np.array([nu[0], nu[1], 0.0, 0.0, 0.0, nu[2]])

        q = Rotation.from_euler("xyz", eta[3:6]).as_quat()

        self.publish_odom(eta, nu, q)
        self.publish_transform(eta, q)
        self.publish_tau()

        if self.counter % self.log_every == 0:
            self.get_logger().info(f"t = {self.counter * self.dt:.1f} s, x = {eta[0]:.3f} m, y = {eta[1]:.3f} m, psi = {eta[5]:.3f} rad")
        


    def publish_odom(self, eta, nu, q):
        msg = Odometry()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "world"
        msg.child_frame_id = "base_link_ned"
        msg.pose.pose.position.x = float(eta[0])
        msg.pose.pose.position.y = float(eta[1])
        msg.pose.pose.position.z = float(eta[2])
        msg.pose.pose.orientation.x = q[0]
        msg.pose.pose.orientation.y = q[1]
        msg.pose.pose.orientation.z = q[2]
        msg.pose.pose.orientation.w = q[3]
        msg.twist.twist.linear.x = float(nu[0])
        msg.twist.twist.linear.y = float(nu[1])
        msg.twist.twist.linear.z = float(nu[2])
        msg.twist.twist.angular.x = float(nu[3])
        msg.twist.twist.angular.y = float(nu[4])
        msg.twist.twist.angular.z = float(nu[5])
        self.odom_pub.publish(msg)
        
    def publish_transform(self, eta, q):
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = "world"
        t.child_frame_id = "base_link_ned"
        t.transform.translation.x = float(eta[0])
        t.transform.translation.y = float(eta[1])
        t.transform.translation.z = float(eta[2])
        t.transform.rotation.x = q[0]
        t.transform.rotation.y = q[1]
        t.transform.rotation.z = q[2]
        t.transform.rotation.w = q[3]
        self.tf_broadcaster.sendTransform(t)

    # Only used for vessels without thrusters
    def force_callback(self, msg):
        self.tau[0] = msg.force.x
        self.tau[1] = msg.force.y
        self.tau[2] = msg.force.z
        self.tau[3] = msg.torque.x
        self.tau[4] = msg.torque.y
        self.tau[5] = msg.torque.z

    def publish_tau(self):
        msg = WrenchStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_link_ned"
        msg.wrench.force.x = float(self.tau[0])
        msg.wrench.force.y = float(self.tau[1])
        msg.wrench.force.z = float(self.tau[2])
        msg.wrench.torque.x = float(self.tau[3])
        msg.wrench.torque.y = float(self.tau[4])
        msg.wrench.torque.z = float(self.tau[5])
        self.tau_pub.publish(msg)

def main(args=None):
    rclpy.init(args=args)
    node = McsimNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()