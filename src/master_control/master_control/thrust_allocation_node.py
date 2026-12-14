import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter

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

    def get_param(self, name, param_type):
        # Declare the parameter and read its value from the yaml file
        return self.declare_parameter(name, param_type).value


def main():
    rclpy.init()
    node = ThrustAllocationNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()