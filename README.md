# master_sim

![Voyager turning in RViz with PlotJuggler](docs/turn_test.gif)

## What it is

A ROS 2 node that simulates vessels with mcsimpy and publishes their motion.
Voyager has thruster dynamics and takes one command per thruster, like the real vessel; CSAD takes a force vector tau.

## Installation

Requires ROS 2 Jazzy on Ubuntu 24.04 (desktop install). If it is not installed, follow the official guide: https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html

### 1. System packages

```bash
sudo apt install git ros-dev-tools python3-venv python3-numpy python3-scipy python3-matplotlib
sudo rosdep init
rosdep update
```

### 2. Get the code

```bash
git clone https://github.com/KristianHMNTNU/master-thesis.git ~/master_ws
```

### 3. Python venv

```bash
cd ~/master_ws
python3 -m venv venv --system-site-packages --symlinks
touch venv/COLCON_IGNORE
source venv/bin/activate
pip install -r requirements.txt
```

### 4. Build

```bash
source /opt/ros/jazzy/setup.bash
source ~/master_ws/venv/bin/activate
cd ~/master_ws
rosdep install --from-paths src --ignore-src -y
python3 -m colcon build --symlink-install
```

Use `python3 -m colcon`, not `colcon`. Plain `colcon` builds with the system Python and the node will not find mcsimpy.

### 5. Every new terminal

```bash
source /opt/ros/jazzy/setup.bash
source ~/master_ws/venv/bin/activate
source ~/master_ws/install/setup.bash
```

These lines can be added to `~/.bashrc`.
Do not source `~/ros_ws` or `cybership_software_suite` in the same terminal.

### 6. Optional: PlotJuggler

```bash
sudo apt install ros-jazzy-plotjuggler-ros
ros2 run plotjuggler plotjuggler
```

### Check

```bash
ros2 launch master_sim voyager.launch.py
```

RViz opens with Voyager. The log shows `Simulating Voyager_DP_3DOF (3 DOF)` and one `Listening for ...` line per thruster.
In a second terminal, `ros2 topic hz /voyager/measurement/odom` shows about 100 Hz.

### WSL

- Requires WSL2 on Windows 11 with Ubuntu 24.04.
- Keep the workspace in `~/` inside WSL, not under `/mnt/c/`.
- If the RViz window is black or crashes: `export LIBGL_ALWAYS_SOFTWARE=1`.
- The rest is the same.

## Run

```bash
ros2 launch master_sim voyager.launch.py   # namespace /voyager
ros2 launch master_sim csad.launch.py      # namespace /csad
```

Each launch file starts the simulator, RViz and the 3D model.

## Topics

Voyager, in the `/voyager` namespace:

| Topic | Direction | Type | Content |
|---|---|---|---|
| `thruster/tunnel/command` | in | `geometry_msgs/Wrench` | Command to the tunnel thruster. Same topic as on the real vessel. |
| `thruster/port/command` | in | `geometry_msgs/Wrench` | Command to the port azimuth. Same topic as on the real vessel. |
| `thruster/starboard/command` | in | `geometry_msgs/Wrench` | Command to the starboard azimuth. Same topic as on the real vessel. |
| `measurement/odom` | out | `nav_msgs/Odometry` | Position and heading in NED (`world`), velocities in body frame. |
| `simulator/thrusters` | out | `sensor_msgs/JointState` | Actual angle, propeller speed and thrust per thruster. Simulator only. |
| `simulator/tau` | out | `geometry_msgs/WrenchStamped` | Total force and moment from the thrusters. Simulator only. |

The node also publishes the transform `world` -> `base_link_ned` on `/tf`.

CSAD (`/csad`) has no thrusters. It takes tau on `control/force/command` (`geometry_msgs/Wrench`) and publishes `measurement/odom` and `simulator/tau`.

## What to send

- `u` is normalized to [-1, 1]. It is the fraction of max propeller speed, not a force.
- Azimuth: uses `force.x` and `force.y`. The direction gives the angle. The length gives the propeller speed, limited to 1.
- Tunnel: uses only `force.x`. The sign gives the direction.
- Thrust goes as u²: u = 0.5 gives 1/4 of `f_max`.
- For a desired thrust f_d: u = sqrt(f_d / f_max).
- There is no watchdog. A thruster keeps the last command until it gets a new one.

Examples:

```bash
# Port azimuth forward at half speed
ros2 topic pub --once /voyager/thruster/port/command geometry_msgs/msg/Wrench "{force: {x: 0.5, y: 0.0}}"

# Tunnel to starboard at full speed
ros2 topic pub --once /voyager/thruster/tunnel/command geometry_msgs/msg/Wrench "{force: {x: 1.0}}"

# Stop the port azimuth
ros2 topic pub --once /voyager/thruster/port/command geometry_msgs/msg/Wrench "{}"
```

Fixed test commands with plots (cases: `forward`, `starboard`, `turn`). Restart the simulator between cases:

```bash
python3 src/master_sim/scripts/sim_test.py turn
```

Plots are saved to `src/master_sim/scripts/plots/`.

## What comes out

`simulator/thrusters` (`JointState`):

| Field | Meaning | Unit |
|---|---|---|
| `name` | `tunnel`, `port`, `starboard` (order of `thruster_names`) | |
| `position` | Actual angle alpha | rad |
| `velocity` | Actual propeller speed omega | rad/s |
| `effort` | Actual thrust f | N |

The tunnel angle is fixed at pi/2.

`simulator/tau` is the sum of all thrusters: `force.x` (surge, N), `force.y` (sway, N), `torque.z` (yaw, Nm). The other fields are 0.

## What happens each time step

Setpoint for an azimuth. If ‖u‖ ≤ `u_min`, the angle setpoint is the current angle:

$$\alpha_d = \operatorname{atan2}(u_y, u_x), \qquad \omega_d = \min(\lVert u \rVert, 1)\,\omega_{max}$$

Setpoint for a tunnel:

$$\omega_d = \operatorname{sat}(u_x, 1)\,\omega_{max}$$

Propeller speed, first order with rate limit:

$$\dot\omega = -\operatorname{sat}\left(\frac{\omega - \omega_d}{T_\omega},\ \dot\omega_{max}\right)$$

Azimuth angle, first order with rate limit, shortest way round:

$$\dot\alpha = -\operatorname{sat}\left(\frac{\operatorname{wrap}(\alpha - \alpha_d)}{T_\alpha},\ \dot\alpha_{max}\right)$$

Forward Euler step:

$$\omega_{k+1} = \omega_k + \Delta t\,\dot\omega_k, \qquad \alpha_{k+1} = \operatorname{wrap}(\alpha_k + \Delta t\,\dot\alpha_k)$$

Thrust:

$$f = f_{max}\,\frac{\omega}{\omega_{max}}\left|\frac{\omega}{\omega_{max}}\right|$$

Force and moment on the vessel:

$$\tau = \sum_i \begin{bmatrix} \cos\alpha_i \\ \sin\alpha_i \\ l_{x,i}\sin\alpha_i - l_{y,i}\cos\alpha_i \end{bmatrix} f_i$$

Vessel model, integrated with RK4:

$$M\dot\nu + D(\nu - \nu_c) = \tau, \qquad \dot\eta = R(\psi)\,\nu$$

## Parameters

`src/master_sim/config/voyager.yaml`. Thruster parameters are under `thrusters.<name>`.

| Parameter | Unit | What it does | Value |
|---|---|---|---|
| `vessel` | | Vessel model | |
| `dt` | s | Time step | |
| `initial_pose` | m, m, rad | Start position [x, y, psi] | |
| `current_speed` | m/s | Current speed | |
| `current_direction` | rad | Direction the current goes towards, in NED | |
| `thruster_names` | | Thrusters to simulate. Without it the node takes tau. | |
| `type` | | `tunnel` or `azimuth` | Real |
| `topic` | | Command topic | Real |
| `l_x`, `l_y` | m | Thruster position | Real |
| `alpha` | rad | Fixed tunnel angle | Real |
| `t_alpha` | s | Time constant for the angle | Placeholder |
| `alpha_dot_max` | rad/s | Max turning rate | Placeholder |
| `omega_max` | rad/s | Propeller speed at u = 1 | Placeholder |
| `t_omega` | s | Time constant for the propeller speed | Placeholder |
| `omega_dot_max` | rad/s² | Max propeller acceleration | Placeholder |
| `f_max` | N | Thrust at omega_max | Placeholder |
| `u_min` | | Below this ‖u‖ the azimuth keeps its angle | Same as lab (0) |

The current can be changed while running:

```bash
ros2 param set /voyager/mcsim_node current_speed 0.1
```

## Changing parameters

- `f_max` sets the thrust in newton. The thrust allocation must use the same `f_max`.
- `omega_max` and `omega_dot_max` together set the time from zero to full propeller speed: `omega_max / omega_dot_max`. If one is changed, change the other by the same factor to keep that time.
- `omega_max` alone does not change the thrust.
- The names in `thruster_names` must match the names under `thrusters`.
- With a namespace, the yaml file must start with `/**:`.
- Run `python3 -m colcon build --symlink-install` after changes, and restart the simulator.

## Assumptions

- All thruster dynamics values and `f_max` are placeholders.
- Thrust is quadratic in propeller speed.
- The origin of M and D is the same point as the thruster positions are given relative to.
- The azimuths can rotate freely through 180 degrees.

## Files

| File | Content |
|---|---|
| `requirements.txt` | pip packages for the venv |
| `docs/turn_test.gif` | GIF at the top of this README |
| `src/master_sim/master_sim/mcsim_node.py` | Simulator node |
| `src/master_sim/master_sim/thruster_model.py` | Thruster dynamics, thrust and B(alpha) |
| `src/master_sim/master_sim/voyager.py` | Voyager 3 DOF vessel model (M and D) |
| `src/master_sim/config/voyager.yaml` | Voyager parameters and thrusters |
| `src/master_sim/config/csad.yaml` | CSAD parameters |
| `src/master_sim/config/gunnerus.yaml` | Gunnerus parameters |
| `src/master_sim/launch/voyager.launch.py` | Starts Voyager with RViz |
| `src/master_sim/launch/csad.launch.py` | Starts CSAD with RViz |
| `src/master_sim/launch/gunnerus.launch.py` | Starts Gunnerus, without namespace and RViz |
| `src/master_sim/rviz/voyager.rviz` | RViz setup for Voyager |
| `src/master_sim/rviz/csad.rviz` | RViz setup for CSAD |
| `src/master_sim/scripts/thruster_tests.py` | Offline tests of the thruster model, without ROS |
| `src/master_sim/scripts/sim_test.py` | Fixed thruster commands to the running simulator, with plots |
| `src/cybership_description/` | URDF and 3D models for RViz |
| `MRAC/` | Controller under development. Not part of the simulator. |

## Credits

- The 3D models and URDF files in `cybership_description` are from CyberShip Software Suite, NTNU Marine Cybernetics Laboratory, under GPL-3.0: https://github.com/NTNU-MCS/cybership_software_suite
- The vessel models and the simulator are built on mcsimpy from NTNU-MCS: https://github.com/NTNU-MCS/mcsimpy
- M and D for Voyager are from the lab in TMR4243.
