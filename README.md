# master_sim

![Voyager turning in RViz with PlotJuggler](docs/turn_test.gif)

## What it is

A ROS 2 node that simulates vessels with mcsimpy and publishes their motion.
Voyager has thruster dynamics and takes u and alpha for its thrusters; CSAD takes a force vector tau.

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

RViz opens with Voyager. The log shows `Simulating Voyager_DP_3DOF (3 DOF)` and `Listening for u ... on /voyager/thrusters/command`.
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
| `thrusters/command` | in | `std_msgs/Float32MultiArray` | u and alpha for all thrusters. Same format as in the lab. |
| `measurement/odom` | out | `nav_msgs/Odometry` | Position and heading in NED (`world`), velocities in body frame. |
| `simulator/thrusters` | out | `sensor_msgs/JointState` | Actual angle, propeller speed and thrust per thruster. Simulator only. |
| `simulator/tau` | out | `geometry_msgs/WrenchStamped` | Total force and moment from the thrusters. Simulator only. |

The node also publishes the transform `world` -> `base_link_ned` on `/tf`.

CSAD (`/csad`) has no thrusters. It takes tau on `control/force/command` (`geometry_msgs/Wrench`) and publishes `measurement/odom` and `simulator/tau`.

## What to send

One message on `/voyager/thrusters/command` (`std_msgs/Float32MultiArray`):

```
[u_tunnel, u_port, u_stb, alpha_port, alpha_stb]
```

The order is set by `u_order` and `alpha_order` in `voyager.yaml`.

- `u` is the fraction of max propeller speed, not a force.
- Azimuth: u in [0, 1], negative u gives 0. `alpha` in rad gives the direction of the thrust.
- Azimuth with u = 0: the angle stays where it is.
- Tunnel: u in [-1, 1]. The sign gives the direction (+ is starboard).
- Thrust goes as u²: u = 0.5 gives 1/4 of `f_max`.
- For a desired thrust f_d: u = sqrt(f_d / f_max).
- There is no watchdog. The thrusters keep the last command until a new one comes.

Examples:

```bash
# Port forward, starboard backward: the vessel turns to starboard
ros2 topic pub --once /voyager/thrusters/command std_msgs/msg/Float32MultiArray "{data: [0.0, 1.0, 1.0, 0.0, 3.1416]}"

# Tunnel to starboard at half speed
ros2 topic pub --once /voyager/thrusters/command std_msgs/msg/Float32MultiArray "{data: [0.5, 0.0, 0.0, 0.0, 0.0]}"

# Stop all thrusters
ros2 topic pub --once /voyager/thrusters/command std_msgs/msg/Float32MultiArray "{data: [0.0, 0.0, 0.0, 0.0, 0.0]}"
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

## Running in the lab

On Voyager, run `lab_bridge` instead of the simulator. It takes the same command on `/voyager/thrusters/command` and sends one `geometry_msgs/Wrench` per thruster to the thruster drivers on `/voyager/thruster/<name>/command`.

```bash
ros2 run master_sim lab_bridge --ros-args -r __ns:=/voyager
```

- The thruster drivers start disabled. Enable them with: `ros2 service call /voyager/thruster/enable std_srvs/srv/Empty`
- The drivers have a 2 s watchdog. Without a new command for 2 s, angle and speed are set to 0.

## What happens each time step

Setpoint for an azimuth. If u = 0, the angle setpoint is the current angle:

```math
\alpha_d = \alpha_{cmd}, \qquad \omega_d = \mathrm{clip}(u, 0, 1)\,\omega_{max}
```

Setpoint for a tunnel:

```math
\omega_d = \mathrm{clip}(u, -1, 1)\,\omega_{max}
```

Propeller speed, first order with rate limit:

```math
\dot\omega = -\mathrm{sat}\left(\frac{\omega - \omega_d}{T_\omega},\ \dot\omega_{max}\right)
```

Azimuth angle, first order with rate limit, shortest way round:

```math
\dot\alpha = -\mathrm{sat}\left(\frac{\mathrm{wrap}(\alpha - \alpha_d)}{T_\alpha},\ \dot\alpha_{max}\right)
```

Forward Euler step:

```math
\omega_{k+1} = \omega_k + \Delta t\,\dot\omega_k, \qquad \alpha_{k+1} = \mathrm{wrap}(\alpha_k + \Delta t\,\dot\alpha_k)
```

Thrust:

```math
f = f_{max}\,\frac{\omega}{\omega_{max}}\left|\frac{\omega}{\omega_{max}}\right|
```

Force and moment on the vessel:

```math
\tau = \sum_i \begin{bmatrix} \cos\alpha_i \\ \sin\alpha_i \\ l_{x,i}\sin\alpha_i - l_{y,i}\cos\alpha_i \end{bmatrix} f_i
```

Vessel model, integrated with RK4:

```math
M\dot\nu + D(\nu - \nu_c) = \tau, \qquad \dot\eta = R(\psi)\,\nu
```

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
| `command_topic` | | Topic for u and alpha | |
| `u_order` | | Which thruster each u in the message belongs to | Same as lab |
| `alpha_order` | | Which thruster each alpha in the message belongs to | Same as lab |
| `type` | | `tunnel` or `azimuth` | Real |
| `l_x`, `l_y` | m | Thruster position | Real |
| `alpha` | rad | Fixed tunnel angle | Real |
| `t_alpha` | s | Time constant for the angle | Placeholder |
| `alpha_dot_max` | rad/s | Max turning rate | Placeholder |
| `omega_max` | rad/s | Propeller speed at u = 1 | Placeholder |
| `t_omega` | s | Time constant for the propeller speed | Placeholder |
| `omega_dot_max` | rad/s² | Max propeller acceleration | Placeholder |
| `f_max` | N | Thrust at omega_max | Gezer and Skjetne (2024) |

The current can be changed while running:

```bash
ros2 param set /voyager/mcsim_node current_speed 0.1
```

## Changing parameters

- `f_max` sets the thrust in newton. The thrust allocation must use the same `f_max`.
- `omega_max` and `omega_dot_max` together set the time from zero to full propeller speed: `omega_max / omega_dot_max`. If one is changed, change the other by the same factor to keep that time.
- `omega_max` alone does not change the thrust.
- The names in `thruster_names` must match the names under `thrusters`.
- The names in `u_order` and `alpha_order` must be in `thruster_names`.
- With a namespace, the yaml file must start with `/**:`.
- Run `python3 -m colcon build --symlink-install` after changes, and restart the simulator.

## Assumptions

- All thruster dynamics values are placeholders. `f_max` = 1 N follows Gezer and Skjetne (2024).
- Thrust is quadratic in propeller speed.
- The origin of M and D is the same point as the thruster positions are given relative to.
- The azimuths can rotate freely through 180 degrees.

## Files

| File | Content |
|---|---|
| `requirements.txt` | pip packages for the venv |
| `docs/turn_test.gif` | GIF at the top of this README |
| `src/master_sim/master_sim/mcsim_node.py` | Simulator node |
| `src/master_sim/master_sim/lab_bridge.py` | Sends the command to the thruster drivers in the lab |
| `src/master_sim/master_sim/thruster_model.py` | Thruster dynamics, thrust and T(alpha) |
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
| `src/master_control/` | ROS2 package with the observer, velocity controllers (PI, MRAC) and thrust allocation. Not part of the simulator. |
| `scripts/` | Plain Python scripts without ROS2, such as offline simulations and analysis. |

## Credits

- The 3D models and URDF files in `cybership_description` are from CyberShip Software Suite, NTNU Marine Cybernetics Laboratory, under GPL-3.0: https://github.com/NTNU-MCS/cybership_software_suite
- The vessel models and the simulator are built on mcsimpy from NTNU-MCS: https://github.com/NTNU-MCS/mcsimpy
- M and D for Voyager are from the lab in TMR4243.
