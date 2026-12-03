# Drone RL Project --- Setup Instructions

This document describes the current ROS Noetic / Gazebo setup for the
monocular vision-based drone reinforcement-learning project.

## Terminal 1: Launch Gazebo and the drone

``` bash
source /opt/ros/noetic/setup.bash
source ~/catkin_ws/devel/setup.bash

roslaunch ~/CPS_580/CPS-480-580-Project-Collision-avoidance/launch/quadrotor_sensors.launch
```

This launches: - Gazebo 11 simulation - Hector quadrotor model and
controllers - RGB camera - Hokuyo UTM-30LX LiDAR

### Current LiDAR configuration

Configured in `models/quadrotor_with_sensors.gazebo.xacro`.

-   ROS topic: `/scan`
-   Update rate: `40 Hz`
-   Ray count: `1081`
-   Field of view: `-135°` to `+135°`
-   Mount position relative to `base_link`: `xyz="0.0 0.0 0.10"`

The LiDAR is retained for the existing auxiliary collision check. It is
not the depth input to the D3QN agent.

## Takeoff and initial stabilization

After Gazebo has launched and the drone has spawned, use a separate terminal to engage the motors and issue a short vertical takeoff command.

Source ROS first:

```bash
source /opt/ros/noetic/setup.bash
source ~/catkin_ws/devel/setup.bash
```

Engage the motors:

```bash
python - <<'PY'
import rospy
from geometry_msgs.msg import Twist

rospy.init_node("controlled_takeoff")
pub = rospy.Publisher("/cmd_vel", Twist, queue_size=10)
rate = rospy.Rate(10)

def send_velocity(z):
    msg = Twist()
    msg.linear.z = z
    pub.publish(msg)

while pub.get_num_connections() == 0 and not rospy.is_shutdown():
    rate.sleep()

print("Taking off...")
start = rospy.Time.now()

while (rospy.Time.now() - start).to_sec() < 2.0:
    send_velocity(0.5)
    rate.sleep()

print("Switching to zero velocity...")
while not rospy.is_shutdown():
    send_velocity(0.0)
    rate.sleep()
PY
```

The script commands upward velocity (`linear.z = 0.5`) for two seconds, then continuously publishes zero velocity. Keep it running while the drone is being held at zero commanded velocity. This is a zero-velocity command, not a guarantee of altitude-hold or perfectly stable hovering; monitor the simulation.

## Terminal 2: Start FCRN depth estimation

``` bash
conda deactivate
source ~/CPS_580/yolo-depth-env/bin/activate

source /opt/ros/noetic/setup.bash
source ~/catkin_ws/devel/setup.bash

cd ~/CPS_580/CPS-480-580-Project-Collision-avoidance

python yolo_depth_node.py
```

The FCRN node: 1. Subscribes to `/camera/rgb/image_raw`. 2. Processes
RGB images using the pretrained FCRN model. 3. Estimates depth from the
camera images. 4. Publishes estimated depth to `/estimated_depth`.

Pretrained checkpoint:

`NYU_FCRN-checkpoint/NYU_FCRN.ckpt`

## Terminal 3: Start D3QN training

``` bash
source ~/CPS_580/fcrn-clean-env/bin/activate

source /opt/ros/noetic/setup.bash
source ~/catkin_ws/devel/setup.bash

export PYTHONPATH="$HOME/CPS_580/FCRN-DepthPrediction/tensorflow:$HOME/catkin_ws/devel/lib/python3/dist-packages:/opt/ros/noetic/lib/python3/dist-packages"

cd ~/CPS_580/CPS-480-580-Project-Collision-avoidance

python D3QN_V3.py
```

The D3QN agent: - Receives estimated depth from `/estimated_depth`. -
Uses a six-frame depth stack. - Selects actions for the drone. - Uses
`/scan` for the existing auxiliary collision check.

## Optional: Verify sensor topics

Run these commands in another terminal.

### Check the RGB camera

``` bash
rostopic hz /camera/rgb/image_raw
```

### Check FCRN estimated depth

``` bash
rostopic hz /estimated_depth
```

Expected rate: approximately `5 Hz`.

### Check LiDAR

``` bash
rostopic hz /scan
```

Expected rate: approximately `40 Hz`.

Press `Ctrl+C` to stop each rate check.

## Current project architecture

``` text
       Gazebo Simulation
              |
       +------+------+
       |             |
   RGB Camera      LiDAR
       |             |
       v             v
      FCRN       Collision Check
       |
       v
 Estimated Depth
       |
       v
      D3QN
       |
       v
   Drone Actions
       |
       v
      Gazebo
```

**Important:** The D3QN receives estimated depth from FCRN, not actual
LiDAR depth. LiDAR is retained as an auxiliary collision detector.

## Startup order

1.  Start Gazebo in Terminal 1.
2.  Start FCRN in Terminal 2.
3.  Start D3QN in Terminal 3.

Do not run multiple D3QN instances simultaneously.

## Current progress

-   [x] Gazebo launches with the custom sensor model.
-   [x] RGB camera is configured.
-   [x] FCRN depth estimation is working.
-   [x] D3QN implementation is configured.
-   [x] LiDAR self-interference was addressed by raising its mount to
    `z=0.10`.
-   [ ] Verify that LiDAR detects actual obstacles.
-   [ ] Run and evaluate D3QN training.
