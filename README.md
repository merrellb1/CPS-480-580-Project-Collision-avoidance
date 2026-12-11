# Collision-avoidance
We based our class project on the paper: Towards Monocular Vision Based Collision Avoidance Using Deep Reinforcement Learning
You could see the algorithm verification in real environment from [here](https://www.youtube.com/watch?v=oSQHCsvuE-8). No distance sensors are used. 
The paper can be found in [here](https://www.sciencedirect.com/science/article/pii/S0957417422002111?via%3Dihub).

![충돌회피 1 (2)](https://user-images.githubusercontent.com/44888654/137864151-2f426558-5fd0-48c9-9b8b-7e606caf02e7.gif) ![충돌회피 2 (2)](https://user-images.githubusercontent.com/44888654/137863865-6b8fc3b1-329d-41f0-825e-bb329854d923.gif) ![충돌회피 3](https://user-images.githubusercontent.com/44888654/137863889-5f479905-b3fa-4aad-afb3-8ebdce4480ba.gif) ![충돌회피 5](https://user-images.githubusercontent.com/44888654/137865193-c99dda20-8176-4efe-8108-b9abbbfd18f7.gif)

### Setup:
We are using Ubuntu 20.04

Install ROS Noetic from [here](https://wiki.ros.org/noetic/Installation/Ubuntu)

Run 
```bash
sudo apt update
sudo apt install gazebo11

sudo apt install ros-noetic-gazebo-ros-pkgs ros-noetic-gazebo-ros-control
```

We also use a port of the hector-copter from this github: [](https://github.com/RAFALAMAO/hector-quadrotor-noetic?utm_source=chatgpt.com)
### Citation
```
@article{kim2022towards,
  title={Towards monocular vision-based autonomous flight through deep reinforcement learning},
  author={Kim, Minwoo and Kim, Jongyun and Jung, Minjae and Oh, Hyondong},
  journal={Expert Systems with Applications},
  volume={198},
  pages={116742},
  year={2022},
  publisher={Elsevier}
}  
```
