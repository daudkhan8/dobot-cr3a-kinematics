# Dobot CR3A Robot Arm: Kinematics and Pick-and-Place

A Python model of the Dobot CR3A six-joint robot arm. It works out where the gripper is, finds the joint angles needed to reach a target, and plans a smooth pick-and-place motion.

![Pick-and-place simulation](figures/pick-and-place-dark.gif)

## Results (simulated)

| Check | Result |
|---|---|
| Inverse kinematics, 300 random targets, nearby start | 99.7% solved |
| Same targets, fixed home start | 74.0% solved |
| Same targets, home start with random restarts | 100% solved |
| Position error along the pick-and-place task | Below 0.0000001 m |
| Joint speeds during the task | Within the datasheet limits |

## How it works

- **Forward kinematics:** Denavit-Hartenberg model based on Dobot's published robot description
- **Inverse kinematics:** adaptive damped least squares, which stays stable near singular poses
- **Motion planning:** cubic, quintic and trapezoidal profiles
- **Analysis:** singular poses and reachable workspace

### Where the arm can reach

![Reachable workspace](figures/fig4_workspace.png)

### Joint motion during the task

![Joint angles, speeds and accuracy](figures/fig7_pickplace_results.png)

## Run it

```bash
pip install -r requirements.txt
python run_all.py               # figures, animation and results.json; takes a few minutes
python symbolic_derivation.py   # symbolic derivation
```

## Limits

Simulation only, with no physical robot. The joint acceleration limit is an assumption because Dobot does not publish one.

## Credits

Three-person team project for EE452L Robotics in Automation, GIKI, 2026: Muhammad Daud, Mustaeen Ur Rehman and Zawar Hussain Shah.

Link dimensions come from Dobot's [CR3 robot description](https://github.com/Dobot-Arm/TCP-IP-ROS-6AXis).
