# ASGrasp抓取执行系统使用说明

## 概述

`execute_grasp.py` 是一个完整的抓取执行脚本，整合了ASGrasp推理和Realman RM 75 6F机械臂控制，能够自动完成从场景观测到抓取执行的全流程。

## 功能特点

1. **自动推理**：使用MVS+GSNet进行场景观测和抓取位姿预测
2. **坐标系转换**：自动将相机坐标系下的抓取位姿转换到机械臂基坐标系
3. **路径规划**：自动计算预抓取位置和撤离位置
4. **安全控制**：使用不同速度进行接近、抓取和撤离动作
5. **错误处理**：完善的异常处理和日志输出

## 使用方法

### 基本使用

```bash
python execute_grasp.py
```

### 常用参数

```bash
# 指定机械臂IP和端口
python execute_grasp.py --robot_ip 192.168.1.18 --robot_port 8080

# 调整抓取参数
python execute_grasp.py \
    --approach_distance 0.12 \
    --motion_speed_grasp 5 \
    --gripper_force 200

# 测试模式（抓取后自动释放）
python execute_grasp.py --auto_release

# 抓取后移动到Home位置
python execute_grasp.py --move_home
```

### 完整参数列表

#### 机械臂连接参数
- `--robot_ip`: 机械臂IP地址（默认：192.168.1.18）
- `--robot_port`: 机械臂端口（默认：8080）

#### 相机参数
- `--camera_width`: 相机图像宽度（默认：640）
- `--camera_height`: 相机图像高度（默认：480）
- `--mask_path`: 可选的mask图像路径

#### 抓取执行参数
- `--approach_distance`: 预抓取位置距离，单位米（默认：0.10）
- `--retreat_distance`: 撤离距离，单位米（默认：0.15）
- `--motion_speed_approach`: 接近速度，1-100（默认：10）
- `--motion_speed_grasp`: 抓取速度，1-100（默认：5）
- `--motion_speed_retreat`: 撤离速度，1-100（默认：20）
- `--gripper_speed`: 夹爪速度（默认：500）
- `--gripper_force`: 夹爪力度（默认：200）

#### 其他参数
- `--auto_release`: 抓取后自动释放（用于测试）
- `--move_home`: 抓取后移动到Home位置

#### MVS和GSNet参数
（与`deploy_mvs_2layer_gsnet.py`相同，详见该文件）

## 工作流程

1. **初始化**：加载MVS和GSNet模型，连接机械臂和相机
2. **推理**：使用相机获取RGB和IR图像，进行深度估计和抓取预测
3. **坐标系转换**：将相机坐标系下的抓取位姿转换到基坐标系
4. **路径规划**：计算预抓取位置（沿approach方向后退）
5. **执行抓取**：
   - 移动到预抓取位置（较慢速度）
   - 移动到抓取位置（最慢速度）
   - 执行夹爪抓取
   - 撤离到安全位置（较快速度）

## 注意事项

1. **安全第一**：
   - 确保机械臂工作空间内没有人员
   - 首次使用时建议使用较小的速度参数
   - 建议先使用`--auto_release`进行测试

2. **坐标系标定**：
   - 确保手眼标定文件`calib/hand_eye_calibration/hand_eye_calibration.json`存在且正确
   - 如果标定结果不准确，抓取位置会有偏差

3. **参数调整**：
   - `approach_distance`：根据物体大小和场景调整，太小可能碰撞，太大可能无法到达
   - `motion_speed_grasp`：抓取速度建议设置较小（5-10），确保精确到达
   - `gripper_force`：根据物体材质和重量调整

4. **错误处理**：
   - 如果推理失败，检查相机连接和图像质量
   - 如果运动失败，检查机械臂状态和目标位置是否可达
   - 查看控制台输出的详细错误信息

## 示例场景

### 场景1：单次抓取测试
```bash
python execute_grasp.py --auto_release
```

### 场景2：抓取并放置
```bash
python execute_grasp.py --move_home
```

### 场景3：精细抓取（小物体）
```bash
python execute_grasp.py \
    --approach_distance 0.08 \
    --motion_speed_grasp 3 \
    --gripper_force 150
```

### 场景4：快速抓取（大物体）
```bash
python execute_grasp.py \
    --approach_distance 0.15 \
    --motion_speed_approach 15 \
    --motion_speed_grasp 8 \
    --gripper_force 250
```

## 代码结构

- `GraspExecutor`: 主执行类
  - `execute_grasp()`: 执行完整抓取流程
  - `compute_approach_pose()`: 计算预抓取位置
  - `compute_retreat_pose()`: 计算撤离位置
  - `move_to_pose()`: 移动机械臂到指定位姿
  - `release_grasp()`: 释放夹爪
  - `move_to_home()`: 移动到Home位置

## 依赖项

- `deploy_mvs_2layer_gsnet.py`: ASGrasp部署系统
- `robot_interface.py`: 机械臂接口封装
- `coordinate_transform.py`: 坐标系转换工具
- `d405_capture.py`: D405相机采集

## 故障排除

### 问题1：无法连接到机械臂
- 检查机械臂IP地址和端口是否正确
- 检查网络连接
- 检查机械臂是否处于可控制状态

### 问题2：推理失败
- 检查相机连接
- 检查图像质量（光照、遮挡等）
- 检查模型文件路径

### 问题3：运动失败
- 检查目标位置是否在机械臂工作空间内
- 检查是否有碰撞风险
- 尝试降低运动速度

### 问题4：抓取位置不准确
- 检查手眼标定结果
- 检查坐标系转换是否正确
- 检查相机内参设置

## 扩展功能

如需添加新功能，可以：

1. **添加放置位置规划**：在`execute_grasp()`后添加放置逻辑
2. **添加多抓取尝试**：如果第一次失败，尝试次优抓取
3. **添加视觉反馈**：抓取后再次观测验证是否成功
4. **添加力控抓取**：根据物体特性调整抓取力度

## 联系与支持

如有问题或建议，请查看项目文档或联系开发者。

