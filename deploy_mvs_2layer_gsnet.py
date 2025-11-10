import os
import sys
import numpy as np
import torch
import cv2
import open3d as o3d
import time
import threading
from datetime import datetime
from graspnetAPI.graspnet_eval import GraspGroup

# 添加路径
sys.path.append("./gsnet/pointnet2")
sys.path.append("./gsnet/utils")
sys.path.append("./src/core_multilayers")

from gsnet.models.graspnet import GraspNet, pred_decode
from raft_mvs_multilayers import RAFTMVS_2Layer
from dataset.graspnet_dataset import minkowski_collate_fn
from collision_detector import ModelFreeCollisionDetector
from data_utils import CameraInfo, create_point_cloud_from_depth_image, get_workspace_mask
from D405_camera import D405CameraMgr
from d405_capture import D405Capture
from coordinate_transform import CoordinateTransform
from robot_interface import RobotInterface
import MinkowskiEngine as ME

# 导入IK相关类型 - 使用绝对导入确保类型一致性
from src.RM_API2.Python.Robotic_Arm.rm_ctypes_wrap import rm_inverse_kinematics_params_t

DEBUG_VIS = True

def load_image_from_array(img_array):
    """
    从numpy数组加载图像（用于推理）
    
    Args:
        img_array: numpy数组，RGB格式 (H, W, 3) 或灰度图 (H, W)
    
    Returns:
        torch.Tensor: (1, 3, H, W) 在CUDA上
    """
    # 确保是RGB格式
    if len(img_array.shape) == 2:
        # 如果是灰度图，转换为3通道
        img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
    elif img_array.shape[2] == 1:
        # 如果是单通道，转换为3通道
        img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
    
    # 转换为torch tensor
    img = torch.from_numpy(img_array).permute(2, 0, 1).float()
    return img[None].cuda()

def load_projmatrix_render_d405():
    """
    加载D405相机的投影矩阵（用于MVS）
    
    注意：MVS需要的是从参考相机（Color）到各源相机（IR1, IR2）的变换
    位姿矩阵应该是：T_ir1_color 和 T_ir2_color（从Color到IR1/IR2）
    
    Returns:
        tuple: (proj_matrices, depth_min, depth_max)
    """
    cameraMgr = D405CameraMgr(verbose=False)
    
    # 验证相机配置
    is_valid, issues = cameraMgr.validate_config()
    if not is_valid:
        print("警告: 相机配置验证发现问题:")
        for issue in issues:
            print(f"  - {issue}")
    
    calib_rgb = cameraMgr.sim_d405_rgb()
    calib_ir = cameraMgr.sim_d405_ir()
    pose_rgb = cameraMgr.sim_d405_rgb_pose()
    pose_ir1 = cameraMgr.sim_d405_ir1_pose()
    pose_ir2 = cameraMgr.sim_d405_ir2_pose()

    # MVS深度范围（单位：米）
    depth_min = torch.tensor(0.2)
    depth_max = torch.tensor(1.50)

    # 位姿矩阵：pose_rgb是单位矩阵（参考坐标系），pose_ir1和pose_ir2是从Color到IR1/IR2的变换
    poses = [pose_rgb, pose_ir1, pose_ir2]
    intrinsics = [calib_rgb, calib_ir, calib_ir]

    poses = np.stack(poses, 0).astype(np.float32)
    intrinsics = np.stack(intrinsics, 0).astype(np.float32)

    poses = torch.from_numpy(poses)
    intrinsics = torch.from_numpy(intrinsics)

    # 计算投影矩阵：P = K @ T（其中T是从参考坐标系到相机坐标系的变换）
    proj = poses.clone()
    proj[:, :3, :4] = torch.matmul(intrinsics, poses[:, :3, :4])

    return proj[None].cuda(), depth_min[None].cuda(), depth_max[None].cuda()


class MVSGSNetDeploy:
    """
    MVS+GSNet部署类
    整合相机采集、推理、坐标系转换等功能
    """
    def __init__(self, cfgs, robot_ip="192.168.1.18", robot_port=8080):
        """
        初始化部署系统
        
        Args:
            cfgs: 配置参数（argparse.Namespace）
            robot_ip: 机械臂IP地址
            robot_port: 机械臂端口
        """
        self.args = cfgs
        self.robot_ip = robot_ip
        self.robot_port = robot_port
        
        # 初始化模型
        print("正在加载GSNet模型...")
        net = torch.nn.DataParallel(GraspNet(
            seed_feat_dim=cfgs.seed_feat_dim, 
            graspness_threshold=cfgs.graspness_threshold, 
            is_training=False
        ))
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        net.to(device)
        
        # 加载checkpoint
        checkpoint = torch.load(cfgs.checkpoint_path)
        net.load_state_dict(checkpoint['model_state_dict'])
        net = net.module
        start_epoch = checkpoint['epoch']
        print(f"-> 已加载checkpoint {cfgs.checkpoint_path} (epoch: {start_epoch})")

        # 初始化MVS模型
        print("正在加载MVS模型...")
        mvs_net = torch.nn.DataParallel(RAFTMVS_2Layer(cfgs)).cuda()
        mvs_net.load_state_dict(torch.load(cfgs.restore_ckpt))
        mvs_net = mvs_net.module
        mvs_net.eval()
        net.eval()

        # 设置相机参数
        cameraMgr = D405CameraMgr()
        intrinsic = cameraMgr.sim_d405_rgb()
        # 640x480分辨率下的实际内参
        # 注意：MVS输出的深度单位是米（depth_min=0.2m, depth_max=1.5m）
        # 因此scale=1.0是正确的（如果使用RealSense原始深度流，需要设置scale=1000.0或depth_scale=0.0001）
        self.camera = CameraInfo(
            640.0,                # width
            480.0,                # height
            intrinsic[0][0],      # fx: 391.646850585938
            intrinsic[1][1],      # fy: 391.273895263672
            intrinsic[0][2],      # cx: 322.934448242188
            intrinsic[1][2],      # cy: 242.886978149414
            1.0                   # scale: MVS输出深度单位为米，所以scale=1.0
        )
        
        # 调试输出：打印相机内参
        print("\n" + "=" * 60)
        print("相机内参设置:")
        print(f"分辨率: {self.camera.width} x {self.camera.height}")
        print(f"fx: {self.camera.fx:.6f}")
        print(f"fy: {self.camera.fy:.6f}")
        print(f"cx: {self.camera.cx:.6f}")
        print(f"cy: {self.camera.cy:.6f}")
        print(f"scale: {self.camera.scale} (MVS输出深度单位为米)")
        print("=" * 60 + "\n")

        self.mvs_net = mvs_net
        self.gsnet = net
        self.proj_matrices, self.dmin, self.dmax = load_projmatrix_render_d405()
        
        # 初始化坐标系转换
        print("正在加载手眼标定结果...")
        self.coord_transform = CoordinateTransform()
        
        # 工作空间范围（base坐标系下，单位：米）
        # 格式：{axis: [min, max]}
        # 如果机械臂未连接，将不进行工作空间过滤
        # 可以从配置参数中读取，如果没有则使用默认值
        if hasattr(cfgs, 'workspace_x_min') and hasattr(cfgs, 'workspace_x_max'):
            self.workspace_bounds = {
                'x': [cfgs.workspace_x_min, cfgs.workspace_x_max],
                'y': [cfgs.workspace_y_min, cfgs.workspace_y_max],
                'z': [cfgs.workspace_z_min, cfgs.workspace_z_max]
            }
        else:
            # 默认工作空间范围
            self.workspace_bounds = {
                'x': [0.0, 0.5],      # x轴范围：0到50cm
                'y': [-0.25, 0.25],  # y轴范围：-25cm到+25cm
                'z': [0.0, 0.15]     # z轴范围：0到15cm
            }
        
        # 初始化机械臂接口（可选，如果不需要实时位姿可以跳过）
        self.robot = None
        try:
            print(f"正在连接机械臂 {robot_ip}:{robot_port}...")
            self.robot = RobotInterface(ip=robot_ip, port=robot_port)
        except Exception as e:
            print(f"警告: 无法连接机械臂: {e}")
            print("将仅输出相机坐标系下的抓取位姿")
    
    def create_coordinate_frame_visualization(self, transform_matrix, size=0.1):
        """
        根据变换矩阵创建坐标轴可视化
        
        Args:
            transform_matrix: 4x4变换矩阵（目标坐标系在相机坐标系下的位姿）
            size: 坐标轴长度（米）
        
        Returns:
            o3d.geometry.TriangleMesh: 坐标轴网格对象
        """
        # 提取原点和旋转矩阵
        origin = transform_matrix[:3, 3]
        rotation = transform_matrix[:3, :3]
        
        # 创建标准坐标轴（在原点，单位旋转矩阵）
        coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=size, origin=[0, 0, 0])
        
        # 应用变换：先旋转，再平移
        # 注意：Open3D的坐标轴默认是X红、Y绿、Z蓝，与标准一致
        coord_frame.rotate(rotation, center=[0, 0, 0])
        coord_frame.translate(origin)
        
        return coord_frame
    
    def create_camera_pyramid(self, size=0.05):
        """
        创建相机坐标系的金字塔框（视锥体）
        
        Args:
            size: 金字塔大小参数（米），控制近平面大小
        
        Returns:
            o3d.geometry.LineSet: 金字塔线框
        """
        # 金字塔参数
        near_dist = 0.01  # 近平面距离（米）
        far_dist = size * 1.6  # 远平面距离（米）
        near_size = size  # 近平面大小（米）
        far_size = size * 1.5  # 远平面大小（米）
        
        # 定义金字塔的8个顶点（在相机坐标系下）
        # 近平面4个角点
        near_half = near_size / 2.0
        near_vertices = np.array([
            [-near_half, -near_half, near_dist],  # 左下
            [near_half, -near_half, near_dist],   # 右下
            [near_half, near_half, near_dist],    # 右上
            [-near_half, near_half, near_dist]    # 左上
        ])
        
        # 远平面4个角点
        far_half = far_size / 2.0
        far_vertices = np.array([
            [-far_half, -far_half, far_dist],     # 左下
            [far_half, -far_half, far_dist],      # 右下
            [far_half, far_half, far_dist],       # 右上
            [-far_half, far_half, far_dist]       # 左上
        ])
        
        # 相机原点
        origin = np.array([[0, 0, 0]])
        
        # 合并所有顶点
        vertices = np.vstack([origin, near_vertices, far_vertices])
        
        # 定义连接线（索引从0开始）
        # 从原点到近平面4个角点
        lines_from_origin = [[0, i+1] for i in range(4)]
        # 从原点到远平面4个角点
        lines_to_far = [[0, i+5] for i in range(4)]
        # 近平面边框（4条边）
        lines_near = [[1, 2], [2, 3], [3, 4], [4, 1]]
        # 远平面边框（4条边）
        lines_far = [[5, 6], [6, 7], [7, 8], [8, 5]]
        # 连接近远平面的4条边
        lines_connect = [[1, 5], [2, 6], [3, 7], [4, 8]]
        
        # 合并所有线
        lines = lines_from_origin + lines_to_far + lines_near + lines_far + lines_connect
        
        # 创建LineSet
        line_set = o3d.geometry.LineSet()
        line_set.points = o3d.utility.Vector3dVector(vertices)
        line_set.lines = o3d.utility.Vector2iVector(lines)
        
        # 设置颜色（灰色，半透明效果）
        colors = np.array([[0.5, 0.5, 0.5]] * len(lines))
        line_set.colors = o3d.utility.Vector3dVector(colors)
        
        return line_set
    
    def create_highlight_box(self, center, rotation_matrix, size=0.05):
        """
        创建高亮框（用于标记选中的抓取候选）
        
        Args:
            center: 中心位置 (3,)
            rotation_matrix: 旋转矩阵 (3, 3)
            size: 框的大小（米）
        
        Returns:
            o3d.geometry.LineSet: 高亮框线框
        """
        # 创建立方体的8个顶点（在局部坐标系下）
        half_size = size / 2.0
        vertices_local = np.array([
            [-half_size, -half_size, -half_size],  # 0: 左下前
            [half_size, -half_size, -half_size],   # 1: 右下前
            [half_size, half_size, -half_size],    # 2: 右上前
            [-half_size, half_size, -half_size],   # 3: 左上前
            [-half_size, -half_size, half_size],    # 4: 左下后
            [half_size, -half_size, half_size],    # 5: 右下后
            [half_size, half_size, half_size],     # 6: 右上后
            [-half_size, half_size, half_size]     # 7: 左上后
        ])
        
        # 应用旋转和平移
        vertices = (rotation_matrix @ vertices_local.T).T + center
        
        # 定义立方体的12条边
        lines = [
            [0, 1], [1, 2], [2, 3], [3, 0],  # 前表面
            [4, 5], [5, 6], [6, 7], [7, 4],  # 后表面
            [0, 4], [1, 5], [2, 6], [3, 7]   # 连接前后
        ]
        
        # 创建LineSet
        line_set = o3d.geometry.LineSet()
        line_set.points = o3d.utility.Vector3dVector(vertices)
        line_set.lines = o3d.utility.Vector2iVector(lines)
        
        # 设置颜色（黄色高亮）
        colors = np.array([[1.0, 1.0, 0.0]] * len(lines))  # 黄色
        line_set.colors = o3d.utility.Vector3dVector(colors)
        
        return line_set
    
    def create_bounding_box_for_grasp_and_ee(self, grasp_translation, ee_translation, padding=0.06):
        """
        创建包围盒（用于高亮夹爪和末端系）
        
        Args:
            grasp_translation: 夹爪位置（相机坐标系，3,）
            ee_translation: 末端系位置（相机坐标系，3,）
            padding: 包围盒边界扩展（米）
        
        Returns:
            o3d.geometry.LineSet: 紫色包围盒线框
        """
        # 计算包围盒的最小和最大边界（包含两个位置）
        min_bound = np.minimum(grasp_translation, ee_translation) - padding
        max_bound = np.maximum(grasp_translation, ee_translation) + padding
        
        # 创建包围盒的8个顶点
        vertices = np.array([
            [min_bound[0], min_bound[1], min_bound[2]],  # 0: 左下前
            [max_bound[0], min_bound[1], min_bound[2]],  # 1: 右下前
            [max_bound[0], max_bound[1], min_bound[2]],  # 2: 右上前
            [min_bound[0], max_bound[1], min_bound[2]],  # 3: 左上前
            [min_bound[0], min_bound[1], max_bound[2]],  # 4: 左下后
            [max_bound[0], min_bound[1], max_bound[2]],  # 5: 右下后
            [max_bound[0], max_bound[1], max_bound[2]],  # 6: 右上后
            [min_bound[0], max_bound[1], max_bound[2]]   # 7: 左上后
        ])
        
        # 定义立方体的12条边
        lines = [
            [0, 1], [1, 2], [2, 3], [3, 0],  # 前表面
            [4, 5], [5, 6], [6, 7], [7, 4],  # 后表面
            [0, 4], [1, 5], [2, 6], [3, 7]   # 连接前后
        ]
        
        # 创建LineSet
        line_set = o3d.geometry.LineSet()
        line_set.points = o3d.utility.Vector3dVector(vertices)
        line_set.lines = o3d.utility.Vector2iVector(lines)
        
        # 设置颜色（紫色）
        colors = np.array([[0.8, 0.0, 0.8]] * len(lines))  # 紫色
        line_set.colors = o3d.utility.Vector3dVector(colors)
        
        return line_set
    
    def check_pose_reachability(self, pose_matrix, current_ee_pose, current_joint_angles=None):
        """
        检查位姿矩阵是否可达（通过IK求解）
        
        Args:
            pose_matrix: 目标位姿（4x4变换矩阵，base坐标系）
            current_ee_pose: 当前末端位姿 [x, y, z, rx, ry, rz]（欧拉角，弧度，base坐标系）
            current_joint_angles: 当前关节角度（度），如果为None则从机械臂获取
        
        Returns:
            bool: True表示可达，False表示不可达
        """
        if self.robot is None:
            return True  # 如果机械臂未连接，默认返回True
        
        try:
            # 1. 将4x4矩阵转换为欧拉角格式 [x, y, z, rx, ry, rz]（弧度）
            pose_euler = self.coord_transform.matrix_to_euler(pose_matrix)
            
            # 2. 获取当前关节角度（作为IK求解的参考）
            if current_joint_angles is None:
                res, state = self.robot.robot.rm_get_current_arm_state()
                if res != 0:
                    print(f"警告: 无法获取当前机械臂状态，错误代码: {res}，跳过IK检测")
                    return True
                current_joint_angles = state.get("joint", None)
                if current_joint_angles is None:
                    print("警告: 无法从状态中获取关节角度，跳过IK检测")
                    return True
            
            # 3. 确保q_in是长度为7的列表
            q_in_list = list(current_joint_angles)
            if len(q_in_list) < 7:
                raise RuntimeError(f"获取Realman当前关节角度失败，关节角度数量不足7个，请检查代码")
            elif len(q_in_list) > 7:
                q_in_list = q_in_list[:7]
            
            # 4. 构造IK参数
            ik_params = rm_inverse_kinematics_params_t(q_in_list, pose_euler, 1)
            
            # 5. 调用IK求解
            ret, q_out = self.robot.robot.rm_algo_inverse_kinematics(ik_params)
            
            # 6. 判断是否可达
            if ret == 0:
                return True
            else:
                return False
                
        except Exception as e:
            print(f"警告: IK检测时发生异常: {e}，跳过该位姿的IK检测")
            return True
    
    def check_grasp_reachability(self, grasp, current_ee_pose, approach_distance=0.10):
        """
        检查单个抓取是否可达（通过IK求解），包括抓取位置和预抓取位置
        
        Args:
            grasp: Grasp对象，包含translation和rotation_matrix（在相机坐标系下）
            current_ee_pose: 当前末端位姿 [x, y, z, rx, ry, rz]（欧拉角，弧度，base坐标系）
            approach_distance: 预抓取位置距离（米）
        
        Returns:
            bool: True表示可达（抓取位置和预抓取位置都可达），False表示不可达
        """
        if self.robot is None:
            return True  # 如果机械臂未连接，默认返回True
        
        try:
            # 1. 构建抓取位姿矩阵（相机坐标系）
            grasp_pose_camera = np.eye(4, dtype=np.float32)
            grasp_pose_camera[:3, :3] = grasp.rotation_matrix
            grasp_pose_camera[:3, 3] = grasp.translation
            
            # 2. 将抓取位姿从相机坐标系转换到base坐标系
            grasp_pose_base = self.coord_transform.compute_ideal_ee_pose(
                grasp_pose_camera, current_ee_pose
            )
            
            # 3. 获取当前关节角度（用于IK检测）
            res, state = self.robot.robot.rm_get_current_arm_state()
            if res != 0:
                print(f"警告: 无法获取当前机械臂状态，错误代码: {res}，跳过IK检测")
                return True
            
            current_joint_angles = state.get("joint", None)
            if current_joint_angles is None:
                print("警告: 无法从状态中获取关节角度，跳过IK检测")
                return True
            
            # 4. 检查抓取位置是否可达
            if not self.check_pose_reachability(grasp_pose_base, current_ee_pose, current_joint_angles):
                return False
            
            # 5. 计算并检查预抓取位置是否可达
            # approach方向是旋转矩阵的第一列（X轴方向）
            approach_vector = grasp_pose_base[:3, 2]
            approach_translation = -approach_distance * approach_vector
            approach_pose = grasp_pose_base.copy()
            approach_pose[:3, 3] += approach_translation
            print(f"approach_pose: {approach_pose}")
            
            # 检查预抓取位置是否可达
            if not self.check_pose_reachability(approach_pose, current_ee_pose, current_joint_angles):
                return False
            
            # 6. 如果两个位置都可达，返回True
            return True
                
        except Exception as e:
            print(f"警告: IK检测时发生异常: {e}，跳过该候选的IK检测")
            return True
    
    def infer_from_camera(self, camera_capture, mask_path=None, save_results=True, show_visualization=True, blocking_visualization=False):
        """
        从相机实时获取图像并进行推理
        
        Args:
            camera_capture: D405Capture对象
            mask_path: 可选的mask图像路径
            save_results: 是否保存结果
            show_visualization: 是否显示可视化（默认True）
            blocking_visualization: 是否使用阻塞式可视化（True=阻塞，等待用户按q退出；False=非阻塞，daemon线程）
        
        Returns:
            GraspGroup: 抓取结果，如果失败返回None
        """
        # 获取图像
        try:
            rgb_bgr, ir1, ir2 = camera_capture.get_frames()
        except Exception as e:
            print(f"错误: 从相机获取图像时发生异常: {e}")
            return None
        
        if rgb_bgr is None or ir1 is None or ir2 is None:
            print("错误: 无法从相机获取图像（返回None）")
            return None
        
        # 验证图像尺寸
        if rgb_bgr.shape[:2] != ir1.shape[:2] or rgb_bgr.shape[:2] != ir2.shape[:2]:
            print(f"错误: 图像尺寸不匹配 - RGB: {rgb_bgr.shape}, IR1: {ir1.shape}, IR2: {ir2.shape}")
            return None
        
        # BGR转RGB
        try:
            rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
        except Exception as e:
            print(f"错误: BGR转RGB失败: {e}")
            return None
        
        # 转换为torch tensor
        # RGB图像已经是3通道
        color = load_image_from_array(rgb)
        # IR图像是单通道，需要转换为3通道
        ir1_tensor = load_image_from_array(ir1)
        ir2_tensor = load_image_from_array(ir2)
        
        # MVS深度估计
        try:
            with torch.no_grad():
                depth_up = self.mvs_net(
                    color, ir1_tensor, ir2_tensor, 
                    self.proj_matrices.clone(), 
                    self.dmin, self.dmax, 
                    iters=self.args.valid_iters, 
                    test_mode=True
                )
                depth_up = depth_up.squeeze()
                depth_2layer = depth_up.detach().cpu().numpy().squeeze()
        except Exception as e:
            print(f"错误: MVS深度估计失败: {e}")
            return None
        
        # 验证深度输出
        if depth_2layer is None or depth_2layer.size == 0:
            print("错误: MVS深度估计返回空结果")
            return None
        
        if len(depth_2layer.shape) < 2:
            print(f"错误: 深度输出维度异常: {depth_2layer.shape}")
            return None

        depth = depth_2layer[0]
        
        # 检查深度有效性
        if np.any(np.isnan(depth)) or np.any(np.isinf(depth)):
            print("警告: 深度图像包含NaN或Inf值")
            depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
        
        # 生成点云
        cloud = create_point_cloud_from_depth_image(depth, self.camera, organized=True)
        
        # 清理点云异常值
        if np.any(np.isnan(cloud)) or np.any(np.isinf(cloud)):
            cloud = np.nan_to_num(cloud, nan=0.0, posinf=0.0, neginf=0.0)
        
        # 深度mask：过滤无效深度值
        depth_mask = (depth > 0.25) & (depth < 1.0)
        
        # 点云合理性检查
        z_valid = (cloud[:, :, 2] > 0.1) & (cloud[:, :, 2] < 2.0)
        x_valid = np.abs(cloud[:, :, 0]) < 1.5
        y_valid = np.abs(cloud[:, :, 1]) < 1.5
        depth_mask = depth_mask & z_valid & x_valid & y_valid

        if mask_path is None:
            seg = np.ones(depth.shape, dtype=np.uint8)
        else:
            seg = cv2.imread(mask_path, -1)
            if seg is None:
                print(f"警告: 无法读取mask图像，使用全1 mask")
                seg = np.ones(depth.shape, dtype=np.uint8)
            elif seg.dtype != np.uint8:
                seg = (seg > 0).astype(np.uint8)

        workspace_mask = get_workspace_mask(cloud, seg, organized=True, outlier=0.02)
        mask = (depth_mask & workspace_mask)

        cloud_masked = cloud[mask]
        color_np = color.squeeze().detach().cpu().numpy().squeeze()
        color_np = np.transpose(color_np, [1, 2, 0])
        color_masked = color_np[mask]
        
        if len(cloud_masked) < 25000:
            print(f"警告: 点云数量不足 ({len(cloud_masked)} < 25000)")
            return None
        
        idxs = np.random.choice(len(cloud_masked), 25000, replace=False)
        cloud_sampled = cloud_masked[idxs]
        color_sampled = color_masked[idxs]

        # 添加第二层深度
        depth1 = depth_2layer[1]
        cloud1 = create_point_cloud_from_depth_image(depth1, self.camera, organized=True)
        depth_mask1 = (depth1 > 0.25) & (depth1 < 1.0) & (depth1 - depth > 0.01)
        mask1 = (depth_mask1 & workspace_mask)
        cloud_masked1 = cloud1[mask1]
        comp_num_pt = 10000
        
        if len(cloud_masked1) > 0:
            if len(cloud_masked1) >= comp_num_pt:
                idxs = np.random.choice(len(cloud_masked1), comp_num_pt, replace=False)
            else:
                idxs1 = np.arange(len(cloud_masked1))
                idxs2 = np.random.choice(len(cloud_masked1), comp_num_pt - len(cloud_masked1), replace=True)
                idxs = np.concatenate([idxs1, idxs2], axis=0)
            completed_sampled = cloud_masked1[idxs]
            cloud_sampled = np.concatenate([cloud_sampled, completed_sampled], axis=0)
            objectness_label = np.concatenate([np.ones([25000, ]), (-1) * np.ones([comp_num_pt, ])], axis=0)
            cloud_masked = np.concatenate([cloud_masked, cloud_masked1], axis=0)
        else:
            objectness_label = np.ones([25000, ])

        # 确保coors是float32类型
        voxel_size = 0.005
        coors = cloud_sampled.astype(np.float32) / np.float32(voxel_size)
        coors = coors.astype(np.float32)
        
        ret_dict = {
            'point_clouds': cloud_sampled.astype(np.float32),
            'coors': coors,
            'feats': np.ones_like(cloud_sampled).astype(np.float32),
            'full_point_clouds': cloud_masked.astype(np.float32),
            'objectness_label': objectness_label.astype(np.int32),
        }

        if ret_dict['coors'].dtype != np.float32:
            ret_dict['coors'] = ret_dict['coors'].astype(np.float32)
        
        def safe_minkowski_collate_fn(list_data):
            for d in list_data:
                if 'coors' in d and d['coors'].dtype != np.float32:
                    d['coors'] = d['coors'].astype(np.float32)
            
            coordinates_batch, features_batch = ME.utils.sparse_collate(
                [d["coors"] for d in list_data],
                [d["feats"] for d in list_data]
            )
            
            if coordinates_batch.dtype != torch.float32:
                coordinates_batch = coordinates_batch.float()
            
            coordinates_batch, features_batch, _, quantize2original = ME.utils.sparse_quantize(
                coordinates_batch, features_batch, return_index=True, return_inverse=True
            )
            
            res = {
                "coors": coordinates_batch,
                "feats": features_batch,
                "quantize2original": quantize2original
            }
            
            from collections.abc import Sequence, Mapping
            def collate_fn_(batch):
                if type(batch[0]).__module__ == 'numpy':
                    return torch.stack([torch.from_numpy(b) for b in batch], 0)
                elif isinstance(batch[0], Sequence):
                    return [[torch.from_numpy(sample) for sample in b] for b in batch]
                elif isinstance(batch[0], Mapping):
                    for key in batch[0]:
                        if key == 'coors' or key == 'feats':
                            continue
                        res[key] = collate_fn_([d[key] for d in batch])
                    return res
            res = collate_fn_(list_data)
            return res
        
        batch_data = safe_minkowski_collate_fn([ret_dict])
        for key in batch_data:
            if 'list' in key:
                for i in range(len(batch_data[key])):
                    for j in range(len(batch_data[key][i])):
                        batch_data[key][i][j] = batch_data[key][i][j].cuda()
            else:
                batch_data[key] = batch_data[key].cuda()
        
        # GSNet推理
        try:
            with torch.no_grad():
                end_points = self.gsnet(batch_data)
                grasp_preds = pred_decode(end_points)
        except Exception as e:
            print(f"错误: GSNet推理失败: {e}")
            return None
        
        # 验证推理结果
        if grasp_preds is None or len(grasp_preds) == 0:
            print("警告: GSNet未返回任何抓取预测")
            return None

        torch.cuda.empty_cache()
        preds = grasp_preds[0].detach().cpu().numpy()
        gg = GraspGroup(preds)

        # 碰撞检测
        if self.args.collision_thresh > 0:
            cloud_full = ret_dict['full_point_clouds']
            mfcdetector = ModelFreeCollisionDetector(cloud_full, voxel_size=self.args.voxel_size_cd)
            collision_mask = mfcdetector.detect(gg, approach_dist=0.05, collision_thresh=self.args.collision_thresh)
            gg = gg[~collision_mask]

        gg = gg.nms()
        
        # 保存过滤前的抓取候选（用于可视化）
        gg_before_filter = None
        workspace_mask = None
        
        # 工作空间过滤（在base坐标系下）
        if self.robot is not None and hasattr(self, 'workspace_bounds'):
            try:
                # 获取当前末端位姿（使用官方RM_API2 API）
                res, state = self.robot.robot.rm_get_current_arm_state()
                if res != 0:
                    raise RuntimeError(f"无法获取当前机械臂位姿，错误代码: {res}")
                
                pose = state.get("pose", None)
                if pose is None:
                    raise RuntimeError("无法从状态中获取位姿信息")
                
                ee_pose_list = pose
                
                # 保存过滤前的抓取候选
                gg_before_filter = GraspGroup(gg.grasp_group_array.copy())
                
                # 将欧拉角位姿转换为4x4变换矩阵
                T_ee_base = self.coord_transform.euler_to_matrix(ee_pose_list)
                
                # 获取相机在ee系下的位姿
                T_cam_ee = self.coord_transform.cam2ee
                
                # 计算相机在base系下的位姿
                T_cam_base = T_ee_base @ T_cam_ee
                
                # 获取所有抓取候选的translation（在相机坐标系下）
                grasp_translations_cam = gg.translations  # shape: (N, 3)
                
                # 将translation从相机坐标系转换到base坐标系
                # 方法：p_base = T_cam_base @ [p_cam; 1]
                grasp_translations_cam_homo = np.hstack([
                    grasp_translations_cam,
                    np.ones((grasp_translations_cam.shape[0], 1))
                ])  # shape: (N, 4)
                
                grasp_translations_base = (T_cam_base @ grasp_translations_cam_homo.T).T[:, :3]  # shape: (N, 3)
                
                # 检查每个抓取候选是否在工作空间范围内（向量化操作）
                x, y, z = grasp_translations_base[:, 0], grasp_translations_base[:, 1], grasp_translations_base[:, 2]
                print(f"x: {x}, y: {y}, z: {z}")
                workspace_mask = (
                    (self.workspace_bounds['x'][0] <= x) & (x <= self.workspace_bounds['x'][1]) &
                    (self.workspace_bounds['y'][0] <= y) & (y <= self.workspace_bounds['y'][1]) &
                    (self.workspace_bounds['z'][0] <= z) & (z <= self.workspace_bounds['z'][1])
                )
                
                # 过滤掉工作空间外的抓取候选
                num_before = len(gg)
                gg = gg[workspace_mask]
                num_after = len(gg)
                if num_before > num_after:
                    print(f"工作空间过滤: {num_before} -> {num_after} 个候选（过滤掉 {num_before - num_after} 个）")
            except Exception as e:
                # 重新抛出异常，不捕获
                raise
        
        # IK检测（在工作空间过滤之后、按分数排序之前）
        if (hasattr(self.args, 'enable_ik_check') and self.args.enable_ik_check and 
            self.robot is not None and len(gg) > 0):
            try:
                # 获取当前机械臂位姿（用于IK检测）
                res, state = self.robot.robot.rm_get_current_arm_state()
                if res != 0:
                    print(f"警告: 无法获取当前机械臂位姿进行IK检测，错误代码: {res}，跳过IK检测")
                else:
                    pose = state.get("pose", None)
                    if pose is None:
                        print("警告: 无法从状态中获取位姿信息，跳过IK检测")
                    else:
                        current_ee_pose = pose  # [x, y, z, rx, ry, rz] 欧拉角（弧度）
                        
                        # 先按分数排序，然后对高分候选进行IK检测
                        gg = gg.sort_by_score()
                        num_before_ik = len(gg)
                        
                        # 确定要检测的候选数量
                        max_check = min(
                            getattr(self.args, 'max_ik_check_candidates', 10),
                            len(gg)
                        )
                        
                        # 对前max_check个高分候选进行IK检测
                        reachable_mask = np.ones(len(gg), dtype=bool)
                        checked_count = 0
                        reachable_count = 0
                        
                        for i in range(max_check):
                            grasp = gg[i]
                            # 检查抓取位置和预抓取位置是否都可达
                            is_reachable = self.check_grasp_reachability(
                                grasp, current_ee_pose, 
                                approach_distance=getattr(self.args, 'approach_distance', 0.10)
                            )
                            reachable_mask[i] = is_reachable
                            checked_count += 1
                            if is_reachable:
                                reachable_count += 1
                        
                        # 对于未检测的候选，保持原样（假设可达）
                        # 过滤掉不可达的候选
                        gg = gg[reachable_mask]
                        num_after_ik = len(gg)
                        
                        if num_before_ik > num_after_ik:
                            print(f"IK检测: 检测了 {checked_count} 个高分候选，{reachable_count} 个可达，{checked_count - reachable_count} 个不可达")
                            print(f"IK过滤: {num_before_ik} -> {num_after_ik} 个候选（过滤掉 {num_before_ik - num_after_ik} 个）")
                        else:
                            print(f"IK检测: 检测了 {checked_count} 个高分候选，全部可达")
            except Exception as e:
                print(f"警告: IK检测过程中发生异常: {e}，跳过IK检测")
                import traceback
                traceback.print_exc()
        
        # 按分数排序（如果之前没有排序）
        # 注意：如果启用了IK检测，已经在IK检测前排序过了，但过滤后需要重新排序以保持顺序
        gg = gg.sort_by_score()
        count = gg.__len__()
        if count < 1:
            return None
        if count > 50:
            count = 50
        gg = gg[:count]
        
        # 保存最终选中的抓取（用于高亮显示）
        best_grasp_for_vis = gg[0] if len(gg) > 0 else None

        # 保存可视化所需数据到实例变量，供后续 visualize_grasp_results 使用
        if DEBUG_VIS:
            num_first_layer = 25000
            if len(ret_dict['point_clouds']) >= num_first_layer:
                vis_points = ret_dict['point_clouds'][:num_first_layer]
                vis_colors = color_sampled[:num_first_layer]
            else:
                vis_points = ret_dict['point_clouds']
                vis_colors = color_sampled[:len(vis_points)] if len(color_sampled) >= len(vis_points) else color_sampled
            
            # 保存到实例变量
            self.vis_point_cloud_points = vis_points.astype(np.float32)
            self.vis_point_cloud_colors = vis_colors.astype(np.float32)
            self.vis_gg = gg
            self.vis_gg_before_filter = gg_before_filter
            self.vis_workspace_mask = workspace_mask
            self.vis_best_grasp = best_grasp_for_vis

        # 可视化（如果启用）
        if show_visualization and DEBUG_VIS:
            self.visualize_grasp_results(blocking_visualization=blocking_visualization)

        # 保存结果
        if save_results:
            self.save_results(gg, rgb, depth, cloud_sampled, color_sampled)

        return gg
    
    def save_results(self, gg, rgb_image, depth_image, point_cloud, colors):
        """
        保存推理结果
        
        Args:
            gg: GraspGroup对象
            rgb_image: RGB图像
            depth_image: 深度图像
            point_cloud: 点云
            colors: 点云颜色
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_dir = f"./deploy_results/{timestamp}"
        os.makedirs(save_dir, exist_ok=True)
        
        # 保存图像
        cv2.imwrite(f"{save_dir}/rgb.png", cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR))
        cv2.imwrite(f"{save_dir}/depth.png", (depth_image * 1000).astype(np.uint16))
        
        # 保存点云
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(point_cloud)
        pcd.colors = o3d.utility.Vector3dVector(colors / 255.0)
        o3d.io.write_point_cloud(f"{save_dir}/pointcloud.pcd", pcd)
        
        # 保存抓取位姿（相机坐标系）
        if len(gg) > 0:
            best_grasp = gg[0]
            grasp_pose_camera = np.eye(4)
            grasp_pose_camera[:3, :3] = best_grasp.rotation_matrix
            grasp_pose_camera[:3, 3] = best_grasp.translation
            
            np.save(f"{save_dir}/grasp_pose_camera.npy", grasp_pose_camera)
            
            # 如果机械臂已连接，转换到基坐标系
            if self.robot is not None:
                # 获取当前末端位姿（使用官方RM_API2 API）
                res, state = self.robot.robot.rm_get_current_arm_state()
                if res != 0:
                    raise RuntimeError(f"无法获取当前机械臂位姿，错误代码: {res}")
                
                pose = state.get("pose", None)
                if pose is None:
                    raise RuntimeError("无法从状态中获取位姿信息")
                
                ee_pose = pose  # [x, y, z, rx, ry, rz] 格式
                
                # 使用新的转换方法计算理想的末端位姿
                # T_ideal_ee_base = inv(T_gripper_ee) @ T_ideal_gripper_cam @ T_cam_ee @ T_ee_base
                ideal_ee_pose_base = self.coord_transform.compute_ideal_ee_pose(
                    grasp_pose_camera,  # GSNet输出的理想夹爪在相机坐标系下的位姿（4x4矩阵）
                    ee_pose             # 当前末端在base系下的位姿
                )
                np.save(f"{save_dir}/grasp_pose_base.npy", ideal_ee_pose_base)
                
                # 保存文本格式
                with open(f"{save_dir}/grasp_info.txt", 'w') as f:
                    f.write("=== 抓取信息 ===\n")
                    f.write(f"抓取分数: {best_grasp.score:.4f}\n")
                    f.write(f"抓取宽度: {best_grasp.width:.4f}\n")
                    f.write(f"\n相机坐标系下的位姿:\n")
                    f.write(f"平移: {best_grasp.translation}\n")
                    f.write(f"旋转矩阵:\n{best_grasp.rotation_matrix}\n")
                    f.write(f"\n理想的末端在基坐标系下的位姿:\n")
                    pose_base_euler = self.coord_transform.matrix_to_euler(ideal_ee_pose_base)
                    f.write(f"位置: [{pose_base_euler[0]:.4f}, {pose_base_euler[1]:.4f}, {pose_base_euler[2]:.4f}]\n")
                    f.write(f"欧拉角: [{np.degrees(pose_base_euler[3]):.2f}, {np.degrees(pose_base_euler[4]):.2f}, {np.degrees(pose_base_euler[5]):.2f}]°\n")
                    f.write(f"\n当前末端在基坐标系下的位姿:\n")
                    ee_pose_euler = self.coord_transform.matrix_to_euler(
                        self.coord_transform.euler_to_matrix(ee_pose)
                    )
                    f.write(f"位置: [{ee_pose_euler[0]:.4f}, {ee_pose_euler[1]:.4f}, {ee_pose_euler[2]:.4f}]\n")
                    f.write(f"欧拉角: [{np.degrees(ee_pose_euler[3]):.2f}, {np.degrees(ee_pose_euler[4]):.2f}, {np.degrees(ee_pose_euler[5]):.2f}]°\n")
        
        print(f"结果已保存到: {save_dir}")
    
    def visualize_grasp_results(self, executed_grasp=None, ideal_ee_pose_base=None, blocking_visualization=False):
        """
        统一的可视化方法，显示推理结果和可选的最终执行抓取
        
        Args:
            executed_grasp: 可选，最终执行的抓取（Grasp对象，相机坐标系）
            ideal_ee_pose_base: 可选，理想末端位姿（4x4矩阵，base坐标系）
            blocking_visualization: 是否阻塞式可视化
        """
        if not DEBUG_VIS:
            print("警告: DEBUG_VIS为False，无法可视化")
            return
        
        # 检查是否有保存的可视化数据
        if not hasattr(self, 'vis_point_cloud_points'):
            print("警告: 没有保存的可视化数据，请先调用 infer_from_camera")
            return
        
        # 创建点云
        point_cloud = o3d.geometry.PointCloud()
        point_cloud.points = o3d.utility.Vector3dVector(self.vis_point_cloud_points)
        point_cloud.colors = o3d.utility.Vector3dVector(self.vis_point_cloud_colors / 255.0)
        
        # 准备可视化对象列表
        vis_objects = [point_cloud]
        
        # 1. 显示被工作空间过滤掉的抓取候选（灰色）
        if self.vis_gg_before_filter is not None and self.vis_workspace_mask is not None:
            filtered_out_gg = self.vis_gg_before_filter[~self.vis_workspace_mask]
            if len(filtered_out_gg) > 0:
                for i in range(len(filtered_out_gg)):
                    grasp = filtered_out_gg[i]
                    gray_gripper = grasp.to_open3d_geometry(color=(0.5, 0.5, 0.5))
                    vis_objects.append(gray_gripper)
        
        # 2. 显示有效的抓取候选（正常颜色）
        if self.vis_gg is not None and len(self.vis_gg) > 0:
            grippers = self.vis_gg.to_open3d_geometry_list()
            vis_objects.extend(grippers)
        
        # 3. 高亮显示推理阶段最佳候选（黄色框）
        if self.vis_best_grasp is not None:
            highlight_box = self.create_highlight_box(
                self.vis_best_grasp.translation,
                self.vis_best_grasp.rotation_matrix,
                size=0.06
            )
            vis_objects.append(highlight_box)
        
        # 4. 显示最终执行的抓取和理想末端坐标系（如果提供）
        if executed_grasp is not None and ideal_ee_pose_base is not None and self.robot is not None:
            try:
                # 获取当前末端位姿
                res, state = self.robot.robot.rm_get_current_arm_state()
                if res == 0:
                    pose = state.get("pose", None)
                    if pose is not None:
                        # 计算T_base_cam
                        T_ee_base = self.coord_transform.euler_to_matrix(pose)
                        T_cam_ee = self.coord_transform.cam2ee
                        T_cam_base = T_ee_base @ T_cam_ee
                        T_base_cam = np.linalg.inv(T_cam_base)
                        
                        # 计算理想末端在相机坐标系下的位姿
                        T_ideal_ee_cam = T_base_cam @ ideal_ee_pose_base
                        
                        # 显示理想末端坐标系（标准颜色，增大尺寸确保可见）
                        ideal_ee_frame = self.create_coordinate_frame_visualization(T_ideal_ee_cam, size=0.15)
                        vis_objects.append(ideal_ee_frame)
                        
                        # 显示紫色包围盒
                        purple_box = self.create_bounding_box_for_grasp_and_ee(
                            executed_grasp.translation,
                            T_ideal_ee_cam[:3, 3],
                            padding=0.06
                        )
                        vis_objects.append(purple_box)
            except Exception as e:
                print(f"警告: 无法显示理想末端坐标系: {e}")
        
        # 5. 添加坐标系可视化
        # 相机坐标系
        camera_coord_frame = self.create_coordinate_frame_visualization(np.eye(4), size=0.1)
        camera_pyramid = self.create_camera_pyramid(size=0.08)
        vis_objects.append(camera_coord_frame)
        vis_objects.append(camera_pyramid)
        
        # Base坐标系
        if self.robot is not None:
            try:
                res, state = self.robot.robot.rm_get_current_arm_state()
                if res == 0:
                    pose = state.get("pose", None)
                    if pose is not None:
                        T_ee_base = self.coord_transform.euler_to_matrix(pose)
                        T_cam_ee = self.coord_transform.cam2ee
                        T_cam_base = T_ee_base @ T_cam_ee
                        # for debug
                        print(f"T_cam_base: {T_cam_base}")
                        print(f"T_ee_base: {T_ee_base}")
                        print(f"T_cam_ee: {T_cam_ee}")
                        T_base_cam = np.linalg.inv(T_cam_base)
                        print(f"T_base_cam: {T_base_cam}")
                        base_coord_frame = self.create_coordinate_frame_visualization(T_base_cam, size=0.15)
                        vis_objects.append(base_coord_frame)
            except Exception as e:
                print(f"警告: 无法显示base坐标系: {e}")
        
        # 显示可视化窗口
        window_name = "ASGrasp可视化 - 最终执行抓取" if executed_grasp is not None else "ASGrasp可视化"
        if blocking_visualization:
            window_name += " (按Q键退出)"
        
        if blocking_visualization:
            # 阻塞式可视化：在主线程中运行，等待用户按q键退出
            try:
                vis = o3d.visualization.Visualizer()
                vis.create_window(window_name=window_name, width=1280, height=720, visible=True)
                
                for i, obj in enumerate(vis_objects):
                    vis.add_geometry(obj, reset_bounding_box=(i == 0))
                
                vis.poll_events()
                vis.update_renderer()
                
                print(f"\n可视化窗口已打开，按 'Q' 键或关闭窗口退出...")
                
                should_exit = [False]
                try:
                    def key_callback(vis, key, action, mods):
                        if key == ord('Q') or key == ord('q'):
                            should_exit[0] = True
                            return False
                        return True
                    
                    if hasattr(vis, 'register_key_callback'):
                        vis.register_key_callback(ord('Q'), key_callback)
                        vis.register_key_callback(ord('q'), key_callback)
                except Exception:
                    pass
                
                while vis.poll_events():
                    vis.update_renderer()
                    if should_exit[0]:
                        break
                    time.sleep(0.01)
                
                vis.destroy_window()
                print("可视化窗口已关闭")
            except Exception as e:
                print(f"可视化窗口错误: {e}")
                import traceback
                traceback.print_exc()
        else:
            # 非阻塞式可视化：在独立线程中运行（daemon线程）
            def show_visualization():
                try:
                    vis = o3d.visualization.Visualizer()
                    vis.create_window(window_name=window_name, width=1280, height=720, visible=True)
                    
                    for i, obj in enumerate(vis_objects):
                        vis.add_geometry(obj, reset_bounding_box=(i == 0))
                    
                    vis.poll_events()
                    vis.update_renderer()
                    
                    while vis.poll_events():
                        vis.update_renderer()
                        time.sleep(0.01)
                    
                    vis.destroy_window()
                except Exception as e:
                    print(f"可视化窗口错误: {e}")
                    import traceback
                    traceback.print_exc()
            
            vis_thread = threading.Thread(target=show_visualization, daemon=True)
            vis_thread.start()
            print("可视化窗口已在后台打开...")
            time.sleep(0.3)
    
    def run_once(self, camera_capture, mask_path=None, blocking_visualization=False):
        """
        运行一次推理
        
        Args:
            camera_capture: D405Capture对象
            mask_path: 可选的mask图像路径
            blocking_visualization: 是否使用阻塞式可视化（True=阻塞，等待用户按q退出；False=非阻塞）
                                   当直接运行脚本时，建议设置为True以便查看可视化结果
        """
        print("\n=== 开始推理 ===")
        gg = self.infer_from_camera(camera_capture, mask_path=mask_path, blocking_visualization=blocking_visualization)
        
        if gg is None or len(gg) == 0:
            print("未检测到有效抓取")
            return
        
        # 输出最佳抓取信息
        best_grasp = gg[0]
        print(f"\n最佳抓取:")
        print(f"  分数: {best_grasp.score:.4f}")
        print(f"  宽度: {best_grasp.width:.4f}")
        print(f"  位置(相机坐标系): {best_grasp.translation}")
        
        # 如果机械臂已连接，输出基坐标系下的位姿
        if self.robot is not None:
            try:
                # 获取当前末端位姿（使用官方RM_API2 API）
                res, state = self.robot.robot.rm_get_current_arm_state()
                if res != 0:
                    raise RuntimeError(f"无法获取当前机械臂位姿，错误代码: {res}")
                
                pose = state.get("pose", None)
                if pose is None:
                    raise RuntimeError("无法从状态中获取位姿信息")
                
                gripper_pose = pose  # [x, y, z, rx, ry, rz] 格式
                
                grasp_pose_camera = np.eye(4)
                grasp_pose_camera[:3, :3] = best_grasp.rotation_matrix
                grasp_pose_camera[:3, 3] = best_grasp.translation
                
                grasp_pose_base = self.coord_transform.compute_ideal_ee_pose(
                    grasp_pose_camera, gripper_pose
                )
                pose_base_euler = self.coord_transform.matrix_to_euler(grasp_pose_base)
                
                print(f"\n基坐标系下的位姿:")
                print(f"  位置: [{pose_base_euler[0]:.4f}, {pose_base_euler[1]:.4f}, {pose_base_euler[2]:.4f}]")
                print(f"  欧拉角: [{np.degrees(pose_base_euler[3]):.2f}, {np.degrees(pose_base_euler[4]):.2f}, {np.degrees(pose_base_euler[5]):.2f}]°")
            except Exception as e:
                # 重新抛出异常，不捕获
                raise
    
    def cleanup(self):
        """清理资源"""
        if self.robot is not None:
            try:
                self.robot.disconnect()
            except Exception as e:
                print(f"断开连接时出现异常（可忽略）: {e}")
            finally:
                # 设置为None，防止析构函数重复调用disconnect()
                self.robot = None


if __name__ == '__main__':
    from argparse import ArgumentParser
    
    parser = ArgumentParser()
    parser.add_argument('--mixed_precision', action='store_true', help='use mixed precision')
    parser.add_argument('--valid_iters', type=int, default=16, help='number of flow-field updates during forward pass')

    # Architecture choices
    parser.add_argument('--hidden_dims', nargs='+', type=int, default=[128] * 3,
                        help="hidden state and context dimensions")
    parser.add_argument('--corr_implementation', choices=["reg", "alt", "reg_cuda", "alt_cuda"], default="reg",
                        help="correlation volume implementation")
    parser.add_argument('--shared_backbone', action='store_true',
                        help="use a single backbone for the context and feature encoders")
    parser.add_argument('--corr_levels', type=int, default=4, help="number of levels in the correlation pyramid")
    parser.add_argument('--corr_radius', type=int, default=4, help="width of the correlation pyramid")
    parser.add_argument('--n_downsample', type=int, default=2, help="resolution of the disparity field (1/2^K)")
    parser.add_argument('--context_norm', type=str, default="batch", choices=['group', 'batch', 'instance', 'none'],
                        help="normalization of context encoder")
    parser.add_argument('--slow_fast_gru', action='store_true', help="iterate the low-res GRUs more frequently")
    parser.add_argument('--n_gru_layers', type=int, default=3, help="number of hidden GRU levels")
    parser.add_argument('--num_sample', type=int, default=96, help="number of depth levels")
    parser.add_argument('--depth_min', type=float, default=0.2, help="number of levels in the correlation pyramid")
    parser.add_argument('--depth_max', type=float, default=1.5, help="width of the correlation pyramid")
    parser.add_argument('--train_2layer', default=True, help="")

    parser.add_argument('--restore_ckpt',
                        default=f'./checkpoints/raftmvs_2layer.pth',
                        help="restore checkpoint")

    #########################################################################
    parser.add_argument('--checkpoint_path', default='./checkpoints/minkuresunet_epoch10.tar')
    parser.add_argument('--seed_feat_dim', default=512, type=int, help='Point wise feature dim')
    parser.add_argument('--num_point', type=int, default=25000, help='Point Number [default: 15000]')
    parser.add_argument('--batch_size', type=int, default=1, help='Batch Size during inference [default: 1]')
    parser.add_argument('--voxel_size', type=float, default=0.005, help='Voxel Size for sparse convolution')
    parser.add_argument('--collision_thresh', type=float, default=0.01,
                        help='Collision Threshold in collision detection [default: 0.01]')
    parser.add_argument('--voxel_size_cd', type=float, default=0.01, help='Voxel Size for collision detection')
    parser.add_argument('--graspness_threshold', type=float, default=0, help='graspness threshold')
    
    # 部署相关参数
    parser.add_argument('--robot_ip', type=str, default='192.168.1.18', help='机械臂IP地址')
    parser.add_argument('--robot_port', type=int, default=8080, help='机械臂端口')
    parser.add_argument('--camera_width', type=int, default=640, help='相机图像宽度')
    parser.add_argument('--camera_height', type=int, default=480, help='相机图像高度')
    parser.add_argument('--mask_path', type=str, default=None, help='可选的mask图像路径')
    
    # 工作空间过滤参数（base坐标系下，单位：米）
    parser.add_argument('--workspace_x_min', type=float, default=0.05, help='工作空间X轴最小值（米）')
    parser.add_argument('--workspace_x_max', type=float, default=0.4, help='工作空间X轴最大值（米）')
    parser.add_argument('--workspace_y_min', type=float, default=-0.10, help='工作空间Y轴最小值（米）')
    parser.add_argument('--workspace_y_max', type=float, default=0.10, help='工作空间Y轴最大值（米）')
    parser.add_argument('--workspace_z_min', type=float, default=0.02, help='工作空间Z轴最小值（米）')
    parser.add_argument('--workspace_z_max', type=float, default=0.10, help='工作空间Z轴最大值（米）')
    
    # IK检测参数
    parser.add_argument('--enable_ik_check', action='store_true', help='是否启用IK检测（默认False，保持向后兼容）')
    parser.add_argument('--max_ik_check_candidates', type=int, default=10, help='参与IK检测的最大候选数量（默认10）')

    args = parser.parse_args()
    
    # 初始化部署系统
    deploy = MVSGSNetDeploy(args, robot_ip=args.robot_ip, robot_port=args.robot_port)
    
    # 初始化相机
    try:
        camera = D405Capture(width=args.camera_width, height=args.camera_height)
        
        # 运行一次推理（直接运行脚本时使用阻塞式可视化，等待用户按q退出）
        deploy.run_once(camera, mask_path=args.mask_path, blocking_visualization=True)
        
        # 清理
        camera.stop()
        deploy.cleanup()
        
    except KeyboardInterrupt:
        print("\n用户中断")
        if 'camera' in locals():
            camera.stop()
        deploy.cleanup()
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()
        if 'camera' in locals():
            camera.stop()
        deploy.cleanup()

