import os
import sys
import numpy as np
import time
from argparse import ArgumentParser

# 添加路径
sys.path.append("./gsnet/pointnet2")
sys.path.append("./gsnet/utils")
sys.path.append("./src/core_multilayers")

from deploy_mvs_2layer_gsnet import MVSGSNetDeploy
from d405_capture import D405Capture
from coordinate_transform import CoordinateTransform
from robot_interface import RobotInterface

# 导入IK相关类型 - 使用绝对导入确保类型一致性
from src.RM_API2.Python.Robotic_Arm.rm_ctypes_wrap import rm_inverse_kinematics_params_t


class GraspExecutor:
    """
    抓取执行器
    整合ASGrasp推理和机械臂控制，完成完整的抓取任务
    """
    def __init__(self, deploy_config, robot_ip="192.168.1.18", robot_port=8080):
        """
        初始化抓取执行器
        
        Args:
            deploy_config: MVSGSNetDeploy的配置参数（argparse.Namespace）
            robot_ip: 机械臂IP地址
            robot_port: 机械臂端口
        """
        print("=" * 60)
        print("初始化抓取执行系统...")
        print("=" * 60)
        
        # 初始化部署系统（包含MVS和GSNet模型）
        self.deploy = MVSGSNetDeploy(deploy_config, robot_ip=robot_ip, robot_port=robot_port)
        
        # 初始化坐标系转换工具
        self.coord_transform = CoordinateTransform()
        
        # 确保机械臂已连接
        if self.deploy.robot is None:
            raise RuntimeError("机械臂未连接，无法执行抓取任务")
        
        self.robot = self.deploy.robot
        
        # 抓取参数
        self.approach_distance = 0.10  # 预抓取位置距离（米）
        self.retreat_distance = 0.15   # 撤离距离（米）
        self.motion_speed_approach = 10  # 接近速度（较慢，精确）
        self.motion_speed_grasp = 5     # 抓取速度（最慢）
        self.motion_speed_retreat = 20   # 撤离速度（较快）
        self.gripper_speed = 500         # 夹爪速度
        self.gripper_force = 200         # 夹爪力度
        
        print("抓取执行系统初始化完成\n")
    
    def compute_approach_pose(self, grasp_pose_base):
        """
        计算预抓取位置（沿approach方向后退）
        
        Args:
            grasp_pose_base: 抓取位姿（4x4变换矩阵，基坐标系）
        
        Returns:
            numpy.ndarray: 预抓取位姿（4x4变换矩阵）
        """
        # approach方向是旋转矩阵的第3列（Z轴方向）,因为此时是ee系
        approach_vector = grasp_pose_base[:3, 2]
        
        # 计算预抓取位置（沿approach方向后退）
        approach_translation = -self.approach_distance * approach_vector
        
        # 构建预抓取位姿（位置后退，姿态不变）
        approach_pose = grasp_pose_base.copy()
        approach_pose[:3, 3] += approach_translation
        
        return approach_pose
    
    def compute_retreat_pose(self, grasp_pose_base):
        """
        计算撤离位置（沿approach方向前进）
        
        Args:
            grasp_pose_base: 抓取位姿（4x4变换矩阵，基坐标系）
        
        Returns:
            numpy.ndarray: 撤离位姿（4x4变换矩阵）
        """
        # approach方向是旋转矩阵的第一列（X轴方向）
        approach_vector = grasp_pose_base[:3, 2]
        
        # 计算撤离位置（沿approach方向前进）
        retreat_translation = -self.retreat_distance * approach_vector
        
        # 构建撤离位姿（位置前进，姿态不变）
        retreat_pose = grasp_pose_base.copy()
        retreat_pose[:3, 3] += retreat_translation
        
        return retreat_pose
    
    def matrix_to_pose_list(self, transform_matrix):
        """
        将4x4变换矩阵转换为机械臂API需要的位姿列表格式
        
        Args:
            transform_matrix: 4x4变换矩阵
        
        Returns:
            list: [x, y, z, rx, ry, rz] 位置和欧拉角（弧度）
        """
        pose_euler = self.coord_transform.matrix_to_euler(transform_matrix)
        return pose_euler
    
    def check_pose_reachability(self, pose_matrix, current_joint_angles=None):
        """
        检查位姿矩阵是否可达（通过IK求解）
        
        Args:
            pose_matrix: 目标位姿（4x4变换矩阵，base坐标系）
            current_joint_angles: 当前关节角度（度），如果为None则从机械臂获取
        
        Returns:
            bool: True表示可达，False表示不可达
        """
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
    
    def move_to_pose(self, pose_matrix, speed, description="位置", check_ik=True):
        """
        移动机械臂到指定位姿（移动前进行IK检测）
        
        Args:
            pose_matrix: 目标位姿（4x4变换矩阵）
            speed: 运动速度
            description: 位置描述（用于日志）
            check_ik: 是否在移动前进行IK检测（默认True）
        
        Returns:
            bool: 是否成功
        """
        try:
            # 在移动前进行IK检测
            if check_ik:
                print(f"\n检查{description}是否可达（IK检测）...")
                if not self.check_pose_reachability(pose_matrix):
                    print(f"✗ {description}不可达（IK求解失败），跳过移动")
                    return False
                print(f"✓ {description}可达（IK求解成功）")
            
            pose_list = self.matrix_to_pose_list(pose_matrix)
            print(f"\n移动到{description}:")
            print(f"  位置: [{pose_list[0]:.4f}, {pose_list[1]:.4f}, {pose_list[2]:.4f}]")
            print(f"  欧拉角: [{np.degrees(pose_list[3]):.2f}, {np.degrees(pose_list[4]):.2f}, {np.degrees(pose_list[5]):.2f}]°")
            
            # 使用movej_p进行关节空间运动（更可靠，适合到达目标位姿）
            result = self.robot.robot.rm_movej_p(pose_list, speed, 0, 0, 1)
            
            if result == 0:
                print(f"✓ 成功移动到{description}\n")
                time.sleep(0.5)  # 等待运动完成
                return True
            else:
                print(f"✗ 移动到{description}失败，错误代码: {result}\n")
                return False
        except Exception as e:
            print(f"✗ 移动到{description}时发生异常: {e}\n")
            return False
    
    def execute_grasp(self, camera_capture, mask_path=None, save_results=True):
        """
        执行完整的抓取任务
        
        Args:
            camera_capture: D405Capture对象
            mask_path: 可选的mask图像路径
            save_results: 是否保存推理结果
        
        Returns:
            bool: 是否成功完成抓取
        """
        print("\n" + "=" * 60)
        print("开始执行抓取任务")
        print("=" * 60)
        
        # 步骤1: 推理获取抓取位姿
        print("\n[步骤1/6] 进行ASGrasp推理...")
        gg = self.deploy.infer_from_camera(camera_capture, mask_path=mask_path, save_results=save_results, show_visualization=False)
        
        if gg is None or len(gg) == 0:
            print("✗ 推理失败：未检测到有效抓取")
            return False
        
        print(f"✓ 推理成功：找到 {len(gg)} 个候选抓取")
        
        # 步骤2: 获取当前机械臂位姿并转换坐标系
        print("\n[步骤2/6] 获取当前机械臂位姿并转换坐标系...")
        try:
            res, state = self.robot.robot.rm_get_current_arm_state()
            if res != 0:
                print(f"✗ 无法获取当前机械臂位姿，错误代码: {res}")
                return False
            current_ee_pose = state.get("pose", None)
            if current_ee_pose is None:
                print("✗ 无法从状态中获取位姿信息")
                return False
        except Exception as e:
            print(f"✗ 获取机械臂位姿时发生异常: {e}")
            return False
        
        # 遍历所有候选，找到第一个可达的候选
        best_grasp = None
        grasp_pose_base = None
        approach_pose = None
        
        print(f"\n对 {len(gg)} 个候选进行IK检测（预抓取位置和抓取位置）...")
        for i, grasp in enumerate(gg):
            print(f"\n尝试候选 {i+1}/{len(gg)} (分数: {grasp.score:.4f})...")
            
            # 构建抓取位姿矩阵（相机坐标系）
            grasp_pose_camera = np.eye(4)
            grasp_pose_camera[:3, :3] = grasp.rotation_matrix
            grasp_pose_camera[:3, 3] = grasp.translation
            
            # 转换到基坐标系
            candidate_grasp_pose_base = self.coord_transform.compute_ideal_ee_pose(
                grasp_pose_camera, current_ee_pose
            )
            
            # 计算预抓取位置
            candidate_approach_pose = self.compute_approach_pose(candidate_grasp_pose_base)
            
            # 检查预抓取位置和抓取位置是否都可达
            print(f"  检查预抓取位置是否可达...")
            if not self.check_pose_reachability(candidate_approach_pose):
                print(f"  ✗ 候选 {i+1} 的预抓取位置不可达，跳过")
                continue
            
            print(f"  检查抓取位置是否可达...")
            if not self.check_pose_reachability(candidate_grasp_pose_base):
                print(f"  ✗ 候选 {i+1} 的抓取位置不可达，跳过")
                continue
            
            # 如果两个位置都可达，使用这个候选
            print(f"  ✓ 候选 {i+1} 的预抓取位置和抓取位置都可达")
            best_grasp = grasp
            grasp_pose_base = candidate_grasp_pose_base
            approach_pose = candidate_approach_pose
            break
        
        if best_grasp is None:
            print(f"\n✗ 所有 {len(gg)} 个候选的预抓取位置或抓取位置都不可达")
            return False
        
        pose_base_euler = self.coord_transform.matrix_to_euler(grasp_pose_base)
        print(f"\n✓ 选择了可达的候选抓取")
        print(f"  抓取分数: {best_grasp.score:.4f}")
        print(f"  抓取宽度: {best_grasp.width:.4f}")
        print(f"  目标位置: [{pose_base_euler[0]:.4f}, {pose_base_euler[1]:.4f}, {pose_base_euler[2]:.4f}]")
        print(f"  目标欧拉角: [{np.degrees(pose_base_euler[3]):.2f}, {np.degrees(pose_base_euler[4]):.2f}, {np.degrees(pose_base_euler[5]):.2f}]°")
        
        # 步骤2.5: 显示完整可视化，包括最终执行的抓取和理想末端坐标系
        print("\n[步骤2.5/6] 显示可视化...")
        try:
            # 使用已保存的推理数据和已计算好的 grasp_pose_base 进行可视化，不重复推理
            self.deploy.visualize_grasp_results(
                executed_grasp=best_grasp,  # 最终执行的抓取
                ideal_ee_pose_base=grasp_pose_base,  # 已经通过 compute_ideal_ee_pose 计算好的理想末端位姿
                blocking_visualization=False
            )
            print("✓ 可视化已显示")
        except Exception as e:
            print(f"警告: 可视化显示失败: {e}")
        
        # 步骤3: 计算预抓取位置（已计算，这里只是打印信息）
        print("\n[步骤3/6] 预抓取位置已计算...")
        print(f"✓ 预抓取位置计算完成（后退 {self.approach_distance*1000:.0f}mm）")
        
        # 步骤4: 移动到预抓取位置（IK检测已在上面完成，这里只移动）
        print("\n[步骤4/6] 移动到预抓取位置...")
        if not self.move_to_pose(approach_pose, self.motion_speed_approach, "预抓取位置", check_ik=False):
            return False
        
        # 步骤5: 移动到抓取位置并执行抓取（IK检测已在上面完成，这里只移动）
        print("\n[步骤5/6] 移动到抓取位置并执行抓取...")
        if not self.move_to_pose(grasp_pose_base, self.motion_speed_grasp, "抓取位置", check_ik=False):
            return False
        
        # 执行抓取
        print("  执行夹爪抓取...")
        try:
            result = self.robot.robot.rm_set_gripper_pick_on(
                self.gripper_speed, self.gripper_force, True, 30
            )
            if result == 0:
                print("✓ 夹爪抓取成功")
                time.sleep(1.0)  # 等待抓取完成
            else:
                print(f"✗ 夹爪抓取失败，错误代码: {result}")
                return False
        except Exception as e:
            print(f"✗ 夹爪抓取时发生异常: {e}")
            return False
        
        # 步骤6: 撤离到安全位置
        print("\n[步骤6/6] 撤离到安全位置...")
        retreat_pose = self.compute_retreat_pose(grasp_pose_base)
        if not self.move_to_pose(retreat_pose, self.motion_speed_retreat, "撤离位置"):
            print("警告: 撤离失败，但抓取已完成")
        
        print("\n" + "=" * 60)
        print("✓ 抓取任务完成！")
        print("=" * 60 + "\n")
        
        return True
    
    def release_grasp(self, release_speed=None):
        """
        释放夹爪
        
        Args:
            release_speed: 释放速度，如果为None则使用默认值
        """
        if release_speed is None:
            release_speed = self.gripper_speed
        
        print("\n释放夹爪...")
        try:
            result = self.robot.robot.rm_set_gripper_release(release_speed, True, 30)
            if result == 0:
                print("✓ 夹爪释放成功")
                time.sleep(1.0)
            else:
                print(f"✗ 夹爪释放失败，错误代码: {result}")
        except Exception as e:
            print(f"✗ 夹爪释放时发生异常: {e}")
    
    def move_to_home(self, home_pose=None, speed=20):
        """
        移动到初始位置（Home位置）
        
        Args:
            home_pose: Home位姿（4x4变换矩阵或欧拉角列表），如果为None则使用默认值
            speed: 运动速度
        """
        if home_pose is None:
            # 默认Home位置（可以根据实际情况调整）
            # 这里使用一个安全的观察位置
            home_pose_list = [0.3, 0.0, 0.4, 3.141, 0.0, 0.0]
        elif isinstance(home_pose, np.ndarray) and home_pose.shape == (4, 4):
            home_pose_list = self.matrix_to_pose_list(home_pose)
        else:
            home_pose_list = home_pose
        
        print("\n移动到Home位置...")
        try:
            result = self.robot.robot.rm_movej_p(home_pose_list, speed, 0, 0, 1)
            if result == 0:
                print("✓ 成功移动到Home位置")
                time.sleep(0.5)
            else:
                print(f"✗ 移动到Home位置失败，错误代码: {result}")
        except Exception as e:
            print(f"✗ 移动到Home位置时发生异常: {e}")
    
    def cleanup(self):
        """清理资源"""
        if self.deploy is not None:
            self.deploy.cleanup()


def main():
    """主函数"""
    parser = ArgumentParser(description='ASGrasp抓取执行系统')
    
    # MVS参数
    parser.add_argument('--mixed_precision', action='store_true', help='使用混合精度')
    parser.add_argument('--valid_iters', type=int, default=16, help='前向传播过程中流场更新的次数')
    parser.add_argument('--hidden_dims', nargs='+', type=int, default=[128] * 3,
                        help='隐藏状态和上下文的维度')
    parser.add_argument('--corr_implementation', choices=["reg", "alt", "reg_cuda", "alt_cuda"], default="reg",
                        help='相关性体积实现方式')
    parser.add_argument('--shared_backbone', action='store_true',
                        help='为上下文编码器和特征编码器使用单一骨干网络')
    parser.add_argument('--corr_levels', type=int, default=4, help='相关性金字塔的层数')
    parser.add_argument('--corr_radius', type=int, default=4, help='相关性金字塔的宽度')
    parser.add_argument('--n_downsample', type=int, default=2, help='视差场的分辨率（1/2^K）')
    parser.add_argument('--context_norm', type=str, default="batch", choices=['group', 'batch', 'instance', 'none'],
                        help='上下文编码器的归一化方式')
    parser.add_argument('--slow_fast_gru', action='store_true', help='更频繁地迭代低分辨率GRU')
    parser.add_argument('--n_gru_layers', type=int, default=3, help='隐藏GRU层数')
    parser.add_argument('--num_sample', type=int, default=96, help='深度采样层数')
    parser.add_argument('--depth_min', type=float, default=0.2, help='最小深度值（米）')
    parser.add_argument('--depth_max', type=float, default=1.5, help='最大深度值（米）')
    parser.add_argument('--train_2layer', default=True, help='使用2层深度训练')
    parser.add_argument('--restore_ckpt',
                        default=f'./checkpoints/raftmvs_2layer.pth',
                        help='MVS模型检查点文件路径')
    
    # GSNet参数
    parser.add_argument('--checkpoint_path', default='./checkpoints/minkuresunet_epoch10.tar', 
                        help='GSNet模型检查点文件路径')
    parser.add_argument('--seed_feat_dim', default=512, type=int, help='点特征维度')
    parser.add_argument('--num_point', type=int, default=25000, help='点云采样数量 [默认: 25000]')
    parser.add_argument('--batch_size', type=int, default=1, help='推理时的批次大小 [默认: 1]')
    parser.add_argument('--voxel_size', type=float, default=0.005, help='稀疏卷积的体素大小（米）')
    parser.add_argument('--collision_thresh', type=float, default=0.01,
                        help='碰撞检测的碰撞阈值 [默认: 0.01]')
    parser.add_argument('--voxel_size_cd', type=float, default=0.01, help='碰撞检测的体素大小（米）')
    parser.add_argument('--graspness_threshold', type=float, default=0, help='抓取度阈值')
    
    # IK检测参数
    parser.add_argument('--enable_ik_check', action='store_true', help='是否启用IK检测（默认False，保持向后兼容）')
    parser.add_argument('--max_ik_check_candidates', type=int, default=20, help='参与IK检测的最大候选数量（默认10）')
    
    # 部署相关参数
    parser.add_argument('--robot_ip', type=str, default='192.168.1.18', help='机械臂IP地址')
    parser.add_argument('--robot_port', type=int, default=8080, help='机械臂端口')
    parser.add_argument('--camera_width', type=int, default=640, help='相机图像宽度')
    parser.add_argument('--camera_height', type=int, default=480, help='相机图像高度')
    parser.add_argument('--mask_path', type=str, default=None, help='可选的mask图像路径')
    
    # 抓取执行参数
    parser.add_argument('--approach_distance', type=float, default=0.10, help='预抓取位置距离（米）')
    parser.add_argument('--retreat_distance', type=float, default=0.15, help='撤离距离（米）')
    parser.add_argument('--motion_speed_approach', type=int, default=2, help='接近速度')
    parser.add_argument('--motion_speed_grasp', type=int, default=2, help='抓取速度')
    parser.add_argument('--motion_speed_retreat', type=int, default=20, help='撤离速度')
    parser.add_argument('--gripper_speed', type=int, default=500, help='夹爪速度')
    parser.add_argument('--gripper_force', type=int, default=200, help='夹爪力度')
    parser.add_argument('--auto_release', action='store_true', help='抓取后自动释放（用于测试）')
    parser.add_argument('--move_home', action='store_true', help='抓取后移动到Home位置')
    
    args = parser.parse_args()
    
    # 初始化抓取执行器
    try:
        executor = GraspExecutor(args, robot_ip=args.robot_ip, robot_port=args.robot_port)
        
        # 更新执行参数
        executor.approach_distance = args.approach_distance
        executor.retreat_distance = args.retreat_distance
        executor.motion_speed_approach = args.motion_speed_approach
        executor.motion_speed_grasp = args.motion_speed_grasp
        executor.motion_speed_retreat = args.motion_speed_retreat
        executor.gripper_speed = args.gripper_speed
        executor.gripper_force = args.gripper_force
        
        # 初始化相机
        camera = D405Capture(width=args.camera_width, height=args.camera_height)
        
        # 执行抓取
        success = executor.execute_grasp(camera, mask_path=args.mask_path)
        
        if success:
            # 如果设置了自动释放，则释放夹爪
            if args.auto_release:
                time.sleep(2.0)  # 等待一段时间
                executor.release_grasp()
            
            # 如果设置了移动到Home，则移动
            if args.move_home:
                executor.move_to_home()
        
        # 清理
        camera.stop()
        executor.cleanup()
        
    except KeyboardInterrupt:
        print("\n\n用户中断")
        if 'camera' in locals():
            camera.stop()
        if 'executor' in locals():
            executor.cleanup()
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()
        if 'camera' in locals():
            camera.stop()
        if 'executor' in locals():
            executor.cleanup()


if __name__ == '__main__':
    main()

