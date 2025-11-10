import numpy as np

class D405CameraMgr():
    """
    D405相机管理类
    定义D405相机的内参矩阵和位姿关系（基于官方标定参数）
    
    D405相机规格（根据官方参数）：
    - Color和IR1基本在同一位置（IR1相对Color的平移很小，几乎为0）
    - IR2相对Color的X方向平移约-18mm（IR2在Color左侧）
    - IR1和IR2使用相同的内参，与Color内参略有不同
    """
    def __init__(self, verbose=False):
        """
        初始化D405相机配置
        
        Args:
            verbose (bool): 是否打印配置信息
        """
        # D405相机内参（Color流）- 640x480分辨率下的官方标定值
        self.intrinsic_rgb = np.array([[391.646850585938, 0, 322.934448242188],  # fx, 0, cx
                              [0, 391.273895263672, 242.886978149414],          # 0, fy, cy
                              [0, 0, 1]])
        
        # D405相机内参（IR1和IR2流）- 官方标定值
        # IR1和IR2使用相同的内参
        self.intrinsic_ir = np.array([[388.008636474609, 0, 324.7587890625],
                             [0, 388.008636474609, 241.863647460938],
                             [0, 0, 1]])

        # Color相机位姿（参考坐标系，单位：米）
        self.pose_rgb = np.eye(4, dtype=np.float32)
        
        # IR1（Infrared 1）相对于Color的位姿
        # 根据官方外参：从Color到IR1的变换矩阵
        # 旋转矩阵接近单位矩阵，平移很小（几乎为0）
        self.pose_ir1 = np.array([
            [0.999994, 0.00126385, -0.00311794, 4.10399698012043e-05],
            [-0.00126306, 0.999999, 0.000254772, -2.45883875322761e-05],
            [0.00311826, -0.000250832, 0.999995, -0.000193673782632686],
            [0, 0, 0, 1]
        ], dtype=np.float32)
        
        # IR2（Infrared 2）相对于Color的位姿
        # 根据官方外参：从Color到IR2的变换矩阵
        # 旋转矩阵接近单位矩阵，X方向平移约-18mm
        self.pose_ir2 = np.array([
            [0.999994, 0.00126385, -0.00311794, -0.0180254746228456],
            [-0.00126306, 0.999999, 0.000254772, -2.45883875322761e-05],
            [0.00311826, -0.000250832, 0.999995, -0.000193673782632686],
            [0, 0, 0, 1]
        ], dtype=np.float32)
        
        if verbose:
            self._print_config()
    
    def _print_config(self):
        """打印相机配置信息"""
        print("D405相机配置已加载")
    
    def validate_config(self):
        """
        验证相机配置的合理性
        
        Returns:
            tuple: (is_valid, issues) 配置是否有效和问题列表
        """
        issues = []
        
        # 验证内参
        if self.intrinsic_rgb[0,0] <= 0 or self.intrinsic_rgb[1,1] <= 0:
            issues.append("RGB内参焦距无效")
        if self.intrinsic_ir[0,0] <= 0 or self.intrinsic_ir[1,1] <= 0:
            issues.append("IR内参焦距无效")
        
        # 验证位姿矩阵
        if not np.allclose(np.linalg.det(self.pose_ir1[:3,:3]), 1.0, atol=1e-3):
            issues.append("IR1位姿旋转矩阵行列式不为1")
        if not np.allclose(np.linalg.det(self.pose_ir2[:3,:3]), 1.0, atol=1e-3):
            issues.append("IR2位姿旋转矩阵行列式不为1")
        
        # 验证基线距离（D405的IR1和IR2基线约18mm）
        baseline = abs(self.pose_ir2[0,3] - self.pose_ir1[0,3])
        if baseline < 0.015 or baseline > 0.025:  # 15-25mm范围
            issues.append(f"IR1到IR2基线距离异常: {baseline*1000:.1f}mm (期望约18mm)")
        
        return len(issues) == 0, issues

    def get_d405_rgb_intrinsic(self):
        """
        获取D405 RGB相机的内参（原始分辨率）
        """
        return self.intrinsic_rgb.copy()

    def get_d405_ir_intrinsic(self):
        """
        获取D405 IR相机的内参（原始分辨率）
        """
        return self.intrinsic_ir.copy()

    def sim_d405_rgb(self):
        """
        获取D405 RGB相机的内参（用于MVS，可能需要缩放）
        如果输入图像被缩放，这里也相应缩放内参
        """
        intrinsic = self.intrinsic_rgb.copy()
        # 如果图像被缩放，这里可以调整
        # 例如如果图像是原分辨率的一半，则：
        # intrinsic[: 2] *= 0.5
        # intrinsic[0:2, 2] -= 0.5
        return intrinsic

    def sim_d405_ir(self):
        """
        获取D405 IR相机的内参（用于MVS）
        """
        intrinsic = self.intrinsic_ir.copy()
        # 如果图像被缩放，这里可以调整
        return intrinsic

    def sim_ir12rgb(self):
        """
        获取IR1到RGB的变换矩阵
        """
        return np.linalg.inv(self.pose_ir1)

    def sim_d405_rgb_pose(self):
        """
        获取RGB相机的位姿
        """
        return self.pose_rgb.copy()

    def sim_d405_ir1_pose(self):
        """
        获取IR1相机的位姿
        """
        return self.pose_ir1.copy()

    def sim_d405_ir2_pose(self):
        """
        获取IR2相机的位姿
        """
        return self.pose_ir2.copy()

