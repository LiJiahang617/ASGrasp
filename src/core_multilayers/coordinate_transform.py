import numpy as np
import json
import os
from scipy.spatial.transform import Rotation as R

class CoordinateTransform:
    """
    坐标系转换工具类
    实现从相机坐标系到基坐标系的转换，用于计算理想的末端位姿
    
    坐标系定义：
    - base: 机械臂基坐标系
    - ee: 机械臂末端执行器坐标系（end-effector）
    - cam: 相机坐标系（固定在末端腕部）
    - gripper: 夹爪坐标系（固定在末端前侧）
    
    变换矩阵定义：
    - T_A_B: 从A坐标系到B坐标系的变换矩阵，用于将A坐标系下的点转换到B坐标系：p_B = T_A_B @ p_A
    - T_ee_base: 末端在base系下的位姿（通过Realman API获取）
    - T_cam_ee: 相机在ee坐标系下的位姿（手眼标定结果，保存在hand_eye_calibration.json中）
    - T_gripper_ee: 夹爪在末端坐标系下的相对位姿（97mm沿z轴translation，两指在x轴）
    - T_ideal_gripper_cam: 理想的夹爪在相机坐标系下的位姿（GSNet输出）
    - T_ideal_ee_base: 理想的末端在base坐标系下的位姿（用于控制机械臂）
    
    转换链：
    T_ideal_ee_base =  T_ee_base @ T_cam_ee @ T_ideal_gripper_cam @ inv(T_gripper_ee)
    """
    def __init__(self, hand_eye_calib_path=None, verbose=False):
        """
        初始化坐标系转换工具
        
        Args:
            hand_eye_calib_path (str): 手眼标定结果文件路径
                                     如果为None，则使用默认路径
            verbose (bool): 是否打印详细信息

        夹爪与末端的标定结果：
            轴向对应（列向量为“夹爪轴在末端系中的表达”）
            x_g 对齐 +z_ee
            y_g 对齐 -x_ee
            z_g 对齐 -y_ee
            因此旋转矩阵：
            R_gripper_ee =
            [ 0  -1   0
            0   0  -1
            1   0   0 ]
            平移：夹爪原点在末端 z 轴上，沿 +z_ee 方向相对末端偏移 115 mm
            p_gripper_ee = [ 0, 0, 0.115 ]^T   (单位：m)
            齐次变换（米）：
            T_gripper_ee =
            [ 0  -1   0    0
            0   0  -1    0
            1   0   0  0.115
            0   0   0    1 ]
        """
        self.verbose = verbose
        
        if hand_eye_calib_path is None:
            # 默认路径
            hand_eye_calib_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                'calib', 'hand_eye_calibration', 'hand_eye_calibration.json'
            )
        
        self.hand_eye_calib_path = hand_eye_calib_path
        
        # 加载手眼标定结果：T_cam_ee（相机在ee坐标系下的位姿）
        self.cam2ee = self.load_hand_eye_calibration()
        
        self._validate_transform_matrix(self.cam2ee, "T_cam_ee")
        # 原始是115mm，现在改成117mm
        self.gripper2ee_matrix = np.array([[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0.119], [0, 0, 0, 1]], dtype=np.float32)
        self.ee2gripper_matrix = np.linalg.inv(self.gripper2ee_matrix)
        self._validate_transform_matrix(self.ee2gripper_matrix, "T_ee_gripper")
        self._validate_transform_matrix(self.gripper2ee_matrix, "T_gripper_ee")
        
        if self.verbose:
            print("坐标系转换工具初始化完成")
        
    def load_hand_eye_calibration(self):
        """
        加载手眼标定结果
        
        Returns:
            numpy.ndarray: 4x4变换矩阵，T_cam_ee（相机在ee坐标系下的位姿）
        """
        if not os.path.exists(self.hand_eye_calib_path):
            raise FileNotFoundError(f"手眼标定文件不存在: {self.hand_eye_calib_path}")
        
        with open(self.hand_eye_calib_path, 'r') as f:
            calib_data = json.load(f)
        
        # 获取变换矩阵（这是T_cam_ee，相机在ee坐标系下的位姿）
        transformation_matrix = np.array(
            calib_data['hand_eye_calibration']['transformation_matrix']
        )
        
        print(f"已加载手眼标定结果: {self.hand_eye_calib_path}")
        print(f"T_cam_ee (相机在ee坐标系下的位姿):\n{transformation_matrix}")
        
        return transformation_matrix.astype(np.float32)
    
    def euler_to_matrix(self, pose):
        """
        将欧拉角位姿转换为4x4变换矩阵
        
        Args:
            pose (list): [x, y, z, rx, ry, rz] 位置和欧拉角（弧度）
        
        Returns:
            numpy.ndarray: 4x4变换矩阵
        """
        x, y, z, rx, ry, rz = pose
        
        # 创建旋转矩阵（使用ZYX顺序，即先绕Z轴，再绕Y轴，最后绕X轴）
        rotation = R.from_euler('xyz', [rx, ry, rz], degrees=False)
        rotation_matrix = rotation.as_matrix()
        
        # 构建4x4变换矩阵
        transform = np.eye(4, dtype=np.float32)
        transform[:3, :3] = rotation_matrix
        transform[:3, 3] = [x, y, z]
        
        return transform
    
    def matrix_to_euler(self, transform):
        """
        将4x4变换矩阵转换为欧拉角位姿
        
        Args:
            transform (numpy.ndarray): 4x4变换矩阵
        
        Returns:
            list: [x, y, z, rx, ry, rz] 位置和欧拉角（弧度）
        """
        rotation_matrix = transform[:3, :3]
        translation = transform[:3, 3]
        
        # 转换为欧拉角（ZYX顺序）
        rotation = R.from_matrix(rotation_matrix)
        euler = rotation.as_euler('xyz', degrees=False)
        rx, ry, rz = euler
        
        return [translation[0], translation[1], translation[2], rx, ry, rz]
    
    def compute_ideal_ee_pose(self, grasp_pose_camera, ee_pose_in_base):
        """
        计算理想的末端位姿（用于控制机械臂）
        
        根据用户推导的转换链：
        T_ideal_ee_base =  T_ee_base @ T_cam_ee @ T_ideal_gripper_cam @ inv(T_gripper_ee)
        
        Args:
            grasp_pose_camera: GSNet输出的理想夹爪在相机坐标系下的位姿
                              - 可以是GraspGroup对象
                              - 可以是4x4变换矩阵（T_ideal_gripper_cam）
                              - 可以是包含rotation_matrix和translation的字典
            ee_pose_in_base: 当前时刻末端在base系下的位姿
                            - 可以是list: [x, y, z, rx, ry, rz]（欧拉角，弧度）
                            - 可以是4x4变换矩阵（T_ee_base）
        
        Returns:
            numpy.ndarray: 4x4变换矩阵，理想的末端在base坐标系下的位姿（T_ideal_ee_base）
        """
        # 1. 将grasp_pose_camera转换为4x4矩阵（T_ideal_gripper_cam）
        if hasattr(grasp_pose_camera, 'translation') and hasattr(grasp_pose_camera, 'rotation_matrix'):
            # 如果是GraspGroup对象，取第一个抓取
            translation = grasp_pose_camera.translation[0]
            rotation = grasp_pose_camera.rotation_matrix[0]
            T_ideal_gripper_cam = np.eye(4, dtype=np.float32)
            T_ideal_gripper_cam[:3, :3] = rotation
            T_ideal_gripper_cam[:3, 3] = translation
        elif isinstance(grasp_pose_camera, dict):
            # 如果是字典格式
            T_ideal_gripper_cam = np.eye(4, dtype=np.float32)
            T_ideal_gripper_cam[:3, :3] = grasp_pose_camera['rotation_matrix']
            T_ideal_gripper_cam[:3, 3] = grasp_pose_camera['translation']
        else:
            # 如果已经是矩阵
            T_ideal_gripper_cam = np.array(grasp_pose_camera, dtype=np.float32)
            if T_ideal_gripper_cam.shape != (4, 4):
                raise ValueError(f"grasp_pose_camera必须是4x4矩阵，当前形状: {T_ideal_gripper_cam.shape}")
        
        # 2. 将ee_pose_in_base转换为4x4矩阵（T_ee_base）
        if isinstance(ee_pose_in_base, list):
            T_ee_base = self.euler_to_matrix(ee_pose_in_base)
        else:
            T_ee_base = np.array(ee_pose_in_base, dtype=np.float32)
            if T_ee_base.shape != (4, 4):
                raise ValueError(f"ee_pose_in_base必须是4x4矩阵，当前形状: {T_ee_base.shape}")
        
        # 验证输入矩阵的有效性
        self._validate_transform_matrix(T_ideal_gripper_cam, "T_ideal_gripper_cam")
        self._validate_transform_matrix(T_ee_base, "T_ee_base")
        
        # 3. 执行转换链：T_ideal_ee_base = T_ee_base @ T_cam_ee @ T_ideal_gripper_cam @ inv(T_gripper_ee)
        # 转换链说明：
        # - T_ee_base: 当前末端在base坐标系下的位姿（API获取）
        # - T_cam_ee: 相机在ee坐标系下的位姿（手眼标定）
        # - T_ideal_gripper_cam: 理想夹爪在相机坐标系下的位姿（GSNet输出）
        # - inv(T_gripper_ee): 夹爪到末端的逆变换（即T_ee_gripper）
        # 注意：self.ee2gripper_matrix 就是 T_ee_gripper = inv(T_gripper_ee)
        
        T_ideal_ee_base = T_ee_base @ self.cam2ee @ T_ideal_gripper_cam @ self.ee2gripper_matrix
        
        # 验证结果矩阵
        self._validate_transform_matrix(T_ideal_ee_base, "T_ideal_ee_base")
        
        return T_ideal_ee_base
    
    def _validate_transform_matrix(self, matrix, name):
        """
        验证变换矩阵的有效性
        
        Args:
            matrix: 4x4变换矩阵
            name: 矩阵名称（用于错误提示）
        """
        if matrix.shape != (4, 4):
            raise ValueError(f"{name}必须是4x4矩阵，当前形状: {matrix.shape}")
        
        # 检查是否有NaN或Inf
        if np.any(np.isnan(matrix)) or np.any(np.isinf(matrix)):
            raise ValueError(f"{name}包含NaN或Inf值")
    
    # def compute_ideal_ee_pose_euler(self, grasp_pose_camera, ee_pose_in_base):
    #     """
    #     计算理想的末端位姿（返回欧拉角格式）
        
    #     Args:
    #         grasp_pose_camera: GSNet输出的理想夹爪在相机坐标系下的位姿
    #         ee_pose_in_base: 当前时刻末端在base系下的位姿
        
    #     Returns:
    #         list: [x, y, z, rx, ry, rz] 理想的末端在base坐标系下的位姿（欧拉角，弧度）
    #     """
    #     T_ideal_ee_base = self.compute_ideal_ee_pose(grasp_pose_camera, ee_pose_in_base)
    #     return self.matrix_to_euler(T_ideal_ee_base)
