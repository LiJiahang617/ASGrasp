import sys
import os
import numpy as np

# 获取ASGrasp项目根目录（src的父目录）
current_file_dir = os.path.dirname(os.path.abspath(__file__))
asgrasp_root = os.path.dirname(os.path.dirname(os.path.dirname(current_file_dir)))

# 将项目根目录添加到sys.path，这样就可以使用src.Robotic_Arm的方式导入
if asgrasp_root not in sys.path:
    sys.path.insert(0, asgrasp_root)

try:
    # 使用与示例代码相同的方式导入
    from src.RM_API2.Python.Robotic_Arm.rm_robot_interface import RoboticArm, rm_thread_mode_e
except ImportError as e:
    raise ImportError(
        f"无法导入Realman机械臂API: {e}\n"
        f"请确保RM_API2已正确安装\n"
        f"项目根目录: {asgrasp_root}\n"
        f"预期路径: {os.path.join(asgrasp_root, 'src', 'RM_API2', 'Python', 'Robotic_Arm')}"
    )

class RobotInterface:
    """
    Realman机械臂接口封装类
    简化机械臂API的调用
    """
    def __init__(self, ip="192.168.1.18", port=8080, level=3, mode=2):
        """
        初始化并连接机械臂
        
        Args:
            ip (str): 机械臂IP地址
            port (int): 端口号，默认8080
            level (int): 连接级别，默认3
            mode (int): 线程模式，0=单线程，1=双线程，2=三线程，默认2
        """
        self.ip = ip
        self.port = port
        self.level = level
        
        # 创建机械臂对象
        self.thread_mode = rm_thread_mode_e(mode)
        self.robot = RoboticArm(self.thread_mode)
        
        # 连接机械臂
        self.handle = self.robot.rm_create_robot_arm(ip, port, level)
        
        if self.handle.id == -1:
            raise ConnectionError(f"无法连接到机械臂 {ip}:{port}")
        
        print(f"成功连接到机械臂: {ip}:{port} (handle_id: {self.handle.id})")
        
        # 获取机械臂信息
        try:
            res, info = self.robot.rm_get_robot_info()
            if res == 0:
                self.arm_model = info.get("arm_model", "Unknown")
                self.arm_dof = info.get("arm_dof", 6)
                print(f"机械臂型号: {self.arm_model}, 自由度: {self.arm_dof}")
            else:
                print("警告: 无法获取机械臂信息")
                self.arm_model = "Unknown"
                self.arm_dof = 6
        except Exception as e:
            print(f"警告: 获取机械臂信息时出错: {e}")
            self.arm_model = "Unknown"
            self.arm_dof = 6
    
    def get_current_pose(self):
        """
        获取当前末端位姿（在基坐标系中）
        
        Returns:
            list: [x, y, z, rx, ry, rz] 位置和欧拉角（弧度）
                  如果获取失败，返回None
        """
        try:
            res, state = self.robot.rm_get_current_arm_state()
            if res == 0:
                pose = state.get("pose", None)
                if pose is not None:
                    # API返回的pose格式: [x, y, z, rx, ry, rz]
                    # 根据API文档，位置单位是米，欧拉角单位是弧度（rad）
                    # 所以不需要转换，直接返回
                    pose_list = list(pose) if not isinstance(pose, list) else pose
                    if len(pose_list) == 6:
                        return pose_list
                    else:
                        print(f"警告: pose格式不正确，期望6个元素，实际{len(pose_list)}个")
                        return None
            else:
                print(f"获取机械臂状态失败，错误代码: {res}")
            return None
        except Exception as e:
            print(f"获取机械臂位姿时出错: {e}")
            return None
    
    def get_current_joint(self):
        """
        获取当前关节角度
        
        Returns:
            list: 关节角度列表（弧度），如果获取失败返回None
        """
        try:
            res, state = self.robot.rm_get_current_arm_state()
            if res == 0:
                joint = state.get("joint", None)
                if joint is not None:
                    # 根据API文档，joint单位是度（°），需要转换为弧度
                    joint_list = list(joint) if not isinstance(joint, list) else joint
                    joint_rad = [np.radians(angle) for angle in joint_list]
                    return joint_rad
            else:
                print(f"获取机械臂状态失败，错误代码: {res}")
            return None
        except Exception as e:
            print(f"获取关节角度时出错: {e}")
            return None
    
    def is_connected(self):
        """
        检查机械臂是否已连接
        
        Returns:
            bool: 连接状态
        """
        return self.handle.id != -1
    
    def disconnect(self):
        """
        断开与机械臂的连接
        """
        if self.handle.id != -1:
            result = self.robot.rm_delete_robot_arm()
            if result == 0:
                print("已断开与机械臂的连接")
            else:
                print(f"断开连接时出错，错误代码: {result}")
    
    def __enter__(self):
        """上下文管理器入口"""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口"""
        self.disconnect()
    
    def __del__(self):
        """析构函数"""
        try:
            self.disconnect()
        except:
            pass

