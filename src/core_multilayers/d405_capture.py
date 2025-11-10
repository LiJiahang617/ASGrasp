import numpy as np
import cv2
import pyrealsense2 as rs

class D405Capture:
    """
    D405相机数据采集类
    使用pyrealsense2库连接D405相机并获取RGB、IR1、IR2图像
    """
    def __init__(self, width=640, height=480, fps=30):
        """
        初始化D405相机
        
        Args:
            width (int): 图像宽度，默认640
            height (int): 图像高度，默认480
            fps (int): 帧率，默认30
        """
        self.width = width
        self.height = height
        self.fps = fps
        
        # 创建pipeline和config
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        
        # 配置流
        self.config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        self.config.enable_stream(rs.stream.infrared, 1, width, height, rs.format.y8, fps)  # IR1
        self.config.enable_stream(rs.stream.infrared, 2, width, height, rs.format.y8, fps)  # IR2
        
        # 启动pipeline
        try:
            self.profile = self.pipeline.start(self.config)
            print(f"D405相机连接成功: {width}x{height} @ {fps}fps")
        except Exception as e:
            raise RuntimeError(f"无法连接D405相机: {e}")
        
        # 获取内参（用于后续使用）
        color_profile = rs.video_stream_profile(self.profile.get_stream(rs.stream.color))
        color_intrinsics = color_profile.get_intrinsics()
        
        ir1_profile = rs.video_stream_profile(self.profile.get_stream(rs.stream.infrared, 1))
        ir1_intrinsics = ir1_profile.get_intrinsics()
        
        self.color_intrinsics = {
            'fx': color_intrinsics.fx,
            'fy': color_intrinsics.fy,
            'cx': color_intrinsics.ppx,
            'cy': color_intrinsics.ppy
        }
        
        self.ir1_intrinsics = {
            'fx': ir1_intrinsics.fx,
            'fy': ir1_intrinsics.fy,
            'cx': ir1_intrinsics.ppx,
            'cy': ir1_intrinsics.ppy
        }
        
        print(f"RGB内参: fx={self.color_intrinsics['fx']:.2f}, fy={self.color_intrinsics['fy']:.2f}, "
              f"cx={self.color_intrinsics['cx']:.2f}, cy={self.color_intrinsics['cy']:.2f}")
        print(f"IR1内参: fx={self.ir1_intrinsics['fx']:.2f}, fy={self.ir1_intrinsics['fy']:.2f}, "
              f"cx={self.ir1_intrinsics['cx']:.2f}, cy={self.ir1_intrinsics['cy']:.2f}")
    
    def get_frames(self):
        """
        获取一帧图像（RGB、IR1、IR2）
        
        Returns:
            tuple: (rgb_image, ir1_image, ir2_image) 都是numpy数组
                   rgb_image: (H, W, 3) BGR格式
                   ir1_image: (H, W) 灰度图
                   ir2_image: (H, W) 灰度图
        """
        frames = self.pipeline.wait_for_frames()
        
        # 获取RGB图像
        color_frame = frames.get_color_frame()
        if not color_frame:
            return None, None, None
        
        # 获取IR1图像
        ir1_frame = frames.get_infrared_frame(1)
        if not ir1_frame:
            return None, None, None
        
        # 获取IR2图像
        ir2_frame = frames.get_infrared_frame(2)
        if not ir2_frame:
            return None, None, None
        
        # 转换为numpy数组
        rgb_image = np.asanyarray(color_frame.get_data())
        ir1_image = np.asanyarray(ir1_frame.get_data())
        ir2_image = np.asanyarray(ir2_frame.get_data())
        
        return rgb_image, ir1_image, ir2_image
    
    def get_frames_rgb(self):
        """
        获取RGB图像（转换为RGB格式，用于推理）
        
        Returns:
            numpy.ndarray: (H, W, 3) RGB格式的图像
        """
        rgb_bgr, _, _ = self.get_frames()
        if rgb_bgr is None:
            return None
        # BGR转RGB
        rgb_image = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
        return rgb_image
    
    def stop(self):
        """
        停止相机采集
        """
        self.pipeline.stop()
        print("D405相机已停止")
    
    def __enter__(self):
        """上下文管理器入口"""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口"""
        self.stop()

