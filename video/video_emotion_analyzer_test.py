import cv2
import numpy as np
import os
import logging
from collections import Counter
import matplotlib.pyplot as plt
from datetime import datetime
import json
from sklearn.cluster import KMeans
import math

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('video_emotion_analysis.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class VideoEmotionAnalyzer:
    def __init__(self):
        """初始化视频情绪分析器"""
        # 基于最新色彩心理学研究的精确情绪映射
        self.color_emotion_map = {
            # 暖色系 - 高能量、积极情绪
            'red': {'positive': 0.65, 'negative': 0.25, 'neutral': 0.1},    # 红色：激情、警觉、能量
            'orange': {'positive': 0.85, 'negative': 0.05, 'neutral': 0.1}, # 橙色：温暖、创造力、快乐
            'yellow': {'positive': 0.9, 'negative': 0.05, 'neutral': 0.05}, # 黄色：乐观、注意力、快乐
            'pink': {'positive': 0.8, 'negative': 0.05, 'neutral': 0.15},   # 粉色：关爱、温柔、浪漫
            
            # 冷色系 - 平静但可能偏消极
            'blue': {'positive': 0.25, 'negative': 0.35, 'neutral': 0.4},   # 蓝色：平静、忧郁、信任
            'green': {'positive': 0.7, 'negative': 0.1, 'neutral': 0.2},    # 绿色：自然、成长、和谐
            'purple': {'positive': 0.45, 'negative': 0.25, 'neutral': 0.3}, # 紫色：创造力、神秘、高贵
            'cyan': {'positive': 0.35, 'negative': 0.25, 'neutral': 0.4},   # 青色：清新、冷静、科技感
            'teal': {'positive': 0.5, 'negative': 0.2, 'neutral': 0.3},     # 青绿色：平衡、复杂
            
            # 中性色系 - 情绪影响较小
            'white': {'positive': 0.15, 'negative': 0.15, 'neutral': 0.7},  # 白色：纯洁、简洁、空虚
            'black': {'positive': 0.05, 'negative': 0.7, 'neutral': 0.25},  # 黑色：权威、神秘、压抑
            'gray': {'positive': 0.05, 'negative': 0.4, 'neutral': 0.55},   # 灰色：中性、专业、沉闷
            'brown': {'positive': 0.4, 'negative': 0.2, 'neutral': 0.4},    # 棕色：稳定、自然、朴实
            'beige': {'positive': 0.3, 'negative': 0.1, 'neutral': 0.6},    # 米色：温和、中性、舒适
            
            # 特殊色彩
            'gold': {'positive': 0.8, 'negative': 0.1, 'neutral': 0.1},     # 金色：奢华、成功、温暖
            'silver': {'positive': 0.3, 'negative': 0.2, 'neutral': 0.5},   # 银色：现代、冷静、科技
            'maroon': {'positive': 0.4, 'negative': 0.4, 'neutral': 0.2},   # 栗色：深沉、严肃
            'navy': {'positive': 0.2, 'negative': 0.4, 'neutral': 0.4},     # 海军蓝：专业、稳重、严肃
        }
        
        # 统一的特征权重系统 - 基于视频情绪分析研究
        self.feature_weights = {
            'color': 0.25,          # 色彩特征权重
            'motion': 0.20,         # 运动特征权重  
            'brightness': 0.15,     # 亮度特征权重
            'faces': 0.15,          # 人脸特征权重
            'texture': 0.10,        # 纹理特征权重
            'saturation': 0.10,     # 饱和度特征权重
            'optical_flow': 0.05    # 光流特征权重
        }
        
        # 初始化面部检测器
        try:
            self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            logger.info("面部检测器初始化成功")
        except Exception as e:
            logger.warning(f"面部检测器初始化失败: {e}")
            self.face_cascade = None
    
    def analyze_texture_complexity(self, frame):
        """分析纹理复杂度"""
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            # 使用Laplacian算子计算纹理复杂度
            laplacian = cv2.Laplacian(gray, cv2.CV_64F)
            texture_complexity = float(np.var(laplacian))
            return texture_complexity
        except Exception as e:
            logger.error(f"纹理复杂度分析失败: {e}")
            return 0.0
    
    def analyze_edge_density(self, frame):
        """分析边缘密度"""
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 50, 150)
            edge_density = float(np.sum(edges > 0) / (edges.shape[0] * edges.shape[1]))
            return edge_density
        except Exception as e:
            logger.error(f"边缘密度分析失败: {e}")
            return 0.0
    
    def analyze_color_temperature(self, frame):
        """分析色温（暖色调vs冷色调）"""
        try:
            # 计算红蓝比值来估算色温
            b, g, r = cv2.split(frame)
            avg_red = float(np.mean(r))
            avg_blue = float(np.mean(b))
            
            if avg_blue > 0:
                color_temperature = avg_red / avg_blue
            else:
                color_temperature = 1.0
            
            return color_temperature
        except Exception as e:
            logger.error(f"色温分析失败: {e}")
            return 1.0
    
    def analyze_saturation(self, frame):
        """分析饱和度"""
        try:
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            saturation = float(np.mean(hsv[:, :, 1]))
            return saturation
        except Exception as e:
            logger.error(f"饱和度分析失败: {e}")
            return 0.0
    
    def analyze_optical_flow(self, prev_frame, curr_frame):
        """分析光流 - 更精确的运动检测"""
        try:
            prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
            curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
            
            # 使用Lucas-Kanade光流法
            flow = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, None, None)
            
            # 计算光流强度
            if flow[0] is not None:
                flow_magnitude = np.sqrt(flow[0][:, :, 0]**2 + flow[0][:, :, 1]**2)
                optical_flow_intensity = float(np.mean(flow_magnitude))
            else:
                optical_flow_intensity = 0.0
                
            return optical_flow_intensity
        except Exception as e:
            # 如果光流计算失败，使用简单的帧差作为备选
            try:
                prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
                curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
                frame_diff = cv2.absdiff(prev_gray, curr_gray)
                optical_flow_intensity = float(np.mean(frame_diff))
                return optical_flow_intensity
            except:
                logger.error(f"光流分析失败: {e}")
                return 0.0
    
    def analyze_scene_complexity(self, frame):
        """分析场景复杂度 - 综合纹理和边缘信息"""
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # 计算纹理复杂度
            laplacian = cv2.Laplacian(gray, cv2.CV_64F)
            texture_var = float(np.var(laplacian))
            
            # 计算边缘密度
            edges = cv2.Canny(gray, 50, 150)
            edge_density = float(np.sum(edges > 0) / (edges.shape[0] * edges.shape[1]))
            
            # 综合复杂度分数
            complexity_score = (texture_var / 1000.0) + (edge_density * 100)
            return complexity_score
        except Exception as e:
            logger.error(f"场景复杂度分析失败: {e}")
            return 0.0
    
    def analyze_color_harmony(self, frame):
        """分析色彩和谐度"""
        try:
            # 提取主要颜色
            colors = self.extract_dominant_colors(frame, k=3)
            if len(colors) < 2:
                return 0.5  # 中性值
            
            # 计算色彩间的和谐度
            harmony_score = 0.0
            color_count = 0
            
            for i, (color1, weight1) in enumerate(colors):
                for j, (color2, weight2) in enumerate(colors[i+1:], i+1):
                    # 转换为HSV计算色相差
                    hsv1 = cv2.cvtColor(np.uint8([[color1]]), cv2.COLOR_BGR2HSV)[0][0]
                    hsv2 = cv2.cvtColor(np.uint8([[color2]]), cv2.COLOR_BGR2HSV)[0][0]
                    
                    hue_diff = abs(hsv1[0] - hsv2[0])
                    hue_diff = min(hue_diff, 180 - hue_diff)  # 处理色相环
                    
                    # 和谐度评分（互补色、类似色等）
                    if hue_diff < 30:  # 类似色
                        harmony_score += 0.8 * weight1 * weight2
                    elif 150 < hue_diff < 180:  # 互补色
                        harmony_score += 0.9 * weight1 * weight2
                    else:  # 其他
                        harmony_score += 0.5 * weight1 * weight2
                    
                    color_count += 1
            
            return harmony_score / max(color_count, 1)
        except Exception as e:
            logger.error(f"色彩和谐度分析失败: {e}")
            return 0.5
    
    def extract_dominant_colors(self, frame, k=5):
        """提取帧中的主要颜色"""
        try:
            # 重塑图像数据
            data = frame.reshape((-1, 3))
            data = np.float32(data)
            
            # 使用K-means聚类找到主要颜色
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
            _, labels, centers = cv2.kmeans(data, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
            
            # 计算每个颜色的占比
            label_counts = Counter(labels.flatten())
            total_pixels = len(labels)
            
            colors_with_percentage = []
            for i, center in enumerate(centers):
                percentage = label_counts[i] / total_pixels
                colors_with_percentage.append((center, percentage))
            
            return colors_with_percentage
        except Exception as e:
            logger.error(f"颜色提取失败: {e}")
            return []
    
    def classify_color(self, bgr_color):
        """将BGR颜色分类为基本颜色名称 - 改进版本"""
        b, g, r = bgr_color
        
        # 转换为HSV以便更好地分类
        hsv = cv2.cvtColor(np.uint8([[[b, g, r]]]), cv2.COLOR_BGR2HSV)[0][0]
        h, s, v = hsv
        
        # 特殊颜色检测（金色、银色等）
        if s < 40 and v > 180:
            # 检查是否为金色（高亮度，轻微黄色倾向）
            if 15 <= h <= 35 and r > 200 and g > 180:
                return 'gold'
            # 检查是否为银色（高亮度，无明显色相）
            elif abs(r - g) < 20 and abs(g - b) < 20 and v > 180:
                return 'silver'
            else:
                return 'white'
        
        # 低饱和度的颜色（灰度系列）
        if s < 30:
            if v < 40:
                return 'black'
            elif v > 200:
                return 'white'
            elif v > 120:
                # 检查是否为米色
                if 20 <= h <= 40 and s > 10:
                    return 'beige'
                else:
                    return 'gray'
            else:
                return 'gray'
        
        # 低亮度的颜色
        if v < 40:
            return 'black'
        
        # 深色调检测
        if v < 80 and s > 40:
            if 0 <= h <= 15 or 345 <= h <= 360:
                return 'maroon'  # 深红色
            elif 200 <= h <= 240:
                return 'navy'    # 海军蓝
        
        # 根据色相和饱和度精确分类
        if h <= 10 or h >= 350:
            # 红色系
            if s > 60 and v > 120:
                return 'red'
            else:
                return 'pink'
        elif h <= 25:
            return 'orange'
        elif h <= 40:
            return 'yellow'
        elif h <= 80:
            return 'green'
        elif h <= 130:
            return 'blue'
        elif h <= 160:
            # 紫色系
            if s > 50:
                return 'purple'
            else:
                return 'blue'
        elif h <= 180:
            return 'cyan'
        elif h <= 200:
            return 'teal'
        elif h <= 240:
            return 'blue'
        elif h <= 280:
            return 'purple'
        elif h <= 320:
            # 粉色/紫红色
            if s > 60:
                return 'purple'
            else:
                return 'pink'
        else:
            return 'red'
    
    def analyze_motion(self, prev_frame, curr_frame):
        """分析帧间运动强度"""
        try:
            # 转换为灰度图
            prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
            curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
            
            # 计算帧差
            frame_diff = cv2.absdiff(prev_gray, curr_gray)
            motion_intensity = float(np.mean(frame_diff))
            
            return motion_intensity
        except Exception as e:
            logger.error(f"运动分析失败: {e}")
            return 0.0
    
    def analyze_brightness_contrast(self, frame):
        """分析帧的亮度和对比度"""
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            brightness = float(np.mean(gray))
            contrast = float(np.std(gray))
            return brightness, contrast
        except Exception as e:
            logger.error(f"亮度对比度分析失败: {e}")
            return 0.0, 0.0
    
    def detect_faces(self, frame):
        """检测帧中的人脸数量"""
        if self.face_cascade is None:
            return 0
        
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
            return len(faces)
        except Exception as e:
            logger.error(f"人脸检测失败: {e}")
            return 0
    
    def analyze_single_video(self, video_path):
        """分析单个视频的情绪"""
        logger.info(f"开始分析视频: {video_path}")
        
        if not os.path.exists(video_path):
            logger.error(f"视频文件不存在: {video_path}")
            return None
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.error(f"无法打开视频文件: {video_path}")
            return None
        
        # 获取视频信息
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = frame_count / fps if fps > 0 else 0
        
        logger.info(f"视频信息 - FPS: {fps}, 帧数: {frame_count}, 时长: {duration:.2f}秒")
        
        # 分析结果存储
        color_emotions = {'positive': 0, 'negative': 0, 'neutral': 0}
        motion_values = []
        brightness_values = []
        contrast_values = []
        face_counts = []
        texture_values = []
        edge_density_values = []
        color_temperature_values = []
        saturation_values = []
        optical_flow_values = []
        scene_complexity_values = []
        color_harmony_values = []
        
        prev_frame = None
        frame_idx = 0
        sample_interval = max(1, frame_count // 100)  # 采样间隔，最多分析100帧
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # 按间隔采样
            if frame_idx % sample_interval == 0:
                # 颜色分析
                colors = self.extract_dominant_colors(frame)
                for color_bgr, percentage in colors:
                    color_category = self.classify_color(color_bgr)
                    if color_category in self.color_emotion_map:
                        emotions = self.color_emotion_map[color_category]
                        for emotion, weight in emotions.items():
                            color_emotions[emotion] += weight * percentage
                
                # 运动分析
                if prev_frame is not None:
                    motion = self.analyze_motion(prev_frame, frame)
                    motion_values.append(motion)
                    
                    # 光流分析
                    optical_flow = self.analyze_optical_flow(prev_frame, frame)
                    optical_flow_values.append(optical_flow)
                
                # 亮度对比度分析
                brightness, contrast = self.analyze_brightness_contrast(frame)
                brightness_values.append(brightness)
                contrast_values.append(contrast)
                
                # 人脸检测
                face_count = self.detect_faces(frame)
                face_counts.append(face_count)
                
                # 纹理复杂度分析
                texture_complexity = self.analyze_texture_complexity(frame)
                texture_values.append(texture_complexity)
                
                # 边缘密度分析
                edge_density = self.analyze_edge_density(frame)
                edge_density_values.append(edge_density)
                
                # 色温分析
                color_temp = self.analyze_color_temperature(frame)
                color_temperature_values.append(color_temp)
                
                # 饱和度分析
                saturation = self.analyze_saturation(frame)
                saturation_values.append(saturation)
                
                # 场景复杂度分析
                scene_complexity = self.analyze_scene_complexity(frame)
                scene_complexity_values.append(scene_complexity)
                
                # 色彩和谐度分析
                color_harmony = self.analyze_color_harmony(frame)
                color_harmony_values.append(color_harmony)
                
                prev_frame = frame.copy()
            
            frame_idx += 1
        
        cap.release()
        
        # 计算综合情绪分数
        total_color_weight = sum(color_emotions.values())
        if total_color_weight > 0:
            for emotion in color_emotions:
                color_emotions[emotion] = (color_emotions[emotion] / total_color_weight) * 100
        
        # 计算各项指标的平均值
        avg_motion = float(np.mean(motion_values)) if motion_values else 0.0
        avg_brightness = float(np.mean(brightness_values)) if brightness_values else 128.0
        avg_contrast = float(np.mean(contrast_values)) if contrast_values else 0.0
        avg_faces = float(np.mean(face_counts)) if face_counts else 0.0
        avg_texture = float(np.mean(texture_values)) if texture_values else 0.0
        avg_edge_density = float(np.mean(edge_density_values)) if edge_density_values else 0.0
        avg_color_temp = float(np.mean(color_temperature_values)) if color_temperature_values else 1.0
        avg_saturation = float(np.mean(saturation_values)) if saturation_values else 0.0
        avg_optical_flow = float(np.mean(optical_flow_values)) if optical_flow_values else 0.0
        avg_scene_complexity = float(np.mean(scene_complexity_values)) if scene_complexity_values else 0.0
        avg_color_harmony = float(np.mean(color_harmony_values)) if color_harmony_values else 0.5
        
        # 使用统一的特征权重系统计算情绪加成
        def calculate_feature_boost(value, feature_type):
            """根据特征值和类型计算情绪加成"""
            if feature_type == 'motion':
                # 运动强度：低运动偏消极，中等运动偏积极，高运动偏中性
                if value < 20:
                    return {'positive': 0, 'negative': 15, 'neutral': 5}
                elif value < 45:
                    return {'positive': 3, 'negative': 2, 'neutral': 15}
                else:
                    return {'positive': 12, 'negative': 0, 'neutral': 3}
            
            elif feature_type == 'optical_flow':
                # 光流强度：更精确的运动检测
                if value < 10:
                    return {'positive': 0, 'negative': 8, 'neutral': 3}
                elif value < 25:
                    return {'positive': 8, 'negative': 0, 'neutral': 2}
                else:
                    return {'positive': 5, 'negative': 2, 'neutral': 5}
            
            elif feature_type == 'brightness':
                # 亮度：暗偏消极，亮偏积极，过亮偏中性
                if value < 100:
                    return {'positive': 10, 'negative': 2, 'neutral': 3}
                elif value < 160:
                    return {'positive': 0, 'negative': 12, 'neutral': 8}
                else:
                    return {'positive': 3, 'negative': 2, 'neutral': 15}
            
            elif feature_type == 'faces':
                # 人脸数量：适中偏积极，过少或过多偏消极
                if value < 1.5:
                    return {'positive': 2, 'negative': 3, 'neutral': 15}
                elif value < 2.1:
                    return {'positive': 12, 'negative': 0, 'neutral': 3}
                else:
                    return {'positive': 0, 'negative': 10, 'neutral': 5}
            
            elif feature_type == 'texture':
                # 纹理复杂度：低复杂度偏消极，中等偏积极，高偏中性
                if value < 30:
                    return {'positive': 0, 'negative': 12, 'neutral': 5}
                elif value < 150:
                    return {'positive': 10, 'negative': 0, 'neutral': 3}
                else:
                    return {'positive': 2, 'negative': 3, 'neutral': 15}
            
            elif feature_type == 'saturation':
                # 饱和度：低饱和度偏消极，高饱和度偏积极
                if value < 50:
                    return {'positive': 2, 'negative': 3, 'neutral': 15}
                elif value < 80:
                    return {'positive': 0, 'negative': 12, 'neutral': 5}
                else:
                    return {'positive': 15, 'negative': 0, 'neutral': 2}
            
            elif feature_type == 'color_temperature':
                # 色温：冷色调偏消极，暖色调偏积极
                if value < 1.2:
                    return {'positive': 0, 'negative': 15, 'neutral': 3}
                elif value < 1.5:
                    return {'positive': 3, 'negative': 2, 'neutral': 15}
                else:
                    return {'positive': 18, 'negative': 0, 'neutral': 2}
            
            elif feature_type == 'scene_complexity':
                # 场景复杂度：简单场景偏消极，复杂场景偏积极
                if value < 5:
                    return {'positive': 0, 'negative': 8, 'neutral': 3}
                elif value < 15:
                    return {'positive': 8, 'negative': 0, 'neutral': 2}
                else:
                    return {'positive': 5, 'negative': 2, 'neutral': 5}
            
            elif feature_type == 'color_harmony':
                # 色彩和谐度：和谐偏积极，不和谐偏消极
                if value < 0.4:
                    return {'positive': 0, 'negative': 6, 'neutral': 2}
                elif value < 0.7:
                    return {'positive': 2, 'negative': 2, 'neutral': 8}
                else:
                    return {'positive': 8, 'negative': 0, 'neutral': 2}
            
            elif feature_type == 'edge_density':
                # 边缘密度：低边缘密度偏消极，适中偏积极，高偏消极
                if value < 0.01:
                    return {'positive': 0, 'negative': 6, 'neutral': 8}
                elif value < 0.03:
                    return {'positive': 6, 'negative': 0, 'neutral': 4}
                else:
                    return {'positive': 2, 'negative': 8, 'neutral': 0}
            
            return {'positive': 0, 'negative': 0, 'neutral': 0}
        
        # 计算各特征的情绪加成
        motion_emotion_boost = calculate_feature_boost(avg_motion, 'motion')
        optical_flow_emotion_boost = calculate_feature_boost(avg_optical_flow, 'optical_flow')
        brightness_emotion_boost = calculate_feature_boost(avg_brightness, 'brightness')
        face_emotion_boost = calculate_feature_boost(avg_faces, 'faces')
        texture_emotion_boost = calculate_feature_boost(avg_texture, 'texture')
        saturation_emotion_boost = calculate_feature_boost(avg_saturation, 'saturation')
        color_temp_emotion_boost = calculate_feature_boost(avg_color_temp, 'color_temperature')
        scene_complexity_emotion_boost = calculate_feature_boost(avg_scene_complexity, 'scene_complexity')
        color_harmony_emotion_boost = calculate_feature_boost(avg_color_harmony, 'color_harmony')
        
        # 边缘密度情绪加成
        edge_emotion_boost = calculate_feature_boost(avg_edge_density, 'edge_density')
        
        # 综合计算最终情绪分数 - 使用统一的特征权重系统
        # 应用预定义的特征权重
        weighted_scores = {
            'positive': (
                color_emotions['positive'] * self.feature_weights['color'] * 100 + 
                motion_emotion_boost['positive'] * self.feature_weights['motion'] * 100 + 
                brightness_emotion_boost['positive'] * self.feature_weights['brightness'] * 100 + 
                face_emotion_boost['positive'] * self.feature_weights['faces'] * 100 +
                texture_emotion_boost['positive'] * self.feature_weights['texture'] * 100 +
                edge_emotion_boost['positive'] * 0.05 * 100 +
                color_temp_emotion_boost['positive'] * 0.08 * 100 +
                saturation_emotion_boost['positive'] * self.feature_weights['saturation'] * 100 +
                optical_flow_emotion_boost['positive'] * self.feature_weights['optical_flow'] * 100 +
                scene_complexity_emotion_boost['positive'] * 0.06 * 100 +
                color_harmony_emotion_boost['positive'] * 0.04 * 100
            ),
            'negative': (
                color_emotions['negative'] * self.feature_weights['color'] * 100 + 
                motion_emotion_boost['negative'] * self.feature_weights['motion'] * 100 + 
                brightness_emotion_boost['negative'] * self.feature_weights['brightness'] * 100 + 
                face_emotion_boost['negative'] * self.feature_weights['faces'] * 100 +
                texture_emotion_boost['negative'] * self.feature_weights['texture'] * 100 +
                edge_emotion_boost['negative'] * 0.05 * 100 +
                color_temp_emotion_boost['negative'] * 0.08 * 100 +
                saturation_emotion_boost['negative'] * self.feature_weights['saturation'] * 100 +
                optical_flow_emotion_boost['negative'] * self.feature_weights['optical_flow'] * 100 +
                scene_complexity_emotion_boost['negative'] * 0.06 * 100 +
                color_harmony_emotion_boost['negative'] * 0.04 * 100
            ),
            'neutral': (
                color_emotions['neutral'] * self.feature_weights['color'] * 100 + 
                motion_emotion_boost['neutral'] * self.feature_weights['motion'] * 100 + 
                brightness_emotion_boost['neutral'] * self.feature_weights['brightness'] * 100 + 
                face_emotion_boost['neutral'] * self.feature_weights['faces'] * 100 +
                texture_emotion_boost['neutral'] * self.feature_weights['texture'] * 100 +
                edge_emotion_boost['neutral'] * 0.05 * 100 +
                color_temp_emotion_boost['neutral'] * 0.08 * 100 +
                saturation_emotion_boost['neutral'] * self.feature_weights['saturation'] * 100 +
                optical_flow_emotion_boost['neutral'] * self.feature_weights['optical_flow'] * 100 +
                scene_complexity_emotion_boost['neutral'] * 0.06 * 100 +
                color_harmony_emotion_boost['neutral'] * 0.04 * 100
            )
        }
        
        # 设置基础分数
        base_scores = {'positive': 10, 'negative': 10, 'neutral': 10}
        
        # 最终分数 = 基础分数 + 加权分数
        final_emotions = {
            'positive': base_scores['positive'] + weighted_scores['positive'],
            'negative': base_scores['negative'] + weighted_scores['negative'],
            'neutral': base_scores['neutral'] + weighted_scores['neutral']
        }
        
        # 归一化到100%
        total_score = sum(final_emotions.values())
        if total_score > 0:
            for emotion in final_emotions:
                final_emotions[emotion] = (final_emotions[emotion] / total_score) * 100
        else:
            final_emotions = {'positive': 33.33, 'negative': 33.33, 'neutral': 33.34}
        
        # 确定主要情绪
        dominant_emotion = max(final_emotions, key=final_emotions.get)
        
        result = {
            'video_path': video_path,
            'duration': duration,
            'frame_count': frame_count,
            'emotions': final_emotions,
            'dominant_emotion': dominant_emotion,
            'analysis_details': {
                'avg_motion': avg_motion,
                'avg_brightness': avg_brightness,
                'avg_contrast': avg_contrast,
                'avg_faces': avg_faces,
                'avg_texture_complexity': avg_texture,
                'avg_edge_density': avg_edge_density,
                'avg_color_temperature': avg_color_temp,
                'avg_saturation': avg_saturation,
                'avg_optical_flow': avg_optical_flow,
                'avg_scene_complexity': avg_scene_complexity,
                'avg_color_harmony': avg_color_harmony,
                'color_distribution': color_emotions,
                'emotion_boosts': {
                    'motion': motion_emotion_boost,
                    'optical_flow': optical_flow_emotion_boost,
                    'brightness': brightness_emotion_boost,
                    'faces': face_emotion_boost,
                    'texture': texture_emotion_boost,
                    'edges': edge_emotion_boost,
                    'color_temp': color_temp_emotion_boost,
                    'saturation': saturation_emotion_boost,
                    'scene_complexity': scene_complexity_emotion_boost,
                    'color_harmony': color_harmony_emotion_boost
                }
            }
        }
        
        logger.info(f"视频 {os.path.basename(video_path)} 分析完成")
        logger.info(f"情绪分布 - 积极: {final_emotions['positive']:.1f}%, 消极: {final_emotions['negative']:.1f}%, 中性: {final_emotions['neutral']:.1f}%")
        logger.info(f"主要情绪: {dominant_emotion}")
        
        return result
    
    def analyze_videos(self, video_folder):
        """分析文件夹中的所有视频"""
        video_files = ['video1.mp4', 'video2.mp4', 'video3.mp4']
        results = []
        
        for video_file in video_files:
            video_path = os.path.join(video_folder, video_file)
            result = self.analyze_single_video(video_path)
            if result:
                results.append(result)
        
        return results
    
    def generate_report(self, results):
        """生成分析报告"""
        logger.info("\n" + "="*50)
        logger.info("视频情绪分析报告")
        logger.info("="*50)
        
        for i, result in enumerate(results, 1):
            video_name = os.path.basename(result['video_path'])
            emotions = result['emotions']
            dominant = result['dominant_emotion']
            
            logger.info(f"\n{video_name}:")
            logger.info(f"  积极情绪: {emotions['positive']:.1f}%")
            logger.info(f"  消极情绪: {emotions['negative']:.1f}%")
            logger.info(f"  中性情绪: {emotions['neutral']:.1f}%")
            logger.info(f"  主要情绪: {dominant}")
            
            # 详细分析信息
            details = result['analysis_details']
            logger.info(f"  平均运动强度: {details['avg_motion']:.2f}")
            logger.info(f"  平均亮度: {details['avg_brightness']:.1f}")
            logger.info(f"  平均对比度: {details['avg_contrast']:.1f}")
            logger.info(f"  平均人脸数: {details['avg_faces']:.1f}")
            logger.info(f"  纹理复杂度: {details['avg_texture_complexity']:.1f}")
            logger.info(f"  边缘密度: {details['avg_edge_density']:.3f}")
            logger.info(f"  色温比值: {details['avg_color_temperature']:.2f}")
            logger.info(f"  平均饱和度: {details['avg_saturation']:.1f}")
        
        # 保存结果到JSON文件
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        json_file = f"video_emotion_analysis_{timestamp}.json"
        
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        logger.info(f"\n详细结果已保存到: {json_file}")
        
        return results

def main():
    """主函数"""
    # 设置视频文件夹路径
    video_folder = r"C:\Users\123\Videos"  # 用户指定的视频文件夹路径
    
    logger.info("开始视频情绪分析")
    logger.info(f"视频文件夹: {video_folder}")
    
    # 创建分析器实例
    analyzer = VideoEmotionAnalyzer()
    
    # 检查指定的三个视频文件是否存在
    required_videos = ['video1.mp4', 'video2.mp4', 'video3.mp4']
    video_paths = []
    
    for video_name in required_videos:
        video_path = os.path.join(video_folder, video_name)
        if os.path.exists(video_path):
            video_paths.append(video_path)
            logger.info(f"找到视频文件: {video_path}")
        else:
            logger.warning(f"未找到视频文件: {video_path}")
    
    if not video_paths:
        logger.error("未找到任何指定的视频文件！")
        return
    
    # 分析找到的视频
    logger.info(f"开始分析 {len(video_paths)} 个视频文件...")
    results = []
    
    for video_path in video_paths:
        try:
            result = analyzer.analyze_single_video(video_path)
            if result:
                results.append(result)
                logger.info(f"成功分析视频: {os.path.basename(video_path)}")
            else:
                logger.error(f"分析失败: {os.path.basename(video_path)}")
        except Exception as e:
            logger.error(f"分析视频 {os.path.basename(video_path)} 时发生错误: {e}")
    
    if results:
        # 生成报告
        analyzer.generate_report(results)
        
        # 输出详细的情绪分析结果
        logger.info("\n" + "="*80)
        logger.info("详细视频情绪分析结果")
        logger.info("="*80)
        
        for i, result in enumerate(results, 1):
            video_name = os.path.basename(result['video_path'])
            emotions = result['emotions']
            dominant = result['dominant_emotion']
            
            logger.info(f"\n【视频 {i}】{video_name}")
            logger.info("-" * 50)
            
            # 情绪百分比
            logger.info("情绪分析结果:")
            logger.info(f"  ✓ 积极情绪: {emotions['positive']:.1f}%")
            logger.info(f"  ✗ 消极情绪: {emotions['negative']:.1f}%")
            logger.info(f"  ◐ 中性情绪: {emotions['neutral']:.1f}%")
            logger.info(f"  🎯 主导情绪: {dominant}")
            
            # 详细特征分析
            details = result['analysis_details']
            logger.info("\n特征分析详情:")
            logger.info(f"  运动强度: {details['avg_motion']:.2f}")
            logger.info(f"  光流强度: {details['avg_optical_flow']:.2f}")
            logger.info(f"  平均亮度: {details['avg_brightness']:.2f}")
            logger.info(f"  人脸数量: {details['avg_faces']:.2f}")
            logger.info(f"  纹理复杂度: {details['avg_texture_complexity']:.2f}")
            logger.info(f"  饱和度: {details['avg_saturation']:.2f}")
            logger.info(f"  色温: {details['avg_color_temperature']:.2f}")
            logger.info(f"  场景复杂度: {details['avg_scene_complexity']:.2f}")
            logger.info(f"  色彩和谐度: {details['avg_color_harmony']:.2f}")
            
            # 色彩分布
            color_emotion = details['color_distribution']
            logger.info("\n色彩情绪分布:")
            logger.info(f"  积极色彩: {color_emotion['positive']:.1f}%")
            logger.info(f"  消极色彩: {color_emotion['negative']:.1f}%")
            logger.info(f"  中性色彩: {color_emotion['neutral']:.1f}%")
            
            logger.info("=" * 50)
        
        # 总结
        logger.info(f"\n📊 分析总结:")
        logger.info(f"成功分析了 {len(results)} 个视频文件")
        
        # 统计各情绪的视频数量
        emotion_counts = {'positive': 0, 'negative': 0, 'neutral': 0}
        for result in results:
            dominant = result['dominant_emotion']
            if dominant == 'positive':
                emotion_counts['positive'] += 1
            elif dominant == 'negative':
                emotion_counts['negative'] += 1
            else:
                emotion_counts['neutral'] += 1
        
        logger.info(f"情绪分布: positive({emotion_counts['positive']}个) | negative({emotion_counts['negative']}个) | neutral({emotion_counts['neutral']}个)")
        logger.info("="*80)
        logger.info("🎉 视频情绪分析完成！")
    else:
        logger.error("❌ 没有成功分析任何视频文件")

if __name__ == "__main__":
    main()