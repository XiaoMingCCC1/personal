#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
瞳孔大小特征提取器
用于批量处理眼动数据文件，提取瞳孔大小特征

作者: AI Assistant
创建时间: 2025-01-14
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime
import logging
from pathlib import Path
import glob
import warnings

warnings.filterwarnings('ignore')

class PupilSizeExtractor:
    """瞳孔大小特征提取器"""
    
    def __init__(self, input_dir, output_dir, sampling_rate=120, window_length=2.0, overlap_ratio=0.5):
        """
        初始化瞳孔大小特征提取器
        
        参数:
        input_dir: 输入数据目录
        output_dir: 输出数据目录
        sampling_rate: 采样率 (Hz)
        window_length: 窗口长度 (秒)
        overlap_ratio: 窗口重叠率 (0-1)
        """
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.sampling_rate = sampling_rate
        self.window_length = window_length
        self.overlap_ratio = overlap_ratio
        
        # 计算窗口参数
        self.window_samples = int(window_length * sampling_rate)
        self.step_samples = int(self.window_samples * (1 - overlap_ratio))
        
        # 创建输出目录
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 设置日志
        self.setup_logging()
        
    def setup_logging(self):
        """设置日志记录"""
        log_file = self.output_dir / f"pupil_extraction_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file, encoding='utf-8'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
        
    def load_eyetracking_data(self, file_path):
        """
        加载眼动数据文件
        
        参数:
        file_path: 眼动数据文件路径
        
        返回:
        DataFrame: 眼动数据
        """
        try:
            # 读取文件，跳过注释行
            with open(file_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            # 找到数据开始行
            data_start = 0
            for i, line in enumerate(lines):
                if line.startswith('Time\t'):
                    data_start = i
                    break
            
            # 读取数据
            df = pd.read_csv(file_path, sep='\t', skiprows=data_start, encoding='utf-8')
            
            # 清理列名
            df.columns = df.columns.str.strip()
            
            self.logger.info(f"成功加载文件: {file_path}, 数据行数: {len(df)}")
            return df
            
        except Exception as e:
            self.logger.error(f"加载文件失败 {file_path}: {str(e)}")
            return None
    
    def extract_pupil_features(self, df):
        """
        提取瞳孔大小特征 - 简化版本，只输出时间和瞳孔大小估计值
        
        参数:
        df: 眼动数据DataFrame
        
        返回:
        list: 时间和瞳孔大小数据列表
        """
        pupil_data = []
        
        # 获取瞳孔直径数据
        left_pupil_x = df['L Dia X [px]'].values
        left_pupil_y = df['L Dia Y [px]'].values
        right_pupil_x = df['R Dia X [px]'].values
        right_pupil_y = df['R Dia Y [px]'].values
        
        # 计算平均瞳孔直径
        left_pupil_diameter = (left_pupil_x + left_pupil_y) / 2
        right_pupil_diameter = (right_pupil_x + right_pupil_y) / 2
        
        # 处理无效数据 (0值)
        left_pupil_diameter = np.where(left_pupil_diameter == 0, np.nan, left_pupil_diameter)
        right_pupil_diameter = np.where(right_pupil_diameter == 0, np.nan, right_pupil_diameter)
        
        # 滑动窗口提取特征
        total_samples = len(df)
        
        for start_idx in range(0, total_samples - self.window_samples + 1, self.step_samples):
            end_idx = start_idx + self.window_samples
            
            # 提取窗口数据
            window_left_diameter = left_pupil_diameter[start_idx:end_idx]
            window_right_diameter = right_pupil_diameter[start_idx:end_idx]
            
            # 计算窗口中心时间点
            center_idx = start_idx + self.window_samples // 2
            center_time = df.iloc[center_idx]['Time']
            
            # 计算双眼平均瞳孔大小
            left_mean = np.nanmean(window_left_diameter)
            right_mean = np.nanmean(window_right_diameter)
            
            # 如果两眼都有数据，取平均值；否则取有效眼的数据
            if not np.isnan(left_mean) and not np.isnan(right_mean):
                pupil_size = (left_mean + right_mean) / 2
            elif not np.isnan(left_mean):
                pupil_size = left_mean
            elif not np.isnan(right_mean):
                pupil_size = right_mean
            else:
                pupil_size = np.nan
            
            # 计算相对时间（从数据开始的秒数）
            start_time = df.iloc[0]['Time']
            relative_time = (center_time - start_time) / 1000000  # 转换为秒
            
            pupil_data.append({
                'time_seconds': relative_time,
                'pupil_size': pupil_size
            })
        
        return pupil_data
    
    def save_features(self, pupil_data, subject_id, video_id, original_duration):
        """
        保存瞳孔大小数据到文件 - 简洁格式
        
        参数:
        pupil_data: 瞳孔大小数据列表
        subject_id: 被试ID
        video_id: 视频ID
        original_duration: 原始数据时长
        """
        if not pupil_data:
            self.logger.warning(f"没有提取到瞳孔数据: {subject_id}_{video_id}")
            return
        
        # 生成文件名
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"pupil_size_data_{subject_id}_{video_id}_SMP_{original_duration:.0f}s_{timestamp}.log"
        output_path = self.output_dir / filename
        
        # 写入文件 - 简洁格式
        with open(output_path, 'w', encoding='utf-8') as f:
            # 写入文件头信息
            f.write("# 眼动数据STFT处理后的瞳孔大小数据\n")
            f.write(f"# 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"# 采样率: {self.sampling_rate} Hz\n")
            f.write(f"# STFT窗口: {self.window_length} 秒\n")
            f.write(f"# 重叠率: {self.overlap_ratio * 100}%\n")
            f.write("# winaverage: 0\n")
            f.write("# =====================================\n")
            f.write("\n")
            f.write("# 时间(秒)\t瞳孔大小估计值\n")
            
            # 写入数据
            for data_point in pupil_data:
                time_sec = data_point['time_seconds']
                pupil_size = data_point['pupil_size']
                
                if not np.isnan(pupil_size):
                    f.write(f"{time_sec:.4f}\t{pupil_size:.6f}\n")
                else:
                    f.write(f"{time_sec:.4f}\tNaN\n")
        
        self.logger.info(f"瞳孔数据已保存: {output_path}")
        self.logger.info(f"提取的数据点数: {len(pupil_data)}")
        
    def process_single_file(self, file_path):
        """
        处理单个眼动文件
        
        参数:
        file_path: 文件路径
        """
        try:
            # 解析文件名获取信息
            file_name = Path(file_path).stem
            parts = file_name.split('_')
            
            if len(parts) >= 2:
                subject_id = parts[0]
                video_part = parts[1]
                video_id = video_part.capitalize()  # video1 -> Video1
            else:
                self.logger.error(f"无法解析文件名: {file_name}")
                return
            
            # 加载数据
            df = self.load_eyetracking_data(file_path)
            if df is None:
                return
            
            # 计算原始数据时长
            if len(df) > 0:
                start_time = df.iloc[0]['Time']
                end_time = df.iloc[-1]['Time']
                duration_seconds = (end_time - start_time) / 1000000
            else:
                duration_seconds = 0
            
            # 提取瞳孔数据
            pupil_data = self.extract_pupil_features(df)
            
            # 保存瞳孔数据
            self.save_features(pupil_data, subject_id, video_id, duration_seconds)
            
        except Exception as e:
            self.logger.error(f"处理文件失败 {file_path}: {str(e)}")
    
    def process_all_files(self):
        """处理所有眼动文件"""
        self.logger.info("开始批量处理眼动数据文件...")
        self.logger.info(f"输入目录: {self.input_dir}")
        self.logger.info(f"输出目录: {self.output_dir}")
        self.logger.info(f"采样率: {self.sampling_rate} Hz")
        self.logger.info(f"窗口长度: {self.window_length} 秒")
        self.logger.info(f"窗口重叠率: {self.overlap_ratio * 100}%")
        
        # 查找所有眼动文件
        pattern = str(self.input_dir / "*.txt")
        eyetracking_files = glob.glob(pattern)
        
        if not eyetracking_files:
            self.logger.error(f"在目录 {self.input_dir} 中未找到眼动文件")
            return
        
        self.logger.info(f"找到 {len(eyetracking_files)} 个眼动文件")
        
        # 处理每个文件
        processed_count = 0
        for file_path in eyetracking_files:
            self.logger.info(f"正在处理: {file_path}")
            self.process_single_file(file_path)
            processed_count += 1
            
        self.logger.info(f"批量处理完成! 共处理 {processed_count} 个文件")

def main():
    """主函数"""
    # 设置路径
    input_directory = r"F:\eye_eeg\jiequ\jingxitai_yandong"
    output_directory = r"F:\eye_eeg\jiequ\jingxitai_yandong"
    
    # 设置参数
    sampling_rate = 120  # Hz
    window_length = 2.0  # 秒
    overlap_ratio = 0.5  # 50%重叠
    
    # 创建提取器并运行
    extractor = PupilSizeExtractor(
        input_dir=input_directory,
        output_dir=output_directory,
        sampling_rate=sampling_rate,
        window_length=window_length,
        overlap_ratio=overlap_ratio
    )
    
    # 开始处理
    extractor.process_all_files()

if __name__ == "__main__":
    main()
