#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Video3 自定义时间区间数据可视化脚本
专门绘制Video3在22s-41s时间区间的EEG和眼动数据图表
模仿用户提供的图片样式
"""

import re
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from scipy import stats
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d

# 设置中文字体，不使用ggplot样式以确保纯白背景
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'

class Video3CustomVisualizer:
    def __init__(self):
        """初始化Video3自定义数据可视化器"""
        # Video3的数据文件路径
        self.eeg_file = "f:/eye_eeg/logs/channel_parameters_A00053375_Video3_EEG_AvgRef_20251023_154552.log"
        self.pupil_file = "f:/eye_eeg/tongkong/pupil_size_data_A00053375_Video3_SMP_275s_20251026_220727.log"
        
        # 指定的时间区间
        self.start_time = 22.0
        self.end_time = 41.0
    
    def read_eeg_data(self, file_path, channel):
        """
        读取EEG数据文件中指定通道的offset和exponent参数
        
        Args:
            file_path (str): EEG数据文件路径
            channel (int): 通道号 (25 or 68)
            
        Returns:
            tuple: (time_points, offsets, exponents)
        """
        time_points = []
        offsets = []
        exponents = []
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # 查找指定通道的数据段
            channel_pattern = f"=== 通道 {channel} 参数提取开始 ===(.*?)=== 通道 {channel} 参数提取完成 ==="
            channel_match = re.search(channel_pattern, content, re.DOTALL)
            
            if not channel_match:
                print(f"未找到通道 {channel} 的数据")
                return time_points, offsets, exponents
            
            channel_data = channel_match.group(1)
            
            # 提取时间点数据
            time_pattern = r"时间点 (\d+):"
            offset_pattern = r"偏移\(offset\): ([\d.-]+)"
            exponent_pattern = r"指数\(exponent\): ([\d.-]+)"
            
            time_matches = re.findall(time_pattern, channel_data)
            offset_matches = re.findall(offset_pattern, channel_data)
            exponent_matches = re.findall(exponent_pattern, channel_data)
            
            # 确保数据长度一致
            min_length = min(len(time_matches), len(offset_matches), len(exponent_matches))
            
            for i in range(min_length):
                time_points.append(int(time_matches[i]))
                offsets.append(float(offset_matches[i]))
                exponents.append(float(exponent_matches[i]))
                
        except Exception as e:
            print(f"读取EEG文件 {file_path} 时出错: {e}")
        
        return time_points, offsets, exponents
    
    def read_pupil_data(self, file_path):
        """
        读取眼动数据文件中的瞳孔大小数据
        
        Args:
            file_path (str): 眼动数据文件路径
            
        Returns:
            tuple: (time_points, pupil_sizes)
        """
        time_points = []
        pupil_sizes = []
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            # 跳过注释行，读取数据
            for line in lines:
                line = line.strip()
                if line.startswith('#') or not line:
                    continue
                
                # 解析时间和瞳孔大小数据
                parts = line.split('\t')
                if len(parts) >= 2:
                    try:
                        time_val = float(parts[0].strip())
                        pupil_val = float(parts[1].strip())
                        time_points.append(time_val)
                        pupil_sizes.append(pupil_val)
                    except ValueError:
                        continue
                        
        except Exception as e:
            print(f"读取眼动文件 {file_path} 时出错: {e}")
        
        return time_points, pupil_sizes
        
    def smooth_data(self, data, sigma=1.0):
        """
        使用高斯滤波器平滑数据
        
        Args:
            data (np.array): 原始数据
            sigma (float): 高斯滤波器的标准差，值越大平滑效果越强
            
        Returns:
            np.array: 平滑后的数据
        """
        if len(data) < 3:
            return data
        
        # 使用高斯滤波器进行平滑处理
        smoothed = gaussian_filter1d(data, sigma=sigma)
        return smoothed
    
    def plot_video3_custom_timerange(self):
        """
        绘制Video3在指定时间区间(22s-41s)的图表
        模仿用户提供的图片样式
        """
        print(f"开始绘制Video3在{self.start_time}s-{self.end_time}s时间区间的图表...")
        
        # 读取EEG数据 - 使用通道25的数据
        time_25, offset_25, exponent_25 = self.read_eeg_data(self.eeg_file, 25)
        
        # 读取瞳孔数据
        pupil_time, pupil_sizes = self.read_pupil_data(self.pupil_file)
        
        if not time_25 or not pupil_time:
            print("无法读取Video3的数据")
            return
        
        # 筛选指定时间段的数据
        # EEG数据筛选
        eeg_mask = [(t >= self.start_time and t <= self.end_time) for t in time_25]
        filtered_time = [time_25[i] for i in range(len(time_25)) if eeg_mask[i]]
        filtered_offset = [offset_25[i] for i in range(len(offset_25)) if eeg_mask[i]]
        filtered_exponent = [exponent_25[i] for i in range(len(exponent_25)) if eeg_mask[i]]
        
        # 瞳孔数据筛选
        pupil_mask = [(t >= self.start_time and t <= self.end_time) for t in pupil_time]
        filtered_pupil_time = [pupil_time[i] for i in range(len(pupil_time)) if pupil_mask[i]]
        filtered_pupil_sizes = [pupil_sizes[i] for i in range(len(pupil_sizes)) if pupil_mask[i]]
        
        # 创建图表 - 模仿用户提供的图片样式
        fig, ax = plt.subplots(1, 1, figsize=(8, 5))
        
        # 设置标题 - 简洁明了
        fig.suptitle(f'Video3 - Custom Time Range ({self.start_time:.0f}s-{self.end_time:.0f}s)\n'
                    f'Offset, Exponent and Pupil Size Trend Comparison', 
                    fontsize=12, fontweight='bold', y=0.95)
        
        # 数据标准化处理，使三条线在同一个尺度上显示
        pupil_start_value = None
        
        # 先处理瞳孔数据，获取起点值
        if filtered_pupil_time and filtered_pupil_sizes:
            # 标准化瞳孔数据
            pupil_norm = np.array(filtered_pupil_sizes)
            if len(pupil_norm) > 1 and np.max(pupil_norm) != np.min(pupil_norm):
                pupil_norm = (pupil_norm - np.min(pupil_norm)) / (np.max(pupil_norm) - np.min(pupil_norm))
            else:
                pupil_norm = np.zeros_like(pupil_norm)
            
            # 应用平滑处理
            pupil_smooth = self.smooth_data(pupil_norm, sigma=2.0)
            
            # 获取瞳孔数据的起点值
            if len(pupil_smooth) > 0:
                pupil_start_value = pupil_smooth[0]
            
            # 绘制瞳孔大小线 - 使用红色系
            ax.plot(filtered_pupil_time, pupil_smooth, color='#d62728', label='Pupil Size', 
                   linewidth=4.0, alpha=0.85)
        
        # 处理EEG数据，调整起点与瞳孔数据对齐
        if filtered_time and filtered_offset and filtered_exponent and pupil_start_value is not None:
            # 标准化offset数据
            offset_norm = np.array(filtered_offset)
            if len(offset_norm) > 1 and np.max(offset_norm) != np.min(offset_norm):
                offset_norm = (offset_norm - np.min(offset_norm)) / (np.max(offset_norm) - np.min(offset_norm))
            else:
                offset_norm = np.zeros_like(offset_norm)
            
            # 标准化exponent数据
            exponent_norm = np.array(filtered_exponent)
            if len(exponent_norm) > 1 and np.max(exponent_norm) != np.min(exponent_norm):
                exponent_norm = (exponent_norm - np.min(exponent_norm)) / (np.max(exponent_norm) - np.min(exponent_norm))
            else:
                exponent_norm = np.zeros_like(exponent_norm)
            
            # 应用平滑处理 - 使用较强的平滑效果
            offset_smooth = self.smooth_data(offset_norm, sigma=2.0)
            exponent_smooth = self.smooth_data(exponent_norm, sigma=2.0)
            
            # 计算需要的垂直偏移量，使起点与瞳孔数据对齐
            if len(offset_smooth) > 0:
                offset_shift = pupil_start_value - offset_smooth[0]
                offset_smooth = offset_smooth + offset_shift
            
            if len(exponent_smooth) > 0:
                exponent_shift = pupil_start_value - exponent_smooth[0]
                exponent_smooth = exponent_smooth + exponent_shift
            
            # 绘制offset线 - 使用蓝色系
            ax.plot(filtered_time, offset_smooth, color='#1f77b4', label='Offset', 
                   linewidth=4.0, alpha=0.85)
            
            # 绘制exponent线 - 使用橙色系
            ax.plot(filtered_time, exponent_smooth, color='#ff7f0e', label='Exponent', 
                   linewidth=4.0, alpha=0.85)
        
        # 绘制y=0.4位置的绿色柱子标记特定时间区间
        # 根据用户需求，绿柱子固定在y=0.4位置
        bar_height = 0.03  # 柱子高度
        bar_y_position = 0.4  # 柱子位置固定在y=0.4
        
        # 首先在整个时间区间添加深绿色柱子作为背景
        ax.barh(bar_y_position, self.end_time - self.start_time, left=self.start_time, 
               height=bar_height, color='#5B9133', alpha=1.0, zorder=100)
        
        # 然后在32-33s和35-36s区间添加浅绿色柱子覆盖
        if 32 >= self.start_time and 33 <= self.end_time:
            ax.barh(bar_y_position, 1, left=32, height=bar_height, 
                   color='#8BE78B', alpha=1.0, zorder=101)
        
        if 35 >= self.start_time and 36 <= self.end_time:
            ax.barh(bar_y_position, 1, left=35, height=bar_height, 
                   color='#8BE78B', alpha=1.0, zorder=102)
        
        # 设置图表样式 - 模仿用户图片的简洁风格
        ax.set_xlabel('Time (seconds)', fontsize=16, fontweight='bold', fontfamily='sans-serif')
        ax.set_ylabel('Normalized Value (0-1)', fontsize=16, fontweight='bold', fontfamily='sans-serif')
        
        # 设置网格 - 移除方格，使用纯白背景
        ax.grid(False)  # 完全关闭网格
        ax.set_facecolor('white')  # 设置纯白背景
        
        # 设置图例 - 增大字体，移除边框，大幅增大颜色方格，白色背景
        legend = ax.legend(loc='upper right', frameon=False, fancybox=False, shadow=False, 
                          fontsize=10, handlelength=1.0, handletextpad=1.0)  # 增大图例线条长度和间距
        legend.get_frame().set_facecolor('white')  # 确保图例背景为白色
        
        # 手动设置图例中每个条目的线条粗细，使其与图例字体匹配
        for line in legend.get_lines():
            line.set_linewidth(8.0)  # 大幅增加图例线条粗细
        
        # 设置坐标轴范围 - 固定Y轴范围为0.4到1
        ax.set_xlim(self.start_time, self.end_time)
        ax.set_ylim(0.4, 1.0)  # 固定Y轴范围为0.4到1
        
        # 美化坐标轴 - 简洁风格
        ax.tick_params(axis='both', which='major', labelsize=13)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_linewidth(1.0)
        ax.spines['bottom'].set_linewidth(1.0)
        ax.spines['left'].set_color('#CCCCCC')
        ax.spines['bottom'].set_color('#CCCCCC')
        
        # 调整布局
        plt.tight_layout()
        
        # 保存图表
        output_file = f'f:/eye_eeg/plot/Video3_custom_{self.start_time:.0f}s_{self.end_time:.0f}s_trend_comparison.png'
        plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
        plt.close()
        
        print(f"Video3 custom timerange chart saved as: {output_file}")
        return output_file

def main():
    """主函数"""
    print("=" * 60)
    print("Video3 Custom Timerange Visualization Program Started")
    print("=" * 60)
    
    # 创建可视化器实例
    visualizer = Video3CustomVisualizer()
    
    # 检查文件是否存在
    files_to_check = [visualizer.eeg_file, visualizer.pupil_file]
    missing_files = []
    
    for file_path in files_to_check:
        if not Path(file_path).exists():
            missing_files.append(file_path)
    
    if missing_files:
        print("以下文件不存在:")
        for file_path in missing_files:
            print(f"  - {file_path}")
        print("请检查文件路径是否正确。")
        return
    
    # 绘制图表
    output_file = visualizer.plot_video3_custom_timerange()
    
    if output_file:
        print("=" * 60)
        print("图表绘制完成!")
        print(f"输出文件: {output_file}")
        print("=" * 60)

if __name__ == "__main__":
    main()