#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据可视化脚本
用于绘制EEG和眼动数据的时间序列图表
"""

import re
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from scipy import stats
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d

# 设置ggplot风格和中文字体
plt.style.use('ggplot')
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

class DataVisualizer:
    def __init__(self):
        """初始化数据可视化器"""
        self.eeg_files = [
            "F:\eye_eeg\jiequ\jingxitai\SPRiNT_parameters_jingxitai_20251215_155258.log"
        ]
        
        self.pupil_files = [
            "F:\eye_eeg\jiequ\jingxitai_yandong\pupil_size_result_20251215_155513.txt"
        ]
        self.channel = 25
        self.time_start = 14
        self.time_end = 35
    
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
        
    def interpolate_data(self, time_points, values, target_time_points):
        """
        将数据插值到目标时间点
        
        Args:
            time_points (list): 原始时间点
            values (list): 原始数值
            target_time_points (list): 目标时间点
            
        Returns:
            np.array: 插值后的数值
        """
        if len(time_points) < 2 or len(values) < 2:
            return np.full(len(target_time_points), np.nan)
        
        # 创建插值函数
        f = interp1d(time_points, values, kind='linear', 
                    bounds_error=False, fill_value=np.nan)
        
        return f(target_time_points)
    
    def calculate_correlation(self, data1, data2):
        """
        计算两个数据序列的相关性
        
        Args:
            data1 (np.array): 第一个数据序列
            data2 (np.array): 第二个数据序列
            
        Returns:
            float: 相关系数 (绝对值)
        """
        # 移除NaN值
        mask = ~(np.isnan(data1) | np.isnan(data2))
        if np.sum(mask) < 3:  # 至少需要3个有效数据点
            return 0.0
        
        clean_data1 = data1[mask]
        clean_data2 = data2[mask]
        
        # 计算皮尔逊相关系数
        try:
            corr, _ = stats.pearsonr(clean_data1, clean_data2)
            return abs(corr) if not np.isnan(corr) else 0.0
        except:
            return 0.0
    
    def find_best_segment(self, eeg_time, eeg_data, pupil_time, pupil_data, 
                         segment_duration=20, overlap=0.5):
        """
        找到EEG参数与瞳孔大小一致性最高的时间段
        
        Args:
            eeg_time (list): EEG时间点
            eeg_data (list): EEG数据 (offset或exponent)
            pupil_time (list): 瞳孔时间点
            pupil_data (list): 瞳孔数据
            segment_duration (int): 片段持续时间（秒）
            overlap (float): 重叠比例 (0-1)
            
        Returns:
            tuple: (最佳开始时间, 最佳结束时间, 最高相关系数)
        """
        if not eeg_time or not pupil_time:
            return None, None, 0.0
        
        # 确定时间范围
        min_time = max(min(eeg_time), min(pupil_time))
        max_time = min(max(eeg_time), max(pupil_time))
        
        if max_time - min_time < segment_duration:
            return min_time, max_time, 0.0
        
        # 滑动窗口参数
        step_size = segment_duration * (1 - overlap)
        best_start = min_time
        best_end = min_time + segment_duration
        best_corr = 0.0
        
        # 滑动窗口搜索
        current_start = min_time
        while current_start + segment_duration <= max_time:
            current_end = current_start + segment_duration
            
            # 创建统一的时间网格（每0.1秒一个点）
            time_grid = np.arange(current_start, current_end, 0.1)
            
            # 插值EEG和瞳孔数据到统一时间网格
            eeg_interp = self.interpolate_data(eeg_time, eeg_data, time_grid)
            pupil_interp = self.interpolate_data(pupil_time, pupil_data, time_grid)
            
            # 计算相关性
            corr = self.calculate_correlation(eeg_interp, pupil_interp)
            
            if corr > best_corr:
                best_corr = corr
                best_start = current_start
                best_end = current_end
            
            current_start += step_size
        
        return best_start, best_end, best_corr
        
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
    
    def plot_combined_data_for_video(self, video_index):
        """
        为单个Video绘制综合图表，将offset、exponent、瞳孔大小三条线绘制在同一张图上
        只绘制一致性最高的20秒片段，并应用平滑处理
        
        Args:
            video_index (int): Video索引 (0, 1, 2)
        """
        video_name = f"Video{video_index + 1}"
        
        # 读取EEG数据 - 使用通道25的数据作为主要数据源
        eeg_file = self.eeg_files[video_index]
        time_25, offset_25, exponent_25 = self.read_eeg_data(eeg_file, 25)
        
        # 读取瞳孔数据
        pupil_file = self.pupil_files[video_index]
        pupil_time, pupil_sizes = self.read_pupil_data(pupil_file)
        
        if not time_25 or not pupil_time:
            print(f"无法读取 {video_name} 的数据")
            return
        
        # 找到offset与瞳孔大小一致性最高的片段
        try:
            offset_start, offset_end, offset_corr = self.find_best_segment(
                time_25, offset_25, pupil_time, pupil_sizes)
        except Exception as e:
            print(f"Error finding offset segment for {video_name}: {e}")
            offset_start, offset_end, offset_corr = 0, 20, 0.0
        
        # 找到exponent与瞳孔大小一致性最高的片段
        try:
            exp_start, exp_end, exp_corr = self.find_best_segment(
                time_25, exponent_25, pupil_time, pupil_sizes)
        except Exception as e:
            print(f"Error finding exponent segment for {video_name}: {e}")
            exp_start, exp_end, exp_corr = 0, 20, 0.0
        
        # 选择相关性更高的片段
        if offset_corr >= exp_corr:
            best_start, best_end, best_corr = offset_start, offset_end, offset_corr
            best_param = "Offset"
        else:
            best_start, best_end, best_corr = exp_start, exp_end, exp_corr
            best_param = "Exponent"
        
        print(f"{video_name}: 最佳片段 {best_start:.1f}s - {best_end:.1f}s, "
              f"相关性: {best_corr:.3f} (基于{best_param})")
        
        # 筛选指定时间段的数据
        # EEG数据筛选
        eeg_mask = [(t >= best_start and t <= best_end) for t in time_25]
        filtered_time = [time_25[i] for i in range(len(time_25)) if eeg_mask[i]]
        filtered_offset = [offset_25[i] for i in range(len(offset_25)) if eeg_mask[i]]
        filtered_exponent = [exponent_25[i] for i in range(len(exponent_25)) if eeg_mask[i]]
        
        # 瞳孔数据筛选
        pupil_mask = [(t >= best_start and t <= best_end) for t in pupil_time]
        filtered_pupil_time = [pupil_time[i] for i in range(len(pupil_time)) if pupil_mask[i]]
        filtered_pupil_sizes = [pupil_sizes[i] for i in range(len(pupil_sizes)) if pupil_mask[i]]
        
        # 创建单个图表
        fig, ax = plt.subplots(1, 1, figsize=(16, 8))
        fig.suptitle(f'{video_name} - Best 20s Segment ({best_start:.1f}s-{best_end:.1f}s)\n'
                    f'Smoothed Offset, Exponent and Pupil Size Trend Comparison', 
                    fontsize=16, fontweight='bold', y=0.95)
        
        # 数据标准化处理，使三条线在同一个尺度上显示
        if filtered_time and filtered_offset and filtered_exponent:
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
            
            # 应用平滑处理
            offset_smooth = self.smooth_data(offset_norm, sigma=1.5)
            exponent_smooth = self.smooth_data(exponent_norm, sigma=1.5)
            
            # 绘制offset线 - 使用更深的蓝色，去掉标记点
            ax.plot(filtered_time, offset_smooth, color='#2E86AB', label='Offset', 
                   linewidth=3.5, alpha=0.9)
            
            # 绘制exponent线 - 使用更深的橙色，去掉标记点
            ax.plot(filtered_time, exponent_smooth, color='#F18F01', label='Exponent', 
                   linewidth=3.5, alpha=0.9)
        
        # 处理瞳孔数据
        if filtered_pupil_time and filtered_pupil_sizes:
            # 标准化瞳孔数据
            pupil_norm = np.array(filtered_pupil_sizes)
            if len(pupil_norm) > 1 and np.max(pupil_norm) != np.min(pupil_norm):
                pupil_norm = (pupil_norm - np.min(pupil_norm)) / (np.max(pupil_norm) - np.min(pupil_norm))
            else:
                pupil_norm = np.zeros_like(pupil_norm)
            
            # 应用平滑处理
            pupil_smooth = self.smooth_data(pupil_norm, sigma=1.5)
            
            # 绘制瞳孔大小线 - 使用更深的紫红色，去掉标记点
            ax.plot(filtered_pupil_time, pupil_smooth, color='#C73E1D', label='Pupil Size', 
                   linewidth=3.5, alpha=0.9)
        
        # 设置图表样式
        ax.set_xlabel('Time (seconds)', fontsize=15, fontweight='bold', color='#333333')
        ax.set_ylabel('Normalized Value (0-1)', fontsize=15, fontweight='bold', color='#333333')
        
        # 设置网格和背景
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.8, color='#CCCCCC')
        ax.set_facecolor('#F8F9FA')
        
        # 设置图例 - 放在右上角，增强样式
        legend = ax.legend(loc='upper right', frameon=True, fancybox=True, shadow=True, 
                          fontsize=13, framealpha=0.95, edgecolor='#DDDDDD')
        legend.get_frame().set_facecolor('#FFFFFF')
        
        # 设置坐标轴范围和样式 - 让线条延伸到边缘
        ax.set_xlim(best_start, best_end)
        ax.set_ylim(0, 1)  # 设置Y轴范围为0-1，让线条可以延伸到边缘
        
        # 美化坐标轴
        ax.tick_params(axis='both', which='major', labelsize=12, colors='#555555')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#DDDDDD')
        ax.spines['bottom'].set_color('#DDDDDD')
        
        # 调整布局
        plt.tight_layout()
        
        # 保存图表
        output_file = f'f:/eye_eeg/plot/{video_name}_best_20s_smoothed_trend_comparison.png'
        plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()  # 关闭图表以节省内存
        
        print(f"{video_name} best 20s smoothed trend comparison chart saved as: {output_file}")
    
    def plot_all_combined_data(self):
        """Plot combined charts for all videos"""
        print("Starting to plot trend comparison charts...")
        print("Plotting single chart for time range 20-42 seconds...")
        self.plot_single_trend()
        print("Single trend comparison chart completed!")

    def plot_single_trend(self, channel=None, start=None, end=None):
        if channel is None:
            channel = self.channel
        if start is None:
            start = self.time_start
        if end is None:
            end = self.time_end
        video_name = "Single"
        eeg_file = self.eeg_files[0]
        pupil_file = self.pupil_files[0]
        time_chn, offset_chn, exponent_chn = self.read_eeg_data(eeg_file, channel)
        pupil_time, pupil_sizes = self.read_pupil_data(pupil_file)
        if not time_chn or not pupil_time:
            print("无法读取数据")
            return
        eeg_mask = [(t >= start and t <= end) for t in time_chn]
        filtered_time = [time_chn[i] for i in range(len(time_chn)) if eeg_mask[i]]
        filtered_offset = [offset_chn[i] for i in range(len(offset_chn)) if eeg_mask[i]]
        filtered_exponent = [exponent_chn[i] for i in range(len(exponent_chn)) if eeg_mask[i]]
        pupil_mask = [(t >= start and t <= end) for t in pupil_time]
        filtered_pupil_time = [pupil_time[i] for i in range(len(pupil_time)) if pupil_mask[i]]
        filtered_pupil_sizes = [pupil_sizes[i] for i in range(len(pupil_sizes)) if pupil_mask[i]]
        fig, ax = plt.subplots(1, 1, figsize=(16, 8))
        fig.suptitle(f'{video_name} - Trend (Time {start:.1f}s-{end:.1f}s)\nSmoothed Offset, Exponent and Pupil Size Comparison', fontsize=16, fontweight='bold', y=0.95)
        if filtered_time and filtered_offset and filtered_exponent:
            offset_norm = np.array(filtered_offset)
            if len(offset_norm) > 1 and np.max(offset_norm) != np.min(offset_norm):
                offset_norm = (offset_norm - np.min(offset_norm)) / (np.max(offset_norm) - np.min(offset_norm))
            else:
                offset_norm = np.zeros_like(offset_norm)
            exponent_norm = np.array(filtered_exponent)
            if len(exponent_norm) > 1 and np.max(exponent_norm) != np.min(exponent_norm):
                exponent_norm = (exponent_norm - np.min(exponent_norm)) / (np.max(exponent_norm) - np.min(exponent_norm))
            else:
                exponent_norm = np.zeros_like(exponent_norm)
            offset_smooth = self.smooth_data(offset_norm, sigma=1.5)
            exponent_smooth = self.smooth_data(exponent_norm, sigma=1.5)
            ax.plot(filtered_time, offset_smooth, color='#2E86AB', label='Offset', linewidth=3.5, alpha=0.9)
            ax.plot(filtered_time, exponent_smooth, color='#F18F01', label='Exponent', linewidth=3.5, alpha=0.9)
        if filtered_pupil_time and filtered_pupil_sizes:
            pupil_norm = np.array(filtered_pupil_sizes)
            if len(pupil_norm) > 1 and np.max(pupil_norm) != np.min(pupil_norm):
                pupil_norm = (pupil_norm - np.min(pupil_norm)) / (np.max(pupil_norm) - np.min(pupil_norm))
            else:
                pupil_norm = np.zeros_like(pupil_norm)
            pupil_smooth = self.smooth_data(pupil_norm, sigma=1.5)
            ax.plot(filtered_pupil_time, pupil_smooth, color='#C73E1D', label='Pupil Size', linewidth=3.5, alpha=0.9)
        ax.set_xlabel('Time (seconds)', fontsize=15, fontweight='bold', color='#333333')
        ax.set_ylabel('Normalized Value (0-1)', fontsize=15, fontweight='bold', color='#333333')
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.8, color='#CCCCCC')
        ax.set_facecolor('#F8F9FA')
        legend = ax.legend(loc='upper right', frameon=True, fancybox=True, shadow=True, fontsize=13, framealpha=0.95, edgecolor='#DDDDDD')
        legend.get_frame().set_facecolor('#FFFFFF')
        ax.set_xlim(start, end)
        ax.set_ylim(0, 1)
        ax.tick_params(axis='both', which='major', labelsize=12, colors='#555555')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#DDDDDD')
        ax.spines['bottom'].set_color('#DDDDDD')
        plt.tight_layout()
        output_file = 'f:/eye_eeg/plot/single_trend_20_42.png'
        plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"Single trend chart saved as: {output_file}")
    
    def plot_all_data(self):
        """Plot all data charts"""
        print("Starting to plot single trend chart for 20-42 seconds...")
        self.plot_all_combined_data()
        print("Single trend chart plotting completed!")

def main():
    """Main function"""
    print("=" * 60)
    print("Data Visualization Program Started")
    print("=" * 60)
    
    # Create visualizer instance
    visualizer = DataVisualizer()
    
    # Check if files exist
    all_files = visualizer.eeg_files + visualizer.pupil_files
    missing_files = []
    
    for file_path in all_files:
        if not Path(file_path).exists():
            missing_files.append(file_path)
    
    if missing_files:
        print("The following files do not exist:")
        for file_path in missing_files:
            print(f"  - {file_path}")
        print("Please check if the file paths are correct.")
        return
    
    # Plot all charts
    visualizer.plot_all_data()

if __name__ == "__main__":
    main()
