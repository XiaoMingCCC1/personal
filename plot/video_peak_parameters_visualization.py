#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
视频峰值参数可视化脚本
绘制三个视频(Video1/2/3)的峰值参数CF/PW/BW对比图
每个视频一幅大图，包含三个子图：CF、PW、BW参数
每个子图显示通道25和通道68的参数对比
"""

import os
import re
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from collections import defaultdict
import logging

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class VideoParameterVisualizer:
    def __init__(self, log_dir="f:/eye_eeg/logs"):
        self.log_dir = log_dir
        self.video_data = {}
        
    def parse_log_file(self, log_file_path):
        """解析日志文件，提取峰值参数"""
        data = {
            'channel_25': {'CF': [], 'PW': [], 'BW': []},
            'channel_68': {'CF': [], 'PW': [], 'BW': []}
        }
        
        current_channel = None
        current_time_point = None
        
        try:
            with open(log_file_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
                
            for line in lines:
                line = line.strip()
                
                # 检测通道开始
                if "=== 通道 25 参数提取开始 ===" in line:
                    current_channel = 'channel_25'
                    logger.info(f"开始解析通道25数据")
                elif "=== 通道 68 参数提取开始 ===" in line:
                    current_channel = 'channel_68'
                    logger.info(f"开始解析通道68数据")
                elif "=== 通道" in line and "参数提取完成 ===" in line:
                    current_channel = None
                
                # 解析峰值参数
                if current_channel and "峰值" in line:
                    # 提取峰值编号
                    peak_match = re.search(r'峰值 (\d+):', line)
                    if peak_match:
                        current_time_point = int(peak_match.group(1))
                
                # 解析CF参数
                if current_channel and "中心频率(CF):" in line:
                    cf_match = re.search(r'中心频率\(CF\):\s*([\d.]+)\s*Hz', line)
                    if cf_match:
                        cf_value = float(cf_match.group(1))
                        data[current_channel]['CF'].append(cf_value)
                
                # 解析PW参数
                if current_channel and "幅度(PW):" in line:
                    pw_match = re.search(r'幅度\(PW\):\s*([\d.]+)', line)
                    if pw_match:
                        pw_value = float(pw_match.group(1))
                        data[current_channel]['PW'].append(pw_value)
                
                # 解析BW参数
                if current_channel and "标准差(BW):" in line:
                    bw_match = re.search(r'标准差\(BW\):\s*([\d.]+)', line)
                    if bw_match:
                        bw_value = float(bw_match.group(1))
                        data[current_channel]['BW'].append(bw_value)
                        
        except Exception as e:
            logger.error(f"解析文件 {log_file_path} 时出错: {e}")
            
        return data
    
    def load_video_data(self):
        """加载三个视频的参数数据"""
        video_files = {
            'Video1': 'channel_parameters_A00053375_Video1_EEG_20251015_121856.log',
            'Video2': 'channel_parameters_A00053375_Video2_EEG_20251015_121559.log',
            'Video3': 'channel_parameters_A00053375_Video3_EEG_20251015_121922.log'
        }
        
        for video_name, filename in video_files.items():
            file_path = os.path.join(self.log_dir, filename)
            if os.path.exists(file_path):
                logger.info(f"加载 {video_name} 数据...")
                self.video_data[video_name] = self.parse_log_file(file_path)
                
                # 打印数据统计
                for channel in ['channel_25', 'channel_68']:
                    for param in ['CF', 'PW', 'BW']:
                        count = len(self.video_data[video_name][channel][param])
                        logger.info(f"{video_name} {channel} {param}: {count} 个数据点")
            else:
                logger.warning(f"文件不存在: {file_path}")
    
    def plot_video_parameters(self, video_name):
        """绘制单个视频的参数对比图"""
        if video_name not in self.video_data:
            logger.error(f"没有找到 {video_name} 的数据")
            return
            
        data = self.video_data[video_name]
        
        # 创建图形
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        fig.suptitle(f'{video_name} 峰值参数对比 (通道25 vs 通道68)', fontsize=16, fontweight='bold')
        
        parameters = ['CF', 'PW', 'BW']
        param_names = ['中心频率 (Hz)', '幅度', '标准差']
        colors = {'channel_25': '#1f77b4', 'channel_68': '#ff7f0e'}
        
        for i, (param, param_name) in enumerate(zip(parameters, param_names)):
            ax = axes[i]
            
            # 绘制通道25和通道68的数据
            for channel in ['channel_25', 'channel_68']:
                values = data[channel][param]
                if values:
                    channel_label = '通道25' if channel == 'channel_25' else '通道68'
                    
                    # 绘制散点图
                    x_values = range(1, len(values) + 1)
                    ax.scatter(x_values, values, 
                             color=colors[channel], 
                             alpha=0.7, 
                             s=30,
                             label=channel_label)
                    
                    # 绘制连线
                    ax.plot(x_values, values, 
                           color=colors[channel], 
                           alpha=0.5, 
                           linewidth=1)
                    
                    # 添加统计信息
                    mean_val = np.mean(values)
                    std_val = np.std(values)
                    ax.axhline(y=mean_val, color=colors[channel], 
                              linestyle='--', alpha=0.5, linewidth=1)
                    
                    # 在图例中添加统计信息
                    ax.text(0.02, 0.98 - (0 if channel == 'channel_25' else 0.1), 
                           f'{channel_label}: μ={mean_val:.2f}, σ={std_val:.2f}',
                           transform=ax.transAxes, 
                           verticalalignment='top',
                           bbox=dict(boxstyle='round', facecolor=colors[channel], alpha=0.1))
            
            ax.set_xlabel('峰值序号')
            ax.set_ylabel(param_name)
            ax.set_title(f'{param} 参数对比')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            # 设置合理的y轴范围
            if param == 'CF':
                ax.set_ylim(0, 40)  # 频率范围0-40Hz
            elif param == 'PW':
                ax.set_ylim(0, max(5, max([max(data[ch][param]) if data[ch][param] else 0 
                                         for ch in ['channel_25', 'channel_68']]) * 1.1))
            elif param == 'BW':
                ax.set_ylim(0, 8)  # 带宽范围0-8
        
        plt.tight_layout()
        
        # 保存图片
        output_path = f'f:/eye_eeg/plot/{video_name}_peak_parameters_comparison.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        logger.info(f"图片已保存: {output_path}")
        
        plt.show()
    
    def plot_all_videos(self):
        """绘制所有视频的参数对比图"""
        self.load_video_data()
        
        for video_name in ['Video1', 'Video2', 'Video3']:
            if video_name in self.video_data:
                logger.info(f"绘制 {video_name} 参数图...")
                self.plot_video_parameters(video_name)
            else:
                logger.warning(f"跳过 {video_name}，数据不存在")
    
    def generate_summary_report(self):
        """生成参数统计报告"""
        if not self.video_data:
            self.load_video_data()
            
        logger.info("\n=== 参数统计报告 ===")
        
        for video_name in ['Video1', 'Video2', 'Video3']:
            if video_name not in self.video_data:
                continue
                
            logger.info(f"\n{video_name}:")
            data = self.video_data[video_name]
            
            for channel in ['channel_25', 'channel_68']:
                channel_name = '通道25' if channel == 'channel_25' else '通道68'
                logger.info(f"  {channel_name}:")
                
                for param in ['CF', 'PW', 'BW']:
                    values = data[channel][param]
                    if values:
                        mean_val = np.mean(values)
                        std_val = np.std(values)
                        min_val = np.min(values)
                        max_val = np.max(values)
                        logger.info(f"    {param}: 均值={mean_val:.3f}, 标准差={std_val:.3f}, "
                                  f"范围=[{min_val:.3f}, {max_val:.3f}], 数量={len(values)}")
                    else:
                        logger.info(f"    {param}: 无数据")

def main():
    """主函数"""
    logger.info("开始视频峰值参数可视化...")
    
    # 创建可视化器
    visualizer = VideoParameterVisualizer()
    
    # 绘制所有视频的参数图
    visualizer.plot_all_videos()
    
    # 生成统计报告
    visualizer.generate_summary_report()
    
    logger.info("可视化完成！")

if __name__ == "__main__":
    main()