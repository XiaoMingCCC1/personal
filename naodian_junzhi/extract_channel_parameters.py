#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EEG通道参数提取器
从日志文件中提取每个通道的offset和exponent参数，计算均值并保存到Excel文件
"""

import re
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import logging

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ChannelParameterExtractor:
    def __init__(self):
        """初始化参数提取器"""
        self.log_files = [
            "F:\eye_eeg\logs\channel_parameters_A00053375_Video1_EEG_AvgRef_20251023_151227.log",
            "F:\eye_eeg\logs\channel_parameters_A00053375_Video2_EEG_AvgRef_20251023_152953.log", 
            "F:\eye_eeg\logs\channel_parameters_A00053375_Video3_EEG_AvgRef_20251023_154552.log"
        ]
        self.channel_data = {}  # 存储每个通道的参数数据
        
    def parse_log_file(self, log_file_path):
        """
        解析单个日志文件，提取通道参数
        
        Args:
            log_file_path (str): 日志文件路径
            
        Returns:
            dict: 通道参数数据
        """
        logger.info(f"开始解析日志文件: {log_file_path}")
        
        if not Path(log_file_path).exists():
            logger.error(f"日志文件不存在: {log_file_path}")
            return {}
            
        channel_params = {}
        current_channel = None
        
        try:
            with open(log_file_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
                
            for line in lines:
                line = line.strip()
                
                # 匹配通道开始标记
                channel_match = re.search(r'=== 通道 (\d+) 参数提取开始 ===', line)
                if channel_match:
                    current_channel = int(channel_match.group(1))
                    if current_channel not in channel_params:
                        channel_params[current_channel] = {
                            'offsets': [],
                            'exponents': []
                        }
                    continue
                
                # 匹配offset参数
                offset_match = re.search(r'偏移\(offset\):\s*([-+]?\d*\.?\d+)', line)
                if offset_match and current_channel is not None:
                    offset_value = float(offset_match.group(1))
                    channel_params[current_channel]['offsets'].append(offset_value)
                    continue
                
                # 匹配exponent参数
                exponent_match = re.search(r'指数\(exponent\):\s*([-+]?\d*\.?\d+)', line)
                if exponent_match and current_channel is not None:
                    exponent_value = float(exponent_match.group(1))
                    channel_params[current_channel]['exponents'].append(exponent_value)
                    continue
                    
        except Exception as e:
            logger.error(f"解析日志文件时出错: {e}")
            return {}
            
        logger.info(f"成功解析 {len(channel_params)} 个通道的参数")
        return channel_params
    
    def extract_all_parameters(self):
        """
        从所有日志文件中提取参数
        """
        logger.info("开始从所有日志文件中提取参数...")
        
        all_data = {}
        
        for log_file in self.log_files:
            video_name = self._extract_video_name(log_file)
            logger.info(f"处理视频: {video_name}")
            
            channel_params = self.parse_log_file(log_file)
            if channel_params:
                all_data[video_name] = channel_params
                logger.info(f"{video_name} 提取了 {len(channel_params)} 个通道的数据")
            else:
                logger.warning(f"{video_name} 未提取到任何数据")
        
        self.channel_data = all_data
        return all_data
    
    def _extract_video_name(self, log_file_path):
        """从日志文件路径中提取视频名称"""
        filename = Path(log_file_path).name
        if 'Video1' in filename:
            return 'Video1'
        elif 'Video2' in filename:
            return 'Video2'
        elif 'Video3' in filename:
            return 'Video3'
        else:
            return 'Unknown'
    
    def calculate_channel_means(self):
        """
        计算每个视频每个通道的offset和exponent均值
        
        Returns:
            dict: 每个视频每个通道的均值数据
        """
        logger.info("开始计算每个视频每个通道的参数均值...")
        
        video_channel_means = {}
        
        # 为每个视频计算每个通道的均值
        for video_name, video_data in self.channel_data.items():
            logger.info(f"计算 {video_name} 的通道均值...")
            
            video_channel_means[video_name] = {}
            
            # 初始化所有128个通道
            for channel in range(1, 129):
                video_channel_means[video_name][channel] = {
                    'offset_mean': np.nan,
                    'exponent_mean': np.nan
                }
            
            # 计算每个通道的均值
            for channel, params in video_data.items():
                if 1 <= channel <= 128:
                    # 计算offset均值
                    if params['offsets']:
                        offset_mean = np.mean(params['offsets'])
                        video_channel_means[video_name][channel]['offset_mean'] = offset_mean
                    
                    # 计算exponent均值
                    if params['exponents']:
                        exponent_mean = np.mean(params['exponents'])
                        video_channel_means[video_name][channel]['exponent_mean'] = exponent_mean
                    
                    logger.debug(f"{video_name} 通道 {channel}: "
                               f"offset均值={video_channel_means[video_name][channel]['offset_mean']:.4f}, "
                               f"exponent均值={video_channel_means[video_name][channel]['exponent_mean']:.4f}")
        
        logger.info("参数均值计算完成")
        return video_channel_means
    
    def save_to_excel(self, video_channel_means, output_file=None):
        """
        将结果保存到Excel文件
        
        Args:
            video_channel_means (dict): 每个视频每个通道的均值数据
            output_file (str): 输出文件路径
        """
        if output_file is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = f"F:/eye_eeg/channel_parameters_means_{timestamp}.xlsx"
        
        logger.info(f"开始保存结果到Excel文件: {output_file}")
        
        try:
            with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
                # 创建主要数据表
                self._create_main_sheet(video_channel_means, writer)
                
                # 创建原始数据表（可选）
                self._create_raw_data_sheet(writer)
                
            logger.info(f"Excel文件保存成功: {output_file}")
            print(f"结果已保存到: {output_file}")
            
        except Exception as e:
            logger.error(f"保存Excel文件时出错: {str(e)}")
            raise
    
    def _create_main_sheet(self, video_channel_means, writer):
        """
        创建主要数据表，包含每个视频每个通道的均值
        
        Args:
            video_channel_means (dict): 每个视频每个通道的均值数据
            writer: Excel writer对象
        """
        # 准备数据
        data = []
        
        # 为每个通道创建一行数据
        for channel in range(1, 129):
            row = {'通道编号': channel}
            
            # 为每个视频添加offset和exponent均值
            for video_name in sorted(video_channel_means.keys()):
                video_data = video_channel_means[video_name]
                
                # 添加offset均值
                offset_col_name = f"{video_name}-offset均值"
                if channel in video_data:
                    row[offset_col_name] = video_data[channel]['offset_mean']
                else:
                    row[offset_col_name] = np.nan
                
                # 添加exponent均值
                exponent_col_name = f"{video_name}-exponent均值"
                if channel in video_data:
                    row[exponent_col_name] = video_data[channel]['exponent_mean']
                else:
                    row[exponent_col_name] = np.nan
            
            data.append(row)
        
        # 创建DataFrame
        df = pd.DataFrame(data)
        
        # 保存到Excel
        df.to_excel(writer, sheet_name='通道参数均值', index=False)
        
        logger.info(f"主要数据表创建完成，包含 {len(df)} 行数据")
    
    def _create_raw_data_sheet(self, writer):
        """
        创建原始数据表，显示每个视频的数据提取情况
        
        Args:
            writer: Excel writer对象
        """
        raw_data = []
        
        for video_name, video_data in self.channel_data.items():
            for channel, params in video_data.items():
                if 1 <= channel <= 128:
                    raw_data.append({
                        '视频名称': video_name,
                        '通道编号': channel,
                        'Offset数据点数': len(params['offsets']),
                        'Exponent数据点数': len(params['exponents']),
                        '是否有效': 'Yes' if (params['offsets'] or params['exponents']) else 'No'
                    })
        
        if raw_data:
            raw_df = pd.DataFrame(raw_data)
            raw_df.to_excel(writer, sheet_name='原始数据统计', index=False)
            logger.info(f"原始数据统计表创建完成，包含 {len(raw_df)} 行数据")
    
    def run_analysis(self):
        """
        运行完整的分析流程
        """
        logger.info("=== 开始EEG通道参数分析 ===")
        
        # 1. 提取所有参数
        all_data = self.extract_all_parameters()
        
        if not all_data:
            logger.error("未能从任何日志文件中提取到数据，请检查文件路径和格式")
            return
        
        # 2. 计算均值
        video_channel_means = self.calculate_channel_means()
        
        # 3. 保存结果
        self.save_to_excel(video_channel_means)
        
        logger.info("=== 分析完成 ===")

def main():
    """主函数"""
    try:
        extractor = ChannelParameterExtractor()
        extractor.run_analysis()
        
    except Exception as e:
        logger.error(f"程序执行出错: {e}")
        raise

if __name__ == "__main__":
    main()