#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EEG数据段提取脚本
根据触发器事件从EEG数据中提取指定时间段的数据

作者: AI Assistant
日期: 2025年1月
"""

import os
import pandas as pd
import numpy as np
import logging
from pathlib import Path

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('eeg_extraction.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class EEGSegmentExtractor:
    """EEG数据段提取器"""
    
    def __init__(self, sampling_rate=500):
        """
        初始化提取器
        
        Args:
            sampling_rate (int): 采样率，默认500Hz
        """
        self.sampling_rate = sampling_rate
        
        # 预期视频时长（秒）
        self.expected_durations = {
            'video1': 100,
            'video2': 280, 
            'video3': 274
        }
        
        # 不同视频的触发器配置（根据实际events文件数据）
        self.trigger_configs = {
            'video1': [(84, 104)],  # 单段：94开始，5结束
            'video2': [(83, 103)],  # 两段：85-105 和 81-101，需要合并
            'video3': [(81, 101),(84, 104)]   # 单段：83开始，103结束
        }
    
    def read_events_file(self, events_file_path):
        """
        读取events文件，支持不同的文件格式
        
        Args:
            events_file_path (str): events文件路径
            
        Returns:
            list: 包含触发器信息的列表
        """
        try:
            # 尝试读取CSV文件
            events_df = pd.read_csv(events_file_path)
            logging.info(f"成功读取events文件: {events_file_path}")
            logging.info(f"文件包含 {len(events_df)} 行数据")
            logging.info(f"列名: {list(events_df.columns)}")
            
            # 检查文件格式并标准化列名
            # 根据截图，type列包含触发器数值，value列包含"trigger"字符串
            # 我们直接使用type列作为触发器类型，不需要重命名
            
            # 检查必要的列是否存在
            required_columns = ['type', 'latency']
            missing_columns = [col for col in required_columns if col not in events_df.columns]
            
            if missing_columns:
                logging.error(f"缺少必要的列: {missing_columns}")
                return []
            
            # 确保type列是数值类型
            if events_df['type'].dtype == 'object':
                # 先清理数据：去掉引号、空格等
                events_df['type'] = events_df['type'].astype(str).str.strip().str.strip('"').str.strip("'")
                # 尝试转换为数值
                events_df['type'] = pd.to_numeric(events_df['type'], errors='coerce')
                # 删除无法转换的行
                events_df = events_df.dropna(subset=['type'])
                events_df['type'] = events_df['type'].astype(int)
            
            # 显示找到的触发器类型
            unique_triggers = sorted(events_df['type'].unique())
            logging.info(f"找到的触发器类型: {unique_triggers}")
            
            # 转换为原有格式的列表
            triggers = []
            for idx, row in events_df.iterrows():
                triggers.append({
                    'type': str(int(row['type'])),
                    'latency': int(row['latency']),
                    'line_num': idx
                })
            
            logging.info(f"从 {events_file_path} 读取到 {len(triggers)} 个触发器")
            return triggers
            
        except Exception as e:
            logging.error(f"读取events文件失败: {events_file_path}, 错误: {e}")
            return []
    
    def find_video_segments(self, triggers, video_type):
        """
        查找视频段的开始和结束位置
        根据视频类型使用不同的触发器配置
        
        Args:
            triggers (list): 触发器列表
            video_type (str): 视频类型
            
        Returns:
            list: 视频段信息列表
        """
        segments = []
        
        # 获取该视频类型的触发器配置
        trigger_pairs = self.trigger_configs.get(video_type, [(84, 104)])
        logging.info(f"视频类型 {video_type} 使用触发器配置: {trigger_pairs}")
        
        # 显示所有可用的触发器类型（调试用）
        all_triggers = sorted(set([t['type'] for t in triggers]))
        logging.info(f"文件中所有可用的触发器: {all_triggers}")
        
        # 处理每个触发器对
        for start_trigger_code, end_trigger_code in trigger_pairs:
            # 查找开始和结束触发器
            start_triggers = [t for t in triggers if t['type'] == str(start_trigger_code)]
            end_triggers = [t for t in triggers if t['type'] == str(end_trigger_code)]
            
            logging.info(f"找到 {len(start_triggers)} 个开始触发器({start_trigger_code}), {len(end_triggers)} 个结束触发器({end_trigger_code})")
            
            # 匹配开始和结束触发器
            for i, start_trigger in enumerate(start_triggers):
                # 查找对应的结束触发器
                matching_end = None
                for end_trigger in end_triggers:
                    if end_trigger['latency'] > start_trigger['latency']:
                        matching_end = end_trigger
                        break
                
                if matching_end:
                    duration_samples = matching_end['latency'] - start_trigger['latency']
                    duration_seconds = duration_samples / self.sampling_rate
                    
                    segment = {
                        'video_num': len(segments) + 1,
                        'start_latency': start_trigger['latency'],
                        'end_latency': matching_end['latency'],
                        'duration_samples': duration_samples,
                        'duration_seconds': duration_seconds,
                        'trigger_pair': (start_trigger_code, end_trigger_code)
                    }
                    segments.append(segment)
                    
                    logging.info(f"视频段{len(segments)}: 开始={start_trigger['latency']}, 结束={matching_end['latency']}, "
                              f"时长={duration_seconds:.1f}秒, 触发器: {start_trigger_code}-{end_trigger_code}")
        
        return segments
    
    def read_eeg_data(self, eeg_file_path):
        """
        读取EEG数据文件
        
        Args:
            eeg_file_path (str): EEG数据文件路径
            
        Returns:
            numpy.ndarray: EEG数据数组 (channels x time_points)
        """
        try:
            # 读取CSV文件，假设是多行多列的EEG数据
            eeg_df = pd.read_csv(eeg_file_path, header=None)
            eeg_data = eeg_df.values  # 转换为numpy数组
            
            logging.info(f"读取EEG数据: {eeg_data.shape[0]} 个通道, {eeg_data.shape[1]} 个时间点, "
                       f"时长约 {eeg_data.shape[1]/self.sampling_rate:.1f} 秒")
            
            return eeg_data
            
        except Exception as e:
            logging.error(f"读取EEG数据失败: {eeg_file_path}, 错误: {e}")
            return None
    
    def extract_segments(self, eeg_data, segments, video_type):
        """
        从EEG数据中提取指定段落
        根据触发器配置自动判断是否需要合并多个段落
        
        Args:
            eeg_data (numpy.ndarray): 完整的EEG数据 (channels x time_points)
            segments (list): 视频段信息列表
            video_type (str): 视频类型
            
        Returns:
            dict: 提取的数据段
        """
        extracted_segments = {}
        
        # 获取该视频类型的触发器配置，判断是否需要合并
        trigger_pairs = self.trigger_configs.get(video_type, [(84, 104)])
        need_merge = len(trigger_pairs) > 1  # 如果有多个触发器对，则需要合并
        
        if need_merge:
            # 需要合并多个段落
            logging.info(f"{video_type}配置了{len(trigger_pairs)}个触发器对，将合并所有段落")
            all_data_parts = []
            total_duration = 0
            segment_info = []
            
            for i, segment in enumerate(segments):
                video_num = segment['video_num']
                # latency值直接作为列索引（时间点索引）
                start_col = segment['start_latency'] - 1  # 转换为0-based索引
                end_col = segment['end_latency'] - 1
                
                # 确保索引在有效范围内
                start_col = max(0, start_col)
                end_col = min(eeg_data.shape[1] - 1, end_col)
                
                if start_col < end_col:
                    # 提取所有通道在指定时间范围内的数据
                    segment_data = eeg_data[:, start_col:end_col+1]
                    all_data_parts.append(segment_data)
                    duration = segment_data.shape[1] / self.sampling_rate
                    total_duration += duration
                    segment_info.append({
                        'trigger_pair': segment['trigger_pair'],
                        'start_latency': segment['start_latency'],
                        'end_latency': segment['end_latency'],
                        'duration_seconds': duration
                    })
                    logging.info(f"提取{video_type}段落{i+1}数据: {segment_data.shape[0]}通道 x {segment_data.shape[1]}时间点 "
                               f"({duration:.1f}秒) "
                               f"触发器: {segment['trigger_pair']}")
            
            # 合并所有段落
            if all_data_parts:
                merged_data = np.concatenate(all_data_parts, axis=1)  # 沿时间轴合并
                extracted_segments[video_type] = {
                    'data': merged_data,
                    'start_col': 0,
                    'end_col': merged_data.shape[1] - 1,
                    'duration_seconds': total_duration,
                    'expected_duration': self.expected_durations.get(video_type, 0),
                    'segments_info': segment_info,
                    'total_samples': merged_data.shape[1],
                    'channels': merged_data.shape[0]
                }
                
                expected_duration = self.expected_durations.get(video_type, 0)
                logging.info(f"{video_type}合并完成: {merged_data.shape[0]}通道 x {merged_data.shape[1]}时间点 "
                           f"({total_duration:.1f}秒), 来自{len(all_data_parts)}个段落")
                
                # 检查时长是否符合预期
                if abs(total_duration - expected_duration) > 5:  # 允许5秒误差
                    logging.warning(f"{video_type}时长不符合预期! "
                                 f"实际={total_duration:.1f}秒, 预期={expected_duration}秒")
        else:
            # 单个触发器对，不需要合并
            logging.info(f"{video_type}配置了{len(trigger_pairs)}个触发器对，不需要合并")
            for segment in segments:
                video_num = segment['video_num']
                # latency值直接作为列索引（时间点索引）
                start_col = segment['start_latency'] - 1  # 转换为0-based索引
                end_col = segment['end_latency'] - 1
                
                # 确保索引在有效范围内
                start_col = max(0, start_col)
                end_col = min(eeg_data.shape[1] - 1, end_col)
                
                if start_col < end_col:
                    # 提取所有通道在指定时间范围内的数据
                    segment_data = eeg_data[:, start_col:end_col+1]
                    extracted_segments[video_type] = {
                        'data': segment_data,
                        'start_col': start_col,
                        'end_col': end_col,
                        'duration_seconds': segment_data.shape[1] / self.sampling_rate,
                        'expected_duration': self.expected_durations.get(video_type, 0),
                        'trigger_pair': segment['trigger_pair'],
                        'channels': segment_data.shape[0],
                        'time_points': segment_data.shape[1]
                    }
                    
                    actual_duration = segment_data.shape[1] / self.sampling_rate
                    expected_duration = self.expected_durations.get(video_type, 0)
                    
                    logging.info(f"提取{video_type}数据: {segment_data.shape[0]}通道 x {segment_data.shape[1]}时间点, "
                              f"实际时长={actual_duration:.1f}秒, 预期时长={expected_duration}秒, "
                              f"触发器: {segment['trigger_pair']}")
                    
                    # 检查时长是否符合预期
                    if abs(actual_duration - expected_duration) > 5:  # 允许5秒误差
                        logging.warning(f"{video_type}时长不符合预期! "
                                     f"实际={actual_duration:.1f}秒, 预期={expected_duration}秒")
        
        return extracted_segments
    
    def save_extracted_data(self, extracted_segments, subject_id, output_dir):
        """
        保存提取的数据
        
        Args:
            extracted_segments (dict): 提取的数据段
            subject_id (str): 被试ID
            output_dir (str): 输出目录
        """
        # 检查并创建必要的目录
        base_dir = Path(output_dir)
        subject_dir = base_dir / subject_id
        
        # 确保基础目录存在
        base_dir.mkdir(parents=True, exist_ok=True)
        
        # 检查被试目录是否存在，如果不存在则创建
        if not subject_dir.exists():
            subject_dir.mkdir(parents=True, exist_ok=True)
            logging.info(f"创建被试目录: {subject_dir}")
        else:
            logging.info(f"被试目录已存在: {subject_dir}")
        
        for video_name, segment_info in extracted_segments.items():
            # 保存为CSV文件
            output_file = subject_dir / f"{subject_id}_{video_name}_extracted.csv"
            
            # 将多通道数据转换为DataFrame并保存
            # 数据格式: channels x time_points -> 每一行是一个通道
            data = segment_info['data']
            if len(data.shape) == 2:
                # 不转置数据，直接保存，使每行为一个通道，每列为一个时间点
                df = pd.DataFrame(data)
                # 设置行索引为通道名
                df.index = [f'channel_{i+1}' for i in range(data.shape[0])]
            else:
                # 如果是一维数据，保持原有格式
                df = pd.DataFrame({'eeg_data': data})
            
            df.to_csv(output_file, index=True)
            
            logging.info(f"保存 {video_name} 数据到: {output_file} "
                        f"(形状: {data.shape})")
            
            # 保存元数据
            metadata_file = subject_dir / f"{subject_id}_{video_name}_metadata.txt"
            with open(metadata_file, 'w', encoding='utf-8') as f:
                f.write(f"被试ID: {subject_id}\n")
                f.write(f"视频: {video_name}\n")
                
                if len(data.shape) == 2:
                    f.write(f"通道数: {data.shape[0]}\n")
                    f.write(f"时间点数: {data.shape[1]}\n")
                    f.write(f"数据形状: {data.shape[0]} 通道 x {data.shape[1]} 时间点\n")
                else:
                    f.write(f"数据点数: {len(data)}\n")
                
                f.write(f"采样率: {self.sampling_rate} Hz\n")
                f.write(f"实际时长: {segment_info['duration_seconds']:.2f} 秒\n")
                f.write(f"预期时长: {segment_info['expected_duration']} 秒\n")
                
                # 使用新的键名
                if 'start_col' in segment_info:
                    f.write(f"开始列索引: {segment_info['start_col']}\n")
                    f.write(f"结束列索引: {segment_info['end_col']}\n")
                elif 'start_idx' in segment_info:
                    f.write(f"开始索引: {segment_info['start_idx']}\n")
                    f.write(f"结束索引: {segment_info['end_idx']}\n")
                
                # 如果是合并的视频（有segments_info），添加合并信息
                if 'segments_info' in segment_info:
                    f.write(f"\n数据合并信息: 来自{len(segment_info['segments_info'])}个段落\n")
                    f.write(f"总时间点数: {segment_info['total_samples']}\n")
                    if 'channels' in segment_info:
                        f.write(f"通道数: {segment_info['channels']}\n")
                    f.write(f"\n各段落详细信息:\n")
                    for i, seg_info in enumerate(segment_info['segments_info']):
                        f.write(f"  段落{i+1}:\n")
                        f.write(f"    触发器: {seg_info['trigger_pair']}\n")
                        f.write(f"    开始时间戳: {seg_info['start_latency']}\n")
                        f.write(f"    结束时间戳: {seg_info['end_latency']}\n")
                        f.write(f"    持续时间: {seg_info['duration_seconds']:.2f}秒\n\n")
                else:
                    # 单段视频的正常处理
                    if 'trigger_pair' in segment_info:
                        f.write(f"触发器: {segment_info['trigger_pair']}\n")
                    if 'channels' in segment_info:
                        f.write(f"通道数: {segment_info['channels']}\n")
                    if 'time_points' in segment_info:
                        f.write(f"时间点数: {segment_info['time_points']}\n")
    
    def process_subject(self, events_file_path, eeg_file_path, subject_id, output_dir, video_type):
        """
        处理单个被试的数据
        
        Args:
            events_file_path (str): events文件路径
            eeg_file_path (str): EEG数据文件路径
            subject_id (str): 被试ID
            output_dir (str): 输出目录
            video_type (str): 视频类型
        """
        logging.info(f"开始处理被试: {subject_id}")
        
        # 读取events文件
        triggers = self.read_events_file(events_file_path)
        if not triggers:
            logging.error(f"无法读取触发器数据: {events_file_path}")
            return False
        
        # 查找视频段
        segments = self.find_video_segments(triggers, video_type)
        if not segments:
            logging.error(f"未找到有效的视频段: {events_file_path}")
            return False
        
        # 读取EEG数据
        eeg_data = self.read_eeg_data(eeg_file_path)
        if eeg_data is None:
            logging.error(f"无法读取EEG数据: {eeg_file_path}")
            return False
        
        # 提取数据段
        extracted_segments = self.extract_segments(eeg_data, segments, video_type)
        if not extracted_segments:
            logging.error(f"未能提取到有效数据段")
            return False
        
        # 保存数据
        self.save_extracted_data(extracted_segments, subject_id, output_dir)
        
        logging.info(f"被试 {subject_id} 处理完成")
        return True

def main():
    """主函数"""
    # 初始化提取器
    extractor = EEGSegmentExtractor(sampling_rate=500)
    
    # 输出目录
    output_dir = "F:/eye_eeg/data_jiequ"
    
    # 被试S01的文件路径配置
    subject_id = "S01"
    
    # 需要处理的文件列表
    file_configs = [
        {
            'events_file': "H:/EEG_EyeTracking/Ages 14-17 (n=26)/S01/pipei/video1/oip_S01005_events.csv",
            'eeg_file': "H:\EEG_EyeTracking/Ages 14-17 (n=26)\S01\pipei/video1/oip_S01005.csv",
            'video_type': 'video1'
        },
        {
            'events_file': "H:/EEG_EyeTracking/Ages 14-17 (n=26)/S01/pipei/video2/gip_S01007_events.csv", 
            'eeg_file': "H:\EEG_EyeTracking/Ages 14-17 (n=26)\S01\pipei/video2/gip_S01007.csv",
            'video_type': 'video2'
        },
        {
            'events_file': "H:/EEG_EyeTracking/Ages 14-17 (n=26)/S01/pipei/video3/oip_S01009_events.csv",
            'eeg_file': "H:\EEG_EyeTracking/Ages 14-17 (n=26)\S01\pipei/video3/oip_S01009.csv", 
            'video_type': 'video3'
        }
    ]
    
    logging.info("开始EEG数据提取任务")
    
    # 处理每个视频的数据
    for i, config in enumerate(file_configs, 1):
        logging.info(f"\n处理第 {i} 个文件配置: {config['video_type']}")
        
        # 检查文件是否存在
        if not os.path.exists(config['events_file']):
            logging.warning(f"Events文件不存在: {config['events_file']}")
            continue
            
        if not os.path.exists(config['eeg_file']):
            logging.warning(f"EEG文件不存在: {config['eeg_file']}")
            continue
        
        # 为每个视频创建单独的处理
        video_subject_id = f"{subject_id}_{config['video_type']}"
        success = extractor.process_subject(
            config['events_file'],
            config['eeg_file'], 
            video_subject_id,
            output_dir,
            config['video_type']
        )
        
        if success:
            logging.info(f"{config['video_type']} 处理成功")
        else:
            logging.error(f"{config['video_type']} 处理失败")
    
    logging.info("EEG数据提取任务完成")

if __name__ == "__main__":
    main()