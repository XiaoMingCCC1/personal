#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
批量提取眼动数据脚本
从四个年龄组目录中提取所有被试的视频观看片段眼动数据

Author: Assistant
Date: 2024
"""

import os
import pandas as pd
import numpy as np
import shutil
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import logging

# 配置日志
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('batch_eyetracking_extraction.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# 数据源目录配置
SOURCE_DIRS = [
    r"H:\EEG_EyeTracking\6-9岁（n=24）",
    r"H:\EEG_EyeTracking\Ages 10-11 (n=21)",
    r"H:\EEG_EyeTracking\Ages 12-13 (n=22)",
    r"H:\EEG_EyeTracking\Ages 14-17 (n=26)"
]

# 输出目录
OUTPUT_BASE_DIR = r"F:\eye_eeg\data_jiequ"

# 视频配置（不再包含固定触发器，触发器将动态识别）
VIDEO_CONFIGS = {
    'video1': {
        'expected_duration': 100,  # 预期时长（秒）
        'sampling_rate': 120,
        'trigger_range': (80, 110)
    },
    'video2': {
        'expected_duration': 280.0,  # 预期时长（秒）
        'sampling_rate': 120,
        'trigger_range': (80, 110)
    },
    'video3': {
        'expected_duration': 274.787,  # 预期时长（秒）
        'sampling_rate': 120,
        'trigger_range': (80, 110)
    }
}


class EyeTrackingExtractor:
    """眼动数据提取器"""
    
    def __init__(self, video_config: Dict):
        self.expected_duration = video_config['expected_duration']
        self.sampling_rate = video_config['sampling_rate']
        self.trigger_range = video_config.get('trigger_range', (80, 110))
    
    def parse_events_file(self, events_path: str) -> List[Tuple[int, int]]:
        """动态解析Events文件，智能识别触发器对，返回多个时间段"""
        try:
            segments = []
            
            # 收集所有触发器事件
            trigger_events = []
            
            with open(events_path, 'r', encoding='utf-8', errors='ignore') as f:
                for line in f:
                    if not line.strip():
                        continue
                    
                    # 查找UserEvent行
                    if line.startswith('UserEvent'):
                        parts = line.strip().split('\t')
                        if len(parts) >= 5:
                            try:
                                time_val = int(parts[3])
                                desc = parts[4]
                                
                                # 提取Message中的触发器数值
                                if "# Message:" in desc:
                                    trigger_value = desc.split("# Message:")[-1].strip()
                                    if trigger_value.isdigit():
                                        trigger_num = int(trigger_value)
                                        # 只关注80-110范围的触发器（视频相关触发器）
                                        if 80 <= trigger_num <= 110:
                                            trigger_events.append((time_val, trigger_num))
                                            logger.debug(f"找到视频触发器 {trigger_num} at {time_val}")
                                        
                            except ValueError:
                                continue
            
            # 按时间排序触发器事件
            trigger_events.sort(key=lambda x: x[0])
            
            if not trigger_events:
                logger.warning("未找到任何视频触发器事件")
                return []
            
            logger.info(f"找到 {len(trigger_events)} 个视频触发器事件: {[t[1] for t in trigger_events]}")
            
            # 特殊处理：对于video1，寻找最接近100秒的单个片段
            if self.expected_duration == 100:
                logger.info("检测到video1，使用特殊策略寻找约100秒的片段")
                
                best_segment = None
                best_diff = float('inf')
                
                # 尝试所有可能的配对
                for i in range(len(trigger_events)):
                    for j in range(i + 1, len(trigger_events)):
                        start_time, start_trigger = trigger_events[i]
                        end_time, end_trigger = trigger_events[j]
                        duration = (end_time - start_time) / 1_000_000.0
                        
                        # 寻找最接近100秒的片段
                        diff = abs(duration - 100)
                        logger.debug(f"测试配对 {start_trigger}-{end_trigger}: {duration:.1f}秒 (差异: {diff:.1f}秒)")
                        
                        if diff < best_diff and 80 <= duration <= 120:  # 允许20秒误差
                            best_diff = diff
                            best_segment = (start_time, end_time, start_trigger, end_trigger, duration)
                            logger.debug(f"更新最佳配对: {start_trigger}-{end_trigger}, {duration:.1f}秒")
                
                if best_segment:
                    start_time, end_time, start_trigger, end_trigger, duration = best_segment
                    segments.append((start_time, end_time))
                    logger.info(f"video1识别到最佳触发器对: {start_trigger}-{end_trigger}, 持续: {duration:.1f}秒")
                    # 对于video1，只返回这一个片段，不继续处理其他触发器
                    return segments
                else:
                    logger.warning("video1未找到合适的100秒片段")
            
            else:
                # 对于其他视频，使用相邻配对策略识别多个独立片段
                logger.info("使用相邻配对策略识别多个视频片段")
                
                # 按时间顺序进行相邻配对
                for i in range(0, len(trigger_events) - 1, 2):
                    if i + 1 < len(trigger_events):
                        start_time, start_trigger = trigger_events[i]
                        end_time, end_trigger = trigger_events[i + 1]
                        duration = (end_time - start_time) / 1_000_000.0
                        
                        # 检查时间间隔是否合理（30-350秒之间）
                        if 30 <= duration <= 350:
                            segments.append((start_time, end_time))
                            logger.info(f"识别到触发器对: {start_trigger}-{end_trigger}, 时间段: [{start_time}, {end_time}], 持续: {duration:.1f}秒")
                        else:
                            logger.warning(f"触发器对 {start_trigger}-{end_trigger} 时长异常: {duration:.1f}秒，跳过")
                
                # 如果没有找到任何有效配对，尝试智能配对作为备用策略
                if not segments:
                    logger.warning("相邻配对未找到有效片段，尝试智能配对策略")
                    used_indices = set()
                    
                    for i in range(len(trigger_events)):
                        if i in used_indices:
                            continue
                            
                        start_time, start_trigger = trigger_events[i]
                        
                        # 寻找最近的未使用的结束触发器
                        for j in range(i + 1, len(trigger_events)):
                            if j in used_indices:
                                continue
                                
                            end_time, end_trigger = trigger_events[j]
                            duration = (end_time - start_time) / 1_000_000.0
                            
                            # 检查时间间隔是否合理
                            if 30 <= duration <= 350:
                                segments.append((start_time, end_time))
                                used_indices.add(i)
                                used_indices.add(j)
                                logger.info(f"智能配对识别到触发器对: {start_trigger}-{end_trigger}, 持续: {duration:.1f}秒")
                                break  # 找到配对就跳出内层循环
            
            # 按开始时间排序片段
            segments.sort(key=lambda x: x[0])
            
            if segments:
                total_duration = sum((end - start) for start, end in segments) / 1_000_000.0
                logger.info(f"总共找到 {len(segments)} 个视频片段，总时长: {total_duration:.1f}秒")
                
                # 验证时长是否合理
                if abs(total_duration - self.expected_duration) > self.expected_duration * 0.3:
                    logger.warning(f"总时长 {total_duration:.1f}秒 与预期时长 {self.expected_duration:.1f}秒 差异较大")
            else:
                logger.warning("未找到任何有效的触发器对")
            
            return segments
            
        except Exception as e:
            logger.error(f"解析Events文件失败 {events_path}: {e}")
            return []
    
    def extract_samples_data(self, samples_path: str, segments: List[Tuple[int, int]], output_path: str) -> bool:
        """提取并合并多个时间段的Samples数据"""
        try:
            if not segments:
                logger.warning("没有有效的时间段，跳过数据提取")
                return False
                
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            
            total_lines = 0
            extracted_lines = 0
            wrote_header = False
            
            # 计算总持续时间
            total_duration = sum((end - start) for start, end in segments) / 1_000_000.0
            
            with open(samples_path, 'r', encoding='utf-8', errors='ignore') as fin, \
                 open(output_path, 'w', encoding='utf-8') as fout:
                
                # 写入提取信息头部
                fout.write(f"## 提取的眼动数据片段（多段合并）\n")
                fout.write(f"## 片段数量: {len(segments)}\n")
                for i, (start, end) in enumerate(segments, 1):
                    fout.write(f"## 片段{i}: {start} - {end} (持续 {(end - start) / 1_000_000.0:.3f} 秒)\n")
                fout.write(f"## 总持续时间: {total_duration:.3f} 秒\n")
                fout.write(f"##\n")
                
                for line in fin:
                    if not line.strip():
                        continue
                    
                    # 保留表头
                    if not wrote_header and line.startswith('Time\tType\t'):
                        fout.write(line)
                        wrote_header = True
                        continue
                    
                    # 处理数据行
                    if line[0].isdigit():
                        total_lines += 1
                        parts = line.strip().split('\t')
                        if len(parts) >= 2:
                            try:
                                time_val = int(parts[0])
                                data_type = parts[1]
                                
                                # 筛选SMP数据且在任一时间段内
                                if data_type == 'SMP':
                                    for start_time, end_time in segments:
                                        if start_time <= time_val <= end_time:
                                            fout.write(line)
                                            extracted_lines += 1
                                            break  # 找到匹配的时间段就跳出循环
                            except ValueError:
                                continue
            
            logger.info(f"眼动数据提取完成: {extracted_lines}/{total_lines} 行，合并了 {len(segments)} 个片段")
            return True
            
        except Exception as e:
            logger.error(f"提取眼动数据失败: {e}")
            return False


class BatchProcessor:
    """批量处理器"""
    
    def __init__(self):
        self.total_subjects = 0
        self.processed_subjects = 0
        self.failed_subjects = []
        
    def find_subjects(self, source_dir: str) -> List[str]:
        """查找指定目录下的所有被试"""
        subjects = []
        try:
            if os.path.exists(source_dir):
                for item in os.listdir(source_dir):
                    subject_path = os.path.join(source_dir, item)
                    if os.path.isdir(subject_path) and item.startswith('A'):
                        # 检查pipei目录是否存在
                        pipei_path = os.path.join(subject_path, 'pipei')
                        if not os.path.exists(pipei_path):
                            # 尝试在子目录中查找pipei
                            for subitem in os.listdir(subject_path):
                                sub_path = os.path.join(subject_path, subitem)
                                if os.path.isdir(sub_path):
                                    pipei_path = os.path.join(sub_path, 'pipei')
                                    if os.path.exists(pipei_path):
                                        break
                        
                        if os.path.exists(pipei_path):
                            subjects.append(item)
                            logger.debug(f"找到被试 {item}，pipei目录: {pipei_path}")
                        else:
                            logger.warning(f"被试 {item} 没有pipei目录")
            else:
                logger.warning(f"源目录不存在: {source_dir}")
        except Exception as e:
            logger.error(f"查找被试失败 {source_dir}: {e}")
        
        return subjects
    
    def get_pipei_path(self, subject_path: str) -> Optional[str]:
        """获取被试的pipei目录路径"""
        # 首先检查直接的pipei目录
        pipei_path = os.path.join(subject_path, 'pipei')
        if os.path.exists(pipei_path):
            return pipei_path
        
        # 如果不存在，检查子目录中的pipei
        try:
            for item in os.listdir(subject_path):
                sub_path = os.path.join(subject_path, item)
                if os.path.isdir(sub_path):
                    pipei_path = os.path.join(sub_path, 'pipei')
                    if os.path.exists(pipei_path):
                        return pipei_path
        except Exception as e:
            logger.error(f"查找pipei目录失败 {subject_path}: {e}")
        
        return None
    
    def get_video_files(self, video_dir: str) -> Dict[str, str]:
        """获取视频目录下的眼动文件"""
        files = {
            'events_txt': None,
            'samples_txt': None
        }
        
        try:
            if os.path.exists(video_dir):
                for file in os.listdir(video_dir):
                    file_path = os.path.join(video_dir, file)
                    if os.path.isfile(file_path):
                        if file.endswith('Events.txt'):
                            files['events_txt'] = file_path
                        elif file.endswith('Samples.txt'):
                            files['samples_txt'] = file_path
        except Exception as e:
            logger.error(f"获取视频文件失败 {video_dir}: {e}")
        
        return files
    
    def process_subject_video(self, subject_id: str, video_name: str, video_dir: str, output_dir: str) -> bool:
        """处理单个被试的单个视频眼动数据"""
        logger.info(f"处理 {subject_id} - {video_name} 眼动数据")
        
        # 获取视频配置
        video_config = VIDEO_CONFIGS.get(video_name)
        if not video_config:
            logger.error(f"未知的视频类型: {video_name}")
            return False
        
        # 获取文件路径
        files = self.get_video_files(video_dir)
        
        # 检查必需的眼动文件
        if not files['events_txt'] or not files['samples_txt']:
            logger.warning(f"缺少眼动文件: {video_dir}")
            logger.debug(f"Events文件: {files['events_txt']}")
            logger.debug(f"Samples文件: {files['samples_txt']}")
            return False
        
        # 创建输出目录
        subject_output_dir = os.path.join(output_dir, subject_id, "眼动")
        os.makedirs(subject_output_dir, exist_ok=True)
        
        # 处理眼动数据
        extractor = EyeTrackingExtractor(video_config)
        
        # 解析事件文件获取所有时间段
        segments = extractor.parse_events_file(files['events_txt'])
        
        if not segments:
            logger.error(f"无法找到 {video_name} 的触发器时间段")
            return False
        
        # 提取眼动数据
        output_file = os.path.join(subject_output_dir, f"{subject_id}_{video_name}_eyetracking.txt")
        success = extractor.extract_samples_data(files['samples_txt'], segments, output_file)
        
        if success:
            logger.info(f"成功提取 {subject_id} - {video_name} 眼动数据")
        else:
            logger.error(f"提取 {subject_id} - {video_name} 眼动数据失败")
        
        return success
    
    def process_single_video(self, subject_id: str, video_name: str) -> bool:
        """处理单个被试的单个视频"""
        logger.info(f"开始处理 {subject_id} 的 {video_name}")
        
        # 查找被试目录
        subject_found = False
        for source_dir in SOURCE_DIRS:
            if not os.path.exists(source_dir):
                continue
                
            subject_path = os.path.join(source_dir, subject_id)
            if os.path.exists(subject_path):
                subject_found = True
                logger.info(f"找到被试目录: {subject_path}")
                
                # 获取pipei路径
                pipei_path = self.get_pipei_path(subject_path)
                if not pipei_path:
                    logger.error(f"未找到 {subject_id} 的pipei目录")
                    return False
                
                # 构建视频目录路径
                video_dir = os.path.join(pipei_path, f"{subject_id}_{video_name.title()}")
                if not os.path.exists(video_dir):
                    logger.error(f"视频目录不存在: {video_dir}")
                    return False
                
                # 处理视频
                return self.process_subject_video(subject_id, video_name, video_dir, OUTPUT_BASE_DIR)
        
        if not subject_found:
            logger.error(f"未找到被试 {subject_id}")
            return False
        
        return False
    
    def process_subject(self, subject_id: str, source_dir: str, output_dir: str) -> bool:
        """处理单个被试的所有视频"""
        logger.info(f"开始处理被试: {subject_id}")
        
        subject_path = os.path.join(source_dir, subject_id)
        pipei_path = self.get_pipei_path(subject_path)
        
        if not pipei_path:
            logger.error(f"找不到被试 {subject_id} 的pipei目录")
            return False
        
        success_count = 0
        total_videos = 0
        
        # 处理每个视频
        for video_name in VIDEO_CONFIGS.keys():
            video_dir = os.path.join(pipei_path, video_name)
            
            if os.path.exists(video_dir):
                total_videos += 1
                if self.process_subject_video(subject_id, video_name, video_dir, output_dir):
                    success_count += 1
            else:
                logger.debug(f"视频目录不存在: {video_dir}")
        
        logger.info(f"被试 {subject_id} 处理完成: {success_count}/{total_videos} 个视频成功")
        return success_count > 0
    
    def run(self):
        """运行批量处理"""
        logger.info("开始批量眼动数据提取")
        logger.info(f"输出目录: {OUTPUT_BASE_DIR}")
        
        # 创建输出目录
        os.makedirs(OUTPUT_BASE_DIR, exist_ok=True)
        
        # 处理每个源目录
        for source_dir in SOURCE_DIRS:
            logger.info(f"处理源目录: {source_dir}")
            
            # 查找被试
            subjects = self.find_subjects(source_dir)
            logger.info(f"找到 {len(subjects)} 个被试")
            
            self.total_subjects += len(subjects)
            
            # 处理每个被试
            for subject_id in subjects:
                try:
                    if self.process_subject(subject_id, source_dir, OUTPUT_BASE_DIR):
                        self.processed_subjects += 1
                    else:
                        self.failed_subjects.append(subject_id)
                except Exception as e:
                    logger.error(f"处理被试 {subject_id} 时出错: {e}")
                    self.failed_subjects.append(subject_id)
        
        # 输出处理结果
        logger.info("=" * 60)
        logger.info("批量眼动数据提取完成")
        logger.info(f"总被试数: {self.total_subjects}")
        logger.info(f"成功处理: {self.processed_subjects}")
        logger.info(f"失败数量: {len(self.failed_subjects)}")
        
        if self.failed_subjects:
            logger.info(f"失败的被试: {', '.join(self.failed_subjects)}")
        
        logger.info("=" * 60)


def main():
    """主函数"""
    processor = BatchProcessor()
    processor.run()


if __name__ == "__main__":
    main()