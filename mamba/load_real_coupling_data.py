"""
真实眼动-脑电耦合数据加载模块
支持用户提供的新数据格式
"""

import numpy as np
import pandas as pd
import re
import os
from datetime import datetime

def load_pupil_data(file_path):
    """
    加载瞳孔大小数据
    
    Args:
        file_path: 瞳孔数据文件路径
        
    Returns:
        timestamps: 时间戳数组
        pupil_sizes: 瞳孔大小数组
    """
    timestamps = []
    pupil_sizes = []
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            
        # 跳过注释行，找到数据开始位置
        data_started = False
        for line in lines:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            
            # 解析数据行：时间(秒) 瞳孔大小估计值
            parts = line.split()
            if len(parts) >= 2:
                try:
                    timestamp = float(parts[0])
                    pupil_size = float(parts[1])
                    timestamps.append(timestamp)
                    pupil_sizes.append(pupil_size)
                except ValueError:
                    continue
                    
        return np.array(timestamps), np.array(pupil_sizes)
        
    except Exception as e:
        print(f"加载瞳孔数据失败 {file_path}: {e}")
        return np.array([]), np.array([])

def load_eeg_parameters(file_path):
    """
    加载EEG参数数据
    
    Args:
        file_path: EEG参数文件路径
        
    Returns:
        dict: 包含时间点和对应参数的字典
    """
    eeg_data = {
        'timestamps': [],
        'offsets': [],
        'exponents': [],
        'center_frequencies': [],
        'amplitudes': [],
        'bandwidths': []
    }
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 提取非周期性分量（偏移和指数）
        offset_pattern = r'时间点\s+(\d+):\s*.*?偏移\(offset\):\s*([\d.-]+)'
        exponent_pattern = r'时间点\s+(\d+):\s*.*?指数\(exponent\):\s*([\d.-]+)'
        
        offset_matches = re.findall(offset_pattern, content, re.DOTALL)
        exponent_matches = re.findall(exponent_pattern, content, re.DOTALL)
        
        # 提取周期性分量（中心频率、幅度、带宽）
        peak_pattern = r'峰值\s+(\d+):\s*.*?中心频率\(CF\):\s*([\d.-]+).*?幅度\(PW\):\s*([\d.-]+).*?标准差\(BW\):\s*([\d.-]+)'
        peak_matches = re.findall(peak_pattern, content, re.DOTALL)
        
        # 处理非周期性分量
        time_points = set()
        offset_dict = {}
        exponent_dict = {}
        
        for time_point, offset in offset_matches:
            time_point = int(time_point)
            time_points.add(time_point)
            offset_dict[time_point] = float(offset)
            
        for time_point, exponent in exponent_matches:
            time_point = int(time_point)
            time_points.add(time_point)
            exponent_dict[time_point] = float(exponent)
        
        # 按时间点排序
        sorted_time_points = sorted(time_points)
        
        for tp in sorted_time_points:
            eeg_data['timestamps'].append(tp)
            eeg_data['offsets'].append(offset_dict.get(tp, 0.0))
            eeg_data['exponents'].append(exponent_dict.get(tp, 0.0))
            
            # 对于周期性分量，取第一个峰值的参数（如果存在）
            if peak_matches:
                # 简化处理：使用第一个峰值的参数
                _, cf, pw, bw = peak_matches[0]
                eeg_data['center_frequencies'].append(float(cf))
                eeg_data['amplitudes'].append(float(pw))
                eeg_data['bandwidths'].append(float(bw))
            else:
                eeg_data['center_frequencies'].append(0.0)
                eeg_data['amplitudes'].append(0.0)
                eeg_data['bandwidths'].append(0.0)
        
        # 转换为numpy数组
        for key in eeg_data:
            eeg_data[key] = np.array(eeg_data[key])
            
        return eeg_data
        
    except Exception as e:
        print(f"加载EEG参数失败 {file_path}: {e}")
        return None

def synchronize_data(pupil_timestamps, pupil_data, eeg_data):
    """
    同步眼动和脑电数据
    
    Args:
        pupil_timestamps: 瞳孔数据时间戳
        pupil_data: 瞳孔数据
        eeg_data: EEG参数数据
        
    Returns:
        synchronized_data: 同步后的数据矩阵
        timestamps: 同步后的时间戳
    """
    if eeg_data is None or len(pupil_timestamps) == 0:
        return None, None
    
    # 创建时间对齐
    # 假设EEG时间点是整数秒，瞳孔数据也是按秒采样
    eeg_timestamps = eeg_data['timestamps']
    
    # 找到共同的时间范围
    min_time = max(pupil_timestamps.min(), eeg_timestamps.min())
    max_time = min(pupil_timestamps.max(), eeg_timestamps.max())
    
    # 创建同步的时间网格
    sync_timestamps = []
    sync_pupil = []
    sync_offsets = []
    sync_exponents = []
    sync_cfs = []
    sync_amplitudes = []
    sync_bandwidths = []
    
    for t in range(int(min_time), int(max_time) + 1):
        # 找到最接近的瞳孔数据点
        pupil_idx = np.argmin(np.abs(pupil_timestamps - t))
        if np.abs(pupil_timestamps[pupil_idx] - t) <= 1.0:  # 1秒容差
            # 找到对应的EEG数据点
            eeg_idx = np.where(eeg_timestamps == t)[0]
            if len(eeg_idx) > 0:
                eeg_idx = eeg_idx[0]
                sync_timestamps.append(t)
                sync_pupil.append(pupil_data[pupil_idx])
                sync_offsets.append(eeg_data['offsets'][eeg_idx])
                sync_exponents.append(eeg_data['exponents'][eeg_idx])
                sync_cfs.append(eeg_data['center_frequencies'][eeg_idx])
                sync_amplitudes.append(eeg_data['amplitudes'][eeg_idx])
                sync_bandwidths.append(eeg_data['bandwidths'][eeg_idx])
    
    if len(sync_timestamps) == 0:
        return None, None
    
    # 组合数据 - 只使用前三个特征
    synchronized_data = np.column_stack([
        sync_pupil,
        sync_offsets,
        sync_exponents
    ])
    
    return synchronized_data, np.array(sync_timestamps)

def create_feature_matrix(all_data_list):
    """
    创建特征矩阵
    
    Args:
        all_data_list: 所有视频的数据列表
        
    Returns:
        feature_matrix: 特征矩阵
    """
    if not all_data_list:
        return None
    
    # 合并所有数据
    combined_data = np.vstack(all_data_list)
    return combined_data

def preprocess_data(data):
    """
    数据预处理
    
    Args:
        data: 原始数据矩阵
        
    Returns:
        processed_data: 处理后的数据矩阵
    """
    if data is None:
        return None
    
    # 处理NaN和无穷值
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    
    # 移除异常值（3-sigma规则）
    for col in range(data.shape[1]):
        column_data = data[:, col]
        mean_val = np.mean(column_data)
        std_val = np.std(column_data)
        
        # 3-sigma范围
        lower_bound = mean_val - 3 * std_val
        upper_bound = mean_val + 3 * std_val
        
        # 替换异常值为边界值
        data[:, col] = np.clip(column_data, lower_bound, upper_bound)
    
    return data

def load_and_prepare_data():
    """
    加载并准备眼动-脑电耦合数据
    
    Returns:
        data: numpy array, 形状为 (n_samples, n_features)
        feature_names: list, 特征名称列表
        metadata: dict, 元数据信息
    """
    try:
        # 定义数据文件路径
        pupil_files = [
            "F:/GCD-CMR-main/pupil_size_data_A00053375_Video1_SMP_100s_20251012_115608.log",
            "F:/GCD-CMR-main/pupil_size_data_A00053375_Video2_SMP_280s_20251012_115608.log", 
            "F:/GCD-CMR-main/pupil_size_data_A00053375_Video3_SMP_274s_20251012_115609.log"
        ]
        
        eeg_files = [
            "F:/eye_eeg/logs/channel_parameters_A00053375_Video1_EEG_20251012_111452.log",
            "F:/eye_eeg/logs/channel_parameters_A00053375_Video2_EEG_20251012_113659.log",
            "F:/eye_eeg/logs/channel_parameters_A00053375_Video3_EEG_20251012_114641.log"
        ]
        
        # 检查文件是否存在
        for file_path in pupil_files + eeg_files:
            if not os.path.exists(file_path):
                print(f"文件不存在: {file_path}")
                return None, None, None
        
        all_data = []
        
        # 加载每个视频的数据
        for i, (pupil_file, eeg_file) in enumerate(zip(pupil_files, eeg_files)):
            print(f"加载视频 {i+1} 数据...")
            
            # 加载瞳孔数据
            pupil_timestamps, pupil_sizes = load_pupil_data(pupil_file)
            if len(pupil_timestamps) == 0:
                print(f"视频 {i+1} 瞳孔数据加载失败")
                continue
            
            # 加载EEG数据
            eeg_data = load_eeg_parameters(eeg_file)
            if eeg_data is None:
                print(f"视频 {i+1} EEG数据加载失败")
                continue
            
            # 同步数据
            sync_data, sync_timestamps = synchronize_data(pupil_timestamps, pupil_sizes, eeg_data)
            if sync_data is not None:
                all_data.append(sync_data)
                print(f"视频 {i+1} 同步数据形状: {sync_data.shape}")
        
        if not all_data:
            print("没有成功加载任何数据")
            return None, None, None
        
        # 创建特征矩阵
        feature_matrix = create_feature_matrix(all_data)
        
        # 数据预处理
        processed_data = preprocess_data(feature_matrix)
        
        # 特征名称
        feature_names = [
        'Pupil_Size',
        'EEG_Offset',
        'EEG_Exponent'
    ]
        
        # 元数据
        metadata = {
            'n_videos': len(all_data),
            'total_samples': processed_data.shape[0] if processed_data is not None else 0,
            'n_features': len(feature_names),
            'data_source': 'real_eye_eeg_coupling',
            'load_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
        print(f"数据加载完成!")
        print(f"总样本数: {metadata['total_samples']}")
        print(f"特征数: {metadata['n_features']}")
        print(f"特征名称: {feature_names}")
        
        return processed_data, feature_names, metadata
        
    except Exception as e:
        print(f"数据加载过程中出错: {e}")
        return None, None, None

def load_and_prepare_data_by_video():
    """
    按视频分别加载并准备眼动-脑电耦合数据
    
    Returns:
        video_data: dict, 每个视频的数据 {'video1': data1, 'video2': data2, 'video3': data3}
        feature_names: list, 特征名称列表
        metadata: dict, 元数据信息
    """
    try:
        # 定义数据文件路径
        pupil_files = [
            "F:/GCD-CMR-main/pupil_size_data_A00053375_Video1_SMP_100s_20251014_212035.log",
            "F:/GCD-CMR-main/pupil_size_data_A00053375_Video2_SMP_280s_20251014_212036.log", 
            "F:/GCD-CMR-main/pupil_size_data_A00053375_Video3_SMP_274s_20251014_212036.log"
        ]
        
        eeg_files = [
            "F:/eye_eeg/logs/channel_parameters_A00053375_Video1_EEG_20251012_111452.log",
            "F:/eye_eeg/logs/channel_parameters_A00053375_Video2_EEG_20251012_113659.log",
            "F:/eye_eeg/logs/channel_parameters_A00053375_Video3_EEG_20251012_114641.log"
        ]
        
        # 检查文件是否存在
        for file_path in pupil_files + eeg_files:
            if not os.path.exists(file_path):
                print(f"文件不存在: {file_path}")
                return None, None, None
        
        video_data = {}
        video_names = ['video1', 'video2', 'video3']
        
        # 加载每个视频的数据
        for i, (pupil_file, eeg_file) in enumerate(zip(pupil_files, eeg_files)):
            print(f"加载视频 {i+1} 数据...")
            
            # 加载瞳孔数据
            pupil_timestamps, pupil_sizes = load_pupil_data(pupil_file)
            if len(pupil_timestamps) == 0:
                print(f"视频 {i+1} 瞳孔数据加载失败")
                continue
            
            # 加载EEG数据
            eeg_data = load_eeg_parameters(eeg_file)
            if eeg_data is None:
                print(f"视频 {i+1} EEG数据加载失败")
                continue
            
            # 同步数据
            sync_data, sync_timestamps = synchronize_data(pupil_timestamps, pupil_sizes, eeg_data)
            if sync_data is not None:
                # 创建特征矩阵
                feature_matrix = create_feature_matrix([sync_data])
                # 数据预处理
                processed_data = preprocess_data(feature_matrix)
                
                if processed_data is not None:
                    video_data[video_names[i]] = processed_data
                    print(f"视频 {i+1} 处理后数据形状: {processed_data.shape}")
        
        if not video_data:
            print("没有成功加载任何数据")
            return None, None, None
        
        # 特征名称
        feature_names = [
        'Pupil_Size',
        'EEG_Offset',
        'EEG_Exponent'
    ]
        
        # 元数据
        metadata = {
            'n_videos': len(video_data),
            'video_names': list(video_data.keys()),
            'video_samples': {name: data.shape[0] for name, data in video_data.items()},
            'n_features': len(feature_names),
            'data_source': 'real_eye_eeg_coupling_by_video',
            'load_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
        print(f"按视频数据加载完成!")
        for video_name, data in video_data.items():
            print(f"{video_name}: {data.shape[0]} 样本")
        print(f"特征数: {metadata['n_features']}")
        print(f"特征名称: {feature_names}")
        
        return video_data, feature_names, metadata
        
    except Exception as e:
        print(f"数据加载过程中出错: {e}")
        return None, None, None

# 测试代码
if __name__ == "__main__":
    print("测试真实数据加载...")
    data, feature_names, metadata = load_and_prepare_data()
    
    if data is not None:
        print(f"成功加载数据，形状: {data.shape}")
        print(f"特征名称: {feature_names}")
        print(f"元数据: {metadata}")
        
        # 显示数据统计信息
        print("\n数据统计:")
        for i, name in enumerate(feature_names):
            col_data = data[:, i]
            print(f"{name}: 均值={np.mean(col_data):.4f}, 标准差={np.std(col_data):.4f}, 范围=[{np.min(col_data):.4f}, {np.max(col_data):.4f}]")
    else:
        print("数据加载失败")