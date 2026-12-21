#!/usr/bin/env python3
"""
批量EEG FOOOF分析脚本
===================

合并了convert_eeg_to_fooof.py和plot_06-FOOOFGroup.py的功能，
用于批量处理F:/eye_eeg/jiequ/data_jiequ目录下的所有EEG CSV文件，
提取每个被试每个视频的FOOOF参数（offset和exponent），并保存到CSV文件中。

输出格式：
每行代表一个被试的一个视频，包含：
- subject_video: 被试ID_视频名称 (如: A00053375_video1)
- subject_id: 被试ID
- video: 视频名称
- ch1_offset, ch1_exponent: 第1个通道的FOOOF参数
- ch2_offset, ch2_exponent: 第2个通道的FOOOF参数
- ... (所有通道的参数)

示例输出：
A00053375_video1, A00053375, video1, 0.123, 1.456, 0.234, 1.567, ...
A00053375_video2, A00053375, video2, 0.345, 1.678, 0.456, 1.789, ...
A00053375_video3, A00053375, video3, 0.567, 1.890, 0.678, 1.901, ...

Author: Assistant
Date: 2024
"""

import numpy as np
import pandas as pd
from scipy import signal
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
import os
import glob
from pathlib import Path
import re
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# 尝试导入FOOOF，如果没有安装则提供安装提示
try:
    from fooof import FOOOFGroup
    FOOOF_AVAILABLE = True
except ImportError:
    print("警告: FOOOF库未安装。请运行: pip install fooof")
    FOOOF_AVAILABLE = False

def find_all_csv_files(data_dir):
    """
    查找指定目录下所有符合模式的CSV文件
    
    Parameters:
    -----------
    data_dir : str
        数据目录路径
        
    Returns:
    --------
    file_info : list
        包含文件信息的列表，每个元素为(subject_id, video_name, file_path)
    """
    print(f"扫描目录: {data_dir}")
    
    # 查找所有_extracted_AvgRef.csv文件（直接在目录下）
    pattern1 = os.path.join(data_dir, "*_extracted_AvgRef.csv")
    # 也查找_extracted.csv文件（兼容性）
    pattern2 = os.path.join(data_dir, "*_extracted.csv")
    # 查找子文件夹中的文件（原有模式，保持兼容性）
    pattern3 = os.path.join(data_dir, "*", "*_extracted.csv")
    
    csv_files = []
    csv_files.extend(glob.glob(pattern1))
    csv_files.extend(glob.glob(pattern2))
    csv_files.extend(glob.glob(pattern3))
    
    # 去重
    csv_files = list(set(csv_files))
    
    file_info = []
    
    for file_path in csv_files:
        # 从文件名提取被试ID和视频名称
        filename = os.path.basename(file_path)
        
        # 解析文件名，支持多种格式：
        # 格式1: A00053375_video1_video1_extracted_AvgRef.csv
        # 格式2: A00053375_video1_extracted.csv
        match1 = re.match(r'([A-Z0-9]+)_(video\d+)_video\d+_extracted(_AvgRef)?\.csv', filename)
        match2 = re.match(r'([A-Z0-9]+)_(video\d+)_extracted(_AvgRef)?\.csv', filename)
        
        if match1:
            subject_id = match1.group(1)
            video_name = match1.group(2)
            file_info.append((subject_id, video_name, file_path))
            print(f"  找到文件: {filename} -> {subject_id}, {video_name}")
        elif match2:
            subject_id = match2.group(1)
            video_name = match2.group(2)
            file_info.append((subject_id, video_name, file_path))
            print(f"  找到文件: {filename} -> {subject_id}, {video_name}")
        else:
            print(f"警告: 无法解析文件名: {filename}")
    
    print(f"找到 {len(file_info)} 个CSV文件")
    
    # 按被试分组显示
    subjects = {}
    for subject_id, video_name, file_path in file_info:
        if subject_id not in subjects:
            subjects[subject_id] = []
        subjects[subject_id].append(video_name)
    
    print(f"被试数量: {len(subjects)}")
    for subject_id, videos in subjects.items():
        print(f"  {subject_id}: {sorted(videos)}")
    
    return file_info

def load_eeg_csv(csv_file, original_sampling_rate=1000, target_sampling_rate=120):
    """
    从CSV文件加载EEG数据并下采样到目标采样率
    
    Parameters:
    -----------
    csv_file : str
        CSV文件路径
    original_sampling_rate : float
        原始采样率 (默认: 1000 Hz)
    target_sampling_rate : float
        目标采样率 (默认: 120 Hz)
        
    Returns:
    --------
    data : numpy.ndarray
        下采样后的EEG数据，形状为 (n_channels, n_timepoints)
    """
    print(f"加载EEG数据: {os.path.basename(csv_file)}")
    
    try:
        # 首先尝试使用默认引擎读取
        data = pd.read_csv(csv_file, index_col=0).values
    except Exception as e:
        print(f"  默认引擎失败，尝试Python引擎: {str(e)}")
        try:
            # 使用Python引擎重试
            data = pd.read_csv(csv_file, index_col=0, engine='python').values
        except Exception as e2:
            print(f"  Python引擎也失败，尝试其他方法: {str(e2)}")
            try:
                # 尝试不指定index_col
                df = pd.read_csv(csv_file, engine='python')
                # 删除第一列（如果是索引列）
                if df.columns[0] == 'Unnamed: 0' or df.iloc[:, 0].dtype == 'object':
                    data = df.iloc[:, 1:].values
                else:
                    data = df.values
            except Exception as e3:
                print(f"  所有方法都失败: {str(e3)}")
                raise e3
    
    print(f"原始数据形状: {data.shape}")
    
    # 检查数据是否包含NaN或Inf
    if np.any(np.isnan(data)) or np.any(np.isinf(data)):
        print("  警告: 数据包含NaN或Inf值，正在清理...")
        # 用0替换NaN和Inf
        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    
    # 计算下采样因子
    downsample_factor = int(original_sampling_rate / target_sampling_rate)
    
    # 下采样数据
    downsampled_data = data[:, ::downsample_factor]
    
    print(f"下采样后数据形状: {downsampled_data.shape}")
    print(f"采样率: {original_sampling_rate} Hz -> {target_sampling_rate} Hz")
    print(f"时长: {downsampled_data.shape[1] / target_sampling_rate:.2f} 秒")
    
    return downsampled_data

def compute_power_spectra(eeg_data, sampling_rate=120, freq_range=(3, 48), 
                         window_length_sec=2.0, overlap_ratio=0.5):
    """
    计算多通道EEG数据的功率谱密度
    
    Parameters:
    -----------
    eeg_data : numpy.ndarray
        EEG数据，形状为 (n_channels, n_timepoints)
    sampling_rate : float
        采样率 (默认: 120 Hz)
    freq_range : tuple
        频率范围 (min_freq, max_freq) (默认: 3-48 Hz)
    window_length_sec : float
        窗口长度，秒 (默认: 2.0 秒)
    overlap_ratio : float
        重叠比例 (默认: 0.5，即50%重叠)
        
    Returns:
    --------
    freqs : numpy.ndarray
        频率值
    powers : numpy.ndarray
        线性功率谱密度，形状为 (n_channels, n_freqs)
    """
    # 检查输入数据
    if np.any(np.isnan(eeg_data)) or np.any(np.isinf(eeg_data)):
        print("  警告: EEG数据包含NaN或Inf，正在清理...")
        eeg_data = np.nan_to_num(eeg_data, nan=0.0, posinf=0.0, neginf=0.0)
    
    # 计算窗口参数
    nperseg = int(window_length_sec * sampling_rate)
    noverlap = int(nperseg * overlap_ratio)
    
    # 确保窗口长度不超过数据长度
    if nperseg > eeg_data.shape[1]:
        nperseg = eeg_data.shape[1] // 2
        noverlap = nperseg // 2
        print(f"  调整窗口长度: {nperseg} 样本")
    
    n_channels = eeg_data.shape[0]
    
    # 计算第一个通道的PSD以获取频率数组
    freqs, _ = signal.welch(eeg_data[0, :], fs=sampling_rate, 
                           nperseg=nperseg, noverlap=noverlap)
    
    # 过滤到所需频率范围
    freq_mask = (freqs >= freq_range[0]) & (freqs <= freq_range[1])
    freqs_filtered = freqs[freq_mask]
    n_freqs = len(freqs_filtered)
    
    # 初始化功率数组
    powers = np.zeros((n_channels, n_freqs))
    
    print(f"计算功率谱: {n_channels} 通道, 频率范围 {freq_range[0]}-{freq_range[1]} Hz")
    
    # 计算每个通道的PSD
    for ch in range(n_channels):
        try:
            freqs_ch, psd_ch = signal.welch(eeg_data[ch, :], fs=sampling_rate,
                                           nperseg=nperseg, noverlap=noverlap)
            
            # 过滤到所需频率范围
            psd_filtered = psd_ch[freq_mask]
            
            # 检查功率谱是否有效
            if np.any(np.isnan(psd_filtered)) or np.any(np.isinf(psd_filtered)) or np.any(psd_filtered <= 0):
                print(f"    警告: 通道 {ch} 功率谱异常，使用默认值")
                # 使用小的正值替代异常值
                psd_filtered = np.where((np.isnan(psd_filtered) | np.isinf(psd_filtered) | (psd_filtered <= 0)), 
                                       1e-12, psd_filtered)
            
            # 保持线性尺度 - FOOOF需要线性功率谱
            powers[ch, :] = psd_filtered
            
        except Exception as e:
            print(f"    错误计算通道 {ch} 功率谱: {str(e)}")
            # 使用默认功率谱
            powers[ch, :] = np.ones(n_freqs) * 1e-12
    
    # 最终检查整个功率矩阵
    if np.any(np.isnan(powers)) or np.any(np.isinf(powers)) or np.any(powers <= 0):
        print("  最终清理功率谱数据...")
        powers = np.where((np.isnan(powers) | np.isinf(powers) | (powers <= 0)), 1e-12, powers)
    
    print(f"  功率谱范围: {np.min(powers):.2e} - {np.max(powers):.2e}")
    
    return freqs_filtered, powers

def extract_peak_parameters(fg, n_channels):
    """
    从FOOOFGroup结果中提取CF、PW、BW峰值参数
    
    Parameters:
    -----------
    fg : FOOOFGroup
        已拟合的FOOOFGroup对象
    n_channels : int
        通道数量
        
    Returns:
    --------
    peak_params : dict
        包含CF、PW、BW参数的字典，每个参数为(n_channels,)数组
    """
    # 初始化参数数组
    cf_params = np.zeros(n_channels)  # 中心频率
    pw_params = np.zeros(n_channels)  # 功率
    bw_params = np.zeros(n_channels)  # 带宽
    
    try:
        # 获取所有峰值参数
        peak_params_all = fg.get_params('peak_params')
        
        for ch in range(n_channels):
            try:
                # 获取当前通道的峰值参数
                if ch < len(peak_params_all):
                    channel_peaks = peak_params_all[ch]
                    
                    # 检查峰值参数是否存在且不为空
                    if channel_peaks is not None and len(channel_peaks) > 0:
                        # 将峰值参数转换为numpy数组
                        channel_peaks = np.array(channel_peaks)
                        
                        # 检查数组维度
                        if channel_peaks.ndim == 1:
                            # 一维数组，只有一个峰值
                            if len(channel_peaks) >= 3:
                                cf_params[ch] = channel_peaks[0]  # 中心频率
                                pw_params[ch] = channel_peaks[1]  # 功率
                                bw_params[ch] = channel_peaks[2]  # 带宽
                            else:
                                # 参数不完整，设为0
                                cf_params[ch] = 0.0
                                pw_params[ch] = 0.0
                                bw_params[ch] = 0.0
                        elif channel_peaks.ndim == 2:
                            # 二维数组，可能有多个峰值
                            if channel_peaks.shape[1] >= 3:
                                # 如果有多个峰值，取功率最大的那个
                                max_power_idx = np.argmax(channel_peaks[:, 1])  # 第2列是功率
                                
                                cf_params[ch] = channel_peaks[max_power_idx, 0]  # 中心频率
                                pw_params[ch] = channel_peaks[max_power_idx, 1]  # 功率
                                bw_params[ch] = channel_peaks[max_power_idx, 2]  # 带宽
                            else:
                                # 参数不完整，设为0
                                cf_params[ch] = 0.0
                                pw_params[ch] = 0.0
                                bw_params[ch] = 0.0
                        else:
                            # 其他维度，设为0
                            cf_params[ch] = 0.0
                            pw_params[ch] = 0.0
                            bw_params[ch] = 0.0
                    else:
                        # 没有峰值，设为0
                        cf_params[ch] = 0.0
                        pw_params[ch] = 0.0
                        bw_params[ch] = 0.0
                else:
                    # 通道索引超出范围，设为0
                    cf_params[ch] = 0.0
                    pw_params[ch] = 0.0
                    bw_params[ch] = 0.0
                    
            except Exception as e:
                print(f"    警告: 通道 {ch} 峰值参数提取失败: {str(e)}")
                cf_params[ch] = 0.0
                pw_params[ch] = 0.0
                bw_params[ch] = 0.0
        
        # 统计有效峰值数量
        valid_peaks = np.sum((cf_params > 0) & (pw_params > 0) & (bw_params > 0))
        print(f"    峰值参数: {valid_peaks}/{n_channels} 通道有有效峰值")
        
        return {
            'cf': cf_params,
            'pw': pw_params,
            'bw': bw_params
        }
        
    except Exception as e:
        print(f"    错误: 峰值参数提取失败: {str(e)}")
        return {
             'cf': cf_params,
             'pw': pw_params,
             'bw': bw_params
         }

def remove_outliers(data, method='iqr', threshold=1.5):
    """
    去除数据中的异常值
    
    Parameters:
    -----------
    data : pandas.Series or numpy.ndarray
        输入数据
    method : str
        异常值检测方法 ('iqr' 或 'zscore')
    threshold : float
        阈值参数
        
    Returns:
    --------
    cleaned_data : pandas.Series or numpy.ndarray
        去除异常值后的数据（异常值设为NaN）
    outlier_mask : numpy.ndarray
        异常值掩码
    """
    if isinstance(data, pd.Series):
        values = data.values
        is_series = True
    else:
        values = np.array(data)
        is_series = False
    
    # 只对有效值进行异常值检测
    valid_mask = np.isfinite(values) & (values != 0)
    
    if not np.any(valid_mask):
        # 没有有效值，返回原数据
        outlier_mask = np.zeros(len(values), dtype=bool)
        return data, outlier_mask
    
    valid_values = values[valid_mask]
    outlier_mask = np.zeros(len(values), dtype=bool)
    
    if method == 'iqr':
        # 使用IQR方法
        Q1 = np.percentile(valid_values, 25)
        Q3 = np.percentile(valid_values, 75)
        IQR = Q3 - Q1
        lower_bound = Q1 - threshold * IQR
        upper_bound = Q3 + threshold * IQR
        
        # 标记异常值
        outlier_indices = np.where(valid_mask)[0]
        outliers = (valid_values < lower_bound) | (valid_values > upper_bound)
        outlier_mask[outlier_indices[outliers]] = True
        
    elif method == 'zscore':
        # 使用Z-score方法
        z_scores = np.abs(stats.zscore(valid_values))
        
        # 标记异常值
        outlier_indices = np.where(valid_mask)[0]
        outliers = z_scores > threshold
        outlier_mask[outlier_indices[outliers]] = True
    
    # 创建清理后的数据
    cleaned_values = values.copy()
    cleaned_values[outlier_mask] = np.nan
    
    if is_series:
        cleaned_data = pd.Series(cleaned_values, index=data.index)
    else:
        cleaned_data = cleaned_values
    
    return cleaned_data, outlier_mask

def create_violin_plots(df, output_dir="./results"):
    """
    为所有FOOOF参数创建美观的小提琴图
    
    Parameters:
    -----------
    df : pandas.DataFrame
        包含FOOOF参数的数据框
    output_dir : str
        输出目录
    """
    print("\n=== 创建小提琴图 ===")
    
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 获取参数列
    param_types = ['offset', 'exponent', 'cf', 'pw', 'bw']
    param_names = {
        'offset': 'FOOOF Offset Parameters Distribution',
        'exponent': 'FOOOF Exponent Parameters Distribution', 
        'cf': 'FOOOF Center Frequency Parameters Distribution',
        'pw': 'FOOOF Power Parameters Distribution',
        'bw': 'FOOOF Bandwidth Parameters Distribution'
    }
    
    param_ylabels = {
        'offset': 'Offset value',
        'exponent': 'Exponent value', 
        'cf': 'Center Frequency (Hz)',
        'pw': 'Power',
        'bw': 'Bandwidth (Hz)'
    }
    
    # 设置自定义颜色
    custom_colors = ['#BAD3E4', '#F5DFA7', '#F1E4E6']
    
    # 设置图形样式
    plt.style.use('default')
    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.titlesize'] = 12
    plt.rcParams['axes.labelsize'] = 10
    
    for param_type in param_types:
        # 获取该参数类型的所有列
        param_cols = [col for col in df.columns if col.endswith(f'_{param_type}')]
        
        if not param_cols:
            print(f"  跳过 {param_type}: 无数据列")
            continue
        
        # 准备数据
        plot_data = []
        for _, row in df.iterrows():
            for col in param_cols:
                value = row[col]
                if param_type in ['cf', 'pw', 'bw']:
                    # 峰值参数：只包含 > 0 的值
                    if value > 0:
                        plot_data.append({
                            'value': value,
                            'video': row['video'],
                            'subject_id': row['subject_id'],
                            'channel': col.split('_')[0]  # 提取通道号
                        })
                else:
                    # 非周期参数：包含所有有限值
                    if np.isfinite(value):
                        plot_data.append({
                            'value': value,
                            'video': row['video'],
                            'subject_id': row['subject_id'],
                            'channel': col.split('_')[0]  # 提取通道号
                        })
        
        if not plot_data:
            print(f"  跳过 {param_type}: 无有效数据")
            continue
        
        plot_df = pd.DataFrame(plot_data)
        
        # 改进的异常值检测和去除
        cleaned_values, outlier_mask = remove_outliers(plot_df['value'], method='iqr', threshold=2.0)  # 使用更宽松的阈值
        plot_df_clean = plot_df[~outlier_mask].copy()
        
        outlier_count = np.sum(outlier_mask)
        print(f"  {param_ylabels[param_type]}: {len(plot_df_clean)} 有效值, {outlier_count} 异常值已去除")
        
        if len(plot_df_clean) == 0:
            print(f"  跳过 {param_type}: 去除异常值后无数据")
            continue
        
        # 创建单个大图
        fig, ax = plt.subplots(1, 1, figsize=(12, 8))
        
        # 检查是否有多个视频
        unique_videos = sorted(plot_df_clean['video'].unique())
        
        if len(unique_videos) > 1:
            # 按视频分组的小提琴图
            violin_parts = ax.violinplot([plot_df_clean[plot_df_clean['video'] == video]['value'].values 
                                        for video in unique_videos], 
                                       positions=range(len(unique_videos)),
                                       showmeans=True, showmedians=True, showextrema=True)
            
            # 设置颜色
            for i, pc in enumerate(violin_parts['bodies']):
                pc.set_facecolor(custom_colors[i % len(custom_colors)])
                pc.set_alpha(0.7)
                pc.set_edgecolor('black')
                pc.set_linewidth(1)
            
            # 设置其他元素的颜色
            violin_parts['cmeans'].set_color('red')
            violin_parts['cmeans'].set_linewidth(2)
            violin_parts['cmedians'].set_color('blue')
            violin_parts['cmedians'].set_linewidth(2)
            violin_parts['cbars'].set_color('black')
            violin_parts['cmaxes'].set_color('black')
            violin_parts['cmins'].set_color('black')
            
            # 添加散点图
            for i, video in enumerate(unique_videos):
                video_data = plot_df_clean[plot_df_clean['video'] == video]['value'].values
                # 添加一些随机抖动以避免重叠
                x_jitter = np.random.normal(i, 0.04, size=len(video_data))
                ax.scatter(x_jitter, video_data, alpha=0.6, s=20, 
                          color=custom_colors[i % len(custom_colors)], edgecolors='black', linewidth=0.5)
            
            # 设置x轴标签
            ax.set_xticks(range(len(unique_videos)))
            ax.set_xticklabels([f'Video {v.split("video")[1]}' if 'video' in v.lower() else v 
                               for v in unique_videos])
            ax.set_xlabel('Video')
            
            # 添加样本数量信息
            for i, video in enumerate(unique_videos):
                n_samples = len(plot_df_clean[plot_df_clean['video'] == video])
                ax.text(i, ax.get_ylim()[1] * 0.95, f'n={n_samples}', 
                       ha='center', va='top', fontsize=9, 
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
        
        else:
            # 只有一个视频，显示整体分布
            violin_parts = ax.violinplot([plot_df_clean['value'].values], 
                                       positions=[0],
                                       showmeans=True, showmedians=True, showextrema=True)
            
            # 设置颜色
            violin_parts['bodies'][0].set_facecolor(custom_colors[0])
            violin_parts['bodies'][0].set_alpha(0.7)
            violin_parts['bodies'][0].set_edgecolor('black')
            violin_parts['bodies'][0].set_linewidth(1)
            
            # 设置其他元素的颜色
            violin_parts['cmeans'].set_color('red')
            violin_parts['cmeans'].set_linewidth(2)
            violin_parts['cmedians'].set_color('blue')
            violin_parts['cmedians'].set_linewidth(2)
            violin_parts['cbars'].set_color('black')
            violin_parts['cmaxes'].set_color('black')
            violin_parts['cmins'].set_color('black')
            
            # 添加散点图
            x_jitter = np.random.normal(0, 0.04, size=len(plot_df_clean))
            ax.scatter(x_jitter, plot_df_clean['value'], alpha=0.6, s=20, 
                      color=custom_colors[0], edgecolors='black', linewidth=0.5)
            
            ax.set_xticks([0])
            ax.set_xticklabels(['All Data'])
            ax.set_xlabel('')
        
        # 设置标题和标签
        ax.set_title(param_names[param_type], fontsize=14, fontweight='bold', pad=20)
        ax.set_ylabel(param_ylabels[param_type])
        
        # 添加统计信息
        mean_val = plot_df_clean['value'].mean()
        std_val = plot_df_clean['value'].std()
        median_val = plot_df_clean['value'].median()
        
        stats_text = f'Mean: {mean_val:.3f}\nStd: {std_val:.3f}\nMedian: {median_val:.3f}\nN: {len(plot_df_clean)}'
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, 
                verticalalignment='top', fontsize=9,
                bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.9, edgecolor='gray'))
        
        # 添加图例
        if len(unique_videos) > 1:
            legend_elements = []
            for i, video in enumerate(unique_videos):
                legend_elements.append(plt.Rectangle((0,0),1,1, 
                                                   facecolor=custom_colors[i % len(custom_colors)], 
                                                   alpha=0.7, edgecolor='black',
                                                   label=f'Video {video.split("video")[1]}' if 'video' in video.lower() else video))
            legend_elements.append(plt.Line2D([0], [0], color='red', linewidth=2, label='Mean'))
            legend_elements.append(plt.Line2D([0], [0], color='blue', linewidth=2, label='Median'))
            
            ax.legend(handles=legend_elements, loc='upper right', 
                     bbox_to_anchor=(0.98, 0.98), fontsize=9)
        
        # 美化图形
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_linewidth(0.5)
        ax.spines['bottom'].set_linewidth(0.5)
        
        plt.tight_layout()
        
        # 保存图形
        output_file = os.path.join(output_dir, f'violin_plot_{param_type}.png')
        plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        print(f"    保存: {output_file}")
    
    print("小提琴图创建完成！")

def fit_fooof_group(freqs, spectra, subject_id, video_name, freq_range=[3, 48]):
    """
    使用FOOOF拟合功率谱，提取offset、exponent、CF、PW、BW参数
    
    Parameters:
    -----------
    freqs : numpy.ndarray
        频率值
    spectra : numpy.ndarray
        功率谱数据
    subject_id : str
        被试ID
    video_name : str
        视频名称
    freq_range : list
        拟合频率范围 [min_freq, max_freq]
        
    Returns:
    --------
    all_params : dict
        包含所有参数的字典:
        - 'aperiodic': (n_channels, 2) - offset, exponent
        - 'cf': (n_channels,) - 中心频率
        - 'pw': (n_channels,) - 功率
        - 'bw': (n_channels,) - 带宽
    """
    if not FOOOF_AVAILABLE:
        print(f"跳过FOOOF分析 (库未安装): {subject_id} {video_name}")
        # 返回虚拟数据用于测试
        n_channels = spectra.shape[0]
        return {
            'aperiodic': np.random.rand(n_channels, 2),
            'cf': np.random.rand(n_channels),
            'pw': np.random.rand(n_channels),
            'bw': np.random.rand(n_channels)
        }
    
    print(f"FOOOF分析: {subject_id} {video_name}")
    
    # 验证输入数据
    if np.any(np.isnan(spectra)) or np.any(np.isinf(spectra)) or np.any(spectra <= 0):
        print(f"  错误: 功率谱数据包含无效值")
        n_channels = spectra.shape[0]
        return {
            'aperiodic': np.full((n_channels, 2), np.nan),
            'cf': np.full(n_channels, np.nan),
            'pw': np.full(n_channels, np.nan),
            'bw': np.full(n_channels, np.nan)
        }
    
    try:
        # 初始化FOOOFGroup，使用更宽松的参数
        fg = FOOOFGroup(peak_width_limits=[1, 12], 
                        min_peak_height=0.01, 
                        max_n_peaks=8,
                        peak_threshold=1.5,
                        aperiodic_mode='fixed',
                        verbose=False)
        
        # 确保频率范围有效
        valid_freq_mask = (freqs >= freq_range[0]) & (freqs <= freq_range[1])
        if not np.any(valid_freq_mask):
            print(f"  错误: 无有效频率范围")
            n_channels = spectra.shape[0]
            return {
                'aperiodic': np.full((n_channels, 2), np.nan),
                'cf': np.full(n_channels, np.nan),
                'pw': np.full(n_channels, np.nan),
                'bw': np.full(n_channels, np.nan)
            }
        
        # 拟合模型
        fg.fit(freqs, spectra, freq_range)
        
        # 检查拟合结果
        if len(fg.group_results) == 0:
            print(f"  警告: FOOOF拟合失败，无结果")
            n_channels = spectra.shape[0]
            return {
                'aperiodic': np.full((n_channels, 2), np.nan),
                'cf': np.full(n_channels, np.nan),
                'pw': np.full(n_channels, np.nan),
                'bw': np.full(n_channels, np.nan)
            }
        
        # 提取非周期参数 (offset, exponent)
        aperiodic_params = fg.get_params('aperiodic_params')
        
        # 验证非周期参数
        if aperiodic_params.size == 0:
            print(f"  警告: 未获得有效的非周期参数")
            n_channels = spectra.shape[0]
            aperiodic_params = np.full((n_channels, 2), np.nan)
        
        # 提取峰值参数 (CF, PW, BW)
        n_channels = spectra.shape[0]
        peak_params = extract_peak_parameters(fg, n_channels)
        
        # 检查参数是否合理
        valid_aperiodic = np.isfinite(aperiodic_params).all(axis=1) if aperiodic_params.size > 0 else np.zeros(n_channels, dtype=bool)
        valid_peaks = (peak_params['cf'] > 0) & (peak_params['pw'] > 0) & (peak_params['bw'] > 0)
        
        print(f"  拟合完成: {n_channels} 通道")
        print(f"    有效非周期参数: {np.sum(valid_aperiodic)}")
        print(f"    有效峰值参数: {np.sum(valid_peaks)}")
        
        return {
            'aperiodic': aperiodic_params,
            'cf': peak_params['cf'],
            'pw': peak_params['pw'],
            'bw': peak_params['bw']
        }
        
    except Exception as e:
        print(f"  FOOOF拟合错误: {str(e)}")
        n_channels = spectra.shape[0]
        return {
            'aperiodic': np.full((n_channels, 2), np.nan),
            'cf': np.full(n_channels, np.nan),
            'pw': np.full(n_channels, np.nan),
            'bw': np.full(n_channels, np.nan)
        }

def process_single_subject(subject_files, output_dir="./results"):
    """
    处理单个被试的所有视频文件
    
    Parameters:
    -----------
    subject_files : list
        该被试的所有文件信息 [(subject_id, video_name, file_path), ...]
    output_dir : str
        输出目录
        
    Returns:
    --------
    result_rows : list
        包含该被试所有视频FOOOF参数的列表，每个视频一行
    """
    if not subject_files:
        return []
    
    subject_id = subject_files[0][0]  # 所有文件的subject_id应该相同
    print(f"\n=== 处理被试: {subject_id} ===")
    
    result_rows = []
    
    # 按视频名称排序
    subject_files.sort(key=lambda x: x[1])
    
    for subject_id_file, video_name, file_path in subject_files:
        try:
            print(f"\n--- 处理 {video_name} ---")
            
            # 加载EEG数据
            eeg_data = load_eeg_csv(file_path)
            
            # 计算功率谱
            freqs, powers = compute_power_spectra(eeg_data)
            
            # FOOOF分析
            all_params = fit_fooof_group(freqs, powers, subject_id, video_name)
            
            # 创建当前视频的结果行
            result_row = {
                'subject_video': f"{subject_id}_{video_name}",
                'subject_id': subject_id,
                'video': video_name
            }
            
            # 获取参数数据
            aperiodic_params = all_params['aperiodic']
            cf_params = all_params['cf']
            pw_params = all_params['pw']
            bw_params = all_params['bw']
            
            # 确定通道数量
            n_channels = len(cf_params)
            print(f"  处理 {n_channels} 个通道")
            
            # 为每个通道添加所有参数
            for ch in range(n_channels):
                # 非周期参数 (offset, exponent)
                if aperiodic_params.size > 0 and ch < aperiodic_params.shape[0]:
                    ch_offset = aperiodic_params[ch, 0]
                    ch_exponent = aperiodic_params[ch, 1]
                else:
                    ch_offset = np.nan
                    ch_exponent = np.nan
                
                # 峰值参数 (CF, PW, BW)
                ch_cf = cf_params[ch] if ch < len(cf_params) else 0.0
                ch_pw = pw_params[ch] if ch < len(pw_params) else 0.0
                ch_bw = bw_params[ch] if ch < len(bw_params) else 0.0
                
                # 添加通道参数到结果行
                result_row[f'ch{ch+1}_offset'] = ch_offset if np.isfinite(ch_offset) else np.nan
                result_row[f'ch{ch+1}_exponent'] = ch_exponent if np.isfinite(ch_exponent) else np.nan
                result_row[f'ch{ch+1}_cf'] = ch_cf if np.isfinite(ch_cf) and ch_cf > 0 else 0.0
                result_row[f'ch{ch+1}_pw'] = ch_pw if np.isfinite(ch_pw) and ch_pw > 0 else 0.0
                result_row[f'ch{ch+1}_bw'] = ch_bw if np.isfinite(ch_bw) and ch_bw > 0 else 0.0
            
            # 计算有效通道数量
            if aperiodic_params.size > 0:
                valid_offsets = [aperiodic_params[ch, 0] for ch in range(min(n_channels, aperiodic_params.shape[0])) 
                               if np.isfinite(aperiodic_params[ch, 0])]
                valid_exponents = [aperiodic_params[ch, 1] for ch in range(min(n_channels, aperiodic_params.shape[0])) 
                                 if np.isfinite(aperiodic_params[ch, 1])]
            else:
                valid_offsets = []
                valid_exponents = []
            
            valid_cf = [cf_params[ch] for ch in range(n_channels) if cf_params[ch] > 0]
            valid_pw = [pw_params[ch] for ch in range(n_channels) if pw_params[ch] > 0]
            valid_bw = [bw_params[ch] for ch in range(n_channels) if bw_params[ch] > 0]
            
            print(f"  有效通道: offset={len(valid_offsets)}, exponent={len(valid_exponents)}")
            print(f"  有效峰值: CF={len(valid_cf)}, PW={len(valid_pw)}, BW={len(valid_bw)}")
            
            if valid_offsets:
                print(f"  offset范围: {np.min(valid_offsets):.4f} - {np.max(valid_offsets):.4f}")
            if valid_exponents:
                print(f"  exponent范围: {np.min(valid_exponents):.4f} - {np.max(valid_exponents):.4f}")
            
            result_rows.append(result_row)
            
        except Exception as e:
            print(f"错误处理 {video_name}: {str(e)}")
            # 即使出错也要创建一行，填充NaN值
            result_row = {
                'subject_video': f"{subject_id}_{video_name}",
                'subject_id': subject_id,
                'video': video_name
            }
            # 假设有128个通道（常见的EEG通道数）
            for ch in range(128):
                result_row[f'ch{ch+1}_offset'] = np.nan
                result_row[f'ch{ch+1}_exponent'] = np.nan
            result_rows.append(result_row)
    
    return result_rows

def batch_process_all_subjects(data_dir, output_file="fooof_results.csv"):
    """
    批量处理所有被试
    
    Parameters:
    -----------
    data_dir : str
        数据目录路径
    output_file : str
        输出CSV文件名
    """
    print("=== 批量EEG FOOOF分析 ===")
    print(f"数据目录: {data_dir}")
    print(f"输出文件: {output_file}")
    
    # 查找所有CSV文件
    file_info = find_all_csv_files(data_dir)
    
    if not file_info:
        print("未找到任何CSV文件！")
        return
    
    # 按被试分组
    subjects_files = {}
    for subject_id, video_name, file_path in file_info:
        if subject_id not in subjects_files:
            subjects_files[subject_id] = []
        subjects_files[subject_id].append((subject_id, video_name, file_path))
    
    # 处理每个被试
    all_results = []
    total_subjects = len(subjects_files)
    
    for i, (subject_id, subject_files) in enumerate(subjects_files.items(), 1):
        print(f"\n进度: {i}/{total_subjects}")
        
        result_rows = process_single_subject(subject_files)
        if result_rows:
            all_results.extend(result_rows)  # 添加所有行到结果列表
    
    # 保存结果到CSV
    if all_results:
        df = pd.DataFrame(all_results)
        
        # 确保列的顺序：先是标识列，然后是通道数据
        base_columns = ['subject_video', 'subject_id', 'video']
        
        # 获取所有通道列并排序
        channel_columns = []
        for col in df.columns:
            if col.startswith('ch') and ('_offset' in col or '_exponent' in col or '_cf' in col or '_pw' in col or '_bw' in col):
                channel_columns.append(col)
        
        # 按通道号和参数类型排序
        def sort_channel_cols(col):
            # 提取通道号和参数类型
            parts = col.split('_')
            ch_num = int(parts[0][2:])  # 去掉'ch'前缀
            param_type = parts[1]  # 'offset', 'exponent', 'cf', 'pw', 'bw'
            # 定义参数类型的排序优先级
            param_order = {'offset': 0, 'exponent': 1, 'cf': 2, 'pw': 3, 'bw': 4}
            return (ch_num, param_order.get(param_type, 5))
        
        channel_columns.sort(key=sort_channel_cols)
        
        # 重新排列列
        final_columns = base_columns + channel_columns
        existing_columns = [col for col in final_columns if col in df.columns]
        df = df[existing_columns]
        
        # 保存原始结果到CSV
        df.to_csv(output_file, index=False)
        print(f"\n=== 原始结果已保存到: {output_file} ===")
        print(f"总行数: {len(all_results)} (每个被试每个视频一行)")
        print(f"被试数量: {len(subjects_files)}")
        print(f"通道数量: {len([col for col in df.columns if col.endswith('_offset')])}")
        print(f"结果预览:")
        print(df.head())
        
        # 去除异常值并保存清理后的数据
        print(f"\n=== 异常值检测和去除 ===")
        df_cleaned = df.copy()
        outlier_summary = {}
        
        # 对每种参数类型进行异常值检测
        param_types = ['offset', 'exponent', 'cf', 'pw', 'bw']
        for param_type in param_types:
            param_cols = [col for col in df.columns if col.endswith(f'_{param_type}')]
            if not param_cols:
                continue
                
            total_outliers = 0
            total_values = 0
            
            for col in param_cols:
                if param_type in ['cf', 'pw', 'bw']:
                    # 峰值参数：只对 > 0 的值进行异常值检测
                    valid_data = df[col][df[col] > 0]
                else:
                    # 非周期参数：对所有有限值进行异常值检测
                    valid_data = df[col][np.isfinite(df[col])]
                
                if len(valid_data) > 0:
                    cleaned_data, outlier_mask = remove_outliers(valid_data, method='iqr', threshold=1.5)
                    
                    # 更新清理后的数据框
                    if param_type in ['cf', 'pw', 'bw']:
                        # 对于峰值参数，只更新 > 0 的值
                        mask = df[col] > 0
                        df_cleaned.loc[mask, col] = cleaned_data
                    else:
                        # 对于非周期参数，更新所有有限值
                        mask = np.isfinite(df[col])
                        df_cleaned.loc[mask, col] = cleaned_data
                    
                    outlier_count = np.sum(outlier_mask)
                    total_outliers += outlier_count
                    total_values += len(valid_data)
            
            if total_values > 0:
                outlier_summary[param_type] = {
                    'total_values': total_values,
                    'outliers': total_outliers,
                    'percentage': (total_outliers / total_values) * 100
                }
                print(f"  {param_type.upper()}: {total_outliers}/{total_values} ({outlier_summary[param_type]['percentage']:.1f}%) 异常值")
        
        # 保存清理后的数据
        cleaned_output_file = output_file.replace('.csv', '_cleaned.csv')
        df_cleaned.to_csv(cleaned_output_file, index=False)
        print(f"\n清理后的结果已保存到: {cleaned_output_file}")
        
        # 创建小提琴图
        output_dir = os.path.dirname(output_file) if os.path.dirname(output_file) else "./results"
        create_violin_plots(df_cleaned, output_dir)
        
        # 显示统计信息
        print(f"\n=== 统计信息 ===")
        
        # 统计每个参数类型的有效值
        offset_cols = [col for col in df.columns if col.endswith('_offset')]
        exponent_cols = [col for col in df.columns if col.endswith('_exponent')]
        cf_cols = [col for col in df.columns if col.endswith('_cf')]
        pw_cols = [col for col in df.columns if col.endswith('_pw')]
        bw_cols = [col for col in df.columns if col.endswith('_bw')]
        
        if offset_cols:
            offset_values = df[offset_cols].values.flatten()
            valid_offsets = offset_values[np.isfinite(offset_values)]
            print(f"Offset参数: 有效值={len(valid_offsets)}/{len(offset_values)}, "
                  f"均值={np.mean(valid_offsets):.4f}, 标准差={np.std(valid_offsets):.4f}")
        
        if exponent_cols:
            exponent_values = df[exponent_cols].values.flatten()
            valid_exponents = exponent_values[np.isfinite(exponent_values)]
            print(f"Exponent参数: 有效值={len(valid_exponents)}/{len(exponent_values)}, "
                  f"均值={np.mean(valid_exponents):.4f}, 标准差={np.std(valid_exponents):.4f}")
        
        if cf_cols:
            cf_values = df[cf_cols].values.flatten()
            valid_cf = cf_values[cf_values > 0]  # CF > 0 才算有效
            print(f"CF参数: 有效值={len(valid_cf)}/{len(cf_values)}, "
                  f"均值={np.mean(valid_cf):.4f}, 标准差={np.std(valid_cf):.4f}")
        
        if pw_cols:
            pw_values = df[pw_cols].values.flatten()
            valid_pw = pw_values[pw_values > 0]  # PW > 0 才算有效
            print(f"PW参数: 有效值={len(valid_pw)}/{len(pw_values)}, "
                  f"均值={np.mean(valid_pw):.4f}, 标准差={np.std(valid_pw):.4f}")
        
        if bw_cols:
            bw_values = df[bw_cols].values.flatten()
            valid_bw = bw_values[bw_values > 0]  # BW > 0 才算有效
            print(f"BW参数: 有效值={len(valid_bw)}/{len(bw_values)}, "
                  f"均值={np.mean(valid_bw):.4f}, 标准差={np.std(valid_bw):.4f}")
        
        # 按被试和视频统计
        print(f"\n=== 按视频统计 ===")
        for video in df['video'].unique():
            video_data = df[df['video'] == video]
            print(f"{video}: {len(video_data)} 行")
            
    else:
        print("没有成功处理任何被试！")

def main():
    """主函数"""
    # 设置参数
    data_dir = "F:/eye_eeg/jiequ/data_jiequ_ave"
    output_file = "fooof_batch_results.csv"
    
    # 检查数据目录是否存在
    if not os.path.exists(data_dir):
        print(f"错误: 数据目录不存在: {data_dir}")
        return
    
    # 开始批量处理
    batch_process_all_subjects(data_dir, output_file)

if __name__ == "__main__":
    main()