#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Log BW Violin Plot Generator

This script reads the cleaned FOOOF results CSV file and creates violin plots
for log-transformed BW (bandwidth) parameters, following the same style as
the original batch_eeg_fooof_analysis.py file.

Author: AI Assistant
Date: 2025-01-02
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import warnings

# 忽略警告
warnings.filterwarnings('ignore')

def remove_outliers(data, method='iqr', threshold=2.0):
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

def create_logbw_violin_plot(csv_file, output_dir="./results"):
    """
    为log(BW)参数创建小提琴图
    
    Parameters:
    -----------
    csv_file : str
        输入的CSV文件路径
    output_dir : str
        输出目录
    """
    print("\n=== 创建log(BW)小提琴图 ===")
    
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 读取数据
    print(f"读取数据: {csv_file}")
    df = pd.read_csv(csv_file)
    print(f"数据形状: {df.shape}")
    
    # 获取BW参数列
    bw_cols = [col for col in df.columns if col.endswith('_bw')]
    print(f"找到 {len(bw_cols)} 个BW参数列")
    
    if len(bw_cols) == 0:
        print("错误: 未找到BW参数列")
        return
    
    # 设置自定义颜色（与原文件一致）
    custom_colors = ['#BAD3E4', '#F5DFA7', '#F1E4E6']
    
    # 设置图形样式
    plt.style.use('default')
    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.titlesize'] = 12
    plt.rcParams['axes.labelsize'] = 10
    
    # 创建图形
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # 准备数据
    plot_data = []
    for col in bw_cols:
        # 获取大于0的值
        valid_values = df[col].dropna()
        valid_values = valid_values[valid_values > 0]
        plot_data.extend(valid_values.tolist())
    
    if len(plot_data) == 0:
        print("错误: 没有有效的BW数据")
        return
    
    # 对数变换 (使用以10为底的对数)
    log_bw_data = np.log10(plot_data)
    print(f"对数变换前数据范围: {np.min(plot_data):.3f} - {np.max(plot_data):.3f}")
    print(f"log10变换后数据范围: {np.min(log_bw_data):.3f} - {np.max(log_bw_data):.3f}")
    
    # 创建DataFrame用于异常值检测
    log_df = pd.DataFrame({'log_bw': log_bw_data})
    
    # 异常值检测和去除
    print("进行异常值检测...")
    cleaned_data, outlier_mask = remove_outliers(log_df['log_bw'], method='iqr', threshold=2.0)
    
    # 统计异常值
    n_outliers = np.sum(outlier_mask)
    n_total = len(log_bw_data)
    outlier_percentage = (n_outliers / n_total) * 100
    print(f"检测到 {n_outliers} 个异常值 ({outlier_percentage:.1f}%)")
    
    # 去除异常值
    plot_df_clean = pd.DataFrame({'value': cleaned_data.dropna()})
    
    # 添加视频信息（如果存在）
    if 'video' in df.columns:
        # 为每个数据点分配视频标签
        video_labels = []
        for col in bw_cols:
            valid_indices = df[col].dropna().index
            valid_indices = valid_indices[df.loc[valid_indices, col] > 0]
            for idx in valid_indices:
                video_labels.append(df.loc[idx, 'video'])
        
        # 对数变换后的视频标签
        log_video_labels = video_labels.copy()
        
        # 去除异常值对应的视频标签
        clean_video_labels = []
        for i, is_outlier in enumerate(outlier_mask):
            if not is_outlier and np.isfinite(log_bw_data[i]):
                clean_video_labels.append(log_video_labels[i])
        
        plot_df_clean['video'] = clean_video_labels[:len(plot_df_clean)]
        unique_videos = sorted(plot_df_clean['video'].unique())
        print(f"找到 {len(unique_videos)} 个视频: {unique_videos}")
    else:
        unique_videos = ['All Data']
        plot_df_clean['video'] = 'All Data'
    
    # 绘制小提琴图
    if len(unique_videos) > 1:
        # 多个视频，按视频分组绘制
        violin_data = []
        for video in unique_videos:
            video_data = plot_df_clean[plot_df_clean['video'] == video]['value'].values
            violin_data.append(video_data)
        
        violin_parts = ax.violinplot(violin_data, 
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
    ax.set_title('FOOOF Log₁₀(Bandwidth) Parameters Distribution', fontsize=14, fontweight='bold', pad=20)
    ax.set_ylabel('Log₁₀(Bandwidth) (Hz)')
    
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
    output_file = os.path.join(output_dir, 'violin_plot_logbw.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"保存: {output_file}")
    print("log(BW)小提琴图创建完成！")

def main():
    """
    主函数
    """
    # 设置文件路径
    csv_file = "f:/eye_eeg/fooof/fooof_batch_results_cleaned.csv"
    output_dir = "f:/eye_eeg/fooof/results"
    
    # 检查输入文件是否存在
    if not os.path.exists(csv_file):
        print(f"错误: 输入文件不存在: {csv_file}")
        return
    
    # 创建小提琴图
    create_logbw_violin_plot(csv_file, output_dir)

if __name__ == "__main__":
    main()