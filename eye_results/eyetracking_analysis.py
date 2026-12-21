#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Eyetracking Data Analysis Script
Function: Extract eyetracking features and generate boxplot visualization
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import warnings
from scipy import stats
from scipy.stats import mannwhitneyu, ttest_ind, shapiro
import logging
from datetime import datetime

# Set font for Chinese characters (if needed)
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# Ignore warnings
warnings.filterwarnings('ignore')

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def read_eyetracking_file(file_path):
    """读取眼动数据文件"""
    try:
        # 读取文件，跳过注释行
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        # 找到数据开始的行（包含列名的行）
        header_line = None
        for i, line in enumerate(lines):
            if line.startswith('Time\t'):
                header_line = i
                break
        
        if header_line is None:
            logger.warning(f"Data header not found: {file_path}")
            return pd.DataFrame()
        
        # Read data
        df = pd.read_csv(file_path, sep='\t', skiprows=header_line, low_memory=False)
        
        # Clean data
        df = df.replace([np.inf, -np.inf], np.nan)
        
        # Ensure numeric columns are numeric type
        numeric_columns = ['Time', 'L Dia X [px]', 'L Dia Y [px]', 'R Dia X [px]', 'R Dia Y [px]',
                         'L POR X [px]', 'L POR Y [px]', 'R POR X [px]', 'R POR Y [px]', 'Pupil Confidence']
        
        for col in numeric_columns:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        return df
        
    except Exception as e:
        logger.error(f"Failed to read file {file_path}: {e}")
        return pd.DataFrame()

def calculate_saccade_duration(df):
    """Calculate average saccade duration (milliseconds)"""
    try:
        # 获取有效的注视点数据
        valid_data = df[
            ((df['L POR X [px]'] > 0) & (df['L POR Y [px]'] > 0)) |
            ((df['R POR X [px]'] > 0) & (df['R POR Y [px]'] > 0))
        ].copy()
        
        if len(valid_data) < 10:
            return np.nan
        
        # 使用左眼数据，如果不可用则使用右眼
        x_col = 'L POR X [px]' if valid_data['L POR X [px]'].notna().sum() > len(valid_data) * 0.5 else 'R POR X [px]'
        y_col = 'L POR Y [px]' if valid_data['L POR Y [px]'].notna().sum() > len(valid_data) * 0.5 else 'R POR Y [px]'
        
        # 计算相邻点之间的距离
        valid_data['prev_x'] = valid_data[x_col].shift(1)
        valid_data['prev_y'] = valid_data[y_col].shift(1)
        valid_data['distance'] = np.sqrt(
            (valid_data[x_col] - valid_data['prev_x'])**2 + 
            (valid_data[y_col] - valid_data['prev_y'])**2
        )
        
        # 计算时间间隔（转换为毫秒）
        valid_data['time_diff'] = valid_data['Time'].diff() / 1000
        
        # 定义扫视阈值（像素）
        saccade_threshold = 30
        
        # 识别扫视事件
        saccade_mask = valid_data['distance'] > saccade_threshold
        saccade_durations = valid_data[saccade_mask]['time_diff'].dropna()
        
        if len(saccade_durations) > 0:
            return saccade_durations.mean()
        else:
            return valid_data['time_diff'].mean()
            
    except Exception as e:
        logger.warning(f"Failed to calculate saccade duration: {e}")
        return np.nan

def calculate_blink_rate(df):
    """Calculate blink rate (per minute)"""
    try:
        # 眨眼检测：瞳孔直径为0或置信度为0
        blink_condition = (
            ((df['L Dia X [px]'] == 0) | (df['L Dia Y [px]'] == 0)) &
            ((df['R Dia X [px]'] == 0) | (df['R Dia Y [px]'] == 0))
        ) | (df['Pupil Confidence'] == 0)
        
        # 找到眨眼事件的开始
        blink_starts = (blink_condition.astype(int).diff() == 1).sum()
        
        # 计算总时间（分钟）
        if len(df) > 1:
            total_time_minutes = (df['Time'].iloc[-1] - df['Time'].iloc[0]) / (1000 * 1000 * 60)
            if total_time_minutes > 0:
                return blink_starts / total_time_minutes
        
        return np.nan
        
    except Exception as e:
        logger.warning(f"Failed to calculate blink rate: {e}")
        return np.nan

def calculate_average_pupil_size(df):
    """Calculate average pupil size (pixels)"""
    try:
        # 获取有效的瞳孔数据
        left_pupil = df[(df['L Dia X [px]'] > 0) & (df['L Dia Y [px]'] > 0)]['L Dia X [px]']
        right_pupil = df[(df['R Dia X [px]'] > 0) & (df['R Dia Y [px]'] > 0)]['R Dia X [px]']
        
        # 合并左右眼瞳孔数据
        all_pupil_data = []
        if len(left_pupil) > 0:
            all_pupil_data.extend(left_pupil.tolist())
        if len(right_pupil) > 0:
            all_pupil_data.extend(right_pupil.tolist())
        
        if len(all_pupil_data) > 0:
            return np.mean(all_pupil_data)
        else:
            return np.nan
            
    except Exception as e:
        logger.warning(f"Failed to calculate average pupil size: {e}")
        return np.nan

def calculate_gaze_range(df):
    """Calculate gaze range (pixels)"""
    try:
        # 获取有效的注视点数据
        valid_gaze_x = []
        valid_gaze_y = []
        
        # 左眼数据
        left_valid = df[(df['L POR X [px]'] > 0) & (df['L POR Y [px]'] > 0)]
        if len(left_valid) > 0:
            valid_gaze_x.extend(left_valid['L POR X [px]'].tolist())
            valid_gaze_y.extend(left_valid['L POR Y [px]'].tolist())
        
        # 右眼数据
        right_valid = df[(df['R POR X [px]'] > 0) & (df['R POR Y [px]'] > 0)]
        if len(right_valid) > 0:
            valid_gaze_x.extend(right_valid['R POR X [px]'].tolist())
            valid_gaze_y.extend(right_valid['R POR Y [px]'].tolist())
        
        if len(valid_gaze_x) > 0:
            # 计算注视范围
            x_range = max(valid_gaze_x) - min(valid_gaze_x)
            y_range = max(valid_gaze_y) - min(valid_gaze_y)
            return np.sqrt(x_range**2 + y_range**2)
        else:
            return np.nan
            
    except Exception as e:
        logger.warning(f"Failed to calculate gaze range: {e}")
        return np.nan

def extract_features_from_file(file_path, subject_id, video_id):
    """Extract features from single file"""
    df = read_eyetracking_file(file_path)
    
    if df.empty:
        return None
    
    features = {
        'subject_id': subject_id,
        'video_id': video_id,
        'saccade_duration': calculate_saccade_duration(df),
        'blink_rate': calculate_blink_rate(df),
        'average_pupil_size': calculate_average_pupil_size(df),
        'gaze_range': calculate_gaze_range(df)
    }
    
    return features

def process_all_subjects(data_dir):
    """Process all subjects' data"""
    logger.info("Starting to process all subjects' eyetracking data...")
    
    data_path = Path(data_dir)
    subject_dirs = [d for d in data_path.iterdir() if d.is_dir()]
    total_subjects = len(subject_dirs)
    
    features_data = []
    processed_count = 0
    
    for i, subject_dir in enumerate(subject_dirs, 1):
        subject_id = subject_dir.name
        logger.info(f"Processing subject {subject_id} ({i}/{total_subjects})")
        
        eyetracking_dir = subject_dir / "眼动"
        if not eyetracking_dir.exists():
            logger.warning(f"Subject {subject_id} has no eyetracking data directory")
            continue
        
        # Find eyetracking files
        eyetracking_files = list(eyetracking_dir.glob("*_eyetracking.txt"))
        
        for file_path in eyetracking_files:
            # Extract video ID from filename
            filename = file_path.stem
            if 'video1' in filename.lower():
                video_id = 'video1'
            elif 'video2' in filename.lower():
                video_id = 'video2'
            elif 'video3' in filename.lower():
                video_id = 'video3'
            else:
                video_id = 'unknown'
            
            features = extract_features_from_file(str(file_path), subject_id, video_id)
            if features:
                features_data.append(features)
                processed_count += 1
    
    logger.info(f"Data processing completed, extracted {processed_count} records")
    return features_data

def remove_outliers(df, columns, method='iqr'):
    """Remove outliers from data"""
    df_clean = df.copy()
    
    for col in columns:
        if col not in df_clean.columns:
            continue
            
        # 先去除NaN值
        valid_data = df_clean[col].dropna()
        if len(valid_data) == 0:
            continue
            
        if method == 'iqr':
            Q1 = valid_data.quantile(0.25)
            Q3 = valid_data.quantile(0.75)
            IQR = Q3 - Q1
            
            # 对眨眼率和注视范围使用更严格的阈值
            if col in ['blink_rate', 'gaze_range']:
                multiplier = 1.0  # 更严格的阈值
            else:
                multiplier = 1.5  # 标准阈值
                
            lower_bound = Q1 - multiplier * IQR
            upper_bound = Q3 + multiplier * IQR
            
            outliers_mask = (df_clean[col] < lower_bound) | (df_clean[col] > upper_bound)
            
        elif method == 'zscore':
            # 对眨眼率和注视范围使用更严格的z-score阈值
            if col in ['blink_rate', 'gaze_range']:
                threshold = 2.0  # 更严格的阈值
            else:
                threshold = 3.0  # 标准阈值
                
            z_scores = np.abs(stats.zscore(valid_data))
            outliers_indices = valid_data.index[z_scores > threshold]
            outliers_mask = df_clean.index.isin(outliers_indices)
            
        # 记录异常值数量
        outliers_count = outliers_mask.sum()
        if outliers_count > 0:
            logger.info(f"Column {col} detected {outliers_count} outliers")
            df_clean = df_clean[~outliers_mask]
    
    return df_clean

def perform_statistical_tests(df, output_dir):
    """Perform statistical tests between videos for eyetracking features"""
    logger.info("Starting statistical tests between videos...")
    
    # Create log file path
    log_file_path = Path(output_dir) / f"statistical_tests_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    
    # Features to test
    features = ['gaze_range', 'average_pupil_size', 'blink_rate', 'saccade_duration']
    feature_names = {
        'gaze_range': 'Gaze Range (px)',
        'average_pupil_size': 'Average Pupil Size (px)', 
        'blink_rate': 'Blink Rate (per minute)',
        'saccade_duration': 'Saccade Duration (ms)'
    }
    
    # Video pairs to compare
    video_pairs = [('video1', 'video2'), ('video1', 'video3'), ('video2', 'video3')]
    
    # Prepare log content
    log_content = []
    log_content.append("=" * 80)
    log_content.append("STATISTICAL TESTS FOR EYETRACKING FEATURES BETWEEN VIDEOS")
    log_content.append("=" * 80)
    log_content.append(f"Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log_content.append(f"Total subjects analyzed: {df['subject_id'].nunique()}")
    log_content.append("")
    
    # Store results for summary
    all_results = []
    
    for feature in features:
        if feature not in df.columns:
            continue
            
        log_content.append(f"\n{'='*60}")
        log_content.append(f"FEATURE: {feature_names[feature]}")
        log_content.append(f"{'='*60}")
        
        # Get data for each video
        video_data = {}
        for video in ['video1', 'video2', 'video3']:
            data = df[df['video_id'] == video][feature].dropna()
            video_data[video] = data
            log_content.append(f"{video.upper()}: n={len(data)}, mean={data.mean():.4f}, std={data.std():.4f}")
        
        log_content.append("")
        
        # Perform pairwise comparisons
        for video1, video2 in video_pairs:
            if video1 not in video_data or video2 not in video_data:
                continue
                
            data1 = video_data[video1]
            data2 = video_data[video2]
            
            if len(data1) < 3 or len(data2) < 3:
                log_content.append(f"{video1.upper()} vs {video2.upper()}: Insufficient data for comparison")
                continue
            
            log_content.append(f"\n{video1.upper()} vs {video2.upper()}:")
            log_content.append("-" * 30)
            
            # Test for normality
            try:
                _, p_norm1 = shapiro(data1)
                _, p_norm2 = shapiro(data2)
                
                log_content.append(f"Normality test (Shapiro-Wilk):")
                log_content.append(f"  {video1}: p = {p_norm1:.6f} {'(Normal)' if p_norm1 > 0.05 else '(Non-normal)'}")
                log_content.append(f"  {video2}: p = {p_norm2:.6f} {'(Normal)' if p_norm2 > 0.05 else '(Non-normal)'}")
                
                # Choose appropriate test
                if p_norm1 > 0.05 and p_norm2 > 0.05:
                    # Both normal - use t-test
                    statistic, p_value = ttest_ind(data1, data2)
                    test_name = "Independent t-test"
                else:
                    # At least one non-normal - use Mann-Whitney U test
                    statistic, p_value = mannwhitneyu(data1, data2, alternative='two-sided')
                    test_name = "Mann-Whitney U test"
                
                # Effect size (Cohen's d for t-test, r for Mann-Whitney)
                if test_name == "Independent t-test":
                    pooled_std = np.sqrt(((len(data1) - 1) * data1.var() + (len(data2) - 1) * data2.var()) / (len(data1) + len(data2) - 2))
                    effect_size = (data1.mean() - data2.mean()) / pooled_std
                    effect_name = "Cohen's d"
                else:
                    effect_size = statistic / (len(data1) * len(data2))
                    effect_name = "r (effect size)"
                
                # Interpret significance
                significance = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else "ns"
                
                log_content.append(f"\n{test_name}:")
                log_content.append(f"  Statistic = {statistic:.6f}")
                log_content.append(f"  p-value = {p_value:.6f} {significance}")
                log_content.append(f"  {effect_name} = {effect_size:.6f}")
                
                # Store result
                all_results.append({
                    'feature': feature,
                    'comparison': f"{video1}_vs_{video2}",
                    'test_type': test_name,
                    'statistic': statistic,
                    'p_value': p_value,
                    'effect_size': effect_size,
                    'significance': significance
                })
                
            except Exception as e:
                log_content.append(f"Error in statistical test: {str(e)}")
    
    # Add summary section
    log_content.append(f"\n\n{'='*80}")
    log_content.append("SUMMARY OF SIGNIFICANT RESULTS (p < 0.05)")
    log_content.append("="*80)
    
    significant_results = [r for r in all_results if r['p_value'] < 0.05]
    if significant_results:
        for result in significant_results:
            log_content.append(f"{result['feature']} ({result['comparison']}): p = {result['p_value']:.6f} {result['significance']}")
    else:
        log_content.append("No significant differences found between videos.")
    
    log_content.append(f"\n\nNote: * p < 0.05, ** p < 0.01, *** p < 0.001, ns = not significant")
    log_content.append("="*80)
    
    # Write log file
    try:
        with open(log_file_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(log_content))
        logger.info(f"Statistical test results saved to: {log_file_path}")
    except Exception as e:
        logger.error(f"Failed to write log file: {e}")
    
    return all_results

def create_boxplots(df, output_dir):
    """Create boxplots for eyetracking features"""
    # Specified color scheme
    colors = ['#BAD3E4', '#F5DFA7', '#F1E4E6']
    
    # Prepare data
    features = ['saccade_duration', 'blink_rate', 'average_pupil_size', 'gaze_range']
    feature_names = ['Average Fixation Duration (ms)', 'Blink Rate (per minute)', 'Average Pupil Diameter (px)', 'Gaze Range (px)']
    
    # Create figure
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    axes = axes.flatten()
    
    for i, (feature, name) in enumerate(zip(features, feature_names)):
        if feature in df.columns:
            # Prepare data for boxplot
            data_for_plot = []
            labels = []
            
            for video in ['video1', 'video2', 'video3']:
                video_data = df[df['video_id'] == video][feature].dropna()
                if len(video_data) > 0:
                    data_for_plot.append(video_data)
                    labels.append(f'Video {video[-1]}')
            
            if data_for_plot:
                # Create boxplot without outliers
                box_plot = axes[i].boxplot(data_for_plot, labels=labels, patch_artist=True, 
                                         showfliers=False)  # Remove outlier markers
                
                # Set colors
                for j, (patch, color) in enumerate(zip(box_plot['boxes'], colors[:len(data_for_plot)])):
                    patch.set_facecolor(color)
                    patch.set_alpha(0.7)
                
                axes[i].set_title(name, fontsize=14, fontweight='bold')
                axes[i].set_ylabel('Value', fontsize=12)
                axes[i].grid(True, alpha=0.3)
                
                # No mean value annotation (removed as requested)
                
            else:
                axes[i].text(0.5, 0.5, 'No Valid Data', ha='center', va='center', 
                           transform=axes[i].transAxes, fontsize=12)
                axes[i].set_title(name, fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    # Save figure
    output_path = Path(output_dir) / "eyetracking_boxplots.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    logger.info(f"Boxplots saved to: {output_path}")
    
    plt.show()

def save_features_to_csv(df, output_dir):
    """Save feature data to CSV file"""
    output_path = Path(output_dir) / "eyetracking_features.csv"
    df.to_csv(output_path, index=False, encoding='utf-8-sig')
    logger.info(f"Feature data saved to: {output_path}")
    
    # Save statistical summary
    summary_path = Path(output_dir) / "eyetracking_summary.csv"
    
    # Calculate statistics for each video
    summary_data = []
    for video in ['video1', 'video2', 'video3']:
        video_data = df[df['video_id'] == video]
        if len(video_data) > 0:
            for feature in ['saccade_duration', 'blink_rate', 'average_pupil_size', 'gaze_range']:
                if feature in video_data.columns:
                    feature_data = video_data[feature].dropna()
                    if len(feature_data) > 0:
                        summary_data.append({
                            'video_id': video,
                            'feature': feature,
                            'count': len(feature_data),
                            'mean': feature_data.mean(),
                            'std': feature_data.std(),
                            'min': feature_data.min(),
                            'max': feature_data.max(),
                            'median': feature_data.median()
                        })
    
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv(summary_path, index=False, encoding='utf-8-sig')
    logger.info(f"Statistical summary saved to: {summary_path}")

def main():
    """Main function"""
    # Set paths
    data_dir = r"F:\eye_eeg\jiequ\data_jiequ_yd"
    output_dir = r"F:\eye_eeg\results\yandong"
    
    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    logger.info("Starting eyetracking data analysis...")
    
    # 1. Process all subjects' data
    features_data = process_all_subjects(data_dir)
    
    if not features_data:
        logger.error("No feature data extracted")
        return
    
    # 2. Convert to DataFrame
    df = pd.DataFrame(features_data)
    logger.info(f"Original data shape: {df.shape}")
    
    # 3. Save original feature data
    save_features_to_csv(df, output_dir)
    
    # 4. Remove outliers
    feature_columns = ['saccade_duration', 'blink_rate', 'average_pupil_size', 'gaze_range']
    df_clean = remove_outliers(df, feature_columns)
    logger.info(f"Data shape after removing outliers: {df_clean.shape}")
    
    # 5. Save cleaned data
    clean_output_path = Path(output_dir) / "eyetracking_features_clean.csv"
    df_clean.to_csv(clean_output_path, index=False, encoding='utf-8-sig')
    logger.info(f"Cleaned feature data saved to: {clean_output_path}")
    
    # 6. Perform statistical tests between videos
    statistical_results = perform_statistical_tests(df_clean, output_dir)
    
    # 7. Create boxplots
    create_boxplots(df_clean, output_dir)
    
    logger.info("Eyetracking data analysis completed!")

if __name__ == "__main__":
    main()