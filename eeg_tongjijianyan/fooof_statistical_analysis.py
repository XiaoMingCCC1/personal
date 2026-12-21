#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FOOOF Parameters Statistical Analysis and Visualization Script

This script analyzes FOOOF batch processing results, including:
1. Plotting scatter plots of offset and exponent parameters grouped by video
2. Performing statistical tests between different videos (paired t-tests)
3. Logging statistical test results to log files

Author: AI Assistant
Created: 2025
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import logging
from datetime import datetime
import warnings
from sklearn.ensemble import IsolationForest
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

class FOOOFStatisticalAnalyzer:
    """FOOOF Parameters Statistical Analyzer"""
    
    def __init__(self, csv_file_path, log_file_path="fooof_statistical_analysis.log"):
        """
        Initialize the analyzer
        
        Parameters:
        -----------
        csv_file_path : str
            Path to FOOOF batch results CSV file
        log_file_path : str
            Path to log file
        """
        self.csv_file_path = csv_file_path
        self.log_file_path = log_file_path
        self.data = None
        self.processed_data = None
        
        # 设置日志
        self.setup_logging()
        
    def setup_logging(self):
        """Setup logging configuration"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(self.log_file_path, encoding='utf-8'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
        self.logger.info("FOOOF统计分析开始")
        
    def load_data(self):
        """Load CSV data"""
        try:
            self.logger.info(f"正在加载数据文件: {self.csv_file_path}")
            self.data = pd.read_csv(self.csv_file_path)
            self.logger.info(f"数据加载成功，共{len(self.data)}行数据")
            self.logger.info(f"数据列数: {len(self.data.columns)}")
            
            # 显示基本信息
            video_counts = self.data['video'].value_counts()
            self.logger.info(f"各视频数据量: {dict(video_counts)}")
            
            subject_counts = self.data['subject_id'].nunique()
            self.logger.info(f"被试数量: {subject_counts}")
            
            return True
            
        except Exception as e:
            self.logger.error(f"数据加载失败: {str(e)}")
            return False
    
    def preprocess_data(self):
        """Preprocess data, extract offset and exponent parameters"""
        try:
            self.logger.info("开始数据预处理...")
            
            # 获取所有通道的offset和exponent列
            offset_cols = [col for col in self.data.columns if 'offset' in col]
            exponent_cols = [col for col in self.data.columns if 'exponent' in col]
            
            self.logger.info(f"找到{len(offset_cols)}个offset列，{len(exponent_cols)}个exponent列")
            
            # 创建处理后的数据结构
            processed_rows = []
            
            for idx, row in self.data.iterrows():
                subject_id = row['subject_id']
                video = row['video']
                subject_video = row['subject_video']
                
                # 提取所有通道的offset值
                offset_values = []
                for col in offset_cols:
                    val = row[col]
                    # 过滤无效值
                    if pd.notna(val) and val != 0.0 and val != -12.0:
                        offset_values.append(val)
                
                # 提取所有通道的exponent值
                exponent_values = []
                for col in exponent_cols:
                    val = row[col]
                    # 过滤无效值
                    if pd.notna(val) and val != 0.0 and val != -12.0:
                        exponent_values.append(val)
                
                # 为每个有效的offset值创建一行
                for offset_val in offset_values:
                    processed_rows.append({
                        'subject_id': subject_id,
                        'video': video,
                        'subject_video': subject_video,
                        'parameter_type': 'offset',
                        'value': offset_val
                    })
                
                # 为每个有效的exponent值创建一行
                for exponent_val in exponent_values:
                    processed_rows.append({
                        'subject_id': subject_id,
                        'video': video,
                        'subject_video': subject_video,
                        'parameter_type': 'exponent',
                        'value': exponent_val
                    })
            
            self.processed_data = pd.DataFrame(processed_rows)
            
            self.logger.info(f"数据预处理完成，生成{len(self.processed_data)}行处理后数据")
            
            # 统计信息
            for param_type in ['offset', 'exponent']:
                for video in ['video1', 'video2', 'video3']:
                    count = len(self.processed_data[
                        (self.processed_data['parameter_type'] == param_type) & 
                        (self.processed_data['video'] == video)
                    ])
                    self.logger.info(f"{param_type} - {video}: {count}个数据点")
            
            return True
            
        except Exception as e:
            self.logger.error(f"数据预处理失败: {str(e)}")
            return False
    
    def detect_outliers_iqr(self, data, factor=1.5):
        """
        使用IQR方法检测异常值
        
        Parameters:
        -----------
        data : array-like
            输入数据
        factor : float
            IQR倍数因子，默认1.5
            
        Returns:
        --------
        outlier_mask : boolean array
            异常值掩码，True表示异常值
        """
        Q1 = np.percentile(data, 25)
        Q3 = np.percentile(data, 75)
        IQR = Q3 - Q1
        lower_bound = Q1 - factor * IQR
        upper_bound = Q3 + factor * IQR
        
        outlier_mask = (data < lower_bound) | (data > upper_bound)
        return outlier_mask
    
    def detect_outliers_zscore(self, data, threshold=3):
        """
        使用Z-score方法检测异常值
        
        Parameters:
        -----------
        data : array-like
            输入数据
        threshold : float
            Z-score阈值，默认3
            
        Returns:
        --------
        outlier_mask : boolean array
            异常值掩码，True表示异常值
        """
        z_scores = np.abs(stats.zscore(data))
        outlier_mask = z_scores > threshold
        return outlier_mask
    
    def detect_outliers_isolation_forest(self, data, contamination=0.1):
        """
        使用Isolation Forest方法检测异常值
        
        Parameters:
        -----------
        data : array-like
            输入数据
        contamination : float
            异常值比例，默认0.1 (10%)
            
        Returns:
        --------
        outlier_mask : boolean array
            异常值掩码，True表示异常值
        """
        if len(data) < 10:  # 数据太少时不使用Isolation Forest
            return np.zeros(len(data), dtype=bool)
        
        data_reshaped = data.reshape(-1, 1)
        iso_forest = IsolationForest(contamination=contamination, random_state=42)
        outlier_labels = iso_forest.fit_predict(data_reshaped)
        outlier_mask = outlier_labels == -1
        return outlier_mask
    
    def remove_outliers(self, method='iqr', iqr_factor=1.5, zscore_threshold=3, 
                       isolation_contamination=0.1):
        """
        去除异常值
        
        Parameters:
        -----------
        method : str
            异常值检测方法: 'iqr', 'zscore', 'isolation_forest', 'combined'
        iqr_factor : float
            IQR方法的倍数因子
        zscore_threshold : float
            Z-score方法的阈值
        isolation_contamination : float
            Isolation Forest方法的异常值比例
        """
        try:
            self.logger.info(f"开始异常值检测和去除，使用方法: {method}")
            
            original_count = len(self.processed_data)
            outliers_removed = {'offset': 0, 'exponent': 0}
            
            for param_type in ['offset', 'exponent']:
                self.logger.info(f"\n处理{param_type}参数的异常值...")
                
                param_data = self.processed_data[self.processed_data['parameter_type'] == param_type].copy()
                
                if len(param_data) == 0:
                    continue
                
                values = param_data['value'].values
                original_param_count = len(values)
                
                # 根据选择的方法检测异常值
                if method == 'iqr':
                    outlier_mask = self.detect_outliers_iqr(values, iqr_factor)
                elif method == 'zscore':
                    outlier_mask = self.detect_outliers_zscore(values, zscore_threshold)
                elif method == 'isolation_forest':
                    outlier_mask = self.detect_outliers_isolation_forest(values, isolation_contamination)
                elif method == 'combined':
                    # 组合方法：如果任一方法检测为异常值，则认为是异常值
                    mask_iqr = self.detect_outliers_iqr(values, iqr_factor)
                    mask_zscore = self.detect_outliers_zscore(values, zscore_threshold)
                    mask_isolation = self.detect_outliers_isolation_forest(values, isolation_contamination)
                    outlier_mask = mask_iqr | mask_zscore | mask_isolation
                else:
                    self.logger.warning(f"未知的异常值检测方法: {method}，使用IQR方法")
                    outlier_mask = self.detect_outliers_iqr(values, iqr_factor)
                
                # 统计异常值信息
                outlier_count = np.sum(outlier_mask)
                outlier_percentage = (outlier_count / len(values)) * 100
                
                self.logger.info(f"{param_type}参数异常值统计:")
                self.logger.info(f"  原始数据点数: {original_param_count}")
                self.logger.info(f"  检测到异常值: {outlier_count} ({outlier_percentage:.2f}%)")
                
                if outlier_count > 0:
                    outlier_values = values[outlier_mask]
                    self.logger.info(f"  异常值范围: [{np.min(outlier_values):.4f}, {np.max(outlier_values):.4f}]")
                    self.logger.info(f"  正常值范围: [{np.min(values[~outlier_mask]):.4f}, {np.max(values[~outlier_mask]):.4f}]")
                
                # 从数据中移除异常值
                param_indices = self.processed_data[self.processed_data['parameter_type'] == param_type].index
                outlier_indices = param_indices[outlier_mask]
                
                # 记录移除的异常值数量
                outliers_removed[param_type] = outlier_count
                
                # 从processed_data中删除异常值行
                self.processed_data = self.processed_data.drop(outlier_indices)
            
            # 重置索引
            self.processed_data = self.processed_data.reset_index(drop=True)
            
            final_count = len(self.processed_data)
            total_removed = original_count - final_count
            removal_percentage = (total_removed / original_count) * 100
            
            self.logger.info(f"\n异常值去除完成:")
            self.logger.info(f"  原始数据总数: {original_count}")
            self.logger.info(f"  移除异常值总数: {total_removed} ({removal_percentage:.2f}%)")
            self.logger.info(f"  剩余数据总数: {final_count}")
            self.logger.info(f"  offset参数移除: {outliers_removed['offset']}")
            self.logger.info(f"  exponent参数移除: {outliers_removed['exponent']}")
            
            # 更新各视频的数据统计
            self.logger.info(f"\n去除异常值后的数据分布:")
            for param_type in ['offset', 'exponent']:
                for video in ['video1', 'video2', 'video3']:
                    count = len(self.processed_data[
                        (self.processed_data['parameter_type'] == param_type) & 
                        (self.processed_data['video'] == video)
                    ])
                    self.logger.info(f"  {param_type} - {video}: {count}个数据点")
            
            return True
            
        except Exception as e:
            self.logger.error(f"异常值去除失败: {str(e)}")
            return False
    
    def plot_violin_scatter_plots(self, save_plots=True):
        """Plot violin plots with scatter points overlay"""
        try:
            self.logger.info("开始绘制小提琴图与散点图组合...")
            
            # 设置图形样式
            plt.style.use('default')
            sns.set_palette("husl")
            
            # 创建子图
            fig, axes = plt.subplots(1, 2, figsize=(18, 8))
            
            # 颜色映射
            colors = {'video1': '#FF6B6B', 'video2': '#4ECDC4', 'video3': '#45B7D1'}
            
            # 准备数据用于小提琴图
            offset_data = self.processed_data[self.processed_data['parameter_type'] == 'offset']
            exponent_data = self.processed_data[self.processed_data['parameter_type'] == 'exponent']
            
            # 绘制offset小提琴图 + 散点图
            ax1 = axes[0]
            
            # 创建小提琴图数据
            offset_violin_data = []
            offset_labels = []
            for video in ['video1', 'video2', 'video3']:
                video_data = offset_data[offset_data['video'] == video]['value'].values
                if len(video_data) > 0:
                    offset_violin_data.append(video_data)
                    offset_labels.append(f'Video {video[-1]}')
            
            # 绘制小提琴图
            if offset_violin_data:
                violin_parts = ax1.violinplot(offset_violin_data, positions=[1, 2, 3], 
                                            widths=0.6, showmeans=True, showmedians=True)
                
                # 设置小提琴图颜色
                for i, pc in enumerate(violin_parts['bodies']):
                    video_key = f'video{i+1}'
                    pc.set_facecolor(colors[video_key])
                    pc.set_alpha(0.7)
                    pc.set_edgecolor('black')
                    pc.set_linewidth(1)
                
                # 设置其他元素颜色
                violin_parts['cmeans'].set_color('red')
                violin_parts['cmeans'].set_linewidth(2)
                violin_parts['cmedians'].set_color('blue')
                violin_parts['cmedians'].set_linewidth(2)
                violin_parts['cbars'].set_color('black')
                violin_parts['cmaxes'].set_color('black')
                violin_parts['cmins'].set_color('black')
            
            # 在小提琴图上叠加散点图
            for video in ['video1', 'video2', 'video3']:
                video_data = offset_data[offset_data['video'] == video]
                if len(video_data) > 0:
                    # 添加随机抖动
                    x_jitter = np.random.normal(0, 0.05, len(video_data))
                    video_num = int(video[-1])
                    x_pos = video_num + x_jitter
                    
                    ax1.scatter(x_pos, video_data['value'], 
                              color=colors[video], alpha=0.8, s=20, 
                              edgecolors='white', linewidth=0.5,
                              label=f'Video {video_num} (n={len(video_data)})')
            
            ax1.set_xlabel('Video', fontsize=12)
            ax1.set_ylabel('Offset Value', fontsize=12)
            ax1.set_title('FOOOF Offset Parameters Distribution', fontsize=14, fontweight='bold')
            ax1.set_xticks([1, 2, 3])
            ax1.set_xticklabels(['Video 1', 'Video 2', 'Video 3'])
            ax1.legend(loc='upper right')
            ax1.grid(True, alpha=0.3)
            
            # 绘制exponent小提琴图 + 散点图
            ax2 = axes[1]
            
            # 创建小提琴图数据
            exponent_violin_data = []
            exponent_labels = []
            for video in ['video1', 'video2', 'video3']:
                video_data = exponent_data[exponent_data['video'] == video]['value'].values
                if len(video_data) > 0:
                    exponent_violin_data.append(video_data)
                    exponent_labels.append(f'Video {video[-1]}')
            
            # 绘制小提琴图
            if exponent_violin_data:
                violin_parts = ax2.violinplot(exponent_violin_data, positions=[1, 2, 3], 
                                            widths=0.6, showmeans=True, showmedians=True)
                
                # 设置小提琴图颜色
                for i, pc in enumerate(violin_parts['bodies']):
                    video_key = f'video{i+1}'
                    pc.set_facecolor(colors[video_key])
                    pc.set_alpha(0.7)
                    pc.set_edgecolor('black')
                    pc.set_linewidth(1)
                
                # 设置其他元素颜色
                violin_parts['cmeans'].set_color('red')
                violin_parts['cmeans'].set_linewidth(2)
                violin_parts['cmedians'].set_color('blue')
                violin_parts['cmedians'].set_linewidth(2)
                violin_parts['cbars'].set_color('black')
                violin_parts['cmaxes'].set_color('black')
                violin_parts['cmins'].set_color('black')
            
            # 在小提琴图上叠加散点图
            for video in ['video1', 'video2', 'video3']:
                video_data = exponent_data[exponent_data['video'] == video]
                if len(video_data) > 0:
                    # 添加随机抖动
                    x_jitter = np.random.normal(0, 0.05, len(video_data))
                    video_num = int(video[-1])
                    x_pos = video_num + x_jitter
                    
                    ax2.scatter(x_pos, video_data['value'], 
                              color=colors[video], alpha=0.8, s=20, 
                              edgecolors='white', linewidth=0.5,
                              label=f'Video {video_num} (n={len(video_data)})')
            
            ax2.set_xlabel('Video', fontsize=12)
            ax2.set_ylabel('Exponent Value', fontsize=12)
            ax2.set_title('FOOOF Exponent Parameters Distribution', fontsize=14, fontweight='bold')
            ax2.set_xticks([1, 2, 3])
            ax2.set_xticklabels(['Video 1', 'Video 2', 'Video 3'])
            ax2.legend(loc='upper right')
            ax2.grid(True, alpha=0.3)
            
            # 添加图例说明
            fig.text(0.5, 0.02, 'Red line: Mean | Blue line: Median | Violin shape: Data distribution density', 
                    ha='center', fontsize=10, style='italic')
            
            plt.tight_layout()
            plt.subplots_adjust(bottom=0.1)
            
            if save_plots:
                plot_filename = f"fooof_violin_scatter_plots_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
                plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
                self.logger.info(f"小提琴图已保存: {plot_filename}")
            
            plt.show()
            
            return True
            
        except Exception as e:
            self.logger.error(f"绘制小提琴图失败: {str(e)}")
            return False
    
    def perform_statistical_tests(self):
        """Perform statistical tests"""
        try:
            self.logger.info("开始统计检验...")
            
            # 视频对比组合
            video_pairs = [('video1', 'video2'), ('video2', 'video3'), ('video1', 'video3')]
            
            results = {}
            
            for param_type in ['offset', 'exponent']:
                self.logger.info(f"\n=== {param_type.upper()}参数统计检验 ===")
                results[param_type] = {}
                
                param_data = self.processed_data[self.processed_data['parameter_type'] == param_type]
                
                for video1, video2 in video_pairs:
                    self.logger.info(f"\n{video1} vs {video2}:")
                    
                    # 获取两个视频的数据
                    data1 = param_data[param_data['video'] == video1]['value'].values
                    data2 = param_data[param_data['video'] == video2]['value'].values
                    
                    if len(data1) == 0 or len(data2) == 0:
                        self.logger.warning(f"数据不足，跳过{video1} vs {video2}的比较")
                        continue
                    
                    # 描述性统计
                    mean1, std1 = np.mean(data1), np.std(data1)
                    mean2, std2 = np.mean(data2), np.std(data2)
                    
                    self.logger.info(f"{video1}: Mean={mean1:.4f}, SD={std1:.4f}, n={len(data1)}")
                    self.logger.info(f"{video2}: Mean={mean2:.4f}, SD={std2:.4f}, n={len(data2)}")
                    
                    # 正态性检验
                    _, p_norm1 = stats.shapiro(data1[:5000] if len(data1) > 5000 else data1)
                    _, p_norm2 = stats.shapiro(data2[:5000] if len(data2) > 5000 else data2)
                    
                    self.logger.info(f"Normality test - {video1}: p={p_norm1:.4f}, {video2}: p={p_norm2:.4f}")
                    
                    # 方差齐性检验
                    _, p_var = stats.levene(data1, data2)
                    self.logger.info(f"Levene's test for equal variances: p={p_var:.4f}")
                    
                    # 选择合适的检验方法
                    if p_norm1 > 0.05 and p_norm2 > 0.05:
                        # 数据符合正态分布，使用t检验
                        if p_var > 0.05:
                            # 方差齐性，使用独立样本t检验
                            t_stat, p_value = stats.ttest_ind(data1, data2)
                            test_type = "Independent t-test"
                        else:
                            # 方差不齐，使用Welch's t检验
                            t_stat, p_value = stats.ttest_ind(data1, data2, equal_var=False)
                            test_type = "Welch's t-test"
                    else:
                        # 数据不符合正态分布，使用Mann-Whitney U检验
                        t_stat, p_value = stats.mannwhitneyu(data1, data2, alternative='two-sided')
                        test_type = "Mann-Whitney U test"
                    
                    # Effect size calculation (Cohen's d)
                    # Cohen's d measures the standardized difference between two means
                    # Interpretation: <0.2=Small, 0.2-0.5=Medium, 0.5-0.8=Large, >0.8=Very Large
                    # Effect size indicates practical significance, not just statistical significance
                    pooled_std = np.sqrt(((len(data1) - 1) * std1**2 + (len(data2) - 1) * std2**2) / 
                                       (len(data1) + len(data2) - 2))
                    cohens_d = (mean1 - mean2) / pooled_std if pooled_std > 0 else 0
                    
                    # 保存结果
                    results[param_type][f"{video1}_vs_{video2}"] = {
                        'test_type': test_type,
                        'statistic': t_stat,
                        'p_value': p_value,
                        'cohens_d': cohens_d,
                        'mean1': mean1,
                        'mean2': mean2,
                        'std1': std1,
                        'std2': std2,
                        'n1': len(data1),
                        'n2': len(data2)
                    }
                    
                    # 显著性判断
                    significance = ""
                    if p_value < 0.001:
                        significance = "***"
                    elif p_value < 0.01:
                        significance = "**"
                    elif p_value < 0.05:
                        significance = "*"
                    else:
                        significance = "ns"
                    
                    self.logger.info(f"{test_type} results:")
                    self.logger.info(f"Test statistic: {t_stat:.4f}")
                    self.logger.info(f"p-value: {p_value:.6f} {significance}")
                    self.logger.info(f"Effect size (Cohen's d): {cohens_d:.4f}")
                    
                    # Effect size interpretation
                    if abs(cohens_d) < 0.2:
                        effect_size = "Small"
                    elif abs(cohens_d) < 0.5:
                        effect_size = "Medium"
                    elif abs(cohens_d) < 0.8:
                        effect_size = "Large"
                    else:
                        effect_size = "Very Large"
                    
                    self.logger.info(f"Effect size: {effect_size}")
            
            self.logger.info("\n=== 统计检验完成 ===")
            return results
            
        except Exception as e:
            self.logger.error(f"统计检验失败: {str(e)}")
            return None
    
    def run_analysis(self, outlier_method='iqr', iqr_factor=1.5, zscore_threshold=3, 
                     isolation_contamination=0.1):
        """
        Run complete analysis workflow
        
        Parameters:
        -----------
        outlier_method : str
            异常值检测方法: 'iqr', 'zscore', 'isolation_forest', 'combined'
        iqr_factor : float
            IQR方法的倍数因子，默认1.5
        zscore_threshold : float
            Z-score方法的阈值，默认3
        isolation_contamination : float
            Isolation Forest方法的异常值比例，默认0.1
        """
        self.logger.info("开始FOOOF参数统计分析...")
        
        # 1. 加载数据
        if not self.load_data():
            return False
        
        # 2. 预处理数据
        if not self.preprocess_data():
            return False
        
        # 3. 去除异常值
        if not self.remove_outliers(method=outlier_method, 
                                   iqr_factor=iqr_factor,
                                   zscore_threshold=zscore_threshold,
                                   isolation_contamination=isolation_contamination):
            return False
        
        # 4. 绘制小提琴图与散点图组合
        if not self.plot_violin_scatter_plots():
            return False
        
        # 5. 执行统计检验
        results = self.perform_statistical_tests()
        if results is None:
            return False
        
        self.logger.info("FOOOF参数统计分析完成！")
        return True


def main():
    """Main function"""
    # 设置文件路径
    csv_file = "F:\eye_eeg\eeg_tongjijianyan/fooof_batch_results.csv"
    log_file = "F:\eye_eeg\eeg_tongjijianyan/fooof_statistical_analysis.log"
    
    # 异常值检测参数设置
    outlier_method = 'iqr'  # 可选: 'iqr', 'zscore', 'isolation_forest', 'combined'
    iqr_factor = 1.5        # IQR方法的倍数因子
    zscore_threshold = 3    # Z-score方法的阈值
    isolation_contamination = 0.1  # Isolation Forest方法的异常值比例
    
    print(f"🔍 异常值检测设置:")
    print(f"   方法: {outlier_method}")
    print(f"   IQR倍数因子: {iqr_factor}")
    print(f"   Z-score阈值: {zscore_threshold}")
    print(f"   Isolation Forest异常值比例: {isolation_contamination}")
    print()
    
    # 创建分析器并运行分析
    analyzer = FOOOFStatisticalAnalyzer(csv_file, log_file)
    success = analyzer.run_analysis(
        outlier_method=outlier_method,
        iqr_factor=iqr_factor,
        zscore_threshold=zscore_threshold,
        isolation_contamination=isolation_contamination
    )
    
    if success:
        print("\n✅ 分析完成！请查看生成的图片和日志文件。")
        print("📊 已去除异常值并重新进行统计分析和可视化。")
    else:
        print("\n❌ 分析过程中出现错误，请查看日志文件。")


if __name__ == "__main__":
    main()