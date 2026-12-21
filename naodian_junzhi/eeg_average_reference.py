#!/usr/bin/env python3
"""
EEG平均参考处理脚本
模仿EEGLAB的pop_reref.m功能，对脑电数据进行平均参考处理

平均参考原理:
对于每个时间点，计算所有通道的平均值，然后从每个通道减去这个平均值
new_data[channel, timepoint] = original_data[channel, timepoint] - mean(original_data[:, timepoint])
"""

import numpy as np
import pandas as pd
import os
import glob
from datetime import datetime

def apply_average_reference(data):
    """
    应用平均参考到脑电数据
    
    参数:
    data: numpy array, shape (n_channels, n_timepoints)
    
    返回:
    data_avg_ref: numpy array, 平均参考后的数据
    """
    # 计算每个时间点所有通道的平均值
    channel_mean = np.mean(data, axis=0)  # shape: (n_timepoints,)
    
    # 从每个通道减去平均值
    data_avg_ref = data - channel_mean[np.newaxis, :]
    
    return data_avg_ref

def find_extracted_csv_files(input_dir):
    """
    在指定目录下查找所有_extracted.csv文件
    
    参数:
    input_dir: 输入目录路径
    
    返回:
    list: 包含所有找到的CSV文件路径的列表
    """
    pattern = os.path.join(input_dir, "*", "*_extracted.csv")
    print(f"搜索模式: {pattern}")
    csv_files = glob.glob(pattern)
    print(f"glob找到的文件: {csv_files}")
    return csv_files

def process_eeg_files():
    """处理所有脑电文件"""
    
    print("开始脑电数据平均参考处理...")
    print(f"处理时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # 定义输入和输出目录
    input_dir = r"F:\eye_eeg\jiequ\paowan"
    output_dir = r"F:\eye_eeg\jiequ\data_jiequ_ave"
    
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    print(f"输出目录: {output_dir}")
    
    # 查找所有_extracted.csv文件
    csv_files = find_extracted_csv_files(input_dir)
    print(f"找到 {len(csv_files)} 个CSV文件需要处理")
    
    if not csv_files:
        print("错误: 未找到任何_extracted.csv文件!")
        return []
    
    results_summary = []
    
    for i, input_file in enumerate(csv_files):
        print(f"\n正在处理文件 {i+1}/{len(csv_files)}: {os.path.basename(input_file)}")
        
        try:
            # 读取CSV数据 - 使用pandas处理带有行列标签的CSV
            print("  读取数据...")
            df = pd.read_csv(input_file, index_col=0)  # 第一列作为行索引（通道名）
            
            # 转换为numpy数组进行处理
            data = df.values  # shape: (n_channels, n_timepoints)
            channel_names = df.index.tolist()  # 通道名列表
            
            # 显示数据信息
            n_channels, n_timepoints = data.shape
            print(f"  数据维度: {n_channels} 通道 x {n_timepoints} 时间点")
            print(f"  通道名称: {channel_names[:5]}..." if len(channel_names) > 5 else f"  通道名称: {channel_names}")
            print(f"  数据范围: {data.min():.2f} 到 {data.max():.2f}")
            print(f"  原始数据均值: {data.mean():.2f}")
            print(f"  原始数据标准差: {data.std():.2f}")
            
            # 应用平均参考
            print("  计算平均参考...")
            data_avg_ref = apply_average_reference(data)
            
            # 验证平均参考结果
            verification_mean = np.mean(data_avg_ref, axis=0)
            max_residual = np.max(np.abs(verification_mean))
            print(f"  验证: 最大残差 = {max_residual:.2e} (应该接近0)")
            
            # 显示处理后的数据信息
            print(f"  处理后数据范围: {data_avg_ref.min():.2f} 到 {data_avg_ref.max():.2f}")
            print(f"  处理后数据均值: {data_avg_ref.mean():.2f}")
            print(f"  处理后数据标准差: {data_avg_ref.std():.2f}")
            
            # 生成输出文件名
            input_basename = os.path.basename(input_file)
            output_filename = input_basename.replace('_extracted.csv', '_extracted_AvgRef.csv')
            output_file = os.path.join(output_dir, output_filename)
            
            # 创建输出DataFrame，保持原有的行列结构
            df_output = pd.DataFrame(data_avg_ref, index=channel_names, columns=df.columns)
            
            # 保存结果
            print(f"  保存到: {output_filename}")
            df_output.to_csv(output_file)
            
            # 记录处理结果
            results_summary.append({
                'input_file': input_file,
                'output_file': output_file,
                'n_channels': n_channels,
                'n_timepoints': n_timepoints,
                'original_mean': data.mean(),
                'original_std': data.std(),
                'avgref_mean': data_avg_ref.mean(),
                'avgref_std': data_avg_ref.std(),
                'max_residual': max_residual,
                'file_size_kb': os.path.getsize(output_file) / 1024 if os.path.exists(output_file) else 0
            })
            
            print(f"  文件 {os.path.basename(input_file)} 处理完成!")
            
        except Exception as e:
            print(f"错误处理文件 {os.path.basename(input_file)}: {str(e)}")
            continue
    
    # 生成处理报告
    print("\n" + "="*50)
    print("处理报告")
    print("="*50)
    print(f"处理时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"输入目录: {input_dir}")
    print(f"输出目录: {output_dir}")
    print(f"找到文件数: {len(csv_files)}")
    print(f"成功处理文件数: {len(results_summary)}")
    
    if results_summary:
        print("\n详细结果:")
        for result in results_summary:
            print(f"\n文件: {os.path.basename(result['input_file'])}")
            print(f"  输出: {os.path.basename(result['output_file'])}")
            print(f"  维度: {result['n_channels']} x {result['n_timepoints']}")
            print(f"  原始数据 - 均值: {result['original_mean']:.2f}, 标准差: {result['original_std']:.2f}")
            print(f"  平均参考后 - 均值: {result['avgref_mean']:.2f}, 标准差: {result['avgref_std']:.2f}")
            print(f"  验证残差: {result['max_residual']:.2e}")
            print(f"  文件大小: {result['file_size_kb']:.2f} KB")
    
    print(f"\n平均参考处理完成! 共生成 {len(results_summary)} 个输出文件。")
    print(f"所有输出文件保存在: {output_dir}")
    
    return results_summary

if __name__ == "__main__":
    # 运行处理
    results = process_eeg_files()
    
    # 显示生成的文件
    output_dir = r"F:\eye_eeg\jiequ\data_jiequ_ave"
    if os.path.exists(output_dir):
        output_files = [f for f in os.listdir(output_dir) if f.endswith('_AvgRef.csv')]
        if output_files:
            print(f"\n生成的平均参考文件 (共{len(output_files)}个):")
            for output_file in output_files:
                full_path = os.path.join(output_dir, output_file)
                if os.path.exists(full_path):
                    file_size = os.path.getsize(full_path) / 1024
                    print(f"  ✓ {output_file} ({file_size:.2f} KB)")
        else:
            print("\n未找到生成的平均参考文件")
    else:
        print(f"\n输出目录不存在: {output_dir}")