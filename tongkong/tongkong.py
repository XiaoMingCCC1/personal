      * **Events.txtのエラー**: `expected 1 fields in line 4, saw 2`。これは `pd.read_csv` がメタデータ行（"Subject: NA"など）をテーブルデータとして読み込もうとして失敗しています。解決策として、このファイルはCSVとして一括読み込みせず、行ごとに解析してターゲットとなるイベント（UserEvent 1 13）のタイムスタンプを抽出します。
      * **Samples.txtのエラー**: `can only concatenate str (not "float") to str`。これは、データフレームの列が数値ではなく文字列（Object型）として読み込まれていることが原因です（おそらくヘッダーの不整合やMSG行の混入）。解決策として、`Type`列が`SMP`（サンプルデータ）の行のみをフィルタリングし、瞳孔径カラムを強制的に数値型（float）に変換します。

2.  **ロジックの修正 (Logic Refinement)**:

      * **ターゲットイベントの特定**: ユーザーが指定した `UserEvent 1 13` (Message: 20) のタイムスタンプを `Events.txt` から特定する専用関数 `get_cutoff_timestamp` を実装します。
      * **データ抽出範囲**: 特定したタイムスタンプより「前」のデータのみを `Samples.txt` から抽出します。
      * **フォーマット**: 指定されたヘッダー形式（`# STFT窗口...` 等）に合わせて出力関数を書き換えます。

3.  **コード構築 (Code Construction)**:

      * `load_events_cutoff`: Eventsファイルを解析し、終了時刻を取得。
      * `process_single_file`: SamplesとEventsのペアリングを行い、カットオフ時間を適用。
      * `extract_pupil_features`: フィルタリングされたデータに対し、指定された計算処理（左右平均、ウィンドウ処理）を実行。

-----

### 修正後のコード (Python)

```python
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
瞳孔大小特征提取器 (Pupil Size Extractor)
修正版: 解决Events文件解析错误及Samples数据类型错误，并增加特定事件截断功能。

作者: AI Assistant
创建时间: 2025-12-15
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime
import logging
from pathlib import Path
import glob
import warnings

warnings.filterwarnings('ignore')

class PupilSizeExtractor:
    """瞳孔大小特征提取器"""
    
    def __init__(self, input_dir, output_dir, sampling_rate=120, window_length=2.0, overlap_ratio=0.5):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.sampling_rate = sampling_rate
        self.window_length = window_length
        self.overlap_ratio = overlap_ratio
        
        self.window_samples = int(window_length * sampling_rate)
        self.step_samples = int(self.window_samples * (1 - overlap_ratio))
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.setup_logging()
        
    def setup_logging(self):
        log_file = self.output_dir / f"pupil_extraction_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file, encoding='utf-8'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)

    def get_cutoff_timestamp(self, events_path):
        """
        解析Events文件，寻找指定结束事件的时间戳
        目标: UserEvent 1 13 (Message: 20)
        """
        target_trial = "1"
        target_number = "13"
        # 也可以根据 Description: "Message: 20" 判定，但 Trial/Number 更唯一
        
        try:
            with open(events_path, 'r', encoding='utf-8') as f:
                for line in f:
                    # 跳过注释或空行
                    if line.startswith('#') or not line.strip():
                        continue
                        
                    parts = line.strip().split('\t')
                    
                    # 检查是否为 UserEvent 行
                    # 格式: Event Type | Trial | Number | Start | Description
                    if len(parts) >= 4 and parts[0] == "UserEvent":
                        trial = parts[1]
                        number = parts[2]
                        start_time = parts[3]
                        
                        # 检查是否匹配目标事件 (Trial 1, Number 13)
                        if trial == target_trial and number == target_number:
                            self.logger.info(f"找到截断事件: UserEvent {trial} {number} at {start_time}")
                            return float(start_time)
                            
            self.logger.warning(f"未在 {events_path.name} 中找到目标事件(UserEvent 1 13)，将使用全部数据")
            return None
            
        except Exception as e:
            self.logger.error(f"解析Events文件失败 {events_path}: {str(e)}")
            return None

    def load_samples_data(self, file_path):
        """
        加载并清洗Samples数据
        """
        try:
            # 1. 寻找数据起始行 (Time\t...)
            header_line_num = 0
            with open(file_path, 'r', encoding='utf-8') as f:
                for i, line in enumerate(f):
                    if line.startswith('Time\t') or line.startswith('Time '):
                        header_line_num = i
                        break
            
            # 2. 读取数据 (指定分隔符，跳过元数据)
            # low_memory=False 防止混合类型警告
            df = pd.read_csv(file_path, sep='\t', skiprows=header_line_num, low_memory=False)
            
            # 清理列名空格
            df.columns = df.columns.str.strip()
            
            # 3. 过滤只保留 SMP 类型的数据 (去除 MSG 等行)
            if 'Type' in df.columns:
                df = df[df['Type'] == 'SMP']
            
            # 4. 强制转换数值列 (解决 "can only concatenate str" 错误)
            numeric_cols = ['Time', 'L Dia X [px]', 'L Dia Y [px]', 'R Dia X [px]', 'R Dia Y [px]']
            for col in numeric_cols:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors='coerce')
            
            # 删除转换后 Time 为 NaN 的行
            df = df.dropna(subset=['Time'])
            
            self.logger.info(f"成功加载Samples文件: {file_path.name}, 有效SMP数据行数: {len(df)}")
            return df
            
        except Exception as e:
            self.logger.error(f"加载Samples文件失败 {file_path}: {str(e)}")
            return None
    
    def extract_pupil_features(self, df, cutoff_time=None):
        """
        提取瞳孔大小特征
        """
        pupil_data = []
        
        # 1. 如果有截断时间，过滤数据
        if cutoff_time is not None:
            original_len = len(df)
            df = df[df['Time'] < cutoff_time]
            self.logger.info(f"应用时间截断: {cutoff_time}, 数据量 {original_len} -> {len(df)}")
            
        if len(df) == 0:
            return []

        # 2. 获取数据数组
        left_pupil_x = df['L Dia X [px]'].values
        left_pupil_y = df['L Dia Y [px]'].values
        right_pupil_x = df['R Dia X [px]'].values
        right_pupil_y = df['R Dia Y [px]'].values
        time_values = df['Time'].values
        
        # 3. 计算单眼直径 (X, Y平均)
        left_pupil_diameter = (left_pupil_x + left_pupil_y) / 2
        right_pupil_diameter = (right_pupil_x + right_pupil_y) / 2
        
        # 处理无效值 (0 -> NaN)
        left_pupil_diameter = np.where(left_pupil_diameter <= 0, np.nan, left_pupil_diameter)
        right_pupil_diameter = np.where(right_pupil_diameter <= 0, np.nan, right_pupil_diameter)
        
        # 4. 滑动窗口处理
        total_samples = len(df)
        start_time_global = time_values[0]
        
        for start_idx in range(0, total_samples - self.window_samples + 1, self.step_samples):
            end_idx = start_idx + self.window_samples
            
            # 提取窗口
            win_left = left_pupil_diameter[start_idx:end_idx]
            win_right = right_pupil_diameter[start_idx:end_idx]
            win_time = time_values[start_idx:end_idx]
            
            # 窗口中心时间
            center_idx = start_idx + self.window_samples // 2
            # 相对时间（秒）
            relative_time = (time_values[center_idx] - start_time_global) / 1000000.0
            
            # 计算均值
            left_mean = np.nanmean(win_left)
            right_mean = np.nanmean(win_right)
            
            # 双眼合并逻辑
            if not np.isnan(left_mean) and not np.isnan(right_mean):
                pupil_size = (left_mean + right_mean) / 2
            elif not np.isnan(left_mean):
                pupil_size = left_mean
            elif not np.isnan(right_mean):
                pupil_size = right_mean
            else:
                pupil_size = np.nan
            
            pupil_data.append({
                'time_seconds': relative_time,
                'pupil_size': pupil_size
            })
        
        return pupil_data
    
    def save_features(self, pupil_data, events_filename, samples_filename):
        """
        保存结果到txt，符合指定格式
        """
        if not pupil_data:
            return
            
        timestamp_str = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        output_filename = f"pupil_size_result_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        output_path = self.output_dir / output_filename
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("# 眼动数据STFT处理后的瞳孔大小数据\n")
            f.write(f"# 生成时间: {timestamp_str}\n")
            f.write(f"# 采样率: {self.sampling_rate} Hz\n")
            f.write(f"# STFT窗口: {self.window_length} 秒\n")
            # 此时在注释中加入源文件名，符合您的要求示例
            f.write(f"# Events文件: {events_filename}\n") 
            f.write(f"# Samples文件: {samples_filename}\n")
            f.write(f"# 重叠率: {self.overlap_ratio * 100}%\n")
            f.write("# winaverage: 0\n")
            f.write("# =====================================\n")
            f.write("\n")
            f.write("# 时间(秒)\t瞳孔大小估计值\n")
            
            for p in pupil_data:
                t = p['time_seconds']
                val = p['pupil_size']
                if not np.isnan(val):
                    f.write(f"{t:.4f}\t{val:.6f}\n")
                else:
                    f.write(f"{t:.4f}\tNaN\n")
                    
        self.logger.info(f"结果已保存: {output_path}")

    def process_all_files(self):
        """主处理逻辑: 匹配 Events 和 Samples 文件"""
        self.logger.info("开始处理...")
        
        # 查找所有 Samples.txt
        samples_files = glob.glob(str(self.input_dir / "*Samples.txt"))
        
        if not samples_files:
            self.logger.error("未找到 *Samples.txt 文件")
            return
            
        for samples_path_str in samples_files:
            samples_path = Path(samples_path_str)
            base_name = samples_path.name.replace(" Samples.txt", "")
            
            # 尝试找对应的 Events 文件
            events_path = self.input_dir / f"{base_name} Events.txt"
            
            if not events_path.exists():
                self.logger.warning(f"跳过: 找不到对应的Events文件 {events_path}")
                continue
                
            self.logger.info(f"正在处理文件对: {base_name}")
            
            # 1. 获取截断时间 (UserEvent 1 13)
            cutoff_time = self.get_cutoff_timestamp(events_path)
            
            # 2. 加载 Samples 数据
            df = self.load_samples_data(samples_path)
            
            if df is not None:
                # 3. 提取特征 (带时间截断)
                features = self.extract_pupil_features(df, cutoff_time)
                
                # 4. 保存
                self.save_features(features, events_path.name, samples_path.name)
        
        self.logger.info("全部处理完成")

def main():
    # 请根据实际情况修改路径
    input_directory = r"F:\eye_eeg\jiequ\jingxitai_yandong"
    output_directory = r"F:\eye_eeg\jiequ\jingxitai_yandong"
    
    extractor = PupilSizeExtractor(
        input_dir=input_directory,
        output_dir=output_directory,
        sampling_rate=120,   # 根据实际采样率调整
        window_length=2.0,
        overlap_ratio=0.5
    )
    
    extractor.process_all_files()

if __name__ == "__main__":
    main()
