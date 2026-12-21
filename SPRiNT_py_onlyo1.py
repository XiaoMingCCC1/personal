# Python SPRiNT - 批量处理版本
# Author: Luc Wilson (2023)
# Modified for batch processing multiple subjects

from math import floor
from statistics import median
from itertools import compress
import numpy as np
import pandas as pd
import os
import csv
import glob
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import fooof
from fooof.data import FOOOFResults
from fooof.sim.gen import gen_periodic
from fooof.sim.gen import gen_aperiodic
from fooof.objs.utils import combine_fooofs
from copy import deepcopy
import scipy.signal
import logging
from datetime import datetime

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 设置日志记录
def setup_logging(output_dir=None):
    """设置日志记录器"""
    if output_dir is None:
        log_dir = os.path.join('F:', 'eye_eeg', 'jiequ', 'jiequ_fooof_eeg')
    else:
        log_dir = output_dir
    
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
     
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = os.path.join(log_dir, f'SPRiNT_batch_analysis_{timestamp}.log')
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

# 进度管理功能
def get_progress_file_path(output_dir):
    """获取进度文件路径"""
    return os.path.join(output_dir, 'processing_progress.txt')

def load_completed_files(output_dir):
    """加载已完成的文件列表"""
    progress_file = get_progress_file_path(output_dir)
    completed_files = set()
    
    if os.path.exists(progress_file):
        try:
            with open(progress_file, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith('#'):
                        completed_files.add(line)
            print(f"从进度文件加载了 {len(completed_files)} 个已完成的文件")
        except Exception as e:
            print(f"读取进度文件时出错: {e}")
    else:
        print("未找到进度文件，将从头开始处理")
    
    return completed_files

def save_completed_file(output_dir, file_path):
    """保存已完成的文件到进度文件"""
    progress_file = get_progress_file_path(output_dir)
    
    try:
        # 使用追加模式写入
        with open(progress_file, 'a', encoding='utf-8') as f:
            f.write(f"{file_path}\n")
    except Exception as e:
        print(f"保存进度文件时出错: {e}")

def initialize_progress_file(output_dir, total_files):
    """初始化进度文件，写入头部信息"""
    progress_file = get_progress_file_path(output_dir)
    
    try:
        # 如果文件不存在，创建并写入头部信息
        if not os.path.exists(progress_file):
            with open(progress_file, 'w', encoding='utf-8') as f:
                f.write(f"# SPRiNT 批量处理进度文件\n")
                f.write(f"# 开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"# 总文件数: {total_files}\n")
                f.write(f"# 已完成的文件列表:\n")
    except Exception as e:
        print(f"初始化进度文件时出错: {e}")

def get_processing_statistics(completed_files, total_files):
    """获取处理统计信息"""
    completed_count = len(completed_files)
    remaining_count = total_files - completed_count
    completion_rate = (completed_count / total_files * 100) if total_files > 0 else 0
    
    return {
        'completed': completed_count,
        'remaining': remaining_count,
        'total': total_files,
        'completion_rate': completion_rate
    }

def find_eeg_files(data_dir):
    """查找所有的EEG数据文件"""
    # 首先尝试在子目录中查找
    # pattern_subdir = os.path.join(data_dir, '*', '*_AvgRef.csv')
    pattern_subdir = os.path.join(data_dir, '*', '*.csv')
    eeg_files = glob.glob(pattern_subdir)
    
    # 如果在子目录中没找到，直接在目录中查找
    if not eeg_files:
        #pattern_direct = os.path.join(data_dir, '*_AvgRef.csv')
        pattern_direct = os.path.join(data_dir, '*.csv')
        eeg_files = glob.glob(pattern_direct)
    
    return sorted(eeg_files)

def downsample_data(data, original_fs, target_fs):
    """
    将EEG数据从原始采样率降采样到目标采样率
    
    参数:
    data: numpy数组，EEG数据
    original_fs: 原始采样率 (Hz)
    target_fs: 目标采样率 (Hz)
    
    返回:
    downsampled: 降采样后的数据
    """
    if original_fs == target_fs:
        return data
    
    # 计算降采样因子
    downsample_factor = int(original_fs / target_fs)
    
    # 检查数据长度是否足够进行降采样
    if data.ndim == 1:
        min_length = 30  # 1维数据的最小长度
        if len(data) < min_length:
            logger.warning(f"数据长度 {len(data)} 太短，无法进行降采样，返回原始数据")
            return data
        # 1维数据
        downsampled = scipy.signal.decimate(data, downsample_factor, axis=0)
    else:
        min_length = 30  # 多维数据时间轴的最小长度
        time_axis_length = data.shape[1] if data.shape[1] > data.shape[0] else data.shape[0]
        
        if time_axis_length < min_length:
            logger.warning(f"数据时间轴长度 {time_axis_length} 太短，无法进行降采样，返回原始数据")
            return data
            
        # 确定时间轴方向
        if data.shape[1] > data.shape[0]:
            # 时间轴是axis=1
            downsampled = scipy.signal.decimate(data, downsample_factor, axis=1)
        else:
            # 时间轴是axis=0
            downsampled = scipy.signal.decimate(data, downsample_factor, axis=0)
    
    return downsampled

def SPRiNT_stft_py(F, opt):
    ''' SPRiNT_stft_py: Compute a locally averaged short-time Fourier transform
    (for use in SPRiNT)

    Inputs
    F - Time series (nxm numpy array),
    where n is number of channels, m is number of samples
    opt - Model settings/hyperparameters (dict)

    Author: Luc Wilson (2023)
    '''
    # Get sampling frequency
    n_chan = F.shape
    if not len(n_chan) > 1:
        n_sample = n_chan[0]
    else:
        n_sample = n_chan[1]

    sfreq = opt['sfreq']
    avgWin = opt['WinAverage']

    # Initialize returned values
    ind_good = 1  # index for kept data

    # WINDOWING
    Lwin = round(opt['WinLength'] * opt['sfreq'])  # n data points per window
    Loverlap = round(Lwin * opt["WinOverlap"] / 100)  # n data points in overlap

    # If window is too small
    if Lwin < 50:
        print("Time window too small, please increase and run process again.")
        return
    # If window is bigger than the data
    elif Lwin > n_sample:
        Lwin = len(F[0])
        Lwin = Lwin - (Lwin % 2)  # Make sure the number of samples is even
        Loverlap = 0
        Nwin = 1
        print("Time window too large, using entire recording for spectrum.")
    # Else: there is at least one full time window
    else:
        Lwin = Lwin - (Lwin % 2)  # Make sure the number of samples is even
        Nwin = (n_sample - Loverlap) // (Lwin - Loverlap)

    # Positive frequency bins spanned by FFT
    FreqVector = sfreq / 2 * np.linspace(0, 1, round(Lwin / 2 + 1))
    # Determine hamming window shape/power
    Win = np.hanning(Lwin)
    WinNoisePowerGain = sum(Win**2)
    
    # 防止除零错误
    if WinNoisePowerGain == 0:
        WinNoisePowerGain = 1e-10
        logger.warning("WinNoisePowerGain为零，设置为小值以避免除零错误")
    
    # 修改：当WinAverage为0时，不进行平均
    if avgWin == 0:
        avgWin = 1
        ts = np.full(Nwin, np.nan)
        if len(n_chan) > 1:
            TF = np.full((len(F), Nwin, len(FreqVector)), np.nan)
        else:
            TF = np.full((1, Nwin, len(FreqVector)), np.nan)
    else:
        # Initialize STFT, time matrices
        ts = np.full((Nwin-(avgWin-1)),np.nan)
        if len(n_chan) > 1:
            TF = np.full((len(F), Nwin - (avgWin - 1), len(FreqVector)), np.nan)
            TFtmp = np.full((len(F), avgWin, len(FreqVector)), np.nan)
        else:
            TF = np.full((1, Nwin - (avgWin - 1), len(FreqVector)), np.nan)
            TFtmp = np.full((1, avgWin, len(FreqVector)), np.nan)

    # Calculate FFT for each window
    TFfull = np.zeros((len(F), Nwin, len(FreqVector)))
    for iWin in range(Nwin):
        # Build indices
        iTimes = list(range((iWin)*(Lwin-Loverlap),Lwin+(iWin)*(Lwin-Loverlap)))
        center_time = floor(median(np.add(np.array(iTimes),1))-\
            (avgWin-1)/2*(Lwin-Loverlap))/sfreq  # 修改：使用实际采样率
        if len(n_chan) > 1:
            Fwin = F[:, iTimes]
            Fwin = Fwin- Fwin.mean(axis=1, keepdims=True)
        else:
            Fwin = F[iTimes]
            Fwin = Fwin - Fwin.mean()
        # Apply a Hann window to signal
        Fw = np.multiply(Fwin,Win)
        # Compute FFT
        Ffft = np.fft.fft(Fw, Lwin)
        if len(n_chan) > 1:
            TFwin = Ffft[:, :Lwin//2+1] * \
                np.sqrt(2 / (sfreq * WinNoisePowerGain))
            TFwin[:, [0, -1]] = TFwin[:, [0, -1]] / np.sqrt(2)
            TFwin = np.abs(TFwin)**2
            TFfull[:,iWin,:] = TFwin
            if avgWin == 1:
                TF[:, iWin, :] = TFwin
                ts[iWin] = center_time
            else:
                TFtmp[:, iWin % avgWin, :] = TFwin
        else:
            TFwin = Ffft[:Lwin//2+1] * np.sqrt(2 / (sfreq * WinNoisePowerGain))
            TFwin[[0, -1]] = TFwin[[0, -1]] / np.sqrt(2)
            TFwin = np.abs(TFwin)**2
            TFfull[:,iWin,:] = TFwin
            if avgWin == 1:
                TF[:, iWin, :] = TFwin
                ts[iWin] = center_time
            else:
                TFtmp[:, iWin % avgWin, :] = TFwin
        
        if avgWin > 1:
            if np.isnan(TFtmp[-1, -1, -1]):
                pass
            else:
                # Save STFTs for window
                TF[:, iWin - (avgWin - 1), :] = np.mean(TFtmp, axis=1)
                ts[iWin - (avgWin - 1)] = center_time

    output = {
        "TF": TF,
        "freqs": FreqVector,
        "ts": ts,
        "options": opt
    }

    return output

def SPRiNT_remove_outliers(fooof_chan, ts, opt):
    ''' SPRiNT_remove_outliers: helper function to remove outlier peaks
    according to user-defined specifications

    Input
    fooof_chan - fooof model for a given channel (FOOOFObject)
    ts - sampled times (numpy array)
    opt - Model settings/hyperparameters (dict)

    Author: Luc Wilson (2023)
    '''
    n_peaks_changed = True
    peaks = fooof_chan.get_params('gaussian_params')
    n_peaks = len(peaks)
    npeak_bytime = fooof_chan.n_peaks_

    peaks_tmp = peaks
    n_peaks_tmp = n_peaks
    npeak_bytime_tmp = deepcopy(npeak_bytime)

    while n_peaks_changed:
        n_peaks_changed = False
        remove = [False for _ in range(n_peaks_tmp)]
        n_peaks_tmp2 = n_peaks_tmp

        for p in range(n_peaks_tmp):
            n_close = 0
            close_t = [(np.abs(peaks_tmp[p,3] - peaks_tmp[r,3])\
                <= opt['maxTime']) for r in range(n_peaks_tmp2)]
            close_f = [(np.abs(peaks_tmp[p,0] - peaks_tmp[r,0])\
                <= opt['maxFreq']) for r in range(n_peaks_tmp2)]

            for r in range(n_peaks_tmp2):
                if close_t[r] and close_f[r]:
                    n_close +=1

            if n_close < (opt['minNear']+1):
                remove[p] = True
                npeak_bytime_tmp[int(peaks_tmp[p,3])] -= 1
                n_peaks_tmp -= 1
                n_peaks_changed = True

        peaks_tmp = peaks_tmp[[not bln for bln in remove]]

    fg = list([])
    for t in range(len(ts)):
        tmp = fooof_chan.get_fooof(t)
        if npeak_bytime_tmp[t] != npeak_bytime[t]:
            if npeak_bytime_tmp[t] == 0:
                gaus_pars = []
                pk_fit = gen_periodic(tmp.freqs, [])
                ap_pars = tmp._simple_ap_fit(tmp.freqs,tmp.power_spectrum)
                ap_fit = gen_aperiodic(tmp.freqs, ap_pars)
            else:
                gaus_pars = peaks_tmp[np.where(peaks_tmp[:,3] == t)[0],:3]
                pk_fit = gen_periodic(tmp.freqs, np.array(gaus_pars).flatten())
                ap_pars = tmp._simple_ap_fit(tmp.freqs,tmp.power_spectrum-pk_fit)
                ap_fit = gen_aperiodic(tmp.freqs, ap_pars)
            error = np.abs(tmp.power_spectrum - ap_fit - pk_fit).mean()
            r_squared = np.corrcoef(tmp.power_spectrum, ap_fit + pk_fit)[0][1]**2
            tmp.add_results(FOOOFResults(ap_pars,\
                tmp._create_peak_params(gaus_pars), r_squared, error, gaus_pars))
        fg.append(tmp)
    fg = combine_fooofs(fg)
    return fg

# 批量处理函数
def process_single_file(eeg_file_path, output_dir, logger):
    """处理单个EEG文件"""
    try:
        file_name = os.path.basename(eeg_file_path)
        subject_id = os.path.basename(os.path.dirname(eeg_file_path))
        
        logger.info(f"开始处理文件: {file_name} (被试: {subject_id})")
        
        # 为每个文件创建单独的参数日志
        param_log_file = os.path.join(output_dir, f'SPRiNT_parameters_{subject_id}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')
        param_handler = logging.FileHandler(param_log_file, encoding='utf-8')
        param_handler.setLevel(logging.INFO)
        param_formatter = logging.Formatter('%(message)s')
        param_handler.setFormatter(param_formatter)
        
        param_logger = logging.getLogger(f'param_logger_{subject_id}')
        param_logger.setLevel(logging.INFO)
        param_logger.addHandler(param_handler)
        
        param_logger.info(f"=== SPRiNT 参数提取日志 ===")
        param_logger.info(f"文件: {file_name}")
        param_logger.info(f"被试ID: {subject_id}")
        param_logger.info(f"处理时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        param_logger.info(f"")

        # 读取EEG数据
        try:
            # 使用pandas读取CSV文件，正确处理格式：
            # 第一行是列索引（0,1,2,3...），第二行开始是数据
            # 第一列是通道名（channel_1, channel_2...），后面是数据值
            df = pd.read_csv(eeg_file_path, header=0, index_col=0)
            
            # 检查数据是否包含非数值内容
            logger.info(f"读取的数据形状: {df.shape}")
            logger.info(f"数据类型: {df.dtypes.unique()}")
            
            # 尝试转换为数值类型，处理可能的空值或非数值内容
            data = df.apply(pd.to_numeric, errors='coerce').values
            
            # 检查是否有NaN值
            nan_count = np.isnan(data).sum()
            if nan_count > 0:
                logger.warning(f"发现 {nan_count} 个NaN值，将用0替换")
                data = np.nan_to_num(data, nan=0.0)
            
            logger.info(f"转换后数据形状: {data.shape}")
            logger.info(f"数据范围: [{np.min(data):.2f}, {np.max(data):.2f}]")
            
            # 如果行数大于列数，转置数据以确保 (channels x samples) 格式
            if data.shape[0] > data.shape[1]:
                data = data.T
                logger.info(f"数据已转置为 (channels x samples) 格式")
            
            logger.info(f"数据加载成功，形状: {data.shape}")
            
            # 使用所有通道的数据
            logger.info(f"使用所有 {data.shape[0]} 个通道的数据，数据形状: {data.shape}")
            
            # 设置采样率参数
            original_fs = 500  # 原始采样率500Hz
            target_fs = 120    # 目标采样率120Hz
            
            # 降采样处理
            logger.info(f"开始降采样处理: {original_fs}Hz -> {target_fs}Hz")
            from scipy import signal
            
            # 计算降采样因子
            downsample_factor = original_fs // target_fs
            logger.info(f"降采样因子: {downsample_factor}")
            
            # 对每个通道进行降采样
            downsampled_data = []
            for ch_idx in range(data.shape[0]):
                # 使用scipy的decimate函数进行降采样（包含抗混叠滤波）
                downsampled_ch = signal.decimate(data[ch_idx, :], downsample_factor, ftype='iir')
                downsampled_data.append(downsampled_ch)
            
            data = np.array(downsampled_data)
            logger.info(f"降采样完成，新数据形状: {data.shape}")
            
            # 低通滤波到48Hz
            logger.info("开始低通滤波处理...")
            nyquist = target_fs / 2  # 奈奎斯特频率
            cutoff = 48  # 截止频率48Hz
            
            if cutoff >= nyquist:
                logger.warning(f"截止频率 {cutoff}Hz 超过奈奎斯特频率 {nyquist}Hz，调整为 {nyquist * 0.9}Hz")
                cutoff = nyquist * 0.9
            
            # 设计低通滤波器
            b, a = signal.butter(4, cutoff / nyquist, btype='low')
            
            # 对每个通道应用滤波器
            filtered_data = []
            for ch_idx in range(data.shape[0]):
                filtered_ch = signal.filtfilt(b, a, data[ch_idx, :])
                filtered_data.append(filtered_ch)
            
            data = np.array(filtered_data)
            logger.info(f"低通滤波完成，滤波后数据形状: {data.shape}")
            
            # 保持原有变量名以兼容后续代码
            F_selected = data
            fs = target_fs  # 更新采样率
            
            # 设置STFT参数 - 根据用户要求设置
            opt = {
                "sfreq": target_fs,  # 使用降采样后的采样率120Hz
                "WinLength": 2,      # 窗口长度2秒
                "WinOverlap": 50,    # 窗口重叠50%
                "WinAverage": 0,     # 不进行窗口平均
                "rmoutliers": 1,
                "maxTime": 6,
                "maxFreq": 48,       # 最大频率设为48Hz（与滤波器一致）
                "minNear": 3,
            }
            
            logger.info(f"STFT参数设置: 采样率={target_fs}Hz, 窗口长度={opt['WinLength']}秒, 重叠率={opt['WinOverlap']}%")
            
            # 计算STFT
            logger.info("开始STFT分析")
            output = SPRiNT_stft_py(F_selected, opt)
            logger.info("STFT分析完成")
            
            # 检查并处理功率谱
            TF = output['TF']
            TF = np.nan_to_num(TF, nan=0.0, posinf=0.0, neginf=0.0)
            
            # 只处理非正值，设置为极小值以避免log计算问题
            TF[TF <= 0] = 1e-12
            
            # 改进的无效数据检测逻辑
            logger.info(f'STFT原始TF形状: {TF.shape}')
            
            # 统计原始功率谱信息
            logger.info(f'原始功率谱统计: 均值={np.mean(TF):.6e}, 标准差={np.std(TF):.6e}')
            logger.info(f'原始功率谱范围: [{np.min(TF):.6e}, {np.max(TF):.6e}]')
            
            # 更宽松的无效数据检测
            invalid_count = 0
            for ch in range(TF.shape[0]):
                for t in range(TF.shape[1]):
                    # 检查多个条件：标准差为0、全为NaN、全为0、或者数值异常
                    freq_spectrum = TF[ch, t, :]
                    if (np.std(freq_spectrum) == 0 and np.mean(freq_spectrum) == 0) or \
                       np.all(np.isnan(freq_spectrum)) or \
                       np.all(freq_spectrum == 0) or \
                       np.any(np.isinf(freq_spectrum)):
                        TF[ch, t, :] = np.nan
                        invalid_count += 1
            
            logger.info(f'检测到 {invalid_count} 个无效时间窗口（总共 {TF.shape[0] * TF.shape[1]} 个）')
            
            # 只剔除完全无效的通道和时间窗口
            # 通道级别：如果某个通道超过80%的时间窗口无效，则剔除该通道
            invalid_ratio_threshold = 0.8
            mask_ch = np.zeros(TF.shape[0], dtype=bool)
            for ch in range(TF.shape[0]):
                invalid_ratio = np.sum(np.isnan(TF[ch, :, 0])) / TF.shape[1]
                if invalid_ratio < invalid_ratio_threshold:
                    mask_ch[ch] = True
                else:
                    logger.info(f'剔除通道 {ch}，无效比例: {invalid_ratio:.2%}')
            
            # 时间窗口级别：如果某个时间窗口超过80%的通道无效，则剔除该时间窗口
            mask_time = np.zeros(TF.shape[1], dtype=bool)
            for t in range(TF.shape[1]):
                invalid_ratio = np.sum(np.isnan(TF[:, t, 0])) / TF.shape[0]
                if invalid_ratio < invalid_ratio_threshold:
                    mask_time[t] = True
                else:
                    logger.info(f'剔除时间窗口 {t}，无效比例: {invalid_ratio:.2%}')
            
            # 应用掩码
            TF = TF[mask_ch][:, mask_time]
            output['TF'] = TF
            if 'ts' in output:
                output['ts'] = output['ts'][mask_time]
            
            logger.info(f'剔除后TF形状: {TF.shape}')
            logger.info(f'保留通道数: {np.sum(mask_ch)}/{len(mask_ch)}')
            logger.info(f'保留时间窗口数: {np.sum(mask_time)}/{len(mask_time)}')

            # 更宽松的数据有效性检查
            if TF.size == 0:
                logger.error('错误：所有功率谱数据均被剔除，跳过此文件。')
                return None
            elif TF.shape[1] == 0:
                logger.error('错误：所有时间窗口均被剔除，跳过此文件。')
                return None
            elif TF.shape[0] < 10:  # 至少需要10个通道
                logger.warning(f'警告：剩余通道数较少 ({TF.shape[0]})，结果可能不够可靠')
            elif TF.shape[1] < 5:   # 至少需要5个时间窗口
                logger.warning(f'警告：剩余时间窗口数较少 ({TF.shape[1]})，结果可能不够可靠')

            # 替换0值
            TF[TF == 0] = 1e-12
            
            logger.info(f"原始线性功率谱统计: 均值={np.mean(TF):.6e}, 标准差={np.std(TF):.6e}")
            logger.info(f"原始线性功率谱范围: [{np.min(TF):.6e}, {np.max(TF):.6e}]")
            
            # 关键修复：对功率谱进行归一化处理
            # 方法1：除以均值进行归一化，将数值范围控制在合理区间
            TF_normalized = TF / np.mean(TF)
            
            # 方法2：如果数值仍然过大，进一步缩放到微伏级别
            if np.mean(TF_normalized) > 10:
                TF_normalized = TF_normalized / 1000  # 进一步缩放
                logger.info("应用了额外的缩放因子 1/1000")
            
            # 确保没有无效值
            TF_normalized = np.nan_to_num(TF_normalized, nan=1e-12, posinf=1e12, neginf=1e-12)
            TF_normalized[TF_normalized <= 0] = 1e-12
            
            output['TF'] = TF_normalized
            
            logger.info(f"归一化后功率谱统计: 均值={np.mean(TF_normalized):.6e}, 标准差={np.std(TF_normalized):.6e}")
            logger.info(f"归一化后功率谱范围: [{np.min(TF_normalized):.6e}, {np.max(TF_normalized):.6e}]")

            # FOOOF拟合 - 使用标准参数设置，让FOOOF内部处理对数变换
            logger.info("开始FOOOF拟合...")
            fg = fooof.FOOOFGroup(
                peak_width_limits=[2, 6],     # 标准峰宽范围
                min_peak_height=0.5,          # 标准峰高阈值
                max_n_peaks=3,                # 标准峰值数量
                aperiodic_mode='fixed'        # 使用固定的非周期性模式
            )
            fgs = fooof.fit_fooof_3d(fg, output['freqs'], output['TF'], freq_range=[1, 40])
            logger.info("FOOOF分析完成")

            # 处理所有通道
            logger.info(f"开始处理所有 {len(fgs)} 个通道...")
            fgs = [SPRiNT_remove_outliers(fgs[i], output['ts'], opt) for i in range(len(fgs))]

            # 处理所有通道的参数提取
            logger.info(f"提取所有 {len(fgs)} 个通道的参数...")

            # 检查通道是否存在
            if len(fgs) == 0:
                logger.error(f"错误：没有成功处理的通道")
                return None

            # 提取所有通道的特征
            channel_results = {}

            for ch_idx in range(len(fgs)):
                original_ch = ch_idx + 1  # 通道编号从1开始
                logger.info(f"处理通道 {original_ch} (索引 {ch_idx})...")
                param_logger.info(f"=== 通道 {original_ch} 参数提取开始 ===")
                
                # 提取该通道的功率谱特征
                power_spectrum = output['TF'][ch_idx] if ch_idx < len(output['TF']) else None
                if power_spectrum is not None:
                    param_logger.info(f"数据加载成功，形状: {power_spectrum.shape}")
                    param_logger.info(f"功率谱统计: 均值={np.mean(power_spectrum):.6f}, 标准差={np.std(power_spectrum):.6f}")
                
                # 提取该通道的峰值特征
                peak_features = []
                n_timepoints = len(fgs[ch_idx]) if len(fgs) > ch_idx else 0
                
                param_logger.info(f"STFT分析完成")
                param_logger.info(f"FOOOF分析完成")
                param_logger.info(f"")
                param_logger.info(f"通道 {original_ch} 的参数:")
                
                # 先收集所有非周期性参数
                aperiodic_params = []
                for t in range(n_timepoints):
                    try:
                        ap_params = fgs[ch_idx].get_fooof(t).aperiodic_params_
                        if ap_params is not None:
                            ap_info = {
                                'channel': original_ch,
                                'time_point': t,
                                'time_sec': output['ts'][t] if t < len(output['ts']) else np.nan,
                                'offset': ap_params[0] if len(ap_params) > 0 else np.nan,
                                'exponent': ap_params[1] if len(ap_params) > 1 else np.nan
                            }
                            aperiodic_params.append(ap_info)
                    except Exception as e:
                        logger.warning(f"提取通道{original_ch}非周期性参数时出错: {str(e)}")
                        continue
                
                # 记录非周期性分量
                param_logger.info(f"非周期性分量:")
                for ap_info in aperiodic_params:
                    param_logger.info(f"  时间点 {ap_info['time_point']}:")
                    param_logger.info(f"    - 偏移(offset): {ap_info['offset']:.3f}")
                    param_logger.info(f"    - 指数(exponent): {ap_info['exponent']:.3f}")
                
                # 收集所有峰值特征并按峰值分组
                all_peaks = []
                for t in range(n_timepoints):
                    try:
                        peaks = fgs[ch_idx].get_fooof(t).peak_params_
                        if peaks is not None and len(peaks) > 0:
                            for peak_idx, peak in enumerate(peaks):
                                peak_info = {
                                    'channel': original_ch,
                                    'time_point': t,
                                    'time_sec': output['ts'][t] if t < len(output['ts']) else np.nan,
                                    'center_freq': peak[0],
                                    'amplitude': peak[1],
                                    'bandwidth': peak[2]
                                }
                                all_peaks.append(peak_info)
                                peak_features.append(peak_info)
                    except Exception as e:
                        logger.warning(f"处理通道{original_ch}, 时间点{t}时出错: {str(e)}")
                        continue
                
                # 记录周期性分量（按峰值分组）
                param_logger.info(f"周期性分量:")
                if all_peaks:
                    # 按频率分组峰值
                    peak_groups = {}
                    for peak in all_peaks:
                        freq_key = round(peak['center_freq'], 1)  # 按频率分组
                        if freq_key not in peak_groups:
                            peak_groups[freq_key] = []
                        peak_groups[freq_key].append(peak)
                    
                    # 记录每个峰值组
                    for peak_idx, (freq, peaks_in_group) in enumerate(sorted(peak_groups.items()), 1):
                        avg_freq = np.mean([p['center_freq'] for p in peaks_in_group])
                        avg_amplitude = np.mean([p['amplitude'] for p in peaks_in_group])
                        avg_bandwidth = np.mean([p['bandwidth'] for p in peaks_in_group])
                        
                        param_logger.info(f"  峰值 {peak_idx}:")
                        param_logger.info(f"    - 中心频率(CF): {avg_freq:.2f} Hz")
                        param_logger.info(f"    - 幅度(PW): {avg_amplitude:.3f}")
                        param_logger.info(f"    - 标准差(BW): {avg_bandwidth:.3f}")
                
                channel_results[original_ch] = {
                    'power_spectrum': power_spectrum,
                    'peak_features': peak_features,
                    'aperiodic_params': aperiodic_params,
                    'n_timepoints': n_timepoints,
                    'frequencies': output['freqs'],
                    'time_points': output['ts']
                }
                
                param_logger.info(f"=== 通道 {original_ch} 参数提取完成 ===")
                logger.info(f"通道 {original_ch} 提取完成: {len(peak_features)} 个峰值特征, {len(aperiodic_params)} 个非周期性参数")

            logger.info(f"文件 {file_name} 处理完成")
            
        except Exception as e:
            logger.error(f"读取文件 {eeg_file_path} 时出错: {str(e)}")
            return None
            
        # 清理参数日志处理器
        param_logger.removeHandler(param_handler)
        param_handler.close()
        
        return {
            'file_path': eeg_file_path,
            'file_name': file_name,
            'subject_id': subject_id,
            'channel_results': channel_results,
            'status': 'success'
        }
        
    except Exception as e:
        logger.error(f"处理文件 {eeg_file_path} 时出错: {str(e)}")
        return None

# 主程序开始
def main():
    """主函数 - 批量处理多个被试的EEG数据（支持断点续传）"""
    # 设置路径
    data_dir = r'F:\eye_eeg\jiequ\jingxitai'
    output_dir = r'F:\eye_eeg\jiequ\jingxitai'
    
    # 设置日志记录
    logger = setup_logging(output_dir)
    logger.info("="*60)
    logger.info("开始SPRiNT批量分析（支持断点续传）")
    logger.info("="*60)
    
    # 查找所有EEG文件
    eeg_files = find_eeg_files(data_dir)
    logger.info(f"找到 {len(eeg_files)} 个EEG文件")
    
    if not eeg_files:
        logger.error(f"在目录 {data_dir} 中未找到任何*_AvgRef.csv文件")
        return
    
    # 初始化进度文件
    initialize_progress_file(output_dir, len(eeg_files))
    
    # 加载已完成的文件列表
    completed_files = load_completed_files(output_dir)
    
    # 获取处理统计信息
    stats = get_processing_statistics(completed_files, len(eeg_files))
    
    # 显示进度信息
    logger.info(f"处理进度统计:")
    logger.info(f"  总文件数: {stats['total']}")
    logger.info(f"  已完成: {stats['completed']} ({stats['completion_rate']:.1f}%)")
    logger.info(f"  待处理: {stats['remaining']}")
    
    if stats['remaining'] == 0:
        logger.info("所有文件已处理完成！")
        return []
    
    # 过滤出未处理的文件
    remaining_files = [f for f in eeg_files if f not in completed_files]
    logger.info(f"开始处理剩余的 {len(remaining_files)} 个文件...")
    
    # 存储处理结果
    all_results = []
    successful_files = 0
    failed_files = 0
    
    # 批量处理每个未完成的文件
    for i, eeg_file_path in enumerate(remaining_files, 1):
        try:
            current_total = stats['completed'] + i
            logger.info("="*50)
            logger.info(f"处理进度: {current_total}/{stats['total']} ({current_total/stats['total']*100:.1f}%)")
            logger.info(f"当前文件: {os.path.basename(eeg_file_path)}")
            logger.info(f"剩余文件: {len(remaining_files) - i}")
            logger.info("="*50)
            
            result = process_single_file(eeg_file_path, output_dir, logger)
            if result:
                all_results.append(result)
                successful_files += 1
                # 保存已完成的文件到进度文件
                save_completed_file(output_dir, eeg_file_path)
                logger.info(f"✓ 文件处理成功，已保存到进度文件")
            else:
                failed_files += 1
                logger.warning(f"✗ 文件处理失败")
                
        except KeyboardInterrupt:
            logger.info("\n检测到用户中断 (Ctrl+C)")
            logger.info(f"已处理 {successful_files} 个文件，失败 {failed_files} 个文件")
            logger.info("进度已保存，下次运行将从当前位置继续")
            break
        except Exception as e:
            logger.error(f"处理文件 {eeg_file_path} 时出错: {str(e)}")
            failed_files += 1
            continue
    
    # 输出处理总结
    final_stats = get_processing_statistics(load_completed_files(output_dir), len(eeg_files))
    logger.info("="*60)
    logger.info("批量处理总结:")
    logger.info(f"  本次成功处理: {successful_files} 个文件")
    logger.info(f"  本次处理失败: {failed_files} 个文件")
    logger.info(f"  总体完成进度: {final_stats['completed']}/{final_stats['total']} ({final_stats['completion_rate']:.1f}%)")
    if final_stats['remaining'] > 0:
        logger.info(f"  剩余待处理: {final_stats['remaining']} 个文件")
        logger.info("  提示: 重新运行程序将继续处理剩余文件")
    else:
        logger.info("  🎉 所有文件处理完成！")
    logger.info("="*60)
    
    return all_results

if __name__ == "__main__":
    main()
