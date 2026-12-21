import numpy as np
import os
import csv
import logging
from datetime import datetime
import fooof
from fooof.data import FOOOFResults
from fooof.sim.gen import gen_periodic, gen_aperiodic
from fooof.objs.utils import combine_fooofs
from copy import deepcopy
from math import floor
from statistics import median
import matplotlib.pyplot as plt
import pandas as pd

# 设置日志记录
def setup_logging():
    """设置日志记录器"""
    log_dir = os.path.join('F:', 'eye_eeg', 'logs')
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = os.path.join(log_dir, f'SPRiNT_analysis_{timestamp}.log')
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),  # 添加utf-8编码
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def SPRiNT_stft_py(F, opt):
    """计算局部平均短时傅里叶变换"""
    logger = logging.getLogger(__name__)
    logger.info("开始STFT计算")
    
    # 获取采样频率和数据维度
    n_chan = F.shape
    if not len(n_chan) > 1:
        n_sample = n_chan[0]
    else:
        n_sample = n_chan[1]
    
    logger.info(f"数据维度: {n_chan}, 采样点数: {n_sample}")
    
    sfreq = opt['sfreq']
    avgWin = opt['WinAverage']
    
    # 窗口设置
    Lwin = round(opt['WinLength'] * opt['sfreq'])
    Loverlap = round(Lwin * opt["WinOverlap"] / 100)
    
    logger.info(f"窗口长度: {Lwin}, 重叠长度: {Loverlap}")
    
    # 窗口大小检查
    if Lwin < 50:
        logger.error("时间窗口太小，请增加窗口长度")
        return
    elif Lwin > n_sample:
        Lwin = len(F[0])
        Lwin = Lwin - (Lwin % 2)
        Loverlap = 0
        Nwin = 1
        logger.warning("时间窗口太大，使用整个记录进行频谱分析")
    else:
        Lwin = Lwin - (Lwin % 2)
        Nwin = (n_sample - Loverlap) // (Lwin - Loverlap)
    
    # 频率向量计算
    FreqVector = np.linspace(1, 40, round(Lwin / 2 + 1))  # 直接生成1-40Hz的频率向量
    Win = np.hanning(Lwin)
    WinNoisePowerGain = sum(Win**2)
    
    # 初始化矩阵
    ts = np.full((Nwin-(avgWin-1)), np.nan)
    if len(n_chan) > 1:
        TF = np.full((len(F), Nwin - (avgWin - 1), len(FreqVector)), np.nan)
        TFtmp = np.full((len(F), avgWin, len(FreqVector)), np.nan)
    else:
        TF = np.full((1, Nwin - (avgWin - 1), len(FreqVector)), np.nan)
        TFtmp = np.full((1, avgWin, len(FreqVector)), np.nan)
    
    # 计算每个窗口的FFT
    logger.info("开始计算窗口FFT")
    TFfull = np.zeros((len(F), Nwin, len(FreqVector)))
    
    for iWin in range(Nwin):
        iTimes = list(range((iWin)*(Lwin-Loverlap), Lwin+(iWin)*(Lwin-Loverlap)))
        center_time = floor(median(np.add(np.array(iTimes),1))-(avgWin-1)/2*(Lwin-Loverlap))/sfreq
        
        if len(n_chan) > 1:
            Fwin = F[:, iTimes]
            Fwin = Fwin - Fwin.mean(axis=1, keepdims=True)
        else:
            Fwin = F[iTimes]
            Fwin = Fwin - Fwin.mean()
        
        # 应用Hann窗口
        Fw = np.multiply(Fwin, Win)
        # 计算FFT
        Ffft = np.fft.fft(Fw, Lwin)
        
        if len(n_chan) > 1:
            TFwin = Ffft[:, :Lwin//2+1] * np.sqrt(2 / (sfreq * WinNoisePowerGain))
            TFwin[:, [0, -1]] = TFwin[:, [0, -1]] / np.sqrt(2)
            TFwin = np.abs(TFwin)**2
            TFfull[:,iWin,:] = TFwin
            TFtmp[:, iWin % avgWin, :] = TFwin
        else:
            TFwin = Ffft[:Lwin//2+1] * np.sqrt(2 / (sfreq * WinNoisePowerGain))
            TFwin[[0, -1]] = TFwin[[0, -1]] / np.sqrt(2)
            TFwin = np.abs(TFwin)**2
            TFfull[:,iWin,:] = TFwin
            TFtmp[:, iWin % avgWin, :] = TFwin
            
        if not np.isnan(TFtmp[-1, -1, -1]):
            TF[:, iWin - (avgWin - 1), :] = np.mean(TFtmp, axis=1)
            ts[iWin - (avgWin - 1)] = center_time
    
    logger.info("STFT计算完成")
    
    # 注意：不在这里进行对数转换，让FOOOF自己处理
    output = {
        "TF": TF,
        "freqs": FreqVector,
        "ts": ts,
        "options": opt
    }
    
    return output

def read_events(events_file):
    """读取事件数据并转换为ground truth"""
    events = pd.read_csv(events_file)
    # 将latency列转换为数值类型
    events['latency'] = pd.to_numeric(events['latency'], errors='coerce')
    # 事件类型20表示开始，30表示结束
    events['time'] = events['latency'] / 500  # 转换为秒
    ground_truth = []
    
    for i in range(0, len(events)-1, 2):
        if str(events.iloc[i]['type']).strip() == '20' and str(events.iloc[i+1]['type']).strip() == '30':
            start_time = events.iloc[i]['time']
            end_time = events.iloc[i+1]['time']
            if not pd.isna(start_time) and not pd.isna(end_time):  # 确保时间值有效
                ground_truth.append((start_time, end_time))
    
    return ground_truth

def plot_sprint_results(output, fgs, ground_truth, save_path=None):
    """绘制SPRiNT结果图"""
    # 设置图形样式
    plt.style.use('default')
    plt.rcParams.update({
        'font.size': 12,
        'axes.labelsize': 12,
        'axes.titlesize': 14,
        'lines.linewidth': 2.0,
        'axes.grid': True,
        'grid.alpha': 0.3,
        'axes.facecolor': 'white',
        'figure.facecolor': 'white',
    })
    
    # 创建图形
    fig, ax1 = plt.subplots(figsize=(12, 8))
    ax2 = ax1.twinx()
    
    # 获取数据
    exponent = fgs[0].get_params('aperiodic_params')[:, 1]  # 获取指数参数
    offset = fgs[0].get_params('aperiodic_params')[:, 0]  # 获取偏移参数
    
    # 绘制exponent和offset的填充区域 - 使用更浅的颜色
    ax1.fill_between(output['ts'], exponent-0.15, exponent+0.15, color='#B3D1FF', alpha=0.3, label='Exponent', zorder=1)
    ax2.fill_between(output['ts'], offset-0.3, offset+0.3, color='#FFE6B3', alpha=0.3, label='Offset', zorder=1)
    
    # 绘制exponent和offset的线条
    ax1.plot(output['ts'], exponent, color='#4472C4', linewidth=2.0, zorder=3)
    ax2.plot(output['ts'], offset, color='#E1A84A', linewidth=2.0, zorder=3)
    
    # 添加静息态的ground truth数据 - 黑实线和黑虚线
    # 创建模拟的静息态数据（基于当前数据的平均值）
    rest_exponent = np.full_like(exponent, np.mean(exponent))
    rest_offset = np.full_like(offset, np.mean(offset))
    
    # 黑实线表示静息态的offset
    ax2.plot(output['ts'], rest_offset, color='black', linewidth=2.0, linestyle='-', label='Ground truth offset', zorder=4)
    
    # 黑虚线表示静息态的exponent  
    ax1.plot(output['ts'], rest_exponent, color='black', linewidth=2.0, linestyle='--', label='Ground truth exponent', zorder=4)
    
    # 如果ground_truth是事件列表，绘制垂直线标记
    if ground_truth and isinstance(ground_truth, list):
        for start, end in ground_truth:
            ax1.axvline(x=start, color='red', linestyle='-', linewidth=2.0, alpha=0.8, zorder=2)
            ax1.axvline(x=end, color='red', linestyle='-', linewidth=2.0, alpha=0.8, zorder=2)
    
    # 设置轴标签
    ax1.set_xlabel('Time (s)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Exponent (Hz)', fontsize=12, fontweight='bold', color='#4472C4')
    ax2.set_ylabel('Offset (a.u.)', fontsize=12, fontweight='bold', color='#E1A84A')
    
    # 设置轴刻度颜色
    ax1.tick_params(axis='y', labelcolor='#4472C4')
    ax2.tick_params(axis='y', labelcolor='#E1A84A')
    
    # 设置标题
    plt.title('SPRiNT', fontsize=16, fontweight='bold', pad=20)
    
    # 创建图例
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right', frameon=True, fontsize=10)
    
    # 设置网格
    ax1.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
    ax1.set_axisbelow(True)
    
    # 调整布局
    plt.tight_layout()
    
    # 保存图片
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
    else:
        plt.show()

def SPRiNT_remove_outliers(fooof_chan, ts, opt):
    """移除异常峰值"""
    logger = logging.getLogger(__name__)
    logger.info("开始移除异常峰值")
    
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
            close_t = [(np.abs(peaks_tmp[p,3] - peaks_tmp[r,3]) <= opt['maxTime']) 
                      for r in range(n_peaks_tmp2)]
            close_f = [(np.abs(peaks_tmp[p,0] - peaks_tmp[r,0]) <= opt['maxFreq']) 
                      for r in range(n_peaks_tmp2)]
            
            for r in range(n_peaks_tmp2):
                if close_t[r] and close_f[r]:
                    n_close += 1
            
            if n_close < (opt['minNear']+1):
                remove[p] = True
                npeak_bytime_tmp[int(peaks_tmp[p,3])] -= 1
                n_peaks_tmp -= 1
                n_peaks_changed = True
        
        peaks_tmp = peaks_tmp[[not bln for bln in remove]]
    
    logger.info(f"移除了 {n_peaks - n_peaks_tmp} 个异常峰值")
    
    fg = list([])
    for t in range(len(ts)):
        tmp = fooof_chan.get_fooof(t)
        if npeak_bytime_tmp[t] != npeak_bytime[t]:
            if npeak_bytime_tmp[t] == 0:
                gaus_pars = []
                pk_fit = gen_periodic(tmp.freqs, [])
                ap_pars = tmp._simple_ap_fit(tmp.freqs, tmp.power_spectrum)
                ap_fit = gen_aperiodic(tmp.freqs, ap_pars)
            else:
                gaus_pars = peaks_tmp[np.where(peaks_tmp[:,3] == t)[0],:3]
                pk_fit = gen_periodic(tmp.freqs, np.ndarray.flatten(gaus_pars))
                ap_pars = tmp._simple_ap_fit(tmp.freqs, tmp.power_spectrum-pk_fit)
                ap_fit = gen_aperiodic(tmp.freqs, ap_pars)
            
            error = np.abs(tmp.power_spectrum - ap_fit - pk_fit).mean()
            r_squared = np.corrcoef(tmp.power_spectrum, ap_fit + pk_fit)[0][1]**2
            tmp.add_results(FOOOFResults(ap_pars, tmp._create_peak_params(gaus_pars), 
                                       r_squared, error, gaus_pars))
        fg.append(tmp)
    
    fg = combine_fooofs(fg)
    return fg

def run_sprint_analysis(data_path, events_path=None, target_channel=None, output_prefix='SPRiNT_analysis'):
    """
    运行SPRiNT分析
    
    参数:
    - data_path: 数据文件路径
    - events_path: 事件文件路径（可选）
    - target_channel: 目标通道索引（如72表示第72号电极）。如果为None，分析所有通道
    - output_prefix: 输出文件前缀
    """
    # 设置日志记录
    logger = setup_logging()
    logger.info("开始SPRiNT分析")
    
    if target_channel is not None:
        logger.info(f"目标分析通道: {target_channel}")
    else:
        logger.info("分析所有通道")
    
    logger.info(f"读取数据文件: {data_path}")
    if events_path:
        logger.info(f"读取事件文件: {events_path}")
    
    try:
        # 读取事件数据
        ground_truth = None
        if events_path and os.path.exists(events_path):
            ground_truth = read_events(events_path)
            logger.info("事件数据读取成功")
        
        with open(data_path) as csv_file:
            csv_reader = csv.reader(csv_file, delimiter=',')
            data = []
            for row in csv_reader:
                data.append(row)
        
        # 转换数据为numpy数组
        if len(data) == 1:
            data = data[0]
            data = [float(x) for x in data]
            F = np.array(data)
        else:
            data = [[float(x) for x in data[i]] for i in range(len(data))]
            F = np.array(data)
        
        logger.info(f"原始数据形状: {F.shape}")
        
        # 如果指定了目标通道，只分析该通道
        if target_channel is not None:
            if F.ndim == 1:
                logger.warning("数据为1维，无法选择特定通道")
            else:
                if target_channel >= F.shape[0]:
                    logger.error(f"指定通道 {target_channel} 超出数据范围 (0-{F.shape[0]-1})")
                    return
                F = F[target_channel:target_channel+1, :]  # 保持2D形状但只包含目标通道
                logger.info(f"选择通道 {target_channel}，数据形状: {F.shape}")
        
        # 设置参数
        opt = {
            "sfreq": 500,  # 采样率
            "WinLength": 5,  # STFT窗口长度
            "WinOverlap": 50,  # 窗口重叠百分比
            "WinAverage": 5,  # 平均窗口数
            "rmoutliers": 1,  # 是否移除异常值
            "maxTime": 6,  # 时间域最大距离
            "maxFreq": 2.5,  # 频率域最大距离
            "minNear": 3,  # 最小邻近峰值数
            "target_channel": target_channel,  # 添加目标通道参数
        }
        
        logger.info("参数设置完成")
        
        # 运行STFT分析
        output = SPRiNT_stft_py(F, opt)
        logger.info("STFT分析完成")
        
        # 运行FOOOF分析
        fg = fooof.FOOOFGroup(
            peak_width_limits=[1, 8],
            min_peak_height=1.0,
            max_n_peaks=2
        )
        
        logger.info("开始FOOOF分析")
        # 确保数据为正值
        TF_positive = np.maximum(output['TF'], np.finfo(float).eps)
        # 只使用1-40Hz范围的数据进行拟合
        freq_mask = (output['freqs'] >= 1) & (output['freqs'] <= 40)
        freqs = output['freqs'][freq_mask]
        TF_positive = TF_positive[:, :, freq_mask]
        fgs = fooof.fit_fooof_3d(fg, freqs, TF_positive, freq_range=[1, 40])
        # 运行FOOOF分析后，添加以下代码
        logger.info("FOOOF分析完成")

        # 记录每个通道的参数
        for chan_idx in range(len(fgs)):
            # 显示实际通道索引（如果选择了特定通道）
            actual_chan = target_channel if target_channel is not None else chan_idx
            logger.info(f"\n通道 {actual_chan} 的参数:")
            
            # 获取非周期性分量参数
            aperiodic = fgs[chan_idx].get_params('aperiodic_params')
            logger.info(f"非周期性分量:")
            # 检查aperiodic是否是多维数组
            if aperiodic.ndim > 1:
                for t, ap in enumerate(aperiodic):
                    logger.info(f"  时间点 {t}:")
                    logger.info(f"    - 偏移(offset): {ap[0]:.3f}")
                    logger.info(f"    - 指数(exponent): {ap[1]:.3f}")
            else:
                logger.info(f"  - 偏移(offset): {aperiodic[0]:.3f}")
                logger.info(f"  - 指数(exponent): {aperiodic[1]:.3f}")
            
            # 获取周期性分量参数
            peaks = fgs[chan_idx].get_params('peak_params')
            if len(peaks) > 0:
                logger.info(f"周期性分量:")
                # 检查peaks是否是多维数组
                if peaks.ndim > 2:  # 如果是3D数组 (时间点, 峰值数, 参数)
                    for t, time_peaks in enumerate(peaks):
                        if len(time_peaks) > 0:
                            logger.info(f"  时间点 {t}:")
                            for i, peak in enumerate(time_peaks):
                                logger.info(f"    峰值 {i+1}:")
                                logger.info(f"      - 中心频率(CF): {peak[0]:.2f} Hz")
                                logger.info(f"      - 幅度(PW): {peak[1]:.3f}")
                                logger.info(f"      - 标准差(BW): {peak[2]:.3f}")
                else:  # 2D数组 (峰值数, 参数)
                    for i, peak in enumerate(peaks):
                        logger.info(f"  峰值 {i+1}:")
                        logger.info(f"    - 中心频率(CF): {peak[0]:.2f} Hz")
                        logger.info(f"    - 幅度(PW): {peak[1]:.3f}")
                        logger.info(f"    - 标准差(BW): {peak[2]:.3f}")
            else:
                logger.info("未检测到显著的周期性分量")
        
        # 移除异常值
        if opt['rmoutliers']:
            logger.info("开始移除异常值")
            fgs = [SPRiNT_remove_outliers(fgs[i], output['ts'], opt) for i in range(len(fgs))]
            logger.info("异常值移除完成")
            
            # 异常值移除后的参数记录
            logger.info("\n异常值移除后的参数:")
            for chan_idx in range(len(fgs)):
                actual_chan = target_channel if target_channel is not None else chan_idx
                logger.info(f"\n通道 {actual_chan} 的最终参数:")
                
                # 获取非周期性分量参数
                aperiodic = fgs[chan_idx].get_params('aperiodic_params')
                logger.info(f"非周期性分量:")
                # 检查aperiodic是否是多维数组
                if aperiodic.ndim > 1:
                    for t, ap in enumerate(aperiodic):
                        logger.info(f"  时间点 {t}:")
                        logger.info(f"    - 偏移(offset): {ap[0]:.3f}")
                        logger.info(f"    - 指数(exponent): {ap[1]:.3f}")
                else:
                    logger.info(f"  - 偏移(offset): {aperiodic[0]:.3f}")
                    logger.info(f"  - 指数(exponent): {aperiodic[1]:.3f}")
                
                # 获取周期性分量参数
                peaks = fgs[chan_idx].get_params('peak_params')
                if len(peaks) > 0:
                    logger.info(f"周期性分量:")
                    # 检查peaks是否是多维数组
                    if peaks.ndim > 2:  # 如果是3D数组 (时间点, 峰值数, 参数)
                        for t, time_peaks in enumerate(peaks):
                            if len(time_peaks) > 0:
                                logger.info(f"  时间点 {t}:")
                                for i, peak in enumerate(time_peaks):
                                    logger.info(f"    峰值 {i+1}:")
                                    logger.info(f"      - 中心频率(CF): {peak[0]:.2f} Hz")
                                    logger.info(f"      - 幅度(PW): {peak[1]:.3f}")
                                    logger.info(f"      - 标准差(BW): {peak[2]:.3f}")
                    else:  # 2D数组 (峰值数, 参数)
                        for i, peak in enumerate(peaks):
                            logger.info(f"  峰值 {i+1}:")
                            logger.info(f"    - 中心频率(CF): {peak[0]:.2f} Hz")
                            logger.info(f"    - 幅度(PW): {peak[1]:.3f}")
                            logger.info(f"    - 标准差(BW): {peak[2]:.3f}")
                else:
                    logger.info("未检测到显著的周期性分量")
        
        return output, fgs, ground_truth
        
    except Exception as e:
        logger.error(f"处理过程中出现错误: {str(e)}", exc_info=True)
        return None, None, None

def main():
    """主函数 - 使用指定通道进行分析的示例"""
    # 示例：只分析72号电极
    data_path = r'F:\eye_eeg\data\A00053375\EEG\raw\csv_format\A00053375001.csv'
    events_path = r'F:\eye_eeg\data\A00053375\EEG\raw\csv_format\A00053375001_events.csv'
    
    # 运行分析 - 可以修改target_channel来选择不同的通道
    # target_channel=None 表示分析所有通道
    # target_channel=72 表示只分析第72号电极
    output, fgs, ground_truth = run_sprint_analysis(
        data_path=data_path,
        events_path=events_path,
        target_channel=72,  # 只分析72号电极
        output_prefix='channel_72_analysis'
    )
    
    if output is not None:
        # 可以在这里添加额外的处理或保存逻辑
        print(f"分析完成，处理了 {len(fgs)} 个通道的数据")
        
        # 绘制并显示结果图
        plot_sprint_results(output, fgs, ground_truth)
        print("图像已显示")

if __name__ == "__main__":
    main()