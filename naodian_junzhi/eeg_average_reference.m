function eeg_average_reference()
% EEG_AVERAGE_REFERENCE - 对脑电数据进行平均参考处理
% 模仿EEGLAB的pop_reref.m功能，对三个视频的脑电数据进行平均参考处理
%
% 输入文件:
%   A00053375_Video1_EEG.csv
%   A00053375_Video2_EEG.csv  
%   A00053375_Video3_EEG.csv
%
% 输出文件:
%   A00053375_Video1_EEG_AvgRef.csv
%   A00053375_Video2_EEG_AvgRef.csv
%   A00053375_Video3_EEG_AvgRef.csv
%
% 平均参考原理:
%   对于每个时间点，计算所有通道的平均值，然后从每个通道减去这个平均值
%   new_data(channel, timepoint) = original_data(channel, timepoint) - mean(original_data(:, timepoint))

fprintf('开始脑电数据平均参考处理...\n');

% 定义输入和输出文件
input_files = {
    'A00053375_Video1_EEG.csv',
    'A00053375_Video2_EEG.csv', 
    'A00053375_Video3_EEG.csv'
};

output_files = {
    'A00053375_Video1_EEG_AvgRef.csv',
    'A00053375_Video2_EEG_AvgRef.csv',
    'A00053375_Video3_EEG_AvgRef.csv'
};

% 处理每个文件
for file_idx = 1:length(input_files)
    input_file = input_files{file_idx};
    output_file = output_files{file_idx};
    
    fprintf('\n正在处理文件: %s\n', input_file);
    
    % 检查文件是否存在
    if ~exist(input_file, 'file')
        fprintf('错误: 文件 %s 不存在!\n', input_file);
        continue;
    end
    
    try
        % 读取CSV数据
        fprintf('  读取数据...\n');
        data = readmatrix(input_file);
        
        % 显示数据信息
        [n_channels, n_timepoints] = size(data);
        fprintf('  数据维度: %d 通道 x %d 时间点\n', n_channels, n_timepoints);
        fprintf('  数据范围: %.2f 到 %.2f\n', min(data(:)), max(data(:)));
        
        % 计算平均参考
        fprintf('  计算平均参考...\n');
        
        % 对每个时间点计算所有通道的平均值
        channel_mean = mean(data, 1); % 1 x n_timepoints
        
        % 从每个通道减去平均值 (广播操作)
        data_avg_ref = data - repmat(channel_mean, n_channels, 1);
        
        % 验证平均参考结果 (每个时间点的所有通道平均值应该接近0)
        verification_mean = mean(data_avg_ref, 1);
        max_residual = max(abs(verification_mean));
        fprintf('  验证: 最大残差 = %.2e (应该接近0)\n', max_residual);
        
        % 显示处理后的数据信息
        fprintf('  处理后数据范围: %.2f 到 %.2f\n', min(data_avg_ref(:)), max(data_avg_ref(:)));
        
        % 保存结果
        fprintf('  保存到: %s\n', output_file);
        writematrix(data_avg_ref, output_file);
        
        % 计算并显示统计信息
        original_std = std(data(:));
        avgref_std = std(data_avg_ref(:));
        fprintf('  原始数据标准差: %.2f\n', original_std);
        fprintf('  平均参考后标准差: %.2f\n', avgref_std);
        
        fprintf('  文件 %s 处理完成!\n', input_file);
        
    catch ME
        fprintf('错误处理文件 %s: %s\n', input_file, ME.message);
        continue;
    end
end

fprintf('\n所有文件处理完成!\n');

% 生成处理报告
fprintf('\n=== 处理报告 ===\n');
fprintf('处理时间: %s\n', datestr(now));
fprintf('输入文件: %d 个\n', length(input_files));
fprintf('输出文件: %d 个\n', length(output_files));

% 显示输出文件列表
fprintf('\n生成的平均参考文件:\n');
for i = 1:length(output_files)
    if exist(output_files{i}, 'file')
        file_info = dir(output_files{i});
        fprintf('  %s (%.2f KB)\n', output_files{i}, file_info.bytes/1024);
    end
end

fprintf('\n平均参考处理完成!\n');

end

% 辅助函数：显示数据的基本统计信息
function display_data_stats(data, label)
    fprintf('  %s统计信息:\n', label);
    fprintf('    维度: %d x %d\n', size(data, 1), size(data, 2));
    fprintf('    均值: %.2f\n', mean(data(:)));
    fprintf('    标准差: %.2f\n', std(data(:)));
    fprintf('    最小值: %.2f\n', min(data(:)));
    fprintf('    最大值: %.2f\n', max(data(:)));
end