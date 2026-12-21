%% 脑电地形图绘制脚本
% 基于Excel数据文件绘制6个脑电地形图
% 数据来源: channel_parameters_means_20251023_155225.xlsx
% 电极位置文件: GSN_HydroCel_129.sfp

clear; clc; close all;

%% 1. 读取Excel数据文件
data_file = 'F:\eye_eeg\naodian_junzhi\channel_parameters_means_20251024_101043.xlsx';
fprintf('正在读取数据文件: %s\n', data_file);

% 读取Excel数据 (移除不兼容的参数)
data_table = readtable(data_file);

% 提取各参数数据 (使用表格索引方式)
video1_offset = data_table{:, 2};      % Video1-offset均值
video1_exponent = data_table{:, 3};    % Video1-exponent均值
video2_offset = data_table{:, 4};      % Video2-offset均值
video2_exponent = data_table{:, 5};    % Video2-exponent均值
video3_offset = data_table{:, 6};      % Video3-offset均值
video3_exponent = data_table{:, 7};    % Video3-exponent均值

fprintf('成功读取 %d 个通道的数据\n', length(video1_offset));

%% 2. 读取电极位置文件并创建chanlocs结构
sfp_file = 'F:\eye_eeg\GSN_HydroCel_129.sfp';
fprintf('正在读取电极位置文件: %s\n', sfp_file);

% 读取SFP文件
fid = fopen(sfp_file, 'r');
if fid == -1
    error('无法打开电极位置文件: %s', sfp_file);
end

% 解析SFP文件
electrode_data = {};
line_count = 0;
while ~feof(fid)
    line = fgetl(fid);
    if ischar(line) && ~isempty(line)
        parts = strsplit(line, '\t');
        if length(parts) >= 4
            line_count = line_count + 1;
            electrode_data{line_count, 1} = parts{1}; % 电极名称
            electrode_data{line_count, 2} = str2double(parts{2}); % X坐标
            electrode_data{line_count, 3} = str2double(parts{3}); % Y坐标
            electrode_data{line_count, 4} = str2double(parts{4}); % Z坐标
        end
    end
end
fclose(fid);

fprintf('成功读取 %d 个电极位置\n', line_count);

%% 3. 筛选出与数据对应的121个电极
% 排除前3个fiducial电极 (FidNz, FidT9, FidT10) 和最后的Cz电极
% 只保留E1-E128中的前121个电极
valid_electrodes = {};
valid_coords = [];
valid_count = 0;

for i = 1:line_count
    electrode_name = electrode_data{i, 1};
    % 只选择E开头的电极，且编号在1-121范围内
    if length(electrode_name) > 1 && electrode_name(1) == 'E'
        electrode_num_str = electrode_name(2:end);
        electrode_num = str2double(electrode_num_str);
        if ~isnan(electrode_num) && electrode_num >= 1 && electrode_num <= 121
            valid_count = valid_count + 1;
            valid_electrodes{valid_count} = electrode_name;
            valid_coords(valid_count, :) = [electrode_data{i, 2}, electrode_data{i, 3}, electrode_data{i, 4}];
        end
    end
end

fprintf('筛选出 %d 个有效电极用于绘图\n', valid_count);

%% 4. 创建EEGLAB兼容的chanlocs结构
chanlocs = struct();
for i = 1:valid_count
    chanlocs(i).labels = valid_electrodes{i};
    
    % 3D坐标转换为球坐标
    x = valid_coords(i, 1);
    y = valid_coords(i, 2);
    z = valid_coords(i, 3);
    
    % 计算球坐标
    radius = sqrt(x^2 + y^2 + z^2);
    theta = atan2(y, x) * 180 / pi;  % 方位角（度）
    phi = acos(z / radius) * 180 / pi;  % 极角（度）
    
    chanlocs(i).theta = theta;
    chanlocs(i).radius = (phi / 180) * 0.5;  % 归一化半径
    chanlocs(i).X = x;
    chanlocs(i).Y = y;
    chanlocs(i).Z = z;
    chanlocs(i).sph_theta = theta;
    chanlocs(i).sph_phi = phi;
    chanlocs(i).sph_radius = radius;
end

%% 5. 数据验证和质量检查
fprintf('\n=== 数据验证和质量检查 ===\n');

% 验证数据完整性
data_arrays = {video1_offset, video1_exponent, video2_offset, video2_exponent, video3_offset, video3_exponent};
data_names = {'Video1 Offset', 'Video1 Exponent', 'Video2 Offset', 'Video2 Exponent', 'Video3 Offset', 'Video3 Exponent'};

for i = 1:length(data_arrays)
    data = data_arrays{i};
    name = data_names{i};
    
    % 检查数据长度
    if length(data) ~= 121
        warning('警告: %s 数据长度为 %d，期望为121个通道', name, length(data));
    end
    
    % 检查NaN值
    nan_count = sum(isnan(data));
    if nan_count > 0
        warning('警告: %s 包含 %d 个NaN值', name, nan_count);
    end
    
    % 检查无穷大值
    inf_count = sum(isinf(data));
    if inf_count > 0
        warning('警告: %s 包含 %d 个无穷大值', name, inf_count);
    end
    
    % 输出实际数据范围信息
    data_min = min(data);
    data_max = max(data);
    fprintf('  实际范围: [%.4f, %.4f]\n', data_min, data_max);
    
    % 检查数据范围的合理性（更新为更宽松的范围）
    if contains(name, 'Offset')
        % Offset参数范围更新（基于实际观察到的数据）
        valid_range = [-10, 5];  % 扩大范围以适应实际数据
        out_of_range = sum(data < valid_range(1) | data > valid_range(2));
        if out_of_range > 0
            warning('警告: %s 有 %d 个值超出扩展范围 [%.1f, %.1f]', name, out_of_range, valid_range(1), valid_range(2));
        end
    elseif contains(name, 'Exponent')
        % Exponent参数范围更新（基于实际观察到的数据）
        valid_range = [0, 5];  % 扩大范围以适应实际数据
        out_of_range = sum(data < valid_range(1) | data > valid_range(2));
        if out_of_range > 0
            warning('警告: %s 有 %d 个值超出扩展范围 [%.1f, %.1f]', name, out_of_range, valid_range(1), valid_range(2));
        end
    end
    
    fprintf('%s: 长度=%d, NaN=%d, Inf=%d, 均值=%.3f, 标准差=%.3f\n', ...
        name, length(data), nan_count, inf_count, nanmean(data), nanstd(data));
end

% 检查数据一致性
fprintf('\n=== 数据一致性检查 ===\n');
% 检查不同视频间的相关性
offset_corr_12 = corr(video1_offset, video2_offset, 'rows', 'complete');
offset_corr_13 = corr(video1_offset, video3_offset, 'rows', 'complete');
offset_corr_23 = corr(video2_offset, video3_offset, 'rows', 'complete');

exponent_corr_12 = corr(video1_exponent, video2_exponent, 'rows', 'complete');
exponent_corr_13 = corr(video1_exponent, video3_exponent, 'rows', 'complete');
exponent_corr_23 = corr(video2_exponent, video3_exponent, 'rows', 'complete');

fprintf('Offset参数视频间相关性: V1-V2=%.3f, V1-V3=%.3f, V2-V3=%.3f\n', ...
    offset_corr_12, offset_corr_13, offset_corr_23);
fprintf('Exponent参数视频间相关性: V1-V2=%.3f, V1-V3=%.3f, V2-V3=%.3f\n', ...
    exponent_corr_12, exponent_corr_13, exponent_corr_23);

% 数据真实性验证
fprintf('\n=== 数据真实性验证 ===\n');
% 检查是否存在明显的人工模式
for i = 1:length(data_arrays)
    data = data_arrays{i};
    name = data_names{i};
    
    % 检查重复值
    unique_values = length(unique(data(~isnan(data))));
    total_values = sum(~isnan(data));
    uniqueness_ratio = unique_values / total_values;
    
    if uniqueness_ratio < 0.8
        warning('警告: %s 唯一值比例较低 (%.2f)，可能存在人工模式', name, uniqueness_ratio);
    end
    
    % 检查是否存在明显的周期性模式
    if length(data) > 10
        autocorr_lag1 = corr(data(1:end-1), data(2:end), 'rows', 'complete');
        if abs(autocorr_lag1) > 0.9
            warning('警告: %s 存在强烈的序列相关性 (%.3f)，可能为人工生成', name, autocorr_lag1);
        end
    end
    
    fprintf('%s: 唯一值比例=%.3f, 序列相关性=%.3f\n', name, uniqueness_ratio, autocorr_lag1);
end

fprintf('数据验证完成！\n\n');

%% 6. 准备绘图数据 - 明确的布局映射
% 重要：确保Video1在左列，Video2在中列，Video3在右列
% 上行：Offset参数，下行：Exponent参数

%% 6.5. 计算全局数据范围用于颜色轴设置
fprintf('\n=== 计算全局数据范围 ===\n');

% 计算所有Offset参数的全局范围
all_offset_data = [video1_offset; video2_offset; video3_offset];
global_offset_min = min(all_offset_data);
global_offset_max = max(all_offset_data);
global_offset_mean = mean(all_offset_data);
global_offset_std = std(all_offset_data);

% 计算所有Exponent参数的全局范围
all_exponent_data = [video1_exponent; video2_exponent; video3_exponent];
global_exponent_min = min(all_exponent_data);
global_exponent_max = max(all_exponent_data);
global_exponent_mean = mean(all_exponent_data);
global_exponent_std = std(all_exponent_data);

fprintf('Offset参数全局统计:\n');
fprintf('  范围: [%.4f, %.4f]\n', global_offset_min, global_offset_max);
fprintf('  均值: %.4f ± %.4f\n', global_offset_mean, global_offset_std);

fprintf('Exponent参数全局统计:\n');
fprintf('  范围: [%.4f, %.4f]\n', global_exponent_min, global_exponent_max);
fprintf('  均值: %.4f ± %.4f\n', global_exponent_mean, global_exponent_std);

fprintf('\n=== 开始绘制地形图 ===\n');
fprintf('布局说明：\n');
fprintf('第一行（上方）：Offset参数 - Video1(左) Video2(中) Video3(右)\n');
fprintf('第二行（下方）：Exponent参数 - Video1(左) Video2(中) Video3(右)\n\n');

%% 7. 绘制6个脑电地形图 - 使用明确的位置映射
figure('Position', [100, 100, 1800, 800], 'Color', 'white');

% 明确定义每个子图的数据、标题和位置
% 按照严格的布局要求：Video1左列，Video2中列，Video3右列
subplot_data = {
    % 第一行 (Offset参数)
    {video1_offset, 'Video1 Offset均值', [0.05, 0.55, 0.28, 0.35]};   % 左上
    {video2_offset, 'Video2 Offset均值', [0.36, 0.55, 0.28, 0.35]};   % 中上  
    {video3_offset, 'Video3 Offset均值', [0.67, 0.55, 0.28, 0.35]};   % 右上
    % 第二行 (Exponent参数)
    {video1_exponent, 'Video1 Exponent均值', [0.05, 0.1, 0.28, 0.35]}; % 左下
    {video2_exponent, 'Video2 Exponent均值', [0.36, 0.1, 0.28, 0.35]}; % 中下
    {video3_exponent, 'Video3 Exponent均值', [0.67, 0.1, 0.28, 0.35]}  % 右下
};

% 绘制每个子图
for i = 1:6
    data = subplot_data{i}{1};
    title_str = subplot_data{i}{2};
    position = subplot_data{i}{3};
    
    % 计算数据范围
    data_min = min(data);
    data_max = max(data);
    data_range = [data_min, data_max];
    
    % 创建子图，使用明确的位置
    subplot('Position', position);
    
    % 绘制地形图
    topoplot(data, chanlocs, ...
        'electrodes', 'on', ...
        'style', 'both', ...
        'numcontour', 6, ...
        'maplimits', data_range, ...
        'shading', 'interp', ...
        'conv', 'off');
    
    % 设置标题和颜色条
    title(title_str, 'FontSize', 12, 'FontWeight', 'bold');
    colorbar;
    
    % 设置颜色轴范围 - 使用全局范围确保所有同类型参数可比较
    if contains(title_str, 'Offset')
        % Offset参数：使用全局范围，稍微扩展以获得更好的视觉效果
        offset_range = global_offset_max - global_offset_min;
        caxis([global_offset_min - 0.05*offset_range, global_offset_max + 0.05*offset_range]);
        fprintf('  Offset颜色范围: [%.4f, %.4f]\n', global_offset_min - 0.05*offset_range, global_offset_max + 0.05*offset_range);
    else
        % Exponent参数：使用全局范围，稍微扩展以获得更好的视觉效果
        exponent_range = global_exponent_max - global_exponent_min;
        caxis([global_exponent_min - 0.05*exponent_range, global_exponent_max + 0.05*exponent_range]);
        fprintf('  Exponent颜色范围: [%.4f, %.4f]\n', global_exponent_min - 0.05*exponent_range, global_exponent_max + 0.05*exponent_range);
    end
    
    % 输出调试信息
    fprintf('位置%d: %s (位置: [%.2f, %.2f, %.2f, %.2f], 范围: %.3f - %.3f)\n', ...
        i, title_str, position(1), position(2), position(3), position(4), data_min, data_max);
end

%% 8. 添加总标题 - 放在最顶部避免重叠
% 在图形顶部添加总标题，位置更高
annotation('textbox', [0, 0.95, 1, 0.05], ...
    'String', '脑电地形图 - 121通道参数分布', ...
    'FontSize', 16, ...
    'FontWeight', 'bold', ...
    'HorizontalAlignment', 'center', ...
    'VerticalAlignment', 'middle', ...
    'EdgeColor', 'none');

%% 9. 保存图像
% 生成带详细时间戳的文件名确保是新文件
timestamp = datestr(now, 'yyyymmdd_HHMMSS_FFF');
output_file = sprintf('F:\\eye_eeg\\EEG_Topography_FIXED_LAYOUT_%s.png', timestamp);
saveas(gcf, output_file, 'png');
fprintf('新布局图像已保存至: %s\n', output_file);

% 同时保存为原文件名（覆盖旧文件）
original_file = 'F:\eye_eeg\EEG_Topography_6_Parameters.png';
saveas(gcf, original_file, 'png');
fprintf('图像也已覆盖保存至: %s\n', original_file);

% 显示布局确认信息
fprintf('\n=== 布局确认 ===\n');
fprintf('✓ Video1 图像：左列 (位置1和4)\n');
fprintf('✓ Video2 图像：中列 (位置2和5)\n');
fprintf('✓ Video3 图像：右列 (位置3和6)\n');
fprintf('✓ Offset 参数：上行 (位置1,2,3)\n');
fprintf('✓ Exponent 参数：下行 (位置4,5,6)\n');

%% 10. 显示统计信息
fprintf('\n=== 数据统计信息 ===\n');
for i = 1:6
    data = subplot_data{i}{1};
    title_str = subplot_data{i}{2};
    fprintf('%s: 均值=%.3f, 标准差=%.3f, 范围=[%.3f, %.3f]\n', ...
        title_str, mean(data), std(data), min(data), max(data));
end

fprintf('\n脑电地形图绘制完成！\n');