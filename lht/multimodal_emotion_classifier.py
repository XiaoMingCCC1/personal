import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.pca_config import DEFAULT_PCA_CONFIG, PCAPresets

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
from pathlib import Path
import json
import logging
from datetime import datetime

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class MultimodalDataset(Dataset):
    """多模态数据集类"""
    
    def __init__(self, eye_features, image_features, labels):
        self.eye_features = torch.FloatTensor(eye_features)
        self.image_features = torch.FloatTensor(image_features)
        self.labels = torch.LongTensor(labels)
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        return {
            'eye_features': self.eye_features[idx],
            'image_features': self.image_features[idx],
            'label': self.labels[idx]
        }

class MultimodalEmotionClassifier(nn.Module):
    """多模态情绪分类器"""
    
    def __init__(self, eye_feature_dim, image_feature_dim, hidden_dim=128, num_classes=3, 
                 eye_pca_components=8, image_pca_components=20):
        super(MultimodalEmotionClassifier, self).__init__()
        
        # PCA降维参数
        self.eye_pca_components = eye_pca_components
        self.image_pca_components = image_pca_components
        
        # 眼动特征编码器（增加深度和宽度）
        self.eye_encoder = nn.Sequential(
            nn.Linear(eye_pca_components, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # 图片特征编码器（增加深度和宽度）
        self.image_encoder = nn.Sequential(
            nn.Linear(image_pca_components, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # 多头注意力机制
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim // 2,
            num_heads=4,
            dropout=0.1,
            batch_first=True
        )
        
        # 融合层（增加深度）
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.LayerNorm(hidden_dim // 2),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 4, hidden_dim // 4),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # 分类器（增加深度）
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.LayerNorm(hidden_dim // 4),
            nn.Linear(hidden_dim // 4, hidden_dim // 8),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 8, num_classes)
        )
    
    def forward(self, eye_features, image_features):
        # 编码眼动和图片特征
        eye_encoded = self.eye_encoder(eye_features)  # [batch_size, hidden_dim//2]
        image_encoded = self.image_encoder(image_features)  # [batch_size, hidden_dim//2]
        
        # 准备注意力输入 [batch_size, seq_len, hidden_dim//2]
        multimodal_features = torch.stack([eye_encoded, image_encoded], dim=1)
        
        # 应用注意力机制
        attended_features, attention_weights = self.attention(
            multimodal_features, multimodal_features, multimodal_features
        )
        
        # 融合特征
        fused_features = attended_features.mean(dim=1)  # [batch_size, hidden_dim//2]
        
        # 额外的融合处理
        concatenated = torch.cat([eye_encoded, image_encoded], dim=1)  # [batch_size, hidden_dim]
        fusion_output = self.fusion(concatenated)  # [batch_size, hidden_dim//4]
        
        # 分类（使用注意力特征）
        output = self.classifier(fused_features)
        
        return output, attention_weights

class MultimodalEmotionTrainer:
    """多模态情绪分类训练器"""
    
    def __init__(self, project_root=None):
        self.project_root = Path(project_root) if project_root else Path(__file__).parent.parent
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"使用设备: {self.device}")
        
        # 初始化组件
        self.eye_scaler = StandardScaler()
        self.image_scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.model = None
        
    def load_data(self):
        """加载数据：眼动、图片特征，以及黄金被试名单（用于限定样本和标签）。"""
        logger.info("开始加载数据...")
        
        # 加载眼动数据
        eye_data_path = self.project_root / 'data' / 'eye_data' / '眼动数据统计汇总.xlsx'
        eye_df = pd.read_excel(eye_data_path)
        logger.info(f"眼动数据形状: {eye_df.shape}")
        
        # 加载图片融合特征
        image_data_path = self.project_root / 'data' /'images'/ 'subject_gaze_features.csv'
        image_df = pd.read_csv(image_data_path)
        logger.info(f"图片特征数据形状: {image_df.shape}")
        
        # 加载黄金被试名单与标签（updated_label）
        golden_path = self.project_root / '量表' / 'results' / 'golden_subjects_selected.csv'
        golden_df = pd.read_csv(golden_path, encoding='utf-8-sig')
        if 'name' not in golden_df.columns or 'updated_label' not in golden_df.columns:
            raise ValueError('黄金被试文件缺少必要列: name 或 updated_label')
        golden_df['name'] = golden_df['name'].astype(str).str.strip()
        logger.info(f"黄金被试名单形状: {golden_df.shape}")
        
        return eye_df, image_df, golden_df
    
    def prepare_features(self, eye_df, image_df, golden_df):
        """准备特征和标签：仅使用黄金被试名单中的 name，标签取 updated_label。"""
        logger.info("开始特征工程...")
        
        # 眼动特征列
        eye_feature_cols = [
            'blink_count', 'fixations', 'saccades', 'static_entropy', 'transition_entropy',
            'std_diff_left', 'std_diff_right', 'pic_positive', 'pic_neutral', 'pic_negative',
            'face_positive', 'face_neutral', 'face_negative'
        ]
        
        # 图片特征列（排除非特征列和异常列）
        image_feature_cols = [col for col in image_df.columns 
                             if col not in ['name', 'image_type', 'file_name', 'total_images', 'age']
                             and image_df[col].dtype in ['float64', 'int64']]
        
        # 仅使用黄金被试名单中的 name，并以 updated_label 作为标签
        eye_df['name'] = eye_df['name'].astype(str).str.strip()
        image_df['name'] = image_df['name'].astype(str).str.strip()
        merged_df = pd.merge(eye_df, image_df, on='name', how='inner')
        merged_df = pd.merge(merged_df, golden_df[['name', 'updated_label']], on='name', how='inner')
        
        samples = []
        for _, row in merged_df.iterrows():
            eye_features = row[eye_feature_cols].values
            image_features = row[image_feature_cols].values
            # 跳过存在缺失的样本
            if (pd.isna(eye_features).any() or pd.isna(image_features).any() or 
                len(eye_features) == 0 or len(image_features) == 0):
                continue
            label = row['updated_label']
            samples.append({
                'name': row['name'],
                'eye_features': eye_features,
                'image_features': image_features,
                'label': label,
                'image_type': row.get('image_type', None)
            })
        
        logger.info(f"生成样本数量: {len(samples)}")
        
        # 转换为数组
        eye_features = np.array([s['eye_features'] for s in samples])
        image_features = np.array([s['image_features'] for s in samples])
        labels = [s['label'] for s in samples]
        
        # 处理缺失值
        eye_features = np.nan_to_num(eye_features, nan=0.0)
        image_features = np.nan_to_num(image_features, nan=0.0)
        
        # 使用RobustScaler进行标准化，对异常值更鲁棒
        from sklearn.preprocessing import RobustScaler, QuantileTransformer
        from sklearn.decomposition import PCA
        
        # 使用QuantileTransformer进行更强的正则化
        self.eye_scaler = QuantileTransformer(n_quantiles=min(100, len(samples)), random_state=42)
        self.image_scaler = QuantileTransformer(n_quantiles=min(100, len(samples)), random_state=42)
        
        # 标准化特征
        eye_features = self.eye_scaler.fit_transform(eye_features)
        image_features = self.image_scaler.fit_transform(image_features)
        
        # PCA降维 - 使用配置文件中的参数
        pca_config = DEFAULT_PCA_CONFIG
        eye_components = pca_config.get_eye_components(eye_features.shape[1])
        image_components = pca_config.get_image_components(image_features.shape[1])
        
        self.eye_pca = PCA(n_components=min(eye_components, eye_features.shape[0]-1))
        self.image_pca = PCA(n_components=min(image_components, image_features.shape[0]-1))
        
        eye_features = self.eye_pca.fit_transform(eye_features)
        image_features = self.image_pca.fit_transform(image_features)
        
        logger.info(f"PCA配置 - 眼动特征目标维度: {eye_components}, 图片特征目标维度: {image_components}")
        logger.info(f"PCA降维后 - 眼动特征维度: {eye_features.shape[1]}, 图片特征维度: {image_features.shape[1]}")
        logger.info(f"眼动特征方差解释比例: {self.eye_pca.explained_variance_ratio_.sum():.4f}")
        logger.info(f"图片特征方差解释比例: {self.image_pca.explained_variance_ratio_.sum():.4f}")
        
        # 显示每个主成分的方差解释比例
        logger.info(f"眼动特征各主成分方差解释比例: {self.eye_pca.explained_variance_ratio_}")
        logger.info(f"图片特征各主成分方差解释比例: {self.image_pca.explained_variance_ratio_[:5]}...")  # 只显示前5个
        
        # 编码标签
        labels = self.label_encoder.fit_transform(labels)
        
        logger.info(f"眼动特征维度: {eye_features.shape[1]}")
        logger.info(f"图片特征维度: {image_features.shape[1]}")
        logger.info(f"标签分布: {np.bincount(labels)}")
        logger.info(f"标签类别: {self.label_encoder.classes_}")
        
        return eye_features, image_features, labels, samples
    
    def create_model(self, eye_feature_dim, image_feature_dim, num_classes):
        """创建模型"""
        self.model = MultimodalEmotionClassifier(
            eye_feature_dim=eye_feature_dim,
            image_feature_dim=image_feature_dim,
            hidden_dim=96,  # 适度增加模型复杂度
            num_classes=num_classes,
            eye_pca_components=eye_feature_dim,  # 使用PCA降维后的实际维度
            image_pca_components=image_feature_dim
        ).to(self.device)
        
        logger.info(f"模型参数数量: {sum(p.numel() for p in self.model.parameters())}")
        return self.model
    
    def train_model(self, eye_features, image_features, labels, epochs=100, batch_size=8, lr=0.001):
        """训练模型"""
        logger.info("开始训练模型...")
        
        # 划分数据集 (70% 训练, 10% 验证, 20% 测试)
        X_eye_train_val, X_eye_test, X_img_train_val, X_img_test, y_train_val, y_test = train_test_split(
            eye_features, image_features, labels, test_size=0.2, random_state=42, stratify=labels
        )
        
        X_eye_train, X_eye_val, X_img_train, X_img_val, y_train, y_val = train_test_split(
            X_eye_train_val, X_img_train_val, y_train_val, test_size=0.125, random_state=42, stratify=y_train_val  # 0.125 = 0.1/0.8
        )
        
        # 输出数据集划分信息
        total_samples = len(labels)
        train_samples = len(y_train)
        val_samples = len(y_val)
        test_samples = len(y_test)
        
        logger.info(f"数据集划分 - 总样本数: {total_samples}")
        logger.info(f"训练集: {train_samples} ({train_samples/total_samples*100:.1f}%)")
        logger.info(f"验证集: {val_samples} ({val_samples/total_samples*100:.1f}%)")
        logger.info(f"测试集: {test_samples} ({test_samples/total_samples*100:.1f}%)")
        logger.info(f"实际比例 - 训练:验证:测试 = {train_samples/total_samples*10:.1f}:{val_samples/total_samples*10:.1f}:{test_samples/total_samples*10:.1f}")
        
        # 创建数据加载器
        train_dataset = MultimodalDataset(X_eye_train, X_img_train, y_train)
        val_dataset = MultimodalDataset(X_eye_val, X_img_val, y_val)
        test_dataset = MultimodalDataset(X_eye_test, X_img_test, y_test)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
        # 计算类别权重以处理不平衡数据
        class_counts = np.bincount(y_train)
        class_weights = len(y_train) / (len(class_counts) * class_counts)
        class_weights_tensor = torch.FloatTensor(class_weights).to(self.device)
        
        # 定义损失函数和优化器 - 优化配置
        criterion = nn.CrossEntropyLoss(weight=class_weights_tensor, label_smoothing=0.1)  # 加权损失函数
        optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.05)  # 使用AdamW，增加正则化
        # 余弦退火学习率调度
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=30, T_mult=2, eta_min=1e-7)
        
        # 训练历史
        train_losses = []
        train_accuracies = []
        val_losses = []
        val_accuracies = []
       # 早停检查和数据增强
        best_val_acc = 0.0
        best_model_state = None
        early_stop_patience = 150  # 早停耐心值
        patience_counter = 0
        
        for epoch in range(epochs):
            # 训练阶段
            self.model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            
            for batch in train_loader:
                eye_feat = batch['eye_features'].to(self.device)
                img_feat = batch['image_features'].to(self.device)
                labels_batch = batch['label'].to(self.device)
                
                optimizer.zero_grad()
                outputs, _ = self.model(eye_feat, img_feat)
                loss = criterion(outputs, labels_batch)
                loss.backward()
                
                # 梯度裁剪防止梯度爆炸
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                
                optimizer.step()
                
                train_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                train_total += labels_batch.size(0)
                train_correct += (predicted == labels_batch).sum().item()
            
            # 验证阶段
            self.model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                for batch in val_loader:
                    eye_feat = batch['eye_features'].to(self.device)
                    img_feat = batch['image_features'].to(self.device)
                    labels_batch = batch['label'].to(self.device)
                    
                    outputs, _ = self.model(eye_feat, img_feat)
                    loss = criterion(outputs, labels_batch)
                    
                    val_loss += loss.item()
                    _, predicted = torch.max(outputs.data, 1)
                    val_total += labels_batch.size(0)
                    val_correct += (predicted == labels_batch).sum().item()
            
            # 计算平均损失和准确率
            avg_train_loss = train_loss / len(train_loader)
            train_acc = 100 * train_correct / train_total
            avg_val_loss = val_loss / len(val_loader)
            val_acc = 100 * val_correct / val_total
            
            train_losses.append(avg_train_loss)
            train_accuracies.append(train_acc)
            val_losses.append(avg_val_loss)
            val_accuracies.append(val_acc)
            
                # 学习率调度 - 基于验证准确率
            scheduler.step(val_acc)
            
            # 保存最佳模型和早停检查
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_model_state = self.model.state_dict().copy()
                patience_counter = 0  # 重置耐心计数器
                logger.info(f"新的最佳验证准确率: {val_acc:.2f}%")
                # 保存最佳模型到文件
                model_save_path = self.project_root / 'results' / 'best_model_checkpoint.pth'
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'best_val_acc': best_val_acc,
                    'eye_scaler': self.eye_scaler,
                    'image_scaler': self.image_scaler,
                    'eye_pca': self.eye_pca,
                    'image_pca': self.image_pca,
                    'label_encoder': self.label_encoder
                }, model_save_path)
            else:
                patience_counter += 1
            
            if epoch % 10 == 0:
                current_lr = optimizer.param_groups[0]['lr']
                logger.info(f"Epoch {epoch}/{epochs}: "
                          f"Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.2f}%, "
                          f"Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.2f}%, "
                          f"LR: {current_lr:.6f}, Patience: {patience_counter}/{early_stop_patience}")
            
            # 早停检查
            if patience_counter >= early_stop_patience:
                logger.info(f"早停触发！在第 {epoch+1} 轮停止训练，最佳验证准确率: {best_val_acc:.2f}%")
                break
        
        # 加载最佳模型
        self.model.load_state_dict(best_model_state)
        
        logger.info(f"训练完成！最佳验证准确率: {best_val_acc:.2f}%")
        
        return {
            'train_losses': train_losses,
            'train_accuracies': train_accuracies,
            'val_losses': val_losses,
            'val_accuracies': val_accuracies,
            'best_val_acc': best_val_acc,
            'test_data': (X_eye_test, X_img_test, y_test)
        }
    
    def evaluate_model(self, eye_features, image_features, labels):
        """评估模型性能"""
        logger.info("开始评估模型...")
        
        # 划分数据集 (70% 训练, 10% 验证, 20% 测试)
        X_eye_train_val, X_eye_test, X_img_train_val, X_img_test, y_train_val, y_test = train_test_split(
            eye_features, image_features, labels, test_size=0.2, random_state=42, stratify=labels
        )
        
        X_eye_train, X_eye_val, X_img_train, X_img_val, y_train, y_val = train_test_split(
            X_eye_train_val, X_img_train_val, y_train_val, test_size=0.125, random_state=42, stratify=y_train_val  # 0.125 = 0.1/0.8
        )
        
        self.model.eval()
        test_dataset = MultimodalDataset(X_eye_test, X_img_test, y_test)
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
        
        all_predictions = []
        all_labels = []
        all_attention_weights = []
        
        with torch.no_grad():
            for batch in test_loader:
                eye_feat = batch['eye_features'].to(self.device)
                img_feat = batch['image_features'].to(self.device)
                labels_batch = batch['label'].to(self.device)
                
                outputs, attention_weights = self.model(eye_feat, img_feat)
                _, predicted = torch.max(outputs.data, 1)
                
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels_batch.cpu().numpy())
                all_attention_weights.append(attention_weights.cpu().numpy())
        
        # 计算评估指标
        accuracy = accuracy_score(all_labels, all_predictions)
        report = classification_report(all_labels, all_predictions, 
                                     target_names=self.label_encoder.classes_, 
                                     output_dict=True)
        cm = confusion_matrix(all_labels, all_predictions)
        
        logger.info(f"测试准确率: {accuracy:.4f}")
        logger.info(f"分类报告:\n{classification_report(all_labels, all_predictions, target_names=self.label_encoder.classes_)}")
        
        return {
            'accuracy': accuracy,
            'classification_report': report,
            'confusion_matrix': cm,
            'predictions': all_predictions,
            'true_labels': all_labels,
            'attention_weights': np.concatenate(all_attention_weights, axis=0)
        }
    
    def save_results(self, training_history, evaluation_results):
        """保存结果"""
        results_dir = self.project_root / 'results'
        results_dir.mkdir(exist_ok=True)
        
        # 保存模型
        model_path = results_dir / 'best_multimodal_emotion_model.pth'
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'eye_scaler': self.eye_scaler,
            'image_scaler': self.image_scaler,
            'eye_pca': self.eye_pca,
            'image_pca': self.image_pca,
            'label_encoder': self.label_encoder
        }, model_path)
        logger.info(f"模型已保存到: {model_path}")
        
        # 保存评估结果到JSON文件
        results = {
            'timestamp': datetime.now().isoformat(),
            'best_val_accuracy': training_history['best_val_acc'],
            'test_accuracy': evaluation_results['accuracy'],
            'classification_report': evaluation_results['classification_report'],
            'label_classes': list(self.label_encoder.classes_)
        }
        
        results_file = results_dir / 'multimodal_emotion_results.json'
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        logger.info(f"结果已保存到: {results_file}")
        
        return results
    
    def predict(self, eye_features, image_features):
        """预测情绪"""
        self.model.eval()
        
        # 标准化特征
        eye_features = self.eye_scaler.transform(eye_features)
        image_features = self.image_scaler.transform(image_features)
        
        # PCA降维
        eye_features = self.eye_pca.transform(eye_features)
        image_features = self.image_pca.transform(image_features)
        
        # 转换为张量
        eye_tensor = torch.FloatTensor(eye_features).to(self.device)
        image_tensor = torch.FloatTensor(image_features).to(self.device)
        
        with torch.no_grad():
            outputs, _ = self.model(eye_tensor, image_tensor)
            _, predicted = torch.max(outputs.data, 1)
            
        # 转换回原始标签
        predicted_labels = self.label_encoder.inverse_transform(predicted.cpu().numpy())
        
        return predicted_labels
    
    def load_model(self, model_path):
        """加载训练好的模型"""
        # 加载模型和预处理器
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.eye_scaler = checkpoint['eye_scaler']
        self.image_scaler = checkpoint['image_scaler']
        self.eye_pca = checkpoint['eye_pca']
        self.image_pca = checkpoint['image_pca']
        self.label_encoder = checkpoint['label_encoder']
        
        logger.info(f"模型已从 {model_path} 加载")
        
        # 保存评估结果
        results = {
            'timestamp': datetime.now().isoformat(),
            'best_val_accuracy': training_history['best_val_acc'],
            'test_accuracy': evaluation_results['accuracy'],
            'classification_report': evaluation_results['classification_report'],
            'label_classes': self.label_encoder.classes_.tolist()
        }
        
        results_path = results_dir / 'multimodal_emotion_results.json'
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        logger.info(f"结果已保存到: {results_path}")
        
        # 绘制训练曲线
        self.plot_training_curves(training_history, results_dir)
        
        # 绘制混淆矩阵
        self.plot_confusion_matrix(evaluation_results['confusion_matrix'], results_dir)
        
        return results
    
    def plot_training_curves(self, history, save_dir):
        """Plot training curves"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Loss curves
        ax1.plot(history['train_losses'], label='Training Loss', color='blue')
        ax1.plot(history['val_losses'], label='Validation Loss', color='red')
        ax1.set_title('Training and Validation Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True)
        
        # Accuracy curves
        ax2.plot(history['train_accuracies'], label='Training Accuracy', color='blue')
        ax2.plot(history['val_accuracies'], label='Validation Accuracy', color='red')
        ax2.set_title('Training and Validation Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig(save_dir / 'multimodal_training_curves.png', dpi=300, bbox_inches='tight')
        plt.close()
        logger.info("Training curves saved")
    
    def plot_confusion_matrix(self, cm, save_dir):
        """Plot confusion matrix"""
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.label_encoder.classes_,
                   yticklabels=self.label_encoder.classes_)
        plt.title('Multimodal Emotion Classification Confusion Matrix')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.tight_layout()
        plt.savefig(save_dir / 'multimodal_confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.close()
        logger.info("Confusion matrix saved")

def main():
    """主函数"""
    logger.info("开始多模态情绪分类训练...")
    
    # 创建训练器
    trainer = MultimodalEmotionTrainer()
    
    # 加载数据
    eye_df, image_df, golden_df = trainer.load_data()
    
    # 准备特征
    eye_features, image_features, labels, samples = trainer.prepare_features(eye_df, image_df, golden_df)
    
    # 创建模型
    num_classes = len(np.unique(labels))
    model = trainer.create_model(
        eye_feature_dim=eye_features.shape[1],
        image_feature_dim=image_features.shape[1],
        num_classes=num_classes
    )
    
    # 训练模型 - 优化参数提升准确率
    training_history = trainer.train_model(
        eye_features, image_features, labels,
        epochs=300, batch_size=8, lr=0.001
    )
    
    # 评估模型
    evaluation_results = trainer.evaluate_model(eye_features, image_features, labels)
    
    # 绘制训练曲线和混淆矩阵
    results_dir = trainer.project_root / 'results'
    trainer.plot_training_curves(training_history, results_dir)
    trainer.plot_confusion_matrix(evaluation_results['confusion_matrix'], results_dir)
    
    # 保存结果
    results = trainer.save_results(training_history, evaluation_results)
    
    logger.info("多模态情绪分类训练完成！")
    logger.info(f"最终测试准确率: {evaluation_results['accuracy']:.4f}")
    
    return results

if __name__ == "__main__":
    main()