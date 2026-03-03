import numpy as np
import torch
import tensorflow as tf
import torch.nn.functional as F

# --- 准备测试数据 ---
np.random.seed(42)
batch_size = 4
num_classes = 5
gamma = 2.0
alpha_list = [0.5, 10.0, 1.0, 1.0, 1.0]

# 模拟模型的原始输出 (Logits)
logits_np = np.random.randn(batch_size, num_classes).astype(np.float32)

# 模拟真实标签 (Labels)
labels_np = np.array([0, 1, 2, 1], dtype=np.int32)

# --- 1. 执行 PyTorch 版本 ---
class PyTorchSparseFocalLoss(torch.nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super(PyTorchSparseFocalLoss, self).__init__()
        self.gamma = gamma
        self.reduction = reduction
        if alpha is not None:
            self.register_buffer('alpha', torch.tensor(alpha, dtype=torch.float32))
        else:
            self.alpha = None

    def forward(self, logits, y_true):
        y_pred = F.softmax(logits, dim=-1)
        epsilon = 1e-7
        y_pred = torch.clamp(y_pred, epsilon, 1.0 - epsilon)

        # 【核心修复点】：y_true 必须转换为 .long() 才能用于索引
        p_t = y_pred[torch.arange(len(y_true), device=logits.device), y_true.long()]

        ce_loss = -torch.log(p_t)
        focal_loss = ce_loss * ((1.0 - p_t) ** self.gamma)

        if self.alpha is not None:
            # 【核心修复点】：索引 alpha 同样需要 .long()
            alpha_t = self.alpha[y_true.long()]
            focal_loss = alpha_t * focal_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

pt_loss_fn = PyTorchSparseFocalLoss(alpha=alpha_list, gamma=gamma)
pt_loss_val = pt_loss_fn(torch.from_numpy(logits_np), torch.from_numpy(labels_np))

# --- 2. 执行 TensorFlow 版本 ---
class TFSparseFocalLoss(tf.keras.losses.Loss):
    def __init__(self, alpha=None, gamma=2.0):
        # SUM_OVER_BATCH_SIZE 对应 PyTorch 的 mean
        super().__init__(reduction=tf.keras.losses.Reduction.SUM_OVER_BATCH_SIZE)
        self.alpha = tf.convert_to_tensor(alpha, dtype=tf.float32)
        self.gamma = gamma

    def call(self, y_true, y_pred_logits):
        y_pred = tf.nn.softmax(y_pred_logits, axis=-1)
        epsilon = 1e-7
        y_pred = tf.clip_by_value(y_pred, epsilon, 1. - epsilon)
        y_true = tf.cast(y_true, tf.int32)
        y_pred_true = tf.gather(y_pred, y_true, axis=-1, batch_dims=1)
        p_t = y_pred_true
        ce_loss = -tf.math.log(p_t)
        focal_loss = ce_loss * ((1 - p_t) ** self.gamma)
        alpha = tf.gather(self.alpha, y_true, axis=-1)
        return alpha * focal_loss

tf_loss_fn = TFSparseFocalLoss(alpha=alpha_list, gamma=gamma)
# TF 的 call 期望 y_true 是 (batch,) 或者 (batch, 1)
tf_loss_val = tf_loss_fn(labels_np, logits_np)

# --- 3. 结果对比 ---
print(f"PyTorch Loss:    {pt_loss_val.item():.8f}")
print(f"TensorFlow Loss: {tf_loss_val.numpy():.8f}")
print(f"绝对误差:        {abs(pt_loss_val.item() - tf_loss_val.numpy()):.8e}")

# PyTorch Loss:    4.74421120
# TensorFlow Loss: 4.74421120
# 绝对误差:        0.00000000e+00