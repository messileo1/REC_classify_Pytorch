"""
快速诊断：打印 TF 模型所有层的类型和激活函数，
以及对 seed=15（最差输入）的逐层误差对照。
"""
import torch
import torch.nn.functional as F
import tensorflow as tf
import numpy as np
from ecg_model import SparseFocalLoss, SparseFocalLoss_previous
from convert_h5_to_pth import ECGCNN

h5_path  = 'best_ecg_model.h5'
pth_path = 'best_ecg_model.pth'

# ── 1. 打印 TF 模型结构 ────────────────────────────────────────────────────
tf_model = tf.keras.models.load_model(
    h5_path,
    custom_objects={'SparseFocalLoss': SparseFocalLoss,
                    'SparseFocalLoss_previous': SparseFocalLoss_previous}
)

print("=" * 65)
print("TF 模型层结构：")
print(f"  {'idx':>3}  {'层名':<35}  {'类型':<22}  {'激活'}")
print("-" * 65)
for i, layer in enumerate(tf_model.layers):
    activation = getattr(layer, 'activation', None)
    act_name   = activation.__name__ if callable(activation) else str(activation)
    shape_str  = str(getattr(layer, 'output_shape', ''))
    print(f"  {i:>3}  {layer.name:<35}  {layer.__class__.__name__:<22}  {act_name}")
print("=" * 65)

# ── 2. 对 seed=15 做逐层步进对比 ──────────────────────────────────────────
WORST_SEED = 15   # 0-indexed，对应上面输出里的第16行
np.random.seed(WORST_SEED)
test_np = np.random.randn(1, 300).astype(np.float32)
test_pt = torch.from_numpy(test_np).unsqueeze(1)   # (1,1,300)

pt_model = ECGCNN()
pt_model.load_state_dict(torch.load(pth_path, map_location='cpu'))
pt_model.eval()

def get_tf_output(layer_index):
    m = tf.keras.Model(inputs=tf_model.input,
                       outputs=tf_model.layers[layer_index].output)
    out = m.predict(test_np, verbose=0)
    return out

def compare(label, tf_arr, pt_arr):
    tf_f = tf_arr.flatten()
    pt_f = pt_arr.flatten()
    d    = np.abs(tf_f - pt_f)
    print(f"  {'X' if d.max()>1e-4 else 'O'}  {label:<45}  "
          f"max={d.max():.6f}  mean={d.mean():.6f}")

def tf_same_maxpool1d(x, kernel_size=3, stride=2):
    x = F.pad(x, (0, 1), value=float('-inf'))
    return F.max_pool1d(x, kernel_size=kernel_size, stride=stride, padding=0)

def tf_same_avgpool1d(x, kernel_size=3, stride=2):
    x = F.pad(x, (1, 1), value=0.0)
    return F.avg_pool1d(x, kernel_size=kernel_size, stride=stride,
                        padding=0, count_include_pad=False)

print(f"\nseed={WORST_SEED} 逐层误差对照：")
print("-" * 75)

layers = tf_model.layers

def find_layer_idx(keyword, start=0):
    for i in range(start, len(layers)):
        if keyword.lower() in layers[i].name.lower() or \
           keyword.lower() in layers[i].__class__.__name__.lower():
            return i
    return None

with torch.no_grad():
    pt = test_pt.clone()

    idx = find_layer_idx('conv1d', 0)
    if idx is not None:
        tf_out = get_tf_output(idx)
        pt = pt_model.conv1(pt)
        compare(f"[TF:{idx}] conv1", tf_out, pt.numpy().transpose(0,2,1))

    idx2 = find_layer_idx('activ', (idx or 0)+1)
    if idx2 is not None:
        tf_out = get_tf_output(idx2)
        pt = pt_model.relu(pt)
        compare(f"[TF:{idx2}] activation1  (PT=ReLU)", tf_out, pt.numpy().transpose(0,2,1))
    else:
        pt = pt_model.relu(pt)

    idx3 = find_layer_idx('pool', (idx2 or idx or 0)+1)
    if idx3 is not None:
        tf_out = get_tf_output(idx3)
        pt = tf_same_maxpool1d(pt)
        compare(f"[TF:{idx3}] pool1(max)", tf_out, pt.numpy().transpose(0,2,1))

    idx4 = find_layer_idx('conv1d', (idx3 or 0)+1)
    if idx4 is not None:
        tf_out = get_tf_output(idx4)
        pt = pt_model.conv2(pt)
        compare(f"[TF:{idx4}] conv2", tf_out, pt.numpy().transpose(0,2,1))

    idx5 = find_layer_idx('activ', (idx4 or 0)+1)
    if idx5 is not None:
        tf_out = get_tf_output(idx5)
        pt = pt_model.relu(pt)
        compare(f"[TF:{idx5}] activation2  (PT=ReLU)", tf_out, pt.numpy().transpose(0,2,1))
    else:
        pt = pt_model.relu(pt)

    idx6 = find_layer_idx('pool', (idx5 or idx4 or 0)+1)
    if idx6 is not None:
        tf_out = get_tf_output(idx6)
        pt = tf_same_maxpool1d(pt)
        compare(f"[TF:{idx6}] pool2(max)", tf_out, pt.numpy().transpose(0,2,1))

    idx7 = find_layer_idx('conv1d', (idx6 or 0)+1)
    if idx7 is not None:
        tf_out = get_tf_output(idx7)
        pt = pt_model.conv3(pt)
        compare(f"[TF:{idx7}] conv3", tf_out, pt.numpy().transpose(0,2,1))

    idx8 = find_layer_idx('activ', (idx7 or 0)+1)
    if idx8 is not None:
        tf_out = get_tf_output(idx8)
        pt = pt_model.relu(pt)
        compare(f"[TF:{idx8}] activation3  (PT=ReLU)", tf_out, pt.numpy().transpose(0,2,1))
    else:
        pt = pt_model.relu(pt)

    idx9 = find_layer_idx('pool', (idx8 or idx7 or 0)+1)
    if idx9 is not None:
        tf_out = get_tf_output(idx9)
        pt = tf_same_avgpool1d(pt)
        compare(f"[TF:{idx9}] pool3(avg)", tf_out, pt.numpy().transpose(0,2,1))

    idx10 = find_layer_idx('conv1d', (idx9 or 0)+1)
    if idx10 is not None:
        tf_out = get_tf_output(idx10)
        pt = pt_model.conv4(pt)
        compare(f"[TF:{idx10}] conv4", tf_out, pt.numpy().transpose(0,2,1))

    idx11 = find_layer_idx('activ', (idx10 or 0)+1)
    if idx11 is not None:
        tf_out = get_tf_output(idx11)
        pt = pt_model.relu(pt)
        compare(f"[TF:{idx11}] activation4  (PT=ReLU)", tf_out, pt.numpy().transpose(0,2,1))
    else:
        pt = pt_model.relu(pt)

    idx12 = find_layer_idx('flatten', 0)
    if idx12 is not None:
        tf_out = get_tf_output(idx12)
        pt_flat = pt.flatten(start_dim=1)
        compare(f"[TF:{idx12}] flatten", tf_out, pt_flat.numpy())
    else:
        pt_flat = pt.flatten(start_dim=1)

    idx13 = find_layer_idx('dense', 0)
    if idx13 is not None:
        tf_out = get_tf_output(idx13)
        pt_fc1 = pt_model.relu(pt_model.fc1(pt_flat))
        compare(f"[TF:{idx13}] fc1+activ  (PT=ReLU)", tf_out, pt_fc1.numpy())
    else:
        pt_fc1 = pt_model.relu(pt_model.fc1(pt_flat))

    idx14 = find_layer_idx('dense', (idx13 or 0)+1)
    if idx14 is not None:
        tf_out = get_tf_output(idx14)
        pt_soft = torch.softmax(pt_model.fc2(pt_fc1), dim=1)
        compare(f"[TF:{idx14}] fc2+softmax", tf_out, pt_soft.numpy())

print("=" * 75)
print("第一个出现 X 的层即为 Bug 所在。")
print("若 activation 层报 X，说明 TF 用了不同的激活函数（如ELU/LeakyReLU）。")