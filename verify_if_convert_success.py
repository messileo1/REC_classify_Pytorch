import torch
import tensorflow as tf
import numpy as np
from ecg_model import SparseFocalLoss, SparseFocalLoss_previous
from convert_h5_to_pth import ECGCNN


def run_single_inference(tf_model, pt_model, test_input_np):
    """
    对同一份输入，分别跑 TF 和 PT 推理，返回各自的 softmax 概率输出。
    """
    # --- TensorFlow 预测 ---
    tf_output = tf_model.predict(test_input_np, verbose=0)  # shape: (1, 5)  predict默认是eval模式

    # --- PyTorch 预测 ---
    with torch.no_grad():
        pt_input_tensor = torch.from_numpy(test_input_np).unsqueeze(1)  # (1, 1, 300)
        pt_logits = pt_model(pt_input_tensor)
        pt_output = torch.softmax(pt_logits, dim=1).numpy()              # shape: (1, 5)
        pt_output = torch.softmax(pt_logits, dim=1).numpy()              # shape: (1, 5)

    return tf_output, pt_output


def verify():
    h5_path  = 'best_ecg_model.h5'
    pth_path = 'best_ecg_model.pth'

    # ------------------------------------------------------------------ #
    # 1. 加载模型
    # ------------------------------------------------------------------ #
    print("正在加载 TensorFlow 模型...")
    tf_model = tf.keras.models.load_model(
        h5_path,
        custom_objects={
            'SparseFocalLoss':          SparseFocalLoss,
            'SparseFocalLoss_previous': SparseFocalLoss_previous,
        }
    )

    print("正在加载 PyTorch 模型...")
    pt_model = ECGCNN()
    pt_model.load_state_dict(torch.load(pth_path, map_location='cpu'))
    pt_model.eval()   # 必须关闭 Dropout，否则每次输出随机

    # ------------------------------------------------------------------ #
    # 2. 多组随机输入，统计误差分布
    #    • 用固定种子保证每次运行结果可复现
    #    • 跑 20 组，取最大误差作为最终判据
    # ------------------------------------------------------------------ #
    NUM_TRIALS  = 20
    PASS_THRESH = 1e-3    # 跨框架浮点误差的合理阈值（比 1e-4 适当宽松）

    all_max_diffs  = []
    all_mean_diffs = []

    print(f"\n开始进行 {NUM_TRIALS} 组随机输入校验...\n")
    print(f"{'组号':>4}  {'最大绝对误差':>14}  {'平均绝对误差':>14}")
    print("-" * 40)

    for seed in range(NUM_TRIALS):
        np.random.seed(seed)
        test_input_np = np.random.randn(1, 300).astype(np.float32)

        tf_out, pt_out = run_single_inference(tf_model, pt_model, test_input_np)

        abs_diff  = np.abs(tf_out - pt_out)
        max_diff  = float(np.max(abs_diff))
        mean_diff = float(np.mean(abs_diff))

        all_max_diffs.append(max_diff)
        all_mean_diffs.append(mean_diff)

        status = "✓" if max_diff < PASS_THRESH else "✗"
        print(f"  {seed+1:>2}  {max_diff:>14.8f}  {mean_diff:>14.8f}  {status}")

    # ------------------------------------------------------------------ #
    # 3. 汇总统计
    # ------------------------------------------------------------------ #
    overall_max  = max(all_max_diffs)
    overall_mean = float(np.mean(all_mean_diffs))
    pass_count   = sum(d < PASS_THRESH for d in all_max_diffs)

    print("\n" + "=" * 50)
    print("校验汇总：")
    print(f"  通过组数        : {pass_count} / {NUM_TRIALS}")
    print(f"  全局最大绝对误差: {overall_max:.8f}")
    print(f"  全局平均绝对误差: {overall_mean:.8f}")
    print(f"  判定阈值        : {PASS_THRESH}")

    if overall_max < PASS_THRESH:
        print("\n✅  校验通过！权重转换完全正确。")
    else:
        print("\n❌  校验失败！输出结果不一致，请检查转换逻辑。")
    print("=" * 50)

    # ------------------------------------------------------------------ #
    # 4. 展示一组典型样本的输出对比（seed=0）
    # ------------------------------------------------------------------ #
    np.random.seed(0)
    sample_input = np.random.randn(1, 300).astype(np.float32)
    tf_sample, pt_sample = run_single_inference(tf_model, pt_model, sample_input)

    print("\n[典型样本 seed=0] 各类别概率对比：")
    print(f"  {'类别':>4}  {'TF 概率':>10}  {'PT 概率':>10}  {'差值':>10}")
    print("  " + "-" * 40)
    for i in range(tf_sample.shape[1]):
        diff = tf_sample[0, i] - pt_sample[0, i]
        print(f"  {i:>4}  {tf_sample[0,i]:>10.6f}  {pt_sample[0,i]:>10.6f}  {diff:>+10.6f}")


if __name__ == "__main__":
    verify()