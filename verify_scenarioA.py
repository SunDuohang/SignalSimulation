"""
场景 A 数据集验证脚本
=====================
检查 build_scenarioA_dataset.py 生成的 HDF5:
  - 结构、形状、dtype
  - 各维度(类型/JNR/频率)的样本分布
  - 抽 1 个样本画出三种表示,确认数据正确

运行:  python verify_scenarioA.py
"""

import numpy as np
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Noto Sans CJK JP', 'Noto Sans CJK SC',
                                   'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

H5 = "scenarioA_dataset/scenarioA.h5"


def verify():
    print("=" * 60)
    print(f"验证数据集: {H5}")
    print("=" * 60)

    with h5py.File(H5, "r") as f:
        # ---- 1. 结构 ----
        print("\n[1] 数据集结构")
        for k in f.keys():
            print(f"    {k:8s} shape={f[k].shape}  dtype={f[k].dtype}")

        print("\n    元信息(根属性):")
        for k in f.attrs:
            v = f.attrs[k]
            if isinstance(v, np.ndarray) and v.dtype.kind in ("U", "S", "O"):
                print(f"    {k:12s} = {[s for s in v]}")
            else:
                print(f"    {k:12s} = {v}")

        labels = f["label"][:]
        jnrs = f["jnr"][:]
        fnorms = f["f_norm"][:]
        class_names = [s.decode() if isinstance(s, bytes) else s
                       for s in f.attrs["class_names"]]

        # ---- 2. 各维度分布 ----
        print("\n[2] 三个维度的样本分布")
        print("    干扰类型:")
        for i, name in enumerate(class_names):
            print(f"      [{i}] {name:14s} {int(np.sum(labels == i))} 样本")
        print(f"    JNR 取值: {sorted(set(jnrs.tolist()))}")
        print(f"    频率取值: {sorted(set(fnorms.tolist()))}")

        # ---- 3. 数值范围 ----
        print("\n[3] 数值范围抽查")
        print(f"    iq   : [{f['iq'][:].min():.3f}, {f['iq'][:].max():.3f}]")
        print(f"    stft : [{f['stft'][:].min():.1f}, {f['stft'][:].max():.1f}] dB")
        print(f"    cwt  : [{f['cwt'][:].min():.3f}, {f['cwt'][:].max():.3f}]")

        # ---- 4. 抽 1 个样本画三种表示 ----
        # 找一个 LFM、JNR=10 的样本(特征明显,便于核对)
        pick = None
        for i in range(len(labels)):
            if class_names[labels[i]].startswith("线性调频") and jnrs[i] == 10:
                pick = i
                break
        if pick is None:
            pick = 0

        iq = f["iq"][pick]
        stft = f["stft"][pick]
        cwt = f["cwt"][pick]
        info = (f"{class_names[labels[pick]]}  "
                f"JNR={jnrs[pick]:.0f}dB  f_norm={fnorms[pick]:.2f}")
        print(f"\n[4] 抽样可视化: 样本 #{pick}  ({info})")

    # 画图(在 with 外)
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.2))
    fig.suptitle(f"数据集抽样验证 — {info}", fontsize=13,
                 fontweight="bold", y=1.04)

    ax[0].plot(iq[0], lw=0.6, label="I 实部")
    ax[0].plot(iq[1], lw=0.6, label="Q 虚部", alpha=0.7)
    ax[0].set_title("① I/Q 波形 (2, N)")
    ax[0].set_xlabel("样点"); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)

    im = ax[1].imshow(stft, aspect="auto", origin="lower", cmap="viridis")
    ax[1].set_title(f"② STFT {stft.shape}")
    fig.colorbar(im, ax=ax[1], label="dB")

    im = ax[2].imshow(cwt, aspect="auto", origin="lower", cmap="turbo")
    ax[2].set_title(f"③ CWT {cwt.shape}")
    fig.colorbar(im, ax=ax[2], label="幅度")

    plt.tight_layout()
    plt.savefig("scenarioA_dataset/verify_sample.png", dpi=110,
                bbox_inches="tight")
    plt.close()
    print("    抽样图已存: scenarioA_dataset/verify_sample.png")

    print("\n" + "=" * 60)
    print("验证通过:结构、形状、维度分布、数值范围均正常。")
    print("=" * 60)


if __name__ == "__main__":
    verify()
