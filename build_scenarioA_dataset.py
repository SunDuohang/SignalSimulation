"""
场景 A 数据集生成脚本
=====================
按场景 A 流程图,把 scenario_a_pipeline 套上三层循环
(干扰类型 × JNR 网格 × 频率网格),对每个样本计算 I/Q、STFT、CWT
三种表示,打包成 HDF5 数据集。

设计原则
--------
- scenario_a_pipeline 保持"生成一个样本"的单一职责,循环在它外面。
- 不同干扰的频率参数名不同,用 freq_key 映射解决。
- 三种表示算成固定尺寸数值矩阵(深度学习要求统一输入)。
- 当前为【最小验证配置】:每个组合只生成 1 个样本,用于验证代码正确性。
  正式使用时把 REPEAT 调大即可。

运行:  python build_scenarioA_dataset.py
输出:  scenarioA_dataset/scenarioA.h5
"""

import os
import time
import numpy as np
import h5py
from scipy import signal
from scipy.ndimage import zoom
import pywt

# =====================================================================
# 全局参数
# =====================================================================
FS = 1_000_000          # 采样率 1 MHz
N  = 8192               # 每个样本的 I/Q 长度
T_AXIS = np.arange(N) / FS
IMG_SIZE = 128          # STFT / CWT 重采样后的固定尺寸
SEED = 2024

# ---- 数据集维度配置(最小验证配置)----
JNR_GRID  = np.arange(-10, 11, 5)        # [-10, -5, 0, 5, 10] 共 5 个点
FREQ_GRID = np.array([0.10, 0.25, 0.40]) # 频率网格,3 个点
REPEAT    = 1                            # 每个组合的样本数:验证用 1,正式调大

OUT_DIR = "scenarioA_dataset"
OUT_FILE = os.path.join(OUT_DIR, "scenarioA.h5")


# =====================================================================
# 信号层:干扰生成器(场景 A 演示版的 3 类)
# =====================================================================
def gen_single_tone(f_norm=0.15):
    """单音:j(t) = exp(j2π f_j t + φ0)"""
    phi0 = np.random.uniform(0, 2 * np.pi)
    return np.exp(1j * (2 * np.pi * f_norm * FS * T_AXIS + phi0))

def gen_lfm(f0_norm=-0.35, B_norm=0.7):
    """线性调频:瞬时频率从 f0 线性扫到 f0+B"""
    T = N / FS
    f0, B = f0_norm * FS, B_norm * FS
    k = B / T
    return np.exp(1j * 2 * np.pi * (f0 * T_AXIS + 0.5 * k * T_AXIS ** 2))

def gen_pulse(duty=0.2, n_pulses=8, f_norm=0.1):
    """脉冲:断续的高功率突发"""
    carrier = np.exp(1j * 2 * np.pi * f_norm * FS * T_AXIS)
    Tp = N // n_pulses
    Tw = int(duty * Tp)
    env = np.zeros(N)
    for i in range(n_pulses):
        env[i * Tp: i * Tp + Tw] = 1.0
    return env * carrier

# =====================================================================
# 流程工具函数(与演示 Notebook 一致)
# =====================================================================
def normalize_power(x, target=1.0):
    """功率归一化到 target"""
    p = np.mean(np.abs(x) ** 2)
    return x if p < 1e-20 else x * np.sqrt(target / p)


def noise_power_from_jnr(jnr_db, p_jamming=1.0):
    """由 JNR 反推噪声功率
    jnr_db: Jamming-to-Noise-Ratio in dB
    p_jamming: Power of Jamming 干扰功率
    """
    return p_jamming / (10 ** (jnr_db / 10))


def make_awgn(p_noise, n=N):
    """生成指定功率的复高斯白噪声
    :param p_noise: 噪声功率
    :param n: 采样点数
    """
    sigma = np.sqrt(p_noise / 2)
    return sigma * (np.random.randn(n) + 1j * np.random.randn(n))

# =====================================================================
# 核心:场景 A 流程(六步合一)—— 单一职责:生成一个 r(t)
# =====================================================================
def scenario_a_pipeline(jammer_func, jnr_db, **jammer_kwargs):
    """
    场景 A 完整流程。输入:干扰函数、JNR、干扰参数;输出:接收信号 r(t)。
    与演示 Notebook 中的同名函数完全一致,职责不变。
    """
    j = jammer_func(**jammer_kwargs)          # 第1步:生成干扰
    j = normalize_power(j)                    # 第2步:功率归一化
    # 第3步:JNR 已由参数传入
    p_w = noise_power_from_jnr(jnr_db, 1.0)   # 第4步:由 JNR 反推噪声功率
    w = make_awgn(p_w)                        # 第5步:生成噪声
    r = j + w                                 #         合成 r(t)
    return r


# =====================================================================
# 表示层:把 r(t) 算成三种固定尺寸表示
# =====================================================================
def compute_iq(r):
    """I/Q 表示:实部、虚部两通道,形状 (2, N)。原始长度,不重采样。"""
    return np.stack([r.real, r.imag], axis=0).astype(np.float32)


def compute_stft(r, out_size=IMG_SIZE):
    """STFT 幅度谱(dB),重采样到固定尺寸 (out_size, out_size)。"""
    f, t, Z = signal.stft(r, fs=FS, nperseg=256, noverlap=192,
                          return_onesided=False)
    Z = np.fft.fftshift(Z, axes=0)
    mag = 20 * np.log10(np.abs(Z) + 1e-12)
    img = zoom(mag, (out_size / mag.shape[0], out_size / mag.shape[1]),
               order=1)
    return img.astype(np.float32)


def compute_cwt(r, out_size=IMG_SIZE):
    """CWT 尺度图幅度,重采样到固定尺寸 (out_size, out_size)。"""
    scales = np.logspace(np.log10(2), np.log10(128), 96)
    coef, _ = pywt.cwt(r, scales, 'cmor1.5-1.0', sampling_period=1 / FS)
    mag = np.abs(coef)
    img = zoom(mag, (out_size / mag.shape[0], out_size / mag.shape[1]),
               order=1)
    return img.astype(np.float32)


# =====================================================================
# 干扰登记表:函数 + 频率参数名(freq_key)+ 固定参数
# freq_key 解决"不同干扰频率参数名不同"的问题
# =====================================================================
JAMMERS = {
    "单音 ST":      {"func": gen_single_tone, "freq_key": "f_norm",  "fixed": {}},
    "线性调频 LFM": {"func": gen_lfm,         "freq_key": "f0_norm", "fixed": {}},
    "脉冲 Pulse":   {"func": gen_pulse,       "freq_key": "f_norm",  "fixed": {}},
}


# =====================================================================
# 主流程:三层循环 + 写 HDF5
# =====================================================================
def build_dataset():
    np.random.seed(SEED)
    class_names = list(JAMMERS.keys())

    # 总样本数 = 类型数 × JNR数 × 频率数 × 重复数
    M = len(class_names) * len(JNR_GRID) * len(FREQ_GRID) * REPEAT
    print("=" * 60)
    print(f"场景 A 数据集生成")
    print(f"  干扰类型: {len(class_names)}  | JNR: {JNR_GRID.tolist()} dB")
    print(f"  频率网格: {FREQ_GRID.tolist()}  | 每组样本数: {REPEAT}")
    print(f"  总样本数: {M}")
    print("=" * 60)

    os.makedirs(OUT_DIR, exist_ok=True)
    if os.path.exists(OUT_FILE):
        os.remove(OUT_FILE)

    t0 = time.time()
    with h5py.File(OUT_FILE, "w") as h5:
        # 预分配数据集(逐样本写入,内存友好)
        d_iq   = h5.create_dataset("iq",   (M, 2, N), dtype="float32",
                                   compression="gzip")
        d_stft = h5.create_dataset("stft", (M, IMG_SIZE, IMG_SIZE),
                                   dtype="float32", compression="gzip")
        d_cwt  = h5.create_dataset("cwt",  (M, IMG_SIZE, IMG_SIZE),
                                   dtype="float32", compression="gzip")
        d_label = h5.create_dataset("label", (M,), dtype="int64")
        d_jnr   = h5.create_dataset("jnr",   (M,), dtype="float32")
        d_fnorm = h5.create_dataset("f_norm", (M,), dtype="float32")

        idx = 0
        # ---- 三层循环:干扰类型 × JNR × 频率 ----(REPEAT 为第四层)
        for cls_id, name in enumerate(class_names):
            cfg = JAMMERS[name]
            for jnr in JNR_GRID:
                for f in FREQ_GRID:
                    for _ in range(REPEAT):
                        # 用 freq_key 把频率传给该干扰正确的参数名
                        kwargs = {cfg["freq_key"]: float(f), **cfg["fixed"]}
                        # ① 生成 r(t)
                        r = scenario_a_pipeline(cfg["func"],
                                                jnr_db=int(jnr), **kwargs)
                        # ② 算三种表示
                        d_iq[idx]   = compute_iq(r)
                        d_stft[idx] = compute_stft(r)
                        d_cwt[idx]  = compute_cwt(r)
                        # ③ 写标签与参数
                        d_label[idx] = cls_id
                        d_jnr[idx]   = jnr
                        d_fnorm[idx] = f
                        idx += 1
            print(f"  [{cls_id + 1}/{len(class_names)}] {name:14s} 完成")

        # ---- 根属性:元信息 ----
        h5.attrs["class_names"] = np.array(class_names,
                                           dtype=h5py.string_dtype())
        h5.attrs["fs"] = FS
        h5.attrs["n_iq"] = N
        h5.attrs["img_size"] = IMG_SIZE
        h5.attrs["jnr_grid"] = JNR_GRID.astype(np.float32)
        h5.attrs["n_samples"] = M

    dt = time.time() - t0
    size_mb = os.path.getsize(OUT_FILE) / 1e6
    print("=" * 60)
    print(f"完成: {OUT_FILE}  |  {size_mb:.2f} MB  |  耗时 {dt:.1f} s")
    print("=" * 60)


if __name__ == "__main__":
    build_dataset()
