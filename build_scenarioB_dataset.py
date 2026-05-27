"""
场景 B 数据集生成脚本
=====================
按场景 B 流程图,生成含有用信号的接收信号数据集:
    r(t) = s(t) + j(t) + w(t)

把 scenario_b_pipeline 套上六层循环
(干扰类型 × 调制方式 × SJR × JNR × 频率 × 重复次数),
对每个样本计算 I/Q、STFT、CWT 三种表示,打包成 HDF5。

与场景 A 的区别
--------------
场景 A 维度:干扰类型 × JNR × 频率 × 重复
场景 B 维度:干扰类型 × 调制方式 × SJR × JNR × 频率 × 重复
  - 多了"调制方式"——有用信号 s(t) 要覆盖 BPSK/QPSK/OFDM
  - 多了"SJR"——信干比是场景 B 的核心参数,不能写死

设计原则
--------
- scenario_b_pipeline 保持"生成一个样本"的单一职责,循环在它外面。
- 不同干扰频率参数名不同,用 freq_key 映射;无频率参数的用 None。
- 当前为【最小验证配置】:每个组合 REPEAT=1,用于验证代码正确性。
  正式使用时把 REPEAT 调大即可。

运行:  python build_scenarioB_dataset.py
输出:  scenarioB_dataset/scenarioB.h5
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
MODS      = ['BPSK', 'QPSK', 'OFDM']         # 调制方式(场景 B 专属维度)
SJR_GRID  = np.array([-5, 0, 5])             # 信干比网格(场景 B 专属维度)
JNR_GRID  = np.array([0, 10])                # 干噪比网格
FREQ_GRID = np.array([0.15, 0.35])           # 频率网格(归一化频率)
REPEAT    = 1                                # 每个组合的样本数:验证用 1,正式调大

OUT_DIR  = "scenarioB_dataset"
OUT_FILE = os.path.join(OUT_DIR, "scenarioB.h5")


# =====================================================================
# 有用信号层:比特生成 + 调制成型(对应流程第 1 步 A)
# =====================================================================
def rrc_filter(beta=0.35, span=8, sps=8):
    """根升余弦(RRC)成型滤波器系数。"""
    n_taps = span * sps
    t = (np.arange(n_taps + 1) - n_taps / 2) / sps
    h = np.zeros_like(t)
    for i, ti in enumerate(t):
        if abs(ti) < 1e-8:
            h[i] = 1.0 + beta * (4 / np.pi - 1)
        elif abs(abs(ti) - 1 / (4 * beta)) < 1e-8:
            h[i] = (beta / np.sqrt(2)) * (
                (1 + 2 / np.pi) * np.sin(np.pi / (4 * beta)) +
                (1 - 2 / np.pi) * np.cos(np.pi / (4 * beta)))
        else:
            h[i] = (np.sin(np.pi * ti * (1 - beta)) +
                    4 * beta * ti * np.cos(np.pi * ti * (1 + beta))) / (
                    np.pi * ti * (1 - (4 * beta * ti) ** 2))
    return h / np.sqrt(np.sum(h ** 2))


def gen_bits(n_bits):
    """生成 n_bits 个随机 0/1 比特(生成链第 1 环)。"""
    return np.random.randint(0, 2, n_bits)


def bits_needed(mod, sps=8, n_carrier=64):
    """计算某调制方式生成长度 N 信号所需的比特数。"""
    if mod == 'BPSK':
        return N // sps                          # 每符号 1 比特
    elif mod == 'QPSK':
        return (N // sps) * 2                     # 每符号 2 比特
    elif mod == 'OFDM':
        return (N // n_carrier) * n_carrier       # 每子载波 1 比特
    else:
        raise ValueError(f'未知调制方式: {mod}')


def generate_useful_signal(bits, mod='QPSK', sps=8, beta=0.35, n_carrier=64):
    """
    由比特生成复基带有用信号 s(t):调制 -> 成型滤波 -> 功率归一化。
    输出功率统一为 1。
    """
    need = bits_needed(mod, sps, n_carrier)
    if len(bits) < need:
        raise ValueError(f'{mod} 需要 {need} 比特,但只传入了 {len(bits)} 个')

    if mod == 'BPSK':
        n_sym = N // sps
        symbols = (2 * bits[:n_sym] - 1).astype(complex)
    elif mod == 'QPSK':
        n_sym = N // sps
        b = bits[:n_sym * 2].reshape(n_sym, 2)
        symbols = ((2 * b[:, 0] - 1) + 1j * (2 * b[:, 1] - 1)) / np.sqrt(2)
    elif mod == 'OFDM':
        n_ofdm = N // n_carrier
        b = bits[:n_ofdm * n_carrier].reshape(n_ofdm, n_carrier)
        s = np.zeros(N, dtype=complex)
        for k in range(n_ofdm):
            data = (2 * b[k] - 1).astype(complex)
            s[k * n_carrier:(k + 1) * n_carrier] = (np.fft.ifft(data) *
                                                    np.sqrt(n_carrier))
        return s / np.sqrt(np.mean(np.abs(s) ** 2))

    # 成型滤波(BPSK/QPSK)
    up = np.zeros(n_sym * sps, dtype=complex)
    up[::sps] = symbols
    h = rrc_filter(beta=beta, sps=sps)
    s = np.convolve(up, h, mode='same')
    s = s[:N] if len(s) >= N else np.pad(s, (0, N - len(s)))
    return s / np.sqrt(np.mean(np.abs(s) ** 2))


# =====================================================================
# 信号层:干扰生成器(6 类)
# =====================================================================
def gen_single_tone(f_norm=0.15):
    """单音:一个固定频率的纯载波"""
    phi0 = np.random.uniform(0, 2 * np.pi)
    return np.exp(1j * (2 * np.pi * f_norm * FS * T_AXIS + phi0))


def gen_multi_tone(K=4):
    """多音:K 根独立频率的载波叠加(频率内部随机,无频率参数)"""
    j = np.zeros(N, dtype=complex)
    for _ in range(K):
        f = np.random.uniform(-0.4, 0.4)
        phi = np.random.uniform(0, 2 * np.pi)
        j += np.exp(1j * (2 * np.pi * f * FS * T_AXIS + phi))
    return j


def gen_lfm(f0_norm=-0.35, B_norm=0.7):
    """线性调频:瞬时频率从 f0 线性扫到 f0+B"""
    T = N / FS
    f0, B = f0_norm * FS, B_norm * FS
    k = B / T
    return np.exp(1j * 2 * np.pi * (f0 * T_AXIS + 0.5 * k * T_AXIS ** 2))


def gen_wideband_noise():
    """宽带噪声:复高斯白噪声(无频率参数)"""
    return (np.random.randn(N) + 1j * np.random.randn(N)) / np.sqrt(2)


def gen_comb(K=8, df_norm=0.08, f0_norm=-0.3):
    """梳状:K 根等间距谱线"""
    j = np.zeros(N, dtype=complex)
    for k in range(K):
        f = (f0_norm + k * df_norm) * FS
        j += np.exp(1j * (2 * np.pi * f * T_AXIS + np.random.uniform(0, 2 * np.pi)))
    return j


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
# 流程工具函数
# =====================================================================
def normalize_power(x, target=1.0):
    """功率归一化到 target"""
    p = np.mean(np.abs(x) ** 2)
    return x if p < 1e-20 else x * np.sqrt(target / p)


def scale_by_sjr_jnr(s, j, sjr_db, jnr_db):
    """
    按 SJR、JNR 缩放各分量。s、j 须已功率归一化为 1。
    以 P_s = 1 为基准:P_j 由 SJR 反推,P_w 由 JNR 反推。
    返回 缩放后的 s、j 以及噪声功率 P_w。
    """
    sjr_lin = 10 ** (sjr_db / 10)
    jnr_lin = 10 ** (jnr_db / 10)
    p_j = 1.0 / sjr_lin                          # 干扰功率:由 SJR 反推
    p_w = p_j / jnr_lin                          # 噪声功率:由 JNR 反推
    return s, j * np.sqrt(p_j), p_w


def make_awgn(p_noise, n=N):
    """生成指定功率的复高斯白噪声"""
    sigma = np.sqrt(p_noise / 2)
    return sigma * (np.random.randn(n) + 1j * np.random.randn(n))


# =====================================================================
# 核心:场景 B 流程(六步合一)—— 单一职责:生成一个 r(t)
# =====================================================================
def scenario_b_pipeline(jammer_func, sjr_db, jnr_db, mod='QPSK',
                        **jammer_kwargs):
    """
    场景 B 完整流程。
    输入:干扰函数、SJR、JNR、调制方式、干扰参数;输出:接收信号 r(t)。
    """
    # 第1步:生成 s(t) 与 j(t)
    bits = gen_bits(bits_needed(mod))             # 第1环:生成比特
    s = generate_useful_signal(bits, mod=mod)     # 第2、3环:调制+成型(内部已归一化)
    j = jammer_func(**jammer_kwargs)
    # 第2步:功率归一化(s 已归一化,只需归一化 j)
    j = normalize_power(j)
    # 第3步:SJR、JNR 已由参数传入
    # 第4步:按 SJR/JNR 缩放,反推噪声功率
    s_sc, j_sc, p_w = scale_by_sjr_jnr(s, j, sjr_db, jnr_db)
    # 第5步:生成噪声并三路合成
    w = make_awgn(p_w)
    r = s_sc + j_sc + w
    return r


# =====================================================================
# 表示层:把 r(t) 算成三种固定尺寸表示
# =====================================================================
def compute_iq(r):
    """I/Q 表示:实部、虚部两通道,形状 (2, N)。"""
    return np.stack([r.real, r.imag], axis=0).astype(np.float32)


def compute_stft(r, out_size=IMG_SIZE):
    """STFT 幅度谱(dB),重采样到固定尺寸。"""
    f, t, Z = signal.stft(r, fs=FS, nperseg=256, noverlap=192,
                          return_onesided=False)
    Z = np.fft.fftshift(Z, axes=0)
    mag = 20 * np.log10(np.abs(Z) + 1e-12)
    img = zoom(mag, (out_size / mag.shape[0], out_size / mag.shape[1]),
               order=1)
    return img.astype(np.float32)


def compute_cwt(r, out_size=IMG_SIZE):
    """CWT 尺度图幅度,重采样到固定尺寸。"""
    scales = np.logspace(np.log10(2), np.log10(128), 96)
    coef, _ = pywt.cwt(r, scales, 'cmor1.5-1.0', sampling_period=1 / FS)
    mag = np.abs(coef)
    img = zoom(mag, (out_size / mag.shape[0], out_size / mag.shape[1]),
               order=1)
    return img.astype(np.float32)


# =====================================================================
# 干扰登记表:函数 + 频率参数名(freq_key)+ 固定参数
# freq_key = None 表示该干扰无频率参数(如多音、宽带噪声)
# =====================================================================
JAMMERS = {
    "单音 ST":      {"func": gen_single_tone,    "freq_key": "f_norm",  "fixed": {}},
    "多音 MT":      {"func": gen_multi_tone,     "freq_key": None,      "fixed": {}},
    "线性调频 LFM": {"func": gen_lfm,            "freq_key": "f0_norm", "fixed": {}},
    "宽带噪声 WBN": {"func": gen_wideband_noise, "freq_key": None,      "fixed": {}},
    "梳状 Comb":    {"func": gen_comb,           "freq_key": "f0_norm", "fixed": {}},
    "脉冲 Pulse":   {"func": gen_pulse,          "freq_key": "f_norm",  "fixed": {}},
}


# =====================================================================
# 主流程:六层循环 + 写 HDF5
# =====================================================================
def build_dataset():
    np.random.seed(SEED)
    class_names = list(JAMMERS.keys())

    # 总样本数 = 类型 × 调制 × SJR × JNR × 频率 × 重复
    M = (len(class_names) * len(MODS) * len(SJR_GRID) *
         len(JNR_GRID) * len(FREQ_GRID) * REPEAT)
    print("=" * 64)
    print(f"场景 B 数据集生成")
    print(f"  干扰类型: {len(class_names)}   调制方式: {MODS}")
    print(f"  SJR: {SJR_GRID.tolist()} dB    JNR: {JNR_GRID.tolist()} dB")
    print(f"  频率网格: {FREQ_GRID.tolist()}   每组重复: {REPEAT}")
    print(f"  总样本数: {len(class_names)} × {len(MODS)} × {len(SJR_GRID)}"
          f" × {len(JNR_GRID)} × {len(FREQ_GRID)} × {REPEAT} = {M}")
    print("=" * 64)

    os.makedirs(OUT_DIR, exist_ok=True)
    if os.path.exists(OUT_FILE):
        os.remove(OUT_FILE)

    t0 = time.time()
    with h5py.File(OUT_FILE, "w") as h5:
        # 预分配数据集(逐样本写入,内存友好)
        d_iq   = h5.create_dataset("iq", (M, 2, N), dtype="float32",
                                   compression="gzip")
        d_stft = h5.create_dataset("stft", (M, IMG_SIZE, IMG_SIZE),
                                   dtype="float32", compression="gzip")
        d_cwt  = h5.create_dataset("cwt", (M, IMG_SIZE, IMG_SIZE),
                                   dtype="float32", compression="gzip")
        d_label = h5.create_dataset("label", (M,), dtype="int64")
        d_mod   = h5.create_dataset("mod", (M,),
                                    dtype=h5py.string_dtype())
        d_sjr   = h5.create_dataset("sjr", (M,), dtype="float32")
        d_jnr   = h5.create_dataset("jnr", (M,), dtype="float32")
        d_fnorm = h5.create_dataset("f_norm", (M,), dtype="float32")

        idx = 0
        # ---- 六层循环 ----
        for cls_id, name in enumerate(class_names):
            cfg = JAMMERS[name]
            for mod in MODS:
                for sjr in SJR_GRID:
                    for jnr in JNR_GRID:
                        for f in FREQ_GRID:
                            for _ in range(REPEAT):
                                # 用 freq_key 决定是否传频率参数
                                kwargs = dict(cfg["fixed"])
                                if cfg["freq_key"] is not None:
                                    kwargs[cfg["freq_key"]] = float(f)
                                # ① 生成 r(t)
                                r = scenario_b_pipeline(
                                    cfg["func"], sjr_db=int(sjr),
                                    jnr_db=int(jnr), mod=mod, **kwargs)
                                # ② 算三种表示
                                d_iq[idx]   = compute_iq(r)
                                d_stft[idx] = compute_stft(r)
                                d_cwt[idx]  = compute_cwt(r)
                                # ③ 写标签与参数
                                d_label[idx] = cls_id
                                d_mod[idx]   = mod
                                d_sjr[idx]   = sjr
                                d_jnr[idx]   = jnr
                                d_fnorm[idx] = f
                                idx += 1
            print(f"  [{cls_id + 1}/{len(class_names)}] {name:14s} 完成")

        # ---- 根属性:元信息 ----
        h5.attrs["class_names"] = np.array(class_names,
                                           dtype=h5py.string_dtype())
        h5.attrs["mods"] = np.array(MODS, dtype=h5py.string_dtype())
        h5.attrs["fs"] = FS
        h5.attrs["n_iq"] = N
        h5.attrs["img_size"] = IMG_SIZE
        h5.attrs["sjr_grid"] = SJR_GRID.astype(np.float32)
        h5.attrs["jnr_grid"] = JNR_GRID.astype(np.float32)
        h5.attrs["n_samples"] = M

    dt = time.time() - t0
    size_mb = os.path.getsize(OUT_FILE) / 1e6
    print("=" * 64)
    print(f"完成: {OUT_FILE}  |  {size_mb:.2f} MB  |  耗时 {dt:.1f} s")
    print("=" * 64)


if __name__ == "__main__":
    build_dataset()
