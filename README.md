# 通信干扰建模 · 多表示可视化 · JamRadioML 数据集

把调研文档第一章的 10 类干扰(8 基础 + 2 复合)转成 Python 代码,
输出 5 种信号表示,并打包成 HDF5 深度学习数据集 + PyTorch DataLoader。
对应文档 §4.6 提出的 JamRadioML 设想。

## 安装
    pip install numpy scipy matplotlib pywavelets h5py
    pip install torch torchvision     # 训练时需要

## 三条工作流

### A. 可视化:看每类干扰的五种表示图
    python demo.py
    -> output/ 下每类一张五合一对照图(I/Q+FFT+STFT+SCF+CWT+星座)

### B. 生成数据集:打包成 HDF5
    python build_dataset.py
    -> dataset/jamradioml.h5
  数据量在 build_dataset.py 顶部「数据集配置」调:
    当前是小验证配置(10类×3SNR×5样本=150,约2分钟)。
    正式训练:SNR_LIST 用 7 档、SAMPLES_PER_CLASS_PER_SNR 调到 30~100。
    注意四种表示里 SCF(FAM)最慢,大数据集建议后台跑。

### C. 加载 / 训练
    python dataloader.py dataset/jamradioml.h5    DataLoader 自检
    python train_baseline.py                      STFT + ResNet-18 训练基线

## 项目结构
    jamsim/
      config.py        全局参数 + 功率归一化 + 加噪声
      jammers.py       信号层:10 类干扰生成器
      transforms.py    表示层:5 种变换 + resize_matrix
      dataset_repr.py  数据集专用:固定尺寸 STFT 提取(备用)
      plotting.py      绘图层:五合一可视化
    demo.py            可视化主脚本
    build_dataset.py   数据集生成(四表示打包HDF5)
    dataloader.py      PyTorch Dataset/DataLoader(含自检)
    train_baseline.py  ResNet-18 训练基线

## HDF5 数据集结构 (jamradioml.h5)
    iq    (M,2,N)      float16  原始I/Q,通道0实部/通道1虚部
    stft  (M,128,128)  float32  STFT 幅度谱(dB)
    scf   (M,128,128)  float32  SCF 循环谱(dB,FAM算法)
    cwt   (M,128,128)  float32  CWT 尺度图幅度
    label (M,)         int64    干扰类型 0~9
    snr   (M,)         float32  样本JNR(dB)
    split (M,)         int8     0=train 1=val 2=test
    属性: class_names, fs, N, img_size, snr_list

## 关键工程决策
- 存数值矩阵不存PNG:PNG经colormap+8bit量化会丢动态范围。
- 存原始(未per-sample归一化)矩阵:归一化留给DataLoader,
  灵活切换策略,且保留绝对功率信息(低SNR识别有用)。
- I/Q用float16:随机性强gzip压不动,半精度减半体积、精度够用。
- 时频图统一重采样到128×128,I/Q保持原长N。
- 按(类别,SNR)分层划分train/val/test,子集内均衡。
- val/test复用train的归一化统计量,避免信息泄露。
- HDF5句柄惰性打开:多worker下每进程各开各的。

## DataLoader 五种 representation 模式
    'iq'    -> [2,N]      给 1D-CNN/CLDNN
    'stft'  -> [1,128,128] 给 2D-CNN/ResNet/ViT(主流首选)
    'scf'   -> [1,128,128] 循环谱,低SNR鲁棒
    'cwt'   -> [1,128,128] 小波尺度图
    'multi' -> dict       I/Q+STFT+SCF+CWT 全给,多模态融合(文档§5.8)
  另支持 snr_filter 参数做分SNR评测。

## 上次失败原因 & 本次修复
上次失败不是代码错,而是默认数据量太大(2100样本×4表示,
SCF的FAM算法慢)导致容器超时。本次把默认配置改为小验证量,
确认全链路(生成→四表示→HDF5→DataLoader→训练)跑通后,
你在本地按注释放大参数即可。
