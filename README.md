# SNNon51 — STC89C52RC 纯 Rust 脉冲神经网络（0–9 手写数字识别）

> **100% 纯 Rust（零 Python、零 PyTorch）** 实现的边缘端深度学习闭环方案：从 PC 端 BPTT 替代梯度训练、INT8/INT16 定点量化、C/Rust 逐位等价验证、SDCC 编译与 8051 仿真，到 **STC89C52RC** 实机推理、LED 屏显与鼠标手写交互前端。

---

## 项目亮点与实测指标

- **全链路纯 Rust**：`snn-core`（`#![no_std]` 零第三方依赖）、`snn-train`（手写 BPTT + Adam + 量化导出）、`snn-gui`（`eframe/egui` 鼠标绘写前端）、`xtask`（一键训练/编译/仿真/烧录/联调）。
- **极限资源适配（STC89C52RC）**：严格约束在片内 **8 KB Flash / 256 B IRAM / 256 B XRAM** 内运行，不依赖外部扩充芯片：
  - **ROM（Flash）占用**：`4683 / 8192 B`（约 `57.2%`，含 `64×32` 与 `32×10` 权重矩阵及显示驱动）
  - **XRAM 占用**：`158 / 256 B`（`s_i1`、`s_v1`、`s_v2`、`s_cnt` 推理状态缓存）
  - **IRAM 占用**：`98 / 256 B`（剩余堆栈 `158 B`）
- **识别准确率（MNIST `0–9` 完整 10 分类）**：
  - 训练集 `60,000` 样本 / 测试集 `10,000` 样本，训练 20 轮
  - 浮点模型测试准确率：`90.67%`
  - STC89C52RC 定点整数仿真准确率：**`91.01%`**（`VTH1 = 105`，`VTH2 = 139`）
- **逐位等价保证与仿真验证**：
  - `crates/snn-core/tests/c_parity.rs` 调用 GCC 编译固件核心 `snn_infer.c`，在 10 组随机/边界权重 × 25 帧（**250 例**）测试下与 `snn_core::predict_int` **100% 逐位一致**。
  - 集成 SDCC `s51`（uCsim）8051 仿真测试（`cargo xtask sim-fw`），UART 实测输出与预期 `"M052S"` 完全吻合。
- **双模式板载显示（普中 A2 开发板）**：上电默认 **8×8 LED 点阵** 显示识别数字（未推理前显示 `-`），支持通过板载独立按键 **K3** 或桌面 GUI 一键切换至 **8 位动态数码管**（显示 `Sn-    X`）。

---

## 系统架构与工作流

```mermaid
flowchart LR
    A["snn-gui 鼠标手写 28x28 画布"] --> B["snn-core 8x8 包围盒归一化预处理"]
    B --> C["本地 snn-core::predict_int 实时预测 & 10类脉冲柱状图"]
    B --> D["UART 帧打包 0xAA + 8B + 0x55"]
    D -->|"默认 4800 bps @ 12MHz"| E["STC89C52RC 串口中断 32B 环形缓冲"]
    E --> F["snn_infer.c INT8/INT16 LIF SNN (64->32->10, T=8)"]
    F --> G["Timer0 非阻塞扫描: 8x8 点阵 / 数码管显示结果"]
    F -->|"回传 ASCII '0'..'9'"| A
```

---

## 仓库目录结构

```text
SNNon51/
├── .cargo/config.toml                  # 注册快捷别名: cargo xtask
├── Cargo.toml                          # Workspace 根配置
├── Cargo.lock                          # 锁定依赖版本，保证开箱即编译
├── LICENSE                             # MIT License
├── crates/
│   ├── snn-core/                       # #![no_std] 零依赖共享核心
│   │   ├── src/lib.rs                  #   preprocess_28x28_to_8x8 / predict_int / UART 帧编解码
│   │   ├── src/trained_weights.rs      #   [自动导出] 编译期内置量化权重 (DEFAULT_MODEL)
│   │   └── tests/
│   │       ├── core_tests.rs           #   预处理、负电位钳位与破平局单元测试
│   │       └── c_parity.rs             #   250 例 Rust vs C 逐位一致性交叉测试
│   ├── snn-train/                      # 纯 Rust BPTT 训练、量化与 C/Rust 导出器
│   │   ├── src/lib.rs                  #   FloatSnn / Fast-Sigmoid / Adam / quantize_layer
│   │   └── src/main.rs                 #   读取 data/ MNIST IDX 数据并导出权重文件
│   ├── snn-gui/                        # eframe/egui 桌面鼠标绘写与串口控制前端
│   │   ├── src/lib.rs                  #   DrawingCanvas 画布逻辑与非阻塞 SerialWorker
│   │   └── src/main.rs                 #   三栏 GUI（手写区 / 8x8 预览与脉冲图 / 串口与显屏控制）
│   └── xtask/                          # 自动化工程脚手架 (fetch-data/train/build-fw/sim-fw/flash/test-uart/gui)
├── firmware-c51/                       # STC89C52RC 单片机固件（兼容 SDCC 与 Keil C51）
│   ├── snn_weights.h                   #   [自动导出] Flash (__code) 量化权重与阈值宏
│   ├── snn_infer.h / snn_infer.c       #   事件驱动 INT8/INT16 LIF SNN 推理引擎
│   ├── display.h / display.c           #   1ms 扫描驱动: 8x8 点阵 (74HC595) + 数码管 (74HC138) + K3 消抖
│   └── main.c                          #   串口中断环形缓冲、状态机解码与主循环调度
└── docs/superpowers/                   # 设计规格书与实现计划文档
    ├── specs/2026-11-28-stc51-snn-digit-recognizer-design.md
    └── plans/2026-11-28-stc51-snn-digit-recognizer.md
```

> **开箱即用**：仓库已预先提交训练并量化好的 [`crates/snn-core/src/trained_weights.rs`](crates/snn-core/src/trained_weights.rs) 与 [`firmware-c51/snn_weights.h`](firmware-c51/snn_weights.h)，克隆仓库后**无需先下载 MNIST 或重训**，即可直接编译固件、运行仿真、烧录单片机并启动 `snn-gui`。

---

## 核心设计与算法原理（供学习借鉴）

### 1. 为什么在 51 单片机上选择二值输入 SNN？
传统 8051 内核没有硬件浮点单元与单周期乘法累加器（MAC），在 8 KB Flash / 256 B XRAM 中直接运行多层 MLP 或 CNN 会面临算力与内存瓶颈。本项目采用 **64 → 32 → 10 两层 LIF 脉冲神经网络（`T = 8`，`β = 0.75`）**：
- **二值输入免乘法**：将 `28×28` 灰度图压缩并二值化为 `8×8` 位图（仅 `8` 字节传输），第一层只需按置位像素查表累加 `W1`（事件驱动稀疏计算），且由于输入图像在 `T = 8` 步内恒定，输入电流 `i1[0..32]` 在进入时间步循环前只需**预计算一次**。
- **乘法退化为移位减法**：膜电位泄漏系数选定 `β = 0.75`，在整数域精确等价于 `v - (v >> 2)`，无需任何浮点或通用乘法。
- **隐藏层二值脉冲累加**：每步仅有少数隐藏神经元发放（`32` 位打包在 `4` 字节 `hid_spikes[4]` 中），输出层仅对发放神经元的权重行做 `i16` 加法。

### 2. `28×28 → 8×8` 统一预处理（`snn-core`）
无论是训练 MNIST 样本、还是在 `snn-gui` 中鼠标手写，均共享 [`preprocess_28x28_to_8x8`](crates/snn-core/src/lib.rs#L48) 函数：
1. 以像素值 `> 60` 作为前景阈值，扫描并裁剪出紧凑包围盒 `[rmin..rmax, cmin..cmax]`；空白输入直接返回 `[0u8; 8]`（防止除零）。
2. 取 `side = max(h, w)` 做居中正方形填充，避免数字被拉伸变形。
3. 对每个目标像素执行 `4×4` 区域子采样求和，当 16 点采样和 `> 896`（等效均值 `> 56`）时，将该位置 `1`（每行 `MSB = 最左列 0x80`）。

### 3. 训练与防溢出安全量化（`snn-train`）
- **替代梯度 BPTT**：前向按 `T = 8` 步迭代 LIF 动力学（ReLU 负半轴截断 + 硬重置），使用 Fast-Sigmoid 替代梯度 `1 / (1 + 10·|v_pre - 1.0|)²` 与 `logits = out_spikes + 0.05 * v2_post` 计算交叉熵损失，经 Adam + L2 权重衰减训练 20 轮。
- **分层的安全定点量化**（[`quantize_layer`](crates/snn-train/src/lib.rs#L352)）：
  - 计算 `scale = min(127.0 / max_w, 8000.0 / max(V_TH, max_abs_b))`
  - 权重 `W1`、`W2` 量化为 `i8`（`[-127, 127]`）并存入 Flash（`__code`）。
  - 偏置 `B1`、`B2` 与阈值 `VTH1`、`VTH2` 量化为 `i16`，确保最坏情况下 `max|i1| ≤ 64 × 127 + 8000 = 16128`，远低于 `i16` 上限 `32767`，彻底杜绝 8051 上的整数累加溢出。
- **C 与 Rust 逐位一致关键细节**：每时间步结束前若膜电位 `v < 0`，强制钳位 `v = 0`，避免对负数执行右移 `v >> 2` 时因 C 编译器实现细节与 Rust 产生偏差。

### 4. UART 串口通信协议
| 帧类型 | 字节格式 | 单片机行为 | 回传响应 |
|---|---|---|---|
| **图像推理帧** (10 B) | `[0xAA, b0, b1, b2, b3, b4, b5, b6, b7, 0x55]` | 执行 `snn_predict`，刷新当前显示数字（`0..=9`） | 1 字节 ASCII `'0'..'9'` |
| **显示模式切换帧** (3 B) | `[0xAC, cmd, 0x55]`<br>`0x01`: 8×8 点阵 / `0x02`: 数码管 / `0x03`: 翻转 | 更新 `MODE_MATRIX` 或 `MODE_SEG`（原子复位扫描索引） | 1 字节 `'M'`（点阵）或 `'S'`（数码管） |

固件使用串口中断（`__interrupt(4)`）配合 `32 B` 环形缓冲区收数，即便在 `snn_predict` 推理期间也不会丢帧；状态机在尾部校验字节分支直接支持连续帧与包内碰撞字节（`0xAA`/`0xAC`/`0x55`）恢复。

---

## 硬件要求与普中 A2 开发板引脚映射

默认固件面向 **STC89C52RC + 普中 A2 开发板**（`12 MHz` 晶振 `Y2`，板载 CH340G USB 转串口）：

| 外设模块 | 引脚 / 芯片连接 | 工作方式与注意事项 |
|---|---|---|
| **串口通讯 (CH340G)** | `P3.0 (RXD)` / `P3.1 (TXD)` | 默认 `12 MHz` 晶振配 `TH1 = TL1 = 0xF3`、`SMOD = 1` → **`4800 bps`**（若板载为 `11.0592 MHz` 晶振，构建时加 `--11m0592` 即可切换为 `9600 bps` / 6T `19200 bps`）。**切勿复用 `P3.0/P3.1`（A2 上的 K2/K1）。** |
| **8×8 LED 点阵（默认屏）** | 列：`P0.7`（最左 `0x7F`）~ `P0.0`（最右 `0xFE`），低电平有效<br>行：`74HC595`（`SER=P3.4`, `RCLK=P3.5`, `SRCLK=P3.6`） | **务必确认开发板上的 `J24` 跳线帽短接到 `GND`**，否则 8×8 点阵不会点亮。待机显示 `-`，识别后显示 `0–9`。 |
| **8 位动态数码管** | 段选：`P0` 经 `74HC245`（高电平有效）<br>位选：`74HC138`（`LSA=P2.2`, `LSB=P2.3`, `LSC=P2.4`） | 显示格式为 `Sn-    X`（左侧显示 `Sn-`，最右侧 `pos=0` 显示识别数字 `X`，待机为 `-`）。切入数码管模式时 `74HC595` 自动清零熄灭点阵。 |
| **模式切换按键 `K3`** | `P3.2`（低电平有效） | Timer 0 中断内完成 ~20 ms 防抖，短按可在 **8×8 点阵** 与 **数码管** 之间无缝切换。 |

> **A2 开发板硬件特性提示**：根据普中 A2 原理图，`74HC245 (OE=GND)` 与 `74HC138 (G1=VCC, G2A=GND, G2B=GND)` 常驻使能且与点阵列驱动共用 `P0` 口，因此停留在 `8×8 点阵` 模式时，数码管其中一位会出现微弱伴随扫描闪烁（与普中官方点阵实验现象一致，属纯硬件连线特征；切换至 `数码管` 模式后点阵会完全熄灭）。

---

## 环境安装与依赖

1. **Rust 工具链**（已实测 `rustc 1.100.1`）：
   - **Windows**：推荐安装 `stable-x86_64-pc-windows-gnu` 工具链并配合 `MinGW-w64`（确保 `gcc` 在 `PATH` 中，用于编译本地与 `c_parity` C 测试），可完全免除体积庞大的 MSVC Build Tools。
   - **Linux / macOS**：标准稳定版 Rust 配合系统 `gcc` 即可（Linux 编译 `snn-gui` 需图形开发依赖，如 `libgtk-3-dev` / `libxkbcommon-dev` / OpenGL 相关开发包；串口可能需要 `libudev-dev` 与用户组权限 `dialout`）。
2. **SDCC（Small Device C Compiler）**（已实测 `SDCC 4.6.0`）：
   - 前往 [SDCC SourceForge](https://sdcc.sourceforge.net/) 或使用系统包管理器安装（Ubuntu/Debian: `sudo apt install sdcc`，macOS: `brew install sdcc`）。
   - 确保 `sdcc`、`packihx`、`s51`（或 `ucsim_51`）均已加入系统 `PATH`。
3. **烧录工具（二选一）**：
   - 命令行自动化：`pip install stcgal`
   - Windows 图形化（最稳定）：官方 **STC-ISP** 软件（无需额外命令行依赖）

Windows 自定义路径安装示例（若将 Rust 与 SDCC 放在 `F:\`）：
```powershell
$env:RUSTUP_HOME = "F:\Rust\rustup"
$env:CARGO_HOME = "F:\Rust\cargo"
$env:Path = "F:\Rust\cargo\bin;F:\SDCC\bin;F:\mingw64\bin;$env:Path"
```

---

## 快速上手（Clone 即用）

以下命令均在仓库根目录 `SNNon51/` 下执行（以 Windows PowerShell 为例，Linux/macOS 将 `COM3` 替换为 `/dev/ttyUSB0` 等设备路径）：

### 第一步：构建 STC89C52RC 固件与仿真验证（无需先训练，也无需接板）
```powershell
# 1. 编译 12 MHz 晶振版固件（默认 4800 bps，输出到 firmware-c51/build/main.hex）
cargo xtask build-fw

# （如果您的开发板焊接的是 11.0592 MHz 晶振，请改用：）
# cargo xtask build-fw --11m0592

# 2. 调用 s51 8051 虚拟机进行端到端串口与推理仿真（预期输出 "M052S"）
cargo xtask sim-fw

# 3. （可选）运行全工作区测试（包含 250 例 C/Rust 逐位一致性对比）与 Clippy 检查
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
```

### 第二步：烧录到 STC89C52RC 单片机
**方式 A：命令行 `stcgal` 一键烧录**
```powershell
# 标准 12T 模式
cargo xtask flash COM3

# 若开启 6T 双倍速模式（--11m0592 下串口速率翻倍为 19200 bps，12 MHz 下为 9600 bps）
# 注意：本固件串口波特率分频按 12T 计算，若勾选 6T 双倍速请将上位机波特率同步 x2
cargo xtask flash COM3 --6t
```
> 当终端提示冷启动握手时，关闭再打开开发板电源开关即可完成烧录。

**方式 B：官方 STC-ISP 图形化烧录（Windows 推荐兜底）**
1. 打开 STC-ISP，单片机型号选择 **`STC89C52RC`**，选中对应的 CH340 串口。
2. 点击 **打开程序文件**，选择 [`firmware-c51/build/main.hex`](firmware-c51/build/main.hex)。
3. 在硬件选项中确认 **勾选“允许使用内部扩展 RAM (XRAM)”**（极重要！否则片内 256 B `__xdata` 无法正常读写），其余保持默认（`12T` 模式）。
4. 点击 **下载/编程** 并对开发板冷启动（断电再上电）。

### 第三步：启动桌面鼠标手写识别前端 & 联调
```powershell
# 1. （可选）先用 CLI 验证串口与 10 个样板数字的端到端一致性
cargo xtask test-uart COM3

# 2. 启动 Rust 桌面 GUI（也可以运行一次 cargo build --release -p snn-gui 后直接双击 target/release/snn-gui.exe）
cargo xtask gui
```

### `snn-gui` 界面操作指南
- **左栏（手写绘制区）**：在黑色 `280×280` 画布内按住**鼠标左键绘制 0–9**、**右键擦除**；可调笔刷粗细、一键 `Clear`、勾选松笔自动发送或手动点击 `Recognize & Send to MCU`；底部提供 **`0–9` 快捷预设手写按钮**用于快速验证。
- **中栏（`8×8` 预览与本地 SNN）**：实时显示经 `snn-core` 居中压缩后的 `8×8` 二值点阵图、即将发往单片机的 10 字节十六进制帧 `AA ... 55`、本地预测数字及输出层 10 类别（`0–9`）在 `T = 8` 步内的脉冲计数柱状图。
- **右栏（串口与板载显屏控制）**：选择 `COM` 口与波特率（默认 **`4800`** 对应 12 MHz 开发板，也支持 `9600` / `19200`）后点击 `Connect`；发送后实时显示单片机回传数字、往返耗时（ms）以及 `Parity: MATCH` 核验徽章；点击 **`8×8 点阵`** / **`数码管`** 可远程切换开发板显示屏幕，底部实时滚动收发报文日志。

---

## 从零下载 MNIST 并重新训练（可选）

如果您想自己重新训练权重、调整隐藏层/阈值或适配其他手写数据集：
```powershell
# 1. 下载并解压 MNIST 4 个 ubyte 文件到 data/（Windows 下自动调用 curl.exe）
#    若网络镜像访问受限，也可自行将 4 个 *-ubyte 文件放入根目录 data/ 下
cargo xtask fetch-data

# 2. 运行纯 Rust BPTT 训练、INT8/INT16 量化并重新覆盖生成 snn_weights.h 与 trained_weights.rs
cargo xtask train

# 3. 重新编译固件并验证仿真
cargo xtask build-fw
cargo xtask sim-fw
```

### 导出给 Keil C51 使用
如果您更习惯使用 Keil uVision 编辑和编译固件：
```powershell
cargo xtask train --keil
```
生成的 `firmware-c51/snn_weights.h` 会自动将 `__code` 替换为 Keil 标准的 `code` 关键字并内置基础类型 `typedef`。注意：`firmware-c51/` 默认按 SDCC 规范编写（包含 `<8052.h>`、`P3_4` 等位定义、`__code` / `__xdata` / `__interrupt` 及内联汇编 `__asm nop __endasm`），若完整移植到 Keil uVision 编译，请将头文件改为 `<reg52.h>` + `sbit` 引脚定义，并将存储与中断修饰符、`nop_delay()` 替换为 Keil 语法（`code` / `xdata` / `interrupt` / `_nop_()`），同时在工程 Target 设置中开启片内 XRAM 支持。

---

## `cargo xtask` 命令速查表

| 命令 | 说明 |
|---|---|
| `cargo xtask fetch-data` | 下载并解压 MNIST 训练集/测试集到 `data/` |
| `cargo xtask train [--keil]` | 纯 Rust 训练 20 轮、量化并导出 C/Rust 双端权重 |
| `cargo xtask build-fw [--11m0592] [--keil]` | 调用 SDCC 编译固件、打包 `.hex` 并检查 8KB ROM / 256B XRAM / 256B IRAM 上限 |
| `cargo xtask sim-fw` | 使用 `s51`（uCsim）模拟 12 MHz STC89C52RC 运行 `main.ihx` 并检验 UART 输出 |
| `cargo xtask flash <port> [--6t]` | 通过 `stcgal` 烧录 `firmware-c51/build/main.hex` |
| `cargo xtask test-uart <port> [baud]` | 向实机发送 10 组样本并校验 MCU 与 `snn-core` 逐位一致及模式切换 |
| `cargo xtask gui` | 以 Release 模式编译并启动 `snn-gui` |

---

## 常见问题排错（FAQ）

1. **串口无响应、超时或返回乱码**
   - 核对开发板实际晶振频率：**12 MHz**（绝大多数普中 A2 板默认值）请使用默认固件并选择 **`4800 bps`**；**11.0592 MHz** 晶振请使用 `cargo xtask build-fw --11m0592` 编译并在上位机选择 **`9600 bps`**。
   - 检查是否有 STC-ISP 等其他串口调试助手占用了同一个 `COM` 口。
2. **单片机无论收到什么数字都固定输出同一个数 / 准确率异常低下**
   - 检查烧录选项中是否禁用了 STC89C52RC **内部扩展 RAM（XRAM）**。若 XRAM 被关闭，固件中 158 字节 `__xdata` 数组读写均无效，会导致推理失常。
3. **串口显示已成功推理，但 8×8 LED 点阵完全不亮**
   - 检查开发板上 **J24** 跳线帽是否正确短接到 **`GND`** 侧。
   - 尝试按下独立按键 **K3（P3.2）** 或在 GUI 中切换为 **`数码管`**，确认当前是否处于数码管显示模式。
4. **`stcgal` 握手失败**
   - Windows 上部分 CH340 驱动或冷启动时机对 `stcgal` 较敏感，可直接改用官方 **STC-ISP** 手动加载 [`firmware-c51/build/main.hex`](firmware-c51/build/main.hex) 烧录。
5. **运行 `cargo test` 时 `c_parity` 报找不到 `gcc`**
   - `crates/snn-core/tests/c_parity.rs` 会直接调用 `gcc` 将 `firmware-c51/snn_infer.c` 编译成宿主验证程序；请确认 MinGW-w64 或系统 `gcc` 已在 `PATH` 中。

---

## 开源协议

本项目基于 [MIT License](LICENSE) 开源，欢迎大家自由学习、移植到更多 8 位单片机平台或作为嵌入式神经网络教学参考！
