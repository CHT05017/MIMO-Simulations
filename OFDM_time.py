"""
0722 时域OFDM

"""

from PSK_QAM import mapper
from QAM_OFDM import _gray_to_binary

import numpy as np
import matplotlib.pyplot as plt

def generate_ofdm_xIxQ(X, NL):
    """
    将每个子载波进行 NL 点IFFT

    Args:
    - X: 频域子载波符号
    - NL: IFFT 长度（目的是过采样）

    Returns:
    - xI: 每个子载波时域信号的同相分量
    - xQ: 每个子载波时域信号的正交分量    
    """

    X = np.asarray(X, dtype=complex)
    N = len(X) # 子载波数量

    xI = np.zeros((N, NL))
    xQ = np.zeros((N, NL))

    for i in range(N): # 遍历每个子载波
        frequency_symbols = np.zeros(NL, dtype=complex) # 创建频域数组

        if i < N // 2:

            # IFFT 的输入需要 [DC, 正频率，负频率]
            frequency_idx = i # 频域映射-前半部分放正频
        else:
            frequency_idx = NL - N - i # 频率映射-后半部分放负频率

        frequency_symbols[frequency_idx] = X[i] # 放入子载波

        x = np.fft.ifft(frequency_symbols, n=NL) # IFFT，得到时域信号

        # 分离 I/Q
        xI[i, :] = np.real(x)
        xQ[i, :] = np.imag(x)

    return xI, xQ


if __name__ == "__main__":
    N = 8 # 子载波数量
    L = 16 # 过采样倍数
    bit = 2 # QPSK
    M = 2 ** bit # QPSK

    NL = N * L # IFFT长度
    T = 1 / NL # 采样周期

    X = mapper(mod="QPSK", N=N) # 生成频域符号-N个QPSK
    #print(X)

    X[0] = 0.0 + 1j * 0.0 # 去掉DC，第0个子载波不用

    xI, xQ = generate_ofdm_xIxQ(X, NL)

    # 子载波叠加
    sum_xI = np.sum(xI, axis=0)
    sum_xQ = np.sum(xQ, axis=0)

    envelope = np.abs(sum_xI + 1j * sum_xQ) # 包络

    fig, axes = plt.subplots(3, 1)
    time = np.arange(NL) * T

    for carrier in range(N):
        axes[0].plot(time, xI[carrier], label="I", alpha=0.9)

    axes[0].plot(time, sum_xI, label="sum_I")
    axes[0].set_xlabel("time")
    axes[0].set_ylabel(r"$x_I(t)")
    axes[0].grid()

    for carrier in range(N):
        axes[1].plot(time, xQ[carrier], label="Q", alpha=0.9)

    axes[1].plot(time, sum_xQ, label="sum_Q")
    axes[1].set_xlabel("time")
    axes[1].set_ylabel(r"$x_Q(t)")
    axes[1].grid()

    axes[2].plot(time, envelope, label=r"|x(t)|")
    axes[2].set_xlabel("time")
    axes[2].set_ylabel(r"|x(t)|")
    axes[2].grid()

    fig.tight_layout()
    plt.savefig(f"./figures/OFDM_TimeDomainWave.jpg", dpi=600)
    plt.show() 



# python OFDM_time.py






