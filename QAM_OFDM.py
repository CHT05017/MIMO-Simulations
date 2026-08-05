"""
0721 QAM-OFDM

1. 随机信号：产生随机二进制比特
2. A方式QAM调制
3. 调制到相互正交的子载波上，映射到OFDM子载波
4. IFFT：因为子载波映射完成后，数据仍然位于频域。发射机需要通过IFFT将频域子载波转换成时域OFDM波形
5. 加入保护间隔 GI
6. AWGN / 瑞利信道
7. 去除保护间隔
8. FFT：接收端FFT的目的是将接收到的时域OFDM波形重新变换回频域，从而恢复每个子载波上的QAM信号
10. 提取有效子载波
11. 频域均衡
12. QAM 解调
13. BER

"""

import numpy as np


def Add_GuardInterval(Ng, Nfft, NgType, data):
    """
    Args:
    - Ng: 保护间隔长度
    - Nfft: OFDM中FFT大小
    - NgType: "CP" or "ZP"
    - data: 待运算数据

    Returns:
    - got: 加入保护间隔后的数据
    """

    if NgType == "CP":
        data = np.concatenate(
            (
               data[Nfft-Ng:Nfft],
               data[0:Nfft] 
            )
        )
    elif NgType == "ZP":
        data = np.concatenate(
            (
                np.zeros(Ng),
                data[0:Nfft]
            )
        )

    return data


def Remove_GuardInterval(Ng, L_total, NgType, data):
    """
    Args:
    - Ng: 保护间隔长度
    - L_total: 输入符号总长度
    - NgType: 保护类型
    - data: 待处理数据

    Returns:
    - 处理后数据    
    """

    assert Ng != 0

    if NgType == "CP":
        data = data[Ng:L_total]

    elif NgType == "ZP": # Overlap-Add
        data = (
            data[0:L_total-Ng] + np.concatenate(
                (
                    data[L_total-Ng:L_total],
                    np.zeros(L_total-2*Ng)
                )
            )
        )
    else:
        raise NotImplementedError
    
    return data

import math
from scipy.special import erfc
def Q(x):
    x = np.asarray(x)
    y = erfc(x / np.sqrt(2)) / 2
    return y

def BER(EbN0dB, M, channel):
    """
    Args:
    - EbN0dB: 每比特信噪比 dB
    - M: QAM调制阶数
    - channel: AWGN / Rayleigh
    
    """

    N = len(EbN0dB)
    sqM = np.sqrt(M)

    a = 2 * (1 - 1 / sqM) / np.log2(sqM)
    b = 6 * np.log2(sqM) / (M - 1)   

    if channel.lower() == "awgn":
        ber = a * Q(
            np.sqrt(b * np.power(10.0, EbN0dB / 10))
        )
    elif channel.lower() == "rayleigh":
        rn = b * np.power(10.0, EbN0dB / 10) / 2
        ber = 0.5 * a * (
            1 - np.sqrt(rn / (rn + 1))
        )

    return ber

def plot_BER(Nbps, simulated_EbN0=None, simulated_BER=None):
    EbN0dB = np.arange(0, 31)
    M = 2 ** Nbps

    BER_AWGN = BER(EbN0dB, M, channel="AWGN")
    BER_RAYLEIGH = BER(EbN0dB, M, channel="Rayleigh")

    import matplotlib.pyplot as plt
    plt.figure()

    plt.semilogy(EbN0dB, BER_AWGN, marker="o", label="AWGN")
    plt.semilogy(EbN0dB, BER_RAYLEIGH, marker="o", label="Rayleigh")

    if simulated_EbN0 is not None and simulated_BER is not None:
        plt.semilogy(
            simulated_EbN0,
            simulated_BER,
            marker="o",
            label="OFDM simulation"
        )

    plt.grid()
    plt.xlabel("Eb / N0 (dB)")
    plt.ylabel("BER")

    plt.legend()
    plt.axis([0, 30, 1e-5, 1])
    plt.savefig(f"./figures/QAM_OFDM_BER.jpg", dpi=600)
    plt.show()

def _gray_to_binary(gray):
    gray = np.asarray(gray, dtype=np.int64)
    binary = gray.copy()
    shift = gray.copy()

    while np.any(shift):
        shift = shift >> 1
        binary = binary ^ shift

    return binary

def _binary_to_gray(binary):
    binary = np.asarray(binary, dtype=np.int64)
    return binary ^ (binary >> 1)

def qammod_gray(X, M):
    """
    QAM调制

    Args
    - X: 待调制的整数符号（0到M-1），可以是标量或数组
    - M：调制阶数

    Return:
    - 复数星座点 I+jQ
    """
    X = np.asarray(X, dtype=np.int64)

    sqM = int(np.sqrt(M))
    axis_bits = int(np.log2(sqM))
    mask = sqM - 1

    i_gray = X >> axis_bits
    q_gray = X & mask

    i_binary = _gray_to_binary(i_gray)
    q_binary = _gray_to_binary(q_gray)

    i_level = 2 * i_binary - (sqM - 1)
    q_level = 2 * q_binary - (sqM - 1)

    return i_level + 1j * q_level

def qamdemod_gray(Xmod, M):
    """
    QAM 解调

    Args:
    - Xmod: 接收到的复数信号（可含有噪声）
    - M：调制阶数（与调制端一致）

    Returns:
    - 解调后的整数符号（0到M-1）
    """
    Xmod = np.asarray(Xmod)

    sqM = int(np.sqrt(M))
    axis_bits = int(np.log2(sqM))

    i_binary = np.rint(
        (Xmod.real + sqM - 1) / 2
    ).astype(np.int64)

    q_binary = np.rint(
        (Xmod.imag + sqM - 1) / 2
    ).astype(np.int64)

    i_binary = np.clip(i_binary, 0, sqM - 1)
    q_binary = np.clip(q_binary, 0, sqM - 1)

    i_gray = _binary_to_gray(i_binary)
    q_gray = _binary_to_gray(q_binary)

    return (i_gray << axis_bits) | q_gray


from typing import Literal
def OFDM(
        NgType:Literal["CP", "ZP"]="CP",
        channel:Literal["Rayleigh", "AWGN"]="AWGN",
):
    NgType = NgType.upper()
    if NgType not in {"CP", "ZP"}:
        raise ValueError

    channel = channel.lower()
    if channel not in {"awgn", "rayleigh"}:
        raise ValueError
    
    # 信道抽头
    # 信号通过5条不同路径到达接收机
    # 每条路径具有一个延迟Delay,一个复数衰落系数，一个平均功率Power
    PowerdB = np.array([
        0, -8, -17, -21, -25
    ])
    Delay = np.array([
        0, 3, 5, 6, 8
    ])
    Power = np.power(10.0, PowerdB / 10) # 线性尺度下功率特性
    N = len(Power) # 信道抽头数
    L_channel = Delay[-1] + 1 # 根据最大路径延迟确定离散信道冲激响应需要的数组长度

    Nbps = 4
    M = 2 ** Nbps # 16QAM

    signal_power = 0

    Nfft = 64
    Ng = Nfft // 4
    N_total = Nfft + Ng 

    Nvc = Nfft // 4 # 空闲子载波数
    Nused = Nfft - Nvc # 实际承载的子载波数

    EbN0 = np.arange(0, 21, 5)
    N_iter = int(1e5) # 对于每一个EbN0的迭代次数

    Nframe = 3 # 每次迭代发送3个OFDM符号

    # QAM 归一化数组
    # 保存不同调制方式的星座功率归一化因子
    # Nbps=1 <-> M=2**Nbps=2, 因子=1
    # Nbps=2 <-> M=4，因子=\sqrt{2}
    # Nbps=3 <-> M=8，因子=0
    # Nbps=4 <-> M=16，因子=\sqrt{1^2+3^2}=\sqrt{10}
    norms = np.array([
        1, 
        np.sqrt(2),
        0,
        np.sqrt(10)
    ])

    simulated_EbN0 = []
    simulated_BER = []

    from tqdm import tqdm

    for i in range(len(EbN0) + 1): # 取当前仿真的SNR点
        randn_state = np.random.RandomState(seed=0) # 用于产生随机高斯变量
        rand_state = np.random.RandomState(seed=0) # 用于产生随机QAM符号

        Neb = 0
        Ntb = 0

        for m in tqdm(range(N_iter), desc=f"SNR={EbN0[i-1]}"): # 对于当前 SNR点，最多进行 N_iter次随机发送

            # 生成随机QAM符号
            # 生成范围为 [0, M-1]
            # X = [12, 15, 5, 0, 3, ...]
            # 12 = 1100, 15 = 1111, ...
            # 一次迭代生成的总 OFDM 符号数为 Nused * Nframe
            # 一次迭代生成的总比特数为 Nused * Nframe * log_2(M)
            X = rand_state.randint(
                low=0,
                high=M,
                size=Nused * Nframe
            )

            Xmod = qammod_gray(X, M) / norms[Nbps - 1] # 调制后功率归一化

            if NgType != "ZP":
                x_GI = np.zeros(
                    Nframe * N_total,
                    dtype=complex
                )
            else:
                x_GI = np.zeros(
                    Nframe * N_total + Ng,
                    dtype=complex
                )

            kk1_start = 0 # 当前OFDM符号所使用的前半部分数据的起点
            kk2_start = Nused // 2 # 当前OFDM符号所使用的后半部分数据的起点
            
            kk3_start = 0 # 一个 Nfft 长度的切片起点
            kk4_start = 0 # 一个加上GI的OFDM符号起点

            # 逐个构造 OFDM 符号
            for k in range(Nframe):

                # 每个OFDM符号中前24个QAM数据
                kk1 = slice(
                    kk1_start,
                    kk1_start + Nused // 2
                )
                # 每个OFDM符号中后24个QAM数据
                kk2 = slice(
                    kk2_start,
                    kk2_start + Nused // 2
                )

                kk4 = slice(
                    kk4_start,
                    kk4_start + N_total
                )

                # 映射到 OFDM子载波
                if Nvc != 0: # 当存在空闲子载波时

                    # 将不同部分拼接成一个长度为64的频域OFDM向量
                    # 总长度 = Nfft = 64
                    X_shift = np.concatenate((
                        np.array([0]), # 放置一个0，作为DC子载波
                        Xmod[kk2], # 放入当前OFDM符号的后24个QAM数据
                        np.zeros(Nvc - 1), # 放入15个空闲子载波
                        Xmod[kk1] # 放入当前OFDM符号的前24个QAM数据
                    ))
                else:
                    X_shift = np.concatenate((
                        Xmod[kk2],
                        Xmod[kk1]
                    ))

                x = np.fft.ifft(X_shift)
                x_GI[kk4] = Add_GuardInterval(
                    Ng=Ng,
                    Nfft=Nfft,
                    NgType=NgType,
                    data=x
                )

                
                kk1_start += Nused # 当前每个OFDM符号使用 Nused 个QAM数据，因此起点向后移动
                kk2_start += Nused
                kk4_start += N_total # 写入位置向后移动一个完整OFDM符号长度

            if channel == "awgn":
                y = x_GI
            else:
                # 多径衰落信道
                channels = (randn_state.randn(len(PowerdB)) + \
                            1j * randn_state.randn(len(PowerdB))) * np.sqrt(Power / 2)
                
                h = np.zeros(Delay[-1]+1, dtype=complex)
                h[Delay] = channels
                y = np.convolve(x_GI, h)

            # 第0轮只测量信号功率
            if i == 0:
                y1 = y[0:Nframe * N_total]
                signal_power = signal_power + np.vdot(y1, y1).real
                continue

            SNR = (
                EbN0[i-1] + 10 * np.log10(Nbps * (Nused / Nfft))
            )

            noise_magnititude = np.sqrt(
                np.power(10.0, -SNR / 10) * signal_power / 2
            )

            # 添加复高斯白噪声
            y_GI = y + noise_magnititude * (
                randn_state.randn(len(y)) +
                1j * randn_state.randn(len(y))
            )

        
            kk1_start = Ng if NgType == "ZP" else 0
            kk2_start = 0
            kk3_start = 0 # 指向接收QAM的当前写入位置

            kk4_start = Nused // 2 + Nvc # 记录携带的QAM
            kk5_start = 1 if Nvc != 0 else 0 # 记录携带的QAM

            Xmod_r = np.zeros(
                Nused * Nframe,
                dtype=complex
            )

            if channel == "rayleigh": # 只有多径信道模式下才需要频域均衡

                # 先给信道冲激响应补零到Nfft，然后Nfft点FFT
                H = np.fft.fft(
                    np.concatenate(
                        (
                            h, np.zeros(Nfft - (Delay[-1]+1))
                        )
                    )
                )

                H_shift = np.concatenate(
                    (
                        H[kk4_start:kk4_start + Nused // 2],
                        H[kk5_start:kk5_start + Nused // 2]
                    )
                )
            
            # 逐个接收OFDM符号
            for k in range(Nframe):
                # kk1 用于接收完整的、带保护间隔的OFDM符号
                kk1 = slice(
                    kk1_start, 
                    kk1_start + N_total
                )

                # kk3记录每个OFDM符号恢复的Nused QAM数据
                kk3 = slice(
                    kk3_start,
                    kk3_start + Nused
                )

                received_symbol = Remove_GuardInterval(
                    Ng=Ng,
                    L_total=N_total,
                    NgType=NgType,
                    data=y_GI[kk1]
                )

                Y = np.fft.fft(received_symbol)

                Y_shift = np.concatenate((
                    Y[kk4_start:kk4_start + Nused//2],
                    Y[kk5_start:kk5_start + Nused//2]
                ))

                if channel == "awgn":
                    Xmod_r[kk3] = Y_shift # 没有多径信道时不用均衡，直接FFT结果
                else:
                    Xmod_r[kk3] = Y_shift / H_shift # 有多径时要均衡一下

                kk1_start += N_total
                kk3_start += Nused

            X_r = qamdemod_gray(
                Xmod=Xmod_r * norms[Nbps - 1],
                M=M
            )

            xor = np.bitwise_xor(X_r, X)
            bit_positions = np.arange(Nbps)

            wrong_bits = (xor[:, None] >> bit_positions) & 1
            Neb = Neb + np.sum(wrong_bits)

            Ntb = Ntb + Nused * Nframe * Nbps

            Target_neb = 100 if channel == "awgn" else 500
            if Neb > Target_neb:
                break

        if i == 0:
            signal_power = signal_power / N_total / Nframe / N_iter
        else:
            Ber = Neb / Ntb
            simulated_EbN0.append(EbN0[i - 1])
            simulated_BER.append(Ber)

            if Ber < 1e-6:
                break

    plot_BER(Nbps, simulated_EbN0, simulated_BER)

    return np.asarray(simulated_EbN0), np.asarray(simulated_BER)


if __name__ == "__main__":
    OFDM()

# python QAM_OFDM.py


    




    


