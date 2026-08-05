"""
0722 瑞利衰落信道下，分集接收MRC方法的BER性能

接收天线越多，MRC分集增益越明显，BER越低
"""
import numpy as np
import matplotlib.pyplot as plt

from PSK_QAM import mapper
from typing import Literal

def modulator(bit_sequence, mod:Literal["BPSK", "QPSK", "8PSK", "16QAM"]):
    """
    BPSK, QPSK, 8PSK, 16QAM映射
    Args:
    - bit_sequence: 输入比特序列
    - mod: 调制模式

    Returns:
    - modulated: 调制后的符号
    - table: 星座符号表
    - M: 调制阶数    
    """
    bits = np.asarray(bit_sequence, dtype=np.int64).ravel() # ravel()多维数组展开成一维
    N_bits = len(bit_sequence)

    bits_per_symbol = {
        "BPSK": 1,
        "QPSK": 2,
        "8PSK": 3,
        "16QAM": 4
    }
    mode = mod

    b = bits_per_symbol[mode]
    M = 2 ** b

    if mode == "BPSK":
        table = np.array([-1, 1], dtype=complex)
    elif mode == "QPSK":
        phases = np.array(np.pi / 4 * np.array([-3, 3, -1, 1]))
        table = np.exp(1j * phases)
    elif mode == "8PSK":
        phase_indices = np.array([
            0, 1, 3, 2,
            6, 7, 5, 4
        ])
        table = np.exp(1j * np.pi / 4 * phase_indices)
    elif mode == "16QAM":
        pam = np.array([-3, -1, 3, 1])
        table = (pam[:, None] + 1j * pam[None, :]).ravel() / np.sqrt(10)

    bit_groups = bits.reshape(-1, b) # 每b个连续比特组成一个符号

    binary_weights = 2 ** np.arange(b-1, -1, -1)
    symbol_indices = bit_groups @ binary_weights

    modulated = table[symbol_indices]
    return modulated, table, M

def _to_bits(symbol_indices, bits_per_symbol):
    """
    将星座索引转换成 bits 形式

    Args:
    - symbol_indices: 星座符号索引
    - bits_per_symbol: 每符号比特数

    Returns:
    - 将符号转换后的二进制形式    
    """

    symbol_indices = np.asarray(
        symbol_indices,
        dtype=np.int64
    )

    shifts = np.arange(bits_per_symbol-1, -1, -1)

    shifted = (
        (symbol_indices[:, None] >> shifts) & 1
    )

    # 输入
    # [
    # [0],
    # [1],
    # [2],
    # [3]
    # ]   
    # 输出 
    # [
    # [0,0],
    # [0,1],
    # [1,0],
    # [1,1]
    # ]
    return shifted

if __name__ == "__main__":
    L_frame = 130 # 每帧符号数量. 
    bits = {
        "BPSK": 1,
        "QPSK": 2,
        "8PSK": 3,
        "16QAM": 4,
        "64QAM": 6
    }

    # Monte Carlo 次数
    # 总共模拟 N_packet 个数据包
    N_packet = 5000

    mode = "8PSK"

    SNR_dB = np.arange(0, 21, 2)
    norm = np.sqrt(0.5)

    antennas = [
        (1, 1, "SISO"),
        (1, 2, "MRC-T1R2"),
        (1, 4, "MRC-T1R4"),
        (1, 8, "MRC-T1R8")
    ]

    # 模拟3种系统
    # SISO
    # MRC 2天线接收
    # MRC 4天线接收
    BER = np.zeros((len(antennas), len(SNR_dB)))

    plt.figure()
    from tqdm import tqdm
    for antenna_idx, antenna in enumerate(antennas):
        NT, NR, condition = antenna
        s_NT = np.sqrt(NT) # 发射功率归一化

        for SNR_idx, SNR in tqdm(enumerate(SNR_dB), desc=f"{condition}", total=len(SNR_dB)):
            SNR_Linear = 10 ** (SNR / 10)
            noise_sigma = np.sqrt(1 / (2 * SNR_Linear)) # 噪声标准差

            # 记录每个packet产生多少bit错误
            neb_packet = np.zeros(N_packet, dtype=np.int64)

            for packet_idx in range(N_packet):

                # 每次生成一个数据包
                package = np.random.randint(
                    0, 2, size=(L_frame * bits[mode], NT) # (2, 1)
                )

                #print(package.T) # (1, 2)
                #exit()

                modulated, table, M = modulator(bit_sequence=package.T, mod=mode)
                #print(modulated.shape) # (L_frame, )
                #exit()
                X = modulated.reshape(L_frame) # 转变成发送序列

                # SIMO-MRC 接收分集的瑞利信道定义
                # 第0维 L_frame: 表示一帧里的每个符号时刻
                # 第1维 NR: 表示接收天线数量
                # MIMO容量代码的H描述空间，这里描述了时间（SIMO在时间上的堆叠）
                H = norm * (np.random.randn(L_frame, NR) + 1j * np.random.randn(L_frame, NR))
                H = H.reshape(L_frame, NR)

                # MRC接收，每个符号一个合并增益
                H_abs = np.sum(np.abs(H) ** 2, axis=1)

                R = np.zeros((L_frame, NR), dtype=complex) # 接收矩阵
                Z = np.zeros(L_frame, dtype=complex) # MRC 输出

                for receiver_idx in range(NR):
                    noise = noise_sigma * (np.random.randn(L_frame) + 1j * np.random.randn(L_frame))

                    R[:, receiver_idx] = (H[:, receiver_idx] * X) / s_NT + noise


                    # MRC 合并
                    # z = \sum_i h_i^* r_i
                    Z += (R[:, receiver_idx] * np.conj(H[:, receiver_idx]))
                

                # 构造检测距离
                # 保存每个接受符号到每个星座点的距离. 最小的就是判决结果
                distance = np.zeros((L_frame, M))
                for symbol_idx in range(M):

                    # 用最大似然估计度量距离
                    distance[:, symbol_idx] = np.abs(Z - table[symbol_idx]) ** 2 + (H_abs - 1) * np.abs(table[symbol_idx]) ** 2 

                detected_index = np.argmin(distance, axis=1)
                X_received = table[detected_index]

                detected_bits = _to_bits(
                    symbol_indices=detected_index,
                    bits_per_symbol=int(np.log2(M))
                ).ravel() # ravel() 将高维数组展平

                package = package.ravel()

                neb_packet[packet_idx] = (
                    np.count_nonzero(package != detected_bits)
                )

            total_bits = L_frame * bits[mode] * N_packet

            BER[antenna_idx, SNR_idx] = np.sum(neb_packet) / total_bits

        plt.semilogy(SNR_dB, BER[antenna_idx], label=f"{condition}", marker="o")

    plt.xlabel("SNR [dB]")
    plt.ylabel("BER")
    plt.legend()
    plt.grid()
    plt.savefig(f"./figures/MRC_BER.jpg")
    plt.show()

# python Diversity_Reciev_MRC.py
                







