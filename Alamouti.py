"""
0723- 发射分集-Alamouti时空编码(专门用于两根发射天线)

假设信道服从独立的瑞利衰落，并且假设接收机能够完美地估计信道。
在相同的分集阶数下，MRC的性能优于 Alamouti 编码。因为MRC在接收端提供功率合并增益，而Alamouti编码中每根发射天线等分总功率
"""

import numpy as np
import matplotlib.pyplot as plt
from Diversity_Reciev_MRC import modulator, _to_bits

_BITS = {
        "BPSK": 1,
        "QPSK": 2,
        "8PSK": 3,
        "16QAM": 4,
        "64QAM": 6
    }

if __name__ == "__main__":
    N_frame = 130 # 帧数，每帧发送130个符号
    N_Packets = 10000 # Monte Carlo 次数，共发送5000组数据

    NT = 2 
    NR = 1 
    mode = "QPSK"

    SNR_dB = np.arange(0, 31, 2)
    norm_NT = np.sqrt(NT)
    norm_H = np.sqrt(0.5)

    BER = np.zeros(len(SNR_dB))
    from tqdm import tqdm
    for SNR_idx in range(len(SNR_dB)):
        SNR = SNR_dB[SNR_idx]
        SNR_linear = 10 ** (SNR / 10)
        noise_sigma = np.sqrt(1 / (2 * SNR_linear))

        noeb_packet = np.zeros(N_Packets)

        for packet_idx in tqdm(range(N_Packets), desc=f"SNR-{SNR_dB[SNR_idx]}"):

            # size 的理解
            # 第一维为什么是 N_frame * b：
            # 因为 modulator 输入的是一维 bit 序列，每一帧传递一个符号，每个符号有bit个比特
            # 第二维为什么是 NT:
            # 因为有多少根发射天线，就要多少组独立bit流
            packet = np.random.randint(
                low=0,
                high=2,
                size=(N_frame * _BITS[mode], NT)
            ) # (130*2, 2)

            packet = packet.T # (2, 130*2)

            tmp = []
            # 每根天线独立调制
            for antenna_idx in range(NT):
                modulated, table, M = modulator(
                    bit_sequence=packet[antenna_idx, :],
                    mod=mode
                )
                tmp.append(modulated)
            tmp = np.vstack(tmp) # (2, 130)

            X = tmp.T # (130, 2)

            # 第一时隙发送矩阵/第一组发送信号
            X1 = X

            # 第二时隙发送信号
            X2 = np.column_stack(
                (-np.conj(X[:,1]), np.conj(X[:,0]))
            )

            # H[t, f, r]
            # 第 t 根发射天线到第 r 根接收天线在第 f 个符号块上的信道系数
            H = norm_H * (np.random.randn(NT, N_frame, NR) + 1j * np.random.randn(NT, N_frame, NR))

            # 第一个/第二个时隙中，每根接收天线上的噪声
            noise1 = noise_sigma * (np.random.randn(N_frame, NR) + 1j * np.random.randn(N_frame, NR))
            noise2 = noise_sigma * (np.random.randn(N_frame, NR) + 1j * np.random.randn(N_frame, NR))


            # einsum 实现MIMO接收模型
            # 对发射天线维度求和
            R1 = np.einsum("tfr, ft->fr", H, X1) / norm_NT + noise1
            R2 = np.einsum("tfr, ft->fr", H, X2) / norm_NT + noise2

            # 计算每个Alamouti符号块的总信道功率
            # 同时对发射天线和接收天线求和
            H_abs = np.sum(np.abs(H) ** 2, axis=(0, 2)) # (N_frame, )

            Z1 = np.sum(
                R1 * np.conj(H[0, :, :])
                + np.conj(R2) * H[1, :, :],
                axis=1
            )            

            Z2 = np.sum(
                R1 * np.conj(H[1, :, :])
                - np.conj(R2) * H[0, :, :],
                axis=1
            )

            Z1 = norm_NT * Z1
            Z2 = norm_NT * Z2

            distance1 = np.zeros((N_frame, M))
            distance2 = np.zeros((N_frame, M))

            for symbol_idx in range(M):
                distance1[:, symbol_idx] = np.abs(Z1 - table[symbol_idx]) ** 2 + (H_abs - 1) * np.abs(table[symbol_idx]) ** 2
                distance2[:, symbol_idx] = np.abs(Z2 - table[symbol_idx]) ** 2 + (H_abs - 1) * np.abs(table[symbol_idx]) ** 2

            detected_idx1 = np.argmin(
                distance1, axis=1
            )

            detected_idx2 = np.argmin(
                distance2, axis=1
            )

            detected_s1 = table[detected_idx1]
            detected_s2 = table[detected_idx2]

            X_detected = np.column_stack((detected_s1, detected_s2)) # (130, 2)

            detected_bit1 = _to_bits(
                symbol_indices=detected_idx1,
                bits_per_symbol=_BITS[mode]
            ) # (130, 2)
            detected_bit2 = _to_bits(
                symbol_indices=detected_idx2,
                bits_per_symbol=_BITS[mode]
            ) # (130, 2)

            detected_packet = np.vstack((detected_bit1.ravel(), detected_bit2.ravel()))

    
            noeb_packet[packet_idx] = np.count_nonzero(packet != detected_packet)

        total_bits = N_Packets * N_frame * NT * _BITS[mode]
        BER[SNR_idx] = (np.sum(noeb_packet) / total_bits)

    plt.figure()
    plt.semilogy(SNR_dB, BER, marker="o", label="Alamouti")
    plt.legend()
    plt.xlabel("SNR [dB]")
    plt.ylabel("BER")
    plt.grid()
    plt.savefig(f"./figures/Alamouti_BER.jpg", dpi=600)
    plt.show()



"""
Trick:
```python
H.conj().T @ H 

np.einsum("ki,kj->ij", H.conj(), H)
# np.einsum() 的运算规则：相同字母的维度相乘并求和，不同字母保留下来，箭头后面决定输出维度
# 并且，当多个字母相同时，只要某个字母在输入中出现，但是没有出现在 -> 后面，就会被求和

# 二者等价
```
"""            


# python Alamouti.py


