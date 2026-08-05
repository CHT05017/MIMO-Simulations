"""
0722 开环平均功率分配和闭环注水功率分配情况下的MIMO遍历容量

开环MIMO：发射端不知道信道，每根天线平均分配功率
闭环MIMO：发射端知道信道，根据每条空间子信道质量调整功率
"""

import numpy as np
import matplotlib.pyplot as plt
from water_filling import WaterFilling

def matrix_sqrt(matrix):
    """
    计算Hermitian矩阵的平方根
    """
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)

    return (
        eigenvectors
        @ np.diag(np.sqrt(np.maximum(eigenvalues, 0)))
        @ eigenvectors.conj().T
    )

if __name__ == "__main__":
    SNR_dB = np.arange(0, 21, 5)
    SNR_Linear = 10 ** (SNR_dB / 10)

    rho = 0.2 # 天线之间的相关程度

    # 发射天线之间的相关性矩阵
    Rtx = np.array([
        [1, rho, rho**2, rho**3],
        [rho, 1, rho, rho**2],
        [rho**2, rho, 1, rho],
        [rho**3, rho**2, rho, 1],
    ])

    # 接收天线之间的相关矩阵
    Rrx = np.array([
        [1,       rho,     rho**2, rho**3],
        [rho,     1,       rho,    rho**2],
        [rho**2,  rho,     1,      rho],
        [rho**3,  rho**2,  rho,    1],
    ])

    N_iter = 5000 # Monte Carlo 次数，随机生成5000个信道

    NT = 4
    NR = 4
    n = min(NR, NT)

    I = np.eye(n)
    norm = np.sqrt(0.5)

    # 相关信道模型：
    # H = R_{rx}^{0.5} H_{\omega} R_{tx}^{0.5}
    # 其中 H_{\omega} 是独立瑞利信道
    Rtx_sqrt = matrix_sqrt(Rtx) 
    Rrx_sqrt = matrix_sqrt(Rrx)    

    Capacity_OL = np.zeros(len(SNR_dB))
    Capacity_CL = np.zeros(len(SNR_dB))

    for iter in range(N_iter):

        # 独立瑞利信道
        H = norm * (np.random.randn(NR, NT) + 1j * np.random.randn(NR, NT))

        # 相关瑞利信道
        H = Rrx_sqrt @ H @ Rtx_sqrt

        HH = H.conj().T @ H

        # HH 为半正定Hermitian矩阵，因此奇异值等于特征值
        eigenvalues = np.linalg.svd(HH, compute_uv=False)

        for idx, SNR in enumerate(SNR_Linear):
            Capacity_OL[idx] += np.log2(
                np.real(
                    np.linalg.det(
                        I + SNR / NT * HH
                    )
                )
            )

            gamma, _, _ = WaterFilling(
                lambdas=eigenvalues,
                SNR=SNR,
                nT=NT
            )

            #print(gamma)
            #exit()

            Capacity_CL[idx] += np.log2(
                np.real(
                    np.linalg.det(
                        I + SNR / NT * (np.diag(gamma) @ np.diag(eigenvalues))
                    )
                )
            )

    Capacity_CL = np.real(Capacity_CL) / N_iter # 因为求的是遍历容量
    Capacity_OL = np.real(Capacity_OL) / N_iter

    plt.figure()
    plt.plot(SNR_dB, Capacity_OL, marker="o", label="Open Loop")
    plt.plot(SNR_dB, Capacity_CL, marker="o", label="Close Loop")
    plt.legend()
    plt.grid()
    plt.xlabel("SNR [dB]")
    plt.ylabel("Capacity [bps/Hz]")
    plt.savefig(f"./figures/MIMO_Capacity_OpenLoop_CloseLoop.jpg", dpi=600)
    plt.show()

# python MIMO_Capacity_CL_OP.py





