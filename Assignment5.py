"""
动机：传统MIMO y=HVx+n（H是信道矩阵，V是波束赋形矩阵）。如果是全数字波束赋形，每根天线都要有一个 RF chain
性能最好，但是硬件成本极高。毫米波系统采用 V=V_RF V_D，也就是模拟+数字的波束赋形。其中V_RF是模拟部分，由移相器形成，
只能调整相位，V_D是数字部分。

目标：寻找最优 V_RF，V_D，W_RF，W_D，使得系统容量尽可能接近Fully Digital 方案

"""


import os
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from water_filling import WaterFilling


def Algorithm1(F, N_RF, gamma_squared, noise_power, tolerance=1e-4, max_iterations=50):
    """
    得到 V_RF，且约束为 |V_RF(i, j)| = 1

    Args:
    - F: 信道相关矩阵。例如发送端 F = H^H H
    - N_RF: RF chain的数量
    - gamma_sqrd: 发射功率相关参数
    - noise_power: 噪声功率
    - tolerance: 收敛判断阈值
    - max_iter

    Returns:
    - V_RF: 优化后的模拟波束赋形矩阵
    """

    N_antennas = F.shape[0]
    V_RF = np.ones((N_antennas, N_RF), dtype=complex)
    ratio = gamma_squared / noise_power
    previous_objective = None # 用于判断是否收敛

    for _ in range(max_iterations):

        # 逐列优化V_RF
        # 每一列代表 RF chain 对应的模拟波束
        for column_idx in range(N_RF):
            other_columns = np.delete(V_RF, column_idx, axis=1) # 删除当前正在优化的列

            # 如果只有一个RF chain，那么删除后没有其它列
            # 此时没有其它RF chain的干扰
            # G = rho * F
            if other_columns.shape[1] == 0:
                G = ratio * F
            else:

                # C = I + rho * V^H F V
                # 其中 V 表示其它列
                C = np.eye(other_columns.shape[1]) + ratio * other_columns.conj().T @ F @ other_columns
                middle = np.linalg.solve(C, other_columns.conj().T @ F)
                G = ratio * F - ratio ** 2 * F @ other_columns @ middle

            # 对当前RF 列的每个天线元素进行优化
            for row_idx in range(N_antennas):
                eta = 0.0 + 0.0j # 其它天线对当前元素的影响

                # 考虑其它所有天线
                for other_row in range(N_antennas):

                    # 不考虑自身的影响，然后累加其它天线贡献
                    if other_row != row_idx:
                        eta += G[row_idx, other_row] * V_RF[other_row, column_idx]

                if np.abs(eta) < 1e-12:
                    # 如果 eta -> 0, 说明没有明确方向，此时设置相位为0，即v=1
                    V_RF[row_idx, column_idx] = 1
                else:
                    # 保证 |v| == 1，满足模拟相移器约束
                    V_RF[row_idx, column_idx] = eta / np.abs(eta)

        # 计算当前 V_RF对应的目标函数
        objective_matrix = np.eye(N_RF) + ratio * V_RF.conj().T @ F @ V_RF
        _, log_determinant = np.linalg.slogdet(objective_matrix)
        objective = log_determinant / np.log(2)

        # 如果不是第一次迭代，则比较当前性能和上一轮的性能差异。
        # 如果目标函数小于阈值，则认为算法已经收敛，可以停止迭代
        if previous_objective is not None:
            difference = np.abs(objective - previous_objective)
            scale = max(1.0, np.abs(previous_objective))

            if difference <= tolerance * scale:
                break

        previous_objective = objective

    return V_RF


def Algorithm2(channel, N_streams, total_power, noise_power):
    """
    完整的波束赋形

    Keys_Params:
    - V_RF: 发射端模拟波束赋形
    - V_D：发射端数字波束赋形
    - W_RF：接收端模拟合并
    - W_D: 接收端MMSE合并

    Args:
    - channel: 信道矩阵
    - N_Streams: 数据流数量/RF chain数量
    - total_power: 总发射功率
    - noise_power: 噪声功率
    
    """
    N_RX, N_TX = channel.shape
    N_RF = N_streams

    """发射端模拟波束赋形设计"""

    # gamma^2: 每根天线、每条RFchain分配的平均功率
    gamma_squared = total_power / (N_TX * N_RF)

    # 发送端优化矩阵，表示发射方向上的信道增益
    F1 = channel.conj().T @ channel

    # 优化模拟预编码
    V_RF = Algorithm1(F1, N_RF, gamma_squared, noise_power)

    """发射端数字波束赋形设计"""

    # Q矩阵用于补偿模拟波束之间的不正交性
    Q = V_RF.conj().T @ V_RF
    eigenvalues, eigenvectors = np.linalg.eigh(Q)
    eigenvalues = np.maximum(eigenvalues, 1e-12)

    # 模拟预编码归一化
    Q_inverse_sqrt = eigenvectors @ np.diag(1 / np.sqrt(eigenvalues)) @ eigenvectors.conj().T

    # 等效基带信道
    effective_channel = channel @ V_RF @ Q_inverse_sqrt

    # 对等效信道做SVD
    _, singular_values, right_vectors_H = np.linalg.svd(effective_channel, full_matrices=False)

    # 取前NS个最大空间方向作为数字波束方向
    U_e = right_vectors_H.conj().T[:, :N_streams]

    # 功率注水
    channel_gains = singular_values[:N_streams] ** 2
    power_ratio, _, _ = WaterFilling(lambdas=channel_gains, SNR=total_power / noise_power, nT=1)
    allocated_power = total_power * power_ratio # 实际功率
    Gamma_e = np.diag(np.sqrt(allocated_power))

    # 数字预编码矩阵
    V_D = Q_inverse_sqrt @ U_e @ Gamma_e

    # 最终发送端的波束赋形矩阵
    transmit_beamformer = V_RF @ V_D

    """接收端模拟合并设计"""
    F2 = channel @ transmit_beamformer @ transmit_beamformer.conj().T @ channel.conj().T

    # 接收模拟矩阵
    W_RF = Algorithm1(F2, N_RF, 1 / N_RX, noise_power)

    # 接收数字MMSE合并器
    received_channel = channel @ transmit_beamformer
    J = W_RF.conj().T @ received_channel @ received_channel.conj().T @ W_RF + noise_power * W_RF.conj().T @ W_RF
    W_D = np.linalg.solve(J, W_RF.conj().T @ received_channel)

    # 完整接收矩阵
    receive_beamformer = W_RF @ W_D

    # 频谱效率计算
    equivalent_channel = receive_beamformer.conj().T @ channel @ transmit_beamformer
    noise_covariance = noise_power * receive_beamformer.conj().T @ receive_beamformer

    noise_eigenvalues, noise_eigenvectors = np.linalg.eigh(noise_covariance)
    noise_eigenvalues = np.maximum(noise_eigenvalues, 1e-12)
    noise_inverse_sqrt = noise_eigenvectors @ np.diag(1 / np.sqrt(noise_eigenvalues)) @ noise_eigenvectors.conj().T

    rate_matrix = np.eye(N_streams) + noise_inverse_sqrt @ equivalent_channel @ equivalent_channel.conj().T @ noise_inverse_sqrt
    rate_eigenvalues = np.linalg.eigvalsh(rate_matrix)
    spectral_efficiency = np.sum(np.log2(np.maximum(rate_eigenvalues, 1e-12)))

    return np.real(spectral_efficiency)


if __name__ == "__main__":
    rng = np.random.default_rng(seed=0)

    N_TX = 64
    N_RX = 16
    N_STREAMS = 6 # 数据流数量
    N_RF = N_STREAMS # RF chain数量，认为和N_STREAMS相等
    N_PATHS = 15
    N_CHANNELS = 100
    NOISE_POWER = 1.0

    SNR_dB = np.arange(-10, 7, 2)
    rate_fully_digital = np.zeros(len(SNR_dB))
    rate_hybrid = np.zeros(len(SNR_dB))

    for SNR_idx, SNR in enumerate(tqdm(SNR_dB)):
        SNR_linear = 10 ** (SNR / 10)
        total_power = SNR_linear * NOISE_POWER

        for _ in range(N_CHANNELS):

            channel = np.zeros((N_RX, N_TX), dtype=complex)
            departure_angles = rng.uniform(0, 2 * np.pi, N_PATHS)
            arrival_angles = rng.uniform(0, 2 * np.pi, N_PATHS)
            path_gains = (rng.standard_normal(N_PATHS) + 1j * rng.standard_normal(N_PATHS)) / np.sqrt(2)

            tx_antenna_idx = np.arange(N_TX)
            rx_antenna_idx = np.arange(N_RX)

            for path_idx in range(N_PATHS):
                # 发射阵列响应
                tx_response = np.exp(1j * np.pi * tx_antenna_idx * np.sin(departure_angles[path_idx])) / np.sqrt(N_TX)

                # 接收阵列响应
                rx_response = np.exp(1j * np.pi * rx_antenna_idx * np.sin(arrival_angles[path_idx])) / np.sqrt(N_RX)
                channel += path_gains[path_idx] * np.outer(rx_response, tx_response.conj())

            channel *= np.sqrt(N_TX * N_RX / N_PATHS)

            # Fully Digital 波束赋形性能
            singular_values = np.linalg.svd(channel, compute_uv=False)
            channel_gains = singular_values[:N_STREAMS] ** 2
            power_ratio, _, _ = WaterFilling(lambdas=channel_gains, SNR=SNR_linear, nT=1)
            allocated_power = total_power * power_ratio
            rate_fully_digital[SNR_idx] += np.sum(np.log2(1 + allocated_power * channel_gains / NOISE_POWER))

            rate_hybrid[SNR_idx] += Algorithm2(channel, N_STREAMS, total_power, NOISE_POWER)

    rate_fully_digital /= N_CHANNELS
    rate_hybrid /= N_CHANNELS

    plt.figure()
    plt.plot(SNR_dB, rate_fully_digital, marker="o", label=f"Optimal Fully Digital")
    plt.plot(SNR_dB, rate_hybrid, marker="o", label=f"Hybrid, N_RF=N_s")
    plt.xlabel("SNR [dB]")
    plt.ylabel("Spectral Efficiency [bit/s/Hz]")
    plt.grid()
    plt.legend()
    plt.savefig("./figures/Assignment5_1.jpg", dpi=600)
    plt.show()


# python Assignment5.py