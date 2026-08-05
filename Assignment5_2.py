"""
对比了Optimial Fully Digital beamforming, Hybrid beamforming with Alg1,
Hybrid beamforming using annealing 
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from water_filling import WaterFilling
from Assignment5 import Algorithm1


def SimulatedAnnealing(F, N_RF, gamma_squared, noise_power, rng, n_iterations=500, initial_temperature=1.0, cooling_rate=0.99, phase_step=np.pi / 2):
    N_antennas = F.shape[0]
    ratio = gamma_squared / noise_power

    phases = rng.uniform(-np.pi, np.pi, size=(N_antennas, N_RF))
    current_V_RF = np.exp(1j * phases)

    current_matrix = np.eye(N_RF) + ratio * current_V_RF.conj().T @ F @ current_V_RF
    _, current_log_determinant = np.linalg.slogdet(current_matrix)
    current_objective = current_log_determinant / np.log(2)

    best_V_RF = current_V_RF.copy()
    best_objective = current_objective
    temperature = initial_temperature

    for _ in range(n_iterations):
        row_idx = rng.integers(0, N_antennas)
        column_idx = rng.integers(0, N_RF)

        candidate_V_RF = current_V_RF.copy()
        old_phase = np.angle(candidate_V_RF[row_idx, column_idx])
        candidate_phase = old_phase + rng.uniform(-phase_step, phase_step)
        candidate_V_RF[row_idx, column_idx] = np.exp(1j * candidate_phase)

        candidate_matrix = np.eye(N_RF) + ratio * candidate_V_RF.conj().T @ F @ candidate_V_RF
        _, candidate_log_determinant = np.linalg.slogdet(candidate_matrix)
        candidate_objective = candidate_log_determinant / np.log(2)

        objective_difference = candidate_objective - current_objective

        if objective_difference >= 0:
            accept_candidate = True
        else:
            accept_probability = np.exp(objective_difference / max(temperature, 1e-12))
            accept_candidate = rng.random() < accept_probability

        if accept_candidate:
            current_V_RF = candidate_V_RF
            current_objective = candidate_objective

        if current_objective > best_objective:
            best_V_RF = current_V_RF.copy()
            best_objective = current_objective

        temperature *= cooling_rate

    return best_V_RF


def HybridBeamforming(channel, N_streams, total_power, noise_power, method, rng, annealing_iterations=500):
    N_RX, N_TX = channel.shape
    N_RF = N_streams
    gamma_squared = total_power / (N_TX * N_RF)
    F1 = channel.conj().T @ channel

    if method == "Algorithm1":
        V_RF = Algorithm1(F1, N_RF, gamma_squared, noise_power)
    elif method == "SimulatedAnnealing":
        V_RF = SimulatedAnnealing(F1, N_RF, gamma_squared, noise_power, rng, n_iterations=annealing_iterations)
    else:
        raise ValueError("Unknown RF precoder method.")

    Q = V_RF.conj().T @ V_RF
    eigenvalues, eigenvectors = np.linalg.eigh(Q)
    eigenvalues = np.maximum(eigenvalues, 1e-12)
    Q_inverse_sqrt = eigenvectors @ np.diag(1 / np.sqrt(eigenvalues)) @ eigenvectors.conj().T

    effective_channel = channel @ V_RF @ Q_inverse_sqrt
    _, singular_values, right_vectors_H = np.linalg.svd(effective_channel, full_matrices=False)
    U_e = right_vectors_H.conj().T[:, :N_streams]
    channel_gains = singular_values[:N_streams] ** 2

    power_ratio, _, _ = WaterFilling(lambdas=channel_gains, SNR=total_power / noise_power, nT=1)
    allocated_power = total_power * power_ratio
    V_D = Q_inverse_sqrt @ U_e @ np.diag(np.sqrt(allocated_power))
    transmit_beamformer = V_RF @ V_D

    F2 = channel @ transmit_beamformer @ transmit_beamformer.conj().T @ channel.conj().T
    W_RF = Algorithm1(F2, N_RF, 1 / N_RX, noise_power)

    received_channel = channel @ transmit_beamformer
    J = W_RF.conj().T @ received_channel @ received_channel.conj().T @ W_RF + noise_power * W_RF.conj().T @ W_RF
    W_D = np.linalg.solve(J, W_RF.conj().T @ received_channel)
    receive_beamformer = W_RF @ W_D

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
    channel_rng = np.random.default_rng(seed=0)
    annealing_rng = np.random.default_rng(seed=1)

    N_TX = 64
    N_RX = 16
    N_STREAMS = 6
    N_RF = N_STREAMS
    N_PATHS = 15

    N_CHANNELS = 20

    ANNEALING_ITERATIONS = 70000

    NOISE_POWER = 1.0
    SNR_dB = np.arange(-10, 7, 2)

    rate_fully_digital = np.zeros(len(SNR_dB))
    rate_algorithm1 = np.zeros(len(SNR_dB))
    rate_annealing = np.zeros(len(SNR_dB))

    for SNR_idx, SNR in enumerate(tqdm(SNR_dB)):
        SNR_linear = 10 ** (SNR / 10)
        total_power = SNR_linear * NOISE_POWER

        for _ in range(N_CHANNELS):
            channel = np.zeros((N_RX, N_TX), dtype=complex)
            departure_angles = channel_rng.uniform(0, 2 * np.pi, N_PATHS)
            arrival_angles = channel_rng.uniform(0, 2 * np.pi, N_PATHS)
            path_gains = (channel_rng.standard_normal(N_PATHS) + 1j * channel_rng.standard_normal(N_PATHS)) / np.sqrt(2)

            tx_antenna_idx = np.arange(N_TX)
            rx_antenna_idx = np.arange(N_RX)

            for path_idx in range(N_PATHS):
                tx_response = np.exp(1j * np.pi * tx_antenna_idx * np.sin(departure_angles[path_idx])) / np.sqrt(N_TX)
                rx_response = np.exp(1j * np.pi * rx_antenna_idx * np.sin(arrival_angles[path_idx])) / np.sqrt(N_RX)
                channel += path_gains[path_idx] * np.outer(rx_response, tx_response.conj())

            channel *= np.sqrt(N_TX * N_RX / N_PATHS)

            singular_values = np.linalg.svd(channel, compute_uv=False)
            channel_gains = singular_values[:N_STREAMS] ** 2
            power_ratio, _, _ = WaterFilling(lambdas=channel_gains, SNR=SNR_linear, nT=1)
            allocated_power = total_power * power_ratio
            rate_fully_digital[SNR_idx] += np.sum(np.log2(1 + allocated_power * channel_gains / NOISE_POWER))

            rate_algorithm1[SNR_idx] += HybridBeamforming(channel, N_STREAMS, total_power, NOISE_POWER, "Algorithm1", annealing_rng)
            rate_annealing[SNR_idx] += HybridBeamforming(channel, N_STREAMS, total_power, NOISE_POWER, "SimulatedAnnealing", annealing_rng, ANNEALING_ITERATIONS)

    rate_fully_digital /= N_CHANNELS
    rate_algorithm1 /= N_CHANNELS
    rate_annealing /= N_CHANNELS

    plt.figure()
    plt.plot(SNR_dB, rate_fully_digital, marker="o", label="Optimal Fully Digital")
    plt.plot(SNR_dB, rate_algorithm1, marker="s", label="Hybrid - Algorithm 1")
    plt.plot(SNR_dB, rate_annealing, marker="^", label="Hybrid - Simulated Annealing")
    plt.xlabel("SNR [dB]")
    plt.ylabel("Spectral Efficiency [bit/s/Hz]")
    plt.grid()
    plt.legend()
    plt.tight_layout()
    plt.savefig("./figures/Assignment5_2.jpg", dpi=600)
    plt.show()
    plt.close()


# python a.py