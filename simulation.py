import random
import numpy as np
import simpy
import matplotlib.pyplot as plt

# ==========================================
# Project Parameters (Variant B: Flash Sale)
# ==========================================
BASE_LAMBDA = 20.0       # orders per minute (normal)
FLASH_LAMBDA = 40.0      # orders per minute (double during flash sale)
MU = 6.0                 # orders per minute per server
SIM_TIME = 60.0          # minutes per replication
FLASH_START = 20.0       # flash sale starts at minute 20
FLASH_END = 35.0         # flash sale ends at minute 35 (15 minutes)
REPLICATIONS = 20        # at least 20 replications per configuration
CONFIGS = [3, 4, 5]      # number of identical service instances (c)


def get_arrival_rate(current_time):
    """Returns λ based on whether we are in the 15-minute flash sale window."""
    if FLASH_START <= current_time < FLASH_END:
        return FLASH_LAMBDA
    return BASE_LAMBDA


def order_process(env, server, wait_times, service_times):
    """Simulates a single order arriving, waiting, and being processed."""
    arrival_time = env.now
    with server.request() as request:
        yield request
        wait_times.append(env.now - arrival_time)

        service_duration = random.expovariate(MU)
        service_times.append(service_duration)
        yield env.timeout(service_duration)


def arrival_generator(env, server, wait_times, service_times):
    """Generates incoming orders with exponential inter-arrival times."""
    while True:
        rate = get_arrival_rate(env.now)
        inter_arrival = random.expovariate(rate)
        yield env.timeout(inter_arrival)
        env.process(order_process(env, server, wait_times, service_times))


def queue_monitor(env, server, times, queue_lengths):
    """Samples the queue length every 0.2 minutes for plotting."""
    while True:
        times.append(env.now)
        queue_lengths.append(len(server.queue))
        yield env.timeout(0.2)


def run_single_simulation(c, seed=None, track_queue=False):
    if seed is not None:
        random.seed(seed)

    env = simpy.Environment()
    server = simpy.Resource(env, capacity=c)

    wait_times = []
    service_times = []
    times = []
    queue_lengths = []

    env.process(arrival_generator(env, server, wait_times, service_times))
    env.process(queue_monitor(env, server, times, queue_lengths))
    env.run(until=SIM_TIME)

    avg_wait_min = np.mean(wait_times) if wait_times else 0.0
    max_queue = np.max(queue_lengths) if queue_lengths else 0
    total_busy_time = sum(service_times)
    utilization = total_busy_time / (c * SIM_TIME)

    return avg_wait_min, max_queue, utilization, times, queue_lengths


def main():
    summary_results = {}
    sample_traces = {}

    print("=" * 72)
    print(f"SENG 363 Simulation Results (Variant B: Flash Sale, {REPLICATIONS} Replications)")
    print("=" * 72)
    print(f"{'c':<5} | {'Avg Wait (sec)':<16} | {'Max Queue':<12} | {'Utilization (ρ)':<16}")
    print("-" * 72)

    for c in CONFIGS:
        waits, max_qs, utils = [], [], []
        for rep in range(REPLICATIONS):
            w, mq, u, t, ql = run_single_simulation(c, seed=100 + rep)
            waits.append(w * 60)  # convert minutes to seconds
            max_qs.append(mq)
            utils.append(u)
            if rep == 0:
                sample_traces[c] = (t, ql)

        avg_w = np.mean(waits)
        avg_mq = np.mean(max_qs)
        avg_u = np.mean(utils)
        summary_results[c] = (avg_w, avg_mq, avg_u)

        print(f"{c:<5} | {avg_w:<16.2f} | {avg_mq:<12.1f} | {avg_u*100:<15.1f}%")

    print("=" * 72)

    # 1. Plot: Queue Length Over Time
    plt.figure(figsize=(10, 5))
    for c in CONFIGS:
        t, ql = sample_traces[c]
        plt.plot(t, ql, label=f"c = {c} instances")
    plt.axvspan(FLASH_START, FLASH_END, color="red", alpha=0.12, label="Flash Sale (λ = 40/min)")
    plt.title("Queue Length Over Time (Variant B: 15-min Flash Sale)")
    plt.xlabel("Simulation Time (minutes)")
    plt.ylabel("Queue Length (orders)")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("queue_length_over_time.png", dpi=150)

    # 2. Plot: Comparison of Configurations (Average Wait & Utilization)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    cs = [str(c) for c in CONFIGS]
    avg_waits = [summary_results[c][0] for c in CONFIGS]
    utils = [summary_results[c][2] * 100 for c in CONFIGS]

    axes[0].bar(cs, avg_waits, color=["#e74c3c", "#f39c12", "#2ecc71"])
    axes[0].axhline(30, color="black", linestyle="--", label="30s SLA Target")
    axes[0].set_title("Average Wait Time by Configuration")
    axes[0].set_xlabel("Number of Instances (c)")
    axes[0].set_ylabel("Average Wait Time (seconds)")
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)

    axes[1].bar(cs, utils, color=["#e74c3c", "#f39c12", "#2ecc71"])
    axes[1].axhline(100, color="black", linestyle="--", label="100% Capacity")
    axes[1].set_title("Server Utilization (ρ) by Configuration")
    axes[1].set_xlabel("Number of Instances (c)")
    axes[1].set_ylabel("Utilization (%)")
    axes[1].legend()
    axes[1].grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig("comparison_chart.png", dpi=150)
    print("\nSaved charts: queue_length_over_time.png, comparison_chart.png")


if __name__ == "__main__":
    main()