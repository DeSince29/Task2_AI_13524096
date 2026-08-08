import matplotlib.pyplot as plt
import math
from environment import HOUSES, MAP_SIZE

def plot_map(state, cost, title="Visualisasi Hospital Location"):
    # Menggambar peta 2D dan komponen di dalamnya
    plt.figure(figsize=(8, 8))
    
    # Koordinat rumah
    hx = [h[0] for h in HOUSES]
    hy = [h[1] for h in HOUSES]
    h_pops = [h[2] * 10 for h in HOUSES]
    
    # Koordinat rumah sakit
    rx = [r[0] for r in state]
    ry = [r[1] for r in state]
    
    plt.scatter(hx, hy, s=h_pops, c='blue', alpha=0.6, label='Rumah (Demand)')
    plt.scatter(rx, ry, s=300, c='red', marker='*', edgecolor='black', label='Rumah Sakit')
    
    # Garis alokasi
    for h in HOUSES:
        min_dist = float('inf')
        nearest_rs = None
        
        for r in state:
            dist = math.sqrt((h[0] - r[0])**2 + (h[1] - r[1])**2)
            if dist < min_dist:
                min_dist = dist
                nearest_rs = r
                
        plt.plot([h[0], nearest_rs[0]], [h[1], nearest_rs[1]], 'k--', alpha=0.2)
        
    plt.title(f"{title}\nTotal Cost: {cost:.2f}")
    plt.xlim(0, MAP_SIZE)
    plt.ylim(0, MAP_SIZE)
    plt.xlabel("Koordinat X")
    plt.ylabel("Koordinat Y")
    plt.legend()
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.show()

def plot_cost_history(history_costs, algorithm_name="Algoritma"):
    # Menggambar line chart dari nilai objective function
    plt.figure(figsize=(10, 5))
    plt.plot(history_costs, color='purple', linewidth=2)
    plt.title(f"Penurunan Nilai Objective Function - {algorithm_name}")
    plt.xlabel("Iterasi")
    plt.ylabel("Cost (Distance + Penalty)")
    plt.grid(True, alpha=0.3)
    plt.show()