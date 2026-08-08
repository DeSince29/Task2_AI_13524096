import random
import math

# Konfigurasi Parameter Lingkungan
NUM_HOUSES = 50
NUM_HOSPITALS = 3
MAX_CAPACITY = 60
MAP_SIZE = 100
PENALTY_RATE = 1000

# Membangkitkan data rumah statis: (x, y, populasi 1-4)
def generate_houses():
    houses = []
    for _ in range(NUM_HOUSES):
        x = random.uniform(0, MAP_SIZE)
        y = random.uniform(0, MAP_SIZE)
        pop = random.randint(1, 4)
        houses.append((x, y, pop))
    return houses

HOUSES = generate_houses()

def get_random_state():
    # Menghasilkan initial state berupa koordinat acak K rumah sakit
    return [(random.uniform(0, MAP_SIZE), random.uniform(0, MAP_SIZE)) for _ in range(NUM_HOSPITALS)]

def calculate_cost(state):
    # Menghitung total jarak + penalti jika ada RS yang melebihi kapasitas
    total_distance = 0
    hospital_loads = [0] * len(state)
    
    for hx, hy, pop in HOUSES:
        min_dist = float('inf')
        nearest_idx = -1
        
        # Cari RS terdekat
        for i, (rx, ry) in enumerate(state):
            dist = math.sqrt((hx - rx)**2 + (hy - ry)**2)
            if dist < min_dist:
                min_dist = dist
                nearest_idx = i
                
        total_distance += min_dist
        hospital_loads[nearest_idx] += pop
        
    # Penalty Function
    penalty = 0
    for load in hospital_loads:
        if load > MAX_CAPACITY:
            penalty += (load - MAX_CAPACITY) * PENALTY_RATE
            
    return total_distance + penalty, hospital_loads

def get_neighbor(state):
    # Successor Function: Menggeser posisi satu RS secara acak
    new_state = state.copy()
    idx = random.randint(0, len(state) - 1)
    
    dx = random.uniform(-5, 5)
    dy = random.uniform(-5, 5)
    
    new_x = max(0, min(MAP_SIZE, state[idx][0] + dx))
    new_y = max(0, min(MAP_SIZE, state[idx][1] + dy))
    
    new_state[idx] = (new_x, new_y)
    return new_state