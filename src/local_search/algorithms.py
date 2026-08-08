import random
import math
from environment import calculate_cost, get_neighbor, get_random_state, MAP_SIZE

def get_multiple_neighbors(state, num_neighbors=30):
    neighbors = []
    for _ in range(num_neighbors):
        new_state = state.copy()
        idx = random.randint(0, len(state) - 1)
        dx = random.uniform(-5, 5)
        dy = random.uniform(-5, 5)
        
        new_x = max(0, min(MAP_SIZE, state[idx][0] + dx))
        new_y = max(0, min(MAP_SIZE, state[idx][1] + dy))
        
        new_state[idx] = (new_x, new_y)
        neighbors.append(new_state)
    return neighbors

# HILL CLIMBING VARIANTS
def steepest_ascent_hc(initial_state):
    current_state = initial_state
    current_cost, _ = calculate_cost(current_state)
    iteration = 0
    cost_history = [current_cost]
    
    while True:
        neighbors = get_multiple_neighbors(current_state, 30)
        best_neighbor = None
        best_cost = float('inf')
        
        for neighbor in neighbors:
            cost, _ = calculate_cost(neighbor)
            if cost < best_cost:
                best_neighbor = neighbor
                best_cost = cost
                
        if best_cost >= current_cost:
            break
            
        current_state = best_neighbor
        current_cost = best_cost
        iteration += 1
        cost_history.append(current_cost)
        
    return current_state, current_cost, iteration, cost_history

def stochastic_hc(initial_state, max_attempts=500):
    current_state = initial_state
    current_cost, _ = calculate_cost(current_state)
    iteration = 0
    attempts = 0
    cost_history = [current_cost]
    
    while attempts < max_attempts:
        neighbor = get_multiple_neighbors(current_state, 1)[0]
        neighbor_cost, _ = calculate_cost(neighbor)
        
        if neighbor_cost < current_cost:
            current_state = neighbor
            current_cost = neighbor_cost
            attempts = 0 
            iteration += 1
        else:
            attempts += 1
        
        cost_history.append(current_cost)
            
    return current_state, current_cost, iteration, cost_history

def sideways_move_hc(initial_state, max_sideways=50):
    current_state = initial_state
    current_cost, _ = calculate_cost(current_state)
    iteration = 0
    sideways_count = 0
    cost_history = [current_cost]
    
    while sideways_count < max_sideways:
        neighbors = get_multiple_neighbors(current_state, 30)
        best_neighbor = None
        best_cost = float('inf')
        
        for neighbor in neighbors:
            cost, _ = calculate_cost(neighbor)
            if cost < best_cost:
                best_neighbor = neighbor
                best_cost = cost
                
        if best_cost > current_cost:
            break
        elif best_cost == current_cost:
            sideways_count += 1
        else:
            sideways_count = 0
            
        current_state = best_neighbor
        current_cost = best_cost
        iteration += 1
        cost_history.append(current_cost)
        
    return current_state, current_cost, iteration, cost_history

def random_restart_hc(num_restarts=10):
    global_best_state = None
    global_best_cost = float('inf')
    total_iterations = 0
    total_cost_history = []
    
    for i in range(num_restarts):
        initial_state = get_random_state()
        state, cost, iters, history = steepest_ascent_hc(initial_state)
        total_iterations += iters
        total_cost_history.extend(history)
        
        if cost < global_best_cost:
            global_best_cost = cost
            global_best_state = state
            
    return global_best_state, global_best_cost, total_iterations, total_cost_history

# SIMULATED ANNEALING
def simulated_annealing(initial_state, t_initial=1000.0, t_min=0.1, alpha=0.99):
    current_state = initial_state
    current_cost, loads = calculate_cost(current_state)
    best_state = current_state
    best_cost = current_cost
    T = t_initial
    iteration = 0
    cost_history = [current_cost]
    
    print(f"Iterasi 0 (Initial State):")
    for i, (x, y) in enumerate(current_state):
        print(f"  RS {i+1}: ({x:.2f}, {y:.2f})")
    print(f"Cost Awal  : {current_cost:.2f}")
    print(f"Beban Awal : {loads}\n")
    
    while T > t_min:
        neighbor_state = get_neighbor(current_state)
        neighbor_cost, neighbor_loads = calculate_cost(neighbor_state)
        delta = neighbor_cost - current_cost
        
        if delta < 0 or random.random() < math.exp(-delta / T):
            current_state = neighbor_state
            current_cost = neighbor_cost
            if current_cost < best_cost:
                best_state = current_state
                best_cost = current_cost
                
        T *= alpha
        iteration += 1
        cost_history.append(current_cost)
        
        if iteration % 200 == 0:
            print(f"Iterasi {iteration:<4} | Temp: {T:<6.2f} | Current Cost: {current_cost:.2f}")
            
    final_cost, final_loads = calculate_cost(best_state)
    
    print("\n PENCARIAN SELESAI")
    print(f"Total Iterasi    : {iteration}")
    print(f"Best Cost Akhir  : {final_cost:.2f}")
    print(f"Distribusi Beban : {final_loads}")
    print("\nKoordinat RS Terbaik (Final State):")
    for i, (x, y) in enumerate(best_state):
        print(f"  RS {i+1}: ({x:.2f}, {y:.2f})")
        
    return best_state, best_cost, cost_history

# GENETIC ALGORITHM
def crossover(parent1, parent2):
    crossover_point = random.randint(1, len(parent1) - 1)
    child1 = parent1[:crossover_point] + parent2[crossover_point:]
    child2 = parent2[:crossover_point] + parent1[crossover_point:]
    return child1, child2

def mutate(state, mutation_rate=0.2):
    mutated_state = state.copy()
    for i in range(len(mutated_state)):
        if random.random() < mutation_rate:
            dx = random.uniform(-10, 10)
            dy = random.uniform(-10, 10)
            new_x = max(0, min(MAP_SIZE, mutated_state[i][0] + dx))
            new_y = max(0, min(MAP_SIZE, mutated_state[i][1] + dy))
            mutated_state[i] = (new_x, new_y)
    return mutated_state

def genetic_algorithm(pop_size=50, max_generations=200, mutation_rate=0.2):
    population = [get_random_state() for _ in range(pop_size)]
    best_state_overall = None
    best_cost_overall = float('inf')
    cost_history = []
    
    for generation in range(max_generations):
        scored_population = []
        for state in population:
            cost, _ = calculate_cost(state)
            scored_population.append((cost, state))
            
        scored_population.sort(key=lambda x: x[0])
        
        current_best_cost, current_best_state = scored_population[0]
        if current_best_cost < best_cost_overall:
            best_cost_overall = current_best_cost
            best_state_overall = current_best_state
            
        cost_history.append(best_cost_overall)
        
        elite_count = int(0.1 * pop_size)
        new_population = [state for cost, state in scored_population[:elite_count]]
        
        while len(new_population) < pop_size:
            parent1 = random.choice(scored_population[:pop_size//2])[1]
            parent2 = random.choice(scored_population[:pop_size//2])[1]
            
            child1, child2 = crossover(parent1, parent2)
            
            new_population.append(mutate(child1, mutation_rate))
            if len(new_population) < pop_size:
                new_population.append(mutate(child2, mutation_rate))
                
        population = new_population
        
    return best_state_overall, best_cost_overall, cost_history