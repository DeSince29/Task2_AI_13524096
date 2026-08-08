from environment import get_random_state, calculate_cost
from algorithms import (
    steepest_ascent_hc, 
    stochastic_hc, 
    sideways_move_hc, 
    random_restart_hc,
    simulated_annealing,
    genetic_algorithm
)

def main():
    print("Membangkitkan Initial State...\n")
    initial_state = get_random_state()
    initial_cost, _ = calculate_cost(initial_state)
    
    print("\n [1] HILL CLIMBING VARIANTS")
    
    state1, cost1, iter1, hist1 = steepest_ascent_hc(initial_state)
    print(f"-> Steepest-Ascent   : Cost {cost1:.2f} | Iterasi {iter1}")
    
    state2, cost2, iter2, hist2 = stochastic_hc(initial_state)
    print(f"-> Stochastic        : Cost {cost2:.2f} | Iterasi {iter2}")
    
    state3, cost3, iter3, hist3 = sideways_move_hc(initial_state)
    print(f"-> Sideways Move     : Cost {cost3:.2f} | Iterasi {iter3}")
    
    state4, cost4, iter4, hist4 = random_restart_hc(num_restarts=10)
    print(f"-> Random Restart    : Cost {cost4:.2f} | Total Iterasi {iter4}")

    print("\n [2] SIMULATED ANNEALING")

    sa_state, sa_cost, sa_hist = simulated_annealing(
        initial_state=initial_state, 
        t_initial=2000.0, 
        t_min=0.1, 
        alpha=0.99
    )
    
    print("\n [3] GENETIC ALGORITHM")

    pop_size = 50
    max_generations = 200
    mutation_rate=0.2
    
    ga_state, ga_cost, ga_hist = genetic_algorithm(
        pop_size, 
        max_generations, 
        mutation_rate
    )
    
    print(f"-> Hasil Akhir GA    : Cost {ga_cost:.2f} | (Evaluasi dari {pop_size} Populasi x {max_generations} Generasi)")

if __name__ == "__main__":
    main()