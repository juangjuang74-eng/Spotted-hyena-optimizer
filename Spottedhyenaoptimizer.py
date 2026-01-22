import numpy as np
import matplotlib.pyplot as plt

def SHO(objective_func, lb, ub, dim, pop_size=30, max_iter=1000, visualize=True):
    """
    Spotted Hyena Optimizer (SHO) 
    
    Parameters:
    - objective_func: The fitness function to minimize (takes a vector as input).
    - lb: Lower bounds (list or array of size dim).
    - ub: Upper bounds (list or array of size dim).
    - dim: Dimension of the search space.
    - pop_size: Population size (number of hyenas, default 30 as per paper).
    - max_iter: Maximum number of iterations (default 1000 as per paper experiments).
    - visualize: If True, plots the convergence curve (default True).
    
    Returns:
    - best_pos: Best position found.
    - best_fitness: Best fitness value.
    """
    lb = np.array(lb)
    ub = np.array(ub)
    
    # Initialize population
    population = np.random.uniform(lb, ub, (pop_size, dim))
    fitness = np.array([objective_func(x) for x in population])
    
    # Find initial best
    best_idx = np.argmin(fitness)
    best_pos = population[best_idx].copy()
    best_fitness = fitness[best_idx]
    
    # For visualization: Track best fitness over iterations
    fitness_history = [best_fitness]
    
    # Main loop
    for it in range(max_iter):
        # Update h
        h = 5 - (it + 1) * (5.0 / max_iter)
        
        # Generate B and E vectors (now as arrays for vectorized operations)
        rd1 = np.random.rand(dim)
        B = 2 * rd1
        
        rd2 = np.random.rand(dim)
        E = 2 * h * rd2 - h
        
        # Build the cluster C_h
        C_h = np.zeros(dim)
        N = 0
        for i in range(pop_size):
            if i == best_idx:
                continue  # Skip the best (prey)
            D_h = np.abs(B * best_pos - population[i])
            P_k = best_pos - E * D_h
            C_h += P_k
            N += 1
        
        if N == 0:
            continue  # Unlikely, but safety
        
        # Calculate average
        average = C_h / N
        
        # Update positions of all agents except the best to the average
        for i in range(pop_size):
            if i != best_idx:
                population[i] = average
        
        # Apply bounds
        population = np.clip(population, lb, ub)
        
        # Recalculate fitness
        fitness = np.array([objective_func(x) for x in population])
        
        # Update best if better found
        min_fit_idx = np.argmin(fitness)
        if fitness[min_fit_idx] < best_fitness:
            best_pos = population[min_fit_idx].copy()
            best_fitness = fitness[min_fit_idx]
            best_idx = min_fit_idx
        
        # Track for visualization
        fitness_history.append(best_fitness)
    
    # Visualization: Plot convergence curve if enabled
    if visualize:
        plt.figure(figsize=(10, 6))
        plt.plot(range(max_iter + 1), fitness_history, label='Best Fitness')
        plt.xlabel('Iteration')
        plt.ylabel('Fitness Value')
        plt.title('SHO Convergence Curve')
        plt.legend()
        plt.grid(True)
        plt.show()
    
    return best_pos, best_fitness

# Add user input for parameters
if __name__ == "__main__":
    print("Welcome to Spotted Hyena Optimizer!")
    print("Enter the parameters:")
    
    dim = int(input("Dimension of the problem: "))
    
    lower_bound = float(input("Lower bound for all dimensions: "))
    upper_bound = float(input("Upper bound for all dimensions: "))
    lb = [lower_bound] * dim
    ub = [upper_bound] * dim
    
    pop_size = int(input("Population size (default 30): ") or 30)
    max_iter = int(input("Maximum iterations (default 1000): ") or 1000)
    
    visualize = input("Visualize convergence? (y/n, default y): ") or 'y'
    visualize = visualize.lower() == 'y'
    
    # Define a simple objective function (Sphere function as default)
    def sphere(x):
        return np.sum(x**2)
    
    # You can add more functions or let user define, but for simplicity, use sphere
    print("Using Sphere function as objective.")
    
    # Run SHO
    best_position, best_value = SHO(sphere, lb, ub, dim, pop_size, max_iter, visualize)
    print("Best Position:", best_position)
    print("Best Value:", best_value)