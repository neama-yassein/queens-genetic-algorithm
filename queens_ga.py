import random
import time

import matplotlib.pyplot as plt


# one chromosome = one board
# genes[i] is the row (1..n) of the queen in column i+1
# (in Lab 3 the chromosome was a binary string, here it is a permutation of 1..n)
class Individual:

    def __init__(self, n, genes=None):
        self.n = n
        if genes is None:
            genes = random.sample(range(1, n + 1), n)
        self.genes = genes
        self.fitness = self.evaluate()

    @property
    def max_fitness(self):
        # number of queen pairs (28 for n = 8)
        return self.n * (self.n - 1) // 2

    def diagonal_conflicts(self):
        conflicts = 0
        for i in range(self.n):
            for j in range(i + 1, self.n):
                if abs(self.genes[i] - self.genes[j]) == j - i:
                    conflicts += 1
        return conflicts

    def evaluate(self):
        # fitness = 28 - diagonal conflicts (for 8 queens)
        return self.max_fitness - self.diagonal_conflicts()

    def mutate_swap(self, mutation_rate):
        # Lab 3 used bit-flip mutation with probability pm,
        # here we swap two genes instead so the chromosome stays a permutation
        if self.n >= 2 and random.random() < mutation_rate:
            i, j = random.sample(range(self.n), 2)
            self.genes[i], self.genes[j] = self.genes[j], self.genes[i]
            self.fitness = self.evaluate()

    def is_solution(self):
        return self.fitness == self.max_fitness

    def __repr__(self):
        return f"Individual(genes={self.genes}, fitness={self.fitness}/{self.max_fitness})"


# what the GA returns after a run
class GAResult:

    def __init__(self, best, generations, solved, best_history, avg_history, elapsed):
        self.best = best
        self.generations = generations
        self.solved = solved
        self.best_history = best_history
        self.avg_history = avg_history
        self.elapsed = elapsed


# main GA attributes like Lab 3: number of generations, population size,
# number of genes (n), crossover probability and mutation probability
class GeneticAlgorithm:

    def __init__(self, n, population_size=100, max_generations=1000,
                 crossover_rate=0.9, mutation_rate=0.2,
                 tournament_size=3, elitism=2, stagnation_limit=50, seed=None):
        self.n = n
        self.population_size = population_size
        self.max_generations = max_generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.tournament_size = tournament_size
        self.elitism = elitism
        self.stagnation_limit = stagnation_limit
        if seed is not None:
            random.seed(seed)
        self.population = []

    def initialize_population(self):
        self.population = [Individual(self.n) for _ in range(self.population_size)]

    def tournament_selection(self):
        # tournament selection (Lab 3): pick k random individuals and return the best one
        contestants = random.sample(self.population, self.tournament_size)
        return max(contestants, key=lambda ind: ind.fitness)

    def order_crossover(self, p1, p2):
        # the single point crossover from Lab 3 would repeat some rows here,
        # so we use order crossover (OX): children are always valid permutations
        # crossover happens with probability crossover_rate, like pc in Lab 3
        if random.random() > self.crossover_rate:
            return Individual(self.n, p1.genes[:]), Individual(self.n, p2.genes[:])

        a, b = sorted(random.sample(range(self.n + 1), 2))
        child1 = self.ox_child(p1.genes, p2.genes, a, b)
        child2 = self.ox_child(p2.genes, p1.genes, a, b)
        return Individual(self.n, child1), Individual(self.n, child2)

    @staticmethod
    def ox_child(first, second, a, b):
        # copy first[a:b], then fill the rest with the missing genes
        # in the order they appear in second (starting after b)
        n = len(first)
        child = [None] * n
        child[a:b] = first[a:b]
        kept = set(first[a:b])
        pos = b % n
        for gene in second[b:] + second[:b]:
            if gene not in kept:
                child[pos] = gene
                pos = (pos + 1) % n
        return child

    def mutate(self, individual):
        individual.mutate_swap(self.mutation_rate)

    def best_individual(self):
        return max(self.population, key=lambda ind: ind.fitness)

    def average_fitness(self):
        return sum(ind.fitness for ind in self.population) / len(self.population)

    def run(self, verbose=True):
        start = time.time()
        self.initialize_population()
        best_history = []
        avg_history = []
        best_ever = self.best_individual()
        last_improvement = 0

        for gen in range(self.max_generations + 1):
            best = self.best_individual()
            if best.fitness > best_ever.fitness:
                best_ever = best
                last_improvement = gen
            best_history.append(best_ever.fitness)
            avg_history.append(self.average_fitness())

            if verbose and (gen % 10 == 0 or best_ever.is_solution()):
                print(f"Generation {gen} | best fitness = {best_ever.fitness}/"
                      f"{best_ever.max_fitness} | avg = {avg_history[-1]:.2f}")

            if best_ever.is_solution():
                return GAResult(best_ever, gen, True, best_history, avg_history,
                                time.time() - start)

            # elitism (Lecture 6): keep the best individuals as they are
            ranked = sorted(self.population, key=lambda ind: ind.fitness, reverse=True)
            next_pop = [Individual(self.n, ind.genes[:]) for ind in ranked[:self.elitism]]

            while len(next_pop) < self.population_size:
                p1 = self.tournament_selection()
                p2 = self.tournament_selection()
                c1, c2 = self.order_crossover(p1, p2)
                self.mutate(c1)
                self.mutate(c2)
                next_pop.append(c1)
                if len(next_pop) < self.population_size:
                    next_pop.append(c2)

            # no improvement for a long time -> keep elites, replace the rest with random ones
            # (to avoid premature convergence, Lecture 6)
            if self.stagnation_limit and gen - last_improvement >= self.stagnation_limit:
                new_random = [Individual(self.n) for _ in range(self.population_size - self.elitism)]
                next_pop = next_pop[:self.elitism] + new_random
                last_improvement = gen

            self.population = next_pop

        return GAResult(best_ever, self.max_generations, False, best_history, avg_history,
                        time.time() - start)


# the original problem: 8x8 board, max fitness 28
class EightQueensGA(GeneticAlgorithm):

    def __init__(self, **kwargs):
        kwargs.setdefault("population_size", 50)
        kwargs.setdefault("max_generations", 1000)
        super().__init__(n=8, **kwargs)


# the extended problem: N queens on an NxN board
class NQueensGA(GeneticAlgorithm):

    def __init__(self, n, **kwargs):
        if n < 1:
            raise ValueError("N must be a positive integer.")
        if n in (2, 3):
            raise ValueError(f"The {n}-Queens problem has no solution. Choose N = 1 or N >= 4.")
        kwargs.setdefault("population_size", max(100, 10 * n))
        kwargs.setdefault("max_generations", max(1000, 100 * n))
        super().__init__(n=n, **kwargs)

    @classmethod
    def from_user_input(cls, **kwargs):
        # keep asking until the user enters a valid N
        while True:
            text = input("Enter the board size N (1 or an integer >= 4): ").strip()
            try:
                n = int(text)
            except ValueError:
                print(f"Invalid input '{text}': please enter a whole number.")
                continue
            try:
                return cls(n, **kwargs)
            except ValueError as err:
                print(f"Invalid input: {err}")


class Visualizer:

    @staticmethod
    def print_board(individual):
        n = individual.n
        for row in range(n, 0, -1):
            line = ["Q" if individual.genes[col] == row else "." for col in range(n)]
            print(" ".join(line))

    @staticmethod
    def draw_board(individual, save_path=None, show=True):
        n = individual.n
        fig, ax = plt.subplots(figsize=(6, 6))
        for col in range(n):
            for row in range(1, n + 1):
                color = "#f0d9b5" if (col + row) % 2 == 0 else "#b58863"
                ax.add_patch(plt.Rectangle((col, row - 1), 1, 1, color=color))
        for col, row in enumerate(individual.genes):
            ax.text(col + 0.5, row - 0.5, "♛", fontsize=max(8, 200 // n),
                    ha="center", va="center", color="purple")
        ax.set_xlim(0, n)
        ax.set_ylim(0, n)
        ax.set_aspect("equal")
        if n <= 26:
            ax.set_xticks([i + 0.5 for i in range(n)])
            ax.set_xticklabels([chr(ord("a") + i) for i in range(n)])
        ax.set_yticks([i + 0.5 for i in range(n)])
        ax.set_yticklabels(range(1, n + 1))
        ax.set_title(f"{n}-Queens | fitness = {individual.fitness}/{individual.max_fitness}")
        fig.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=150)
        if show:
            plt.show()
        plt.close(fig)

    # fitness vs generations plot, like plot_fitness() in the PyGAD lab (Lab 2)
    @staticmethod
    def plot_fitness(result, save_path=None, show=True):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        gens = range(len(result.best_history))
        ax.plot(gens, result.best_history, label="Best fitness", linewidth=2)
        ax.plot(gens, result.avg_history, label="Average fitness", linestyle="--")
        ax.axhline(result.best.max_fitness, color="green", linestyle=":", label="Max fitness")
        ax.set_xlabel("Generation")
        ax.set_ylabel("Fitness")
        ax.set_title("Best fitness across generations")
        ax.legend(loc="lower right")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=150)
        if show:
            plt.show()
        plt.close(fig)


def report(result, prefix):
    best = result.best
    print("\n" + "=" * 50)
    if result.solved:
        print("Solved!")
    else:
        print("No perfect solution found within the generation limit.")
    print(f"Best chromosome   : {best.genes}")
    print(f"Fitness value     : {best.fitness} / {best.max_fitness}")
    print(f"Generations used  : {result.generations}")
    print(f"Time              : {result.elapsed:.3f} s")
    print("=" * 50)
    Visualizer.print_board(best)
    Visualizer.draw_board(best, save_path=f"{prefix}_board.png")
    Visualizer.plot_fitness(result, save_path=f"{prefix}_fitness.png")


def main():
    print("Queens problem with a Genetic Algorithm")
    print("1) Eight Queens (8x8)")
    print("2) N-Queens (choose N)")
    while True:
        choice = input("Choose 1 or 2: ").strip()
        if choice in ("1", "2"):
            break
        print("Invalid choice. Please enter 1 or 2.")

    if choice == "2":
        ga = NQueensGA.from_user_input()
        prefix = f"{ga.n}_queens"
    else:
        ga = EightQueensGA()
        prefix = "8_queens"

    result = ga.run()
    report(result, prefix)


if __name__ == "__main__":
    main()
