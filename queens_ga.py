import random
import time
from dataclasses import dataclass, field
from typing import List, Optional

import matplotlib.pyplot as plt



class Individual:
    """A single candidate solution (chromosome)."""

    def __init__(self, n: int, genes: Optional[List[int]] = None):
        self.n = n
        self.genes = genes if genes is not None else random.sample(range(1, n + 1), n)
        self.fitness = self.evaluate()

    @property
    def max_fitness(self) -> int:
        return self.n * (self.n - 1) // 2

    def diagonal_conflicts(self) -> int:
        conflicts = 0
        for i in range(self.n):
            for j in range(i + 1, self.n):
                if abs(self.genes[i] - self.genes[j]) == j - i:
                    conflicts += 1
        return conflicts

    def evaluate(self) -> int:
        """Fitness = max possible pairs - diagonal conflicts."""
        return self.max_fitness - self.diagonal_conflicts()

    def mutate_swap(self, mutation_rate: float) -> None:
        """Swap mutation: exchange two random genes (keeps the permutation valid)."""
        if self.n >= 2 and random.random() < mutation_rate:
            i, j = random.sample(range(self.n), 2)
            self.genes[i], self.genes[j] = self.genes[j], self.genes[i]
            self.fitness = self.evaluate()

    def is_solution(self) -> bool:
        return self.fitness == self.max_fitness

    def __repr__(self) -> str:
        return f"Individual(genes={self.genes}, fitness={self.fitness}/{self.max_fitness})"



@dataclass
class GAResult:
    best: Individual
    generations: int                  
    solved: bool
    best_history: List[int] = field(default_factory=list)
    avg_history: List[float] = field(default_factory=list)
    elapsed: float = 0.0



class GeneticAlgorithm:
    """Generic GA engine for the N-Queens permutation encoding."""

    def __init__(self, n: int, population_size: int = 100, max_generations: int = 1000,
                 crossover_rate: float = 0.9, mutation_rate: float = 0.2,
                 tournament_size: int = 3, elitism: int = 2, stagnation_limit: Optional[int] = 50,
                 seed: Optional[int] = None):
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
        self.population: List[Individual] = []

    def initialize_population(self) -> None:
        self.population = [Individual(self.n) for _ in range(self.population_size)]

    def tournament_selection(self) -> Individual:
        """Pick k random individuals, the fittest one becomes a parent."""
        contestants = random.sample(self.population, self.tournament_size)
        return max(contestants, key=lambda ind: ind.fitness)

    def order_crossover(self, p1: Individual, p2: Individual):
        """
        Order Crossover (OX) - designed for permutations.
        A slice of parent 1 is copied to the child; the remaining positions are filled
        (starting after the second cut point, wrapping around) with the missing genes
        in the order they appear in parent 2, read from the same starting point.
        The children are therefore always valid permutations.
        """
        if random.random() > self.crossover_rate:
            return Individual(self.n, p1.genes[:]), Individual(self.n, p2.genes[:])

        a, b = sorted(random.sample(range(self.n + 1), 2))
        return (Individual(self.n, self.ox_child(p1.genes, p2.genes, a, b)),
                Individual(self.n, self.ox_child(p2.genes, p1.genes, a, b)))

    @staticmethod
    def ox_child(first: List[int], second: List[int], a: int, b: int) -> List[int]:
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

   
    def mutate(self, individual: Individual) -> None:
        individual.mutate_swap(self.mutation_rate)

    def best_individual(self) -> Individual:
        return max(self.population, key=lambda ind: ind.fitness)

    def average_fitness(self) -> float:
        return sum(ind.fitness for ind in self.population) / len(self.population)

    def run(self, verbose: bool = True) -> GAResult:
        start = time.time()
        self.initialize_population()
        best_history, avg_history = [], []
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
                print(f"Generation {gen:4d} | best fitness = {best_ever.fitness}/"
                      f"{best_ever.max_fitness} | avg = {avg_history[-1]:.2f}")

            if best_ever.is_solution():
                return GAResult(best_ever, gen, True, best_history, avg_history,
                                time.time() - start)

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

            if self.stagnation_limit and gen - last_improvement >= self.stagnation_limit:
                next_pop = next_pop[:self.elitism] + [Individual(self.n)
                                                      for _ in range(self.population_size - self.elitism)]
                last_improvement = gen

            self.population = next_pop

        return GAResult(best_ever, self.max_generations, False, best_history, avg_history,
                        time.time() - start)



class EightQueensGA(GeneticAlgorithm):
    """Classic Eight Queens problem (8x8 board, 8 queens, max fitness = 28)."""

    def __init__(self, **kwargs):
        kwargs.setdefault("population_size", 50)
        kwargs.setdefault("max_generations", 1000)
        super().__init__(n=8, **kwargs)


class NQueensGA(GeneticAlgorithm):
    def __init__(self, n: int, **kwargs):
        if n < 1:
            raise ValueError("N must be a positive integer.")
        if n in (2, 3):
            raise ValueError(f"The {n}-Queens problem has no solution. Choose N = 1 or N >= 4.")
        kwargs.setdefault("population_size", max(100, 10 * n))
        kwargs.setdefault("max_generations", max(1000, 100 * n))
        super().__init__(n=n, **kwargs)

    @classmethod
    def from_user_input(cls, **kwargs) -> "NQueensGA":
        """Keep asking until the user enters a valid board size N."""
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
    def print_board(individual: Individual) -> None:
        n = individual.n
        for row in range(n, 0, -1):
            line = ["Q" if individual.genes[col] == row else "." for col in range(n)]
            print(" ".join(line))

    @staticmethod
    def draw_board(individual: Individual, save_path: Optional[str] = None, show: bool = True) -> None:
        n = individual.n
        fig, ax = plt.subplots(figsize=(6, 6))
        for col in range(n):
            for row in range(1, n + 1):
                color = "#f0d9b5" if (col + row) % 2 == 0 else "#b58863"
                ax.add_patch(plt.Rectangle((col, row - 1), 1, 1, color=color))
        for col, row in enumerate(individual.genes):
            ax.text(col + 0.5, row - 0.5, "\u265B", fontsize=max(8, 200 // n),
                    ha="center", va="center", color="#7b1fa2")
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

    @staticmethod
    def plot_fitness(result: GAResult, save_path: Optional[str] = None, show: bool = True) -> None:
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



def report(result: GAResult, prefix: str) -> None:
    best = result.best
    print("\n" + "=" * 50)
    print("Solved!" if result.solved else "No perfect solution found within the generation limit.")
    print(f"Best chromosome   : {best.genes}")
    print(f"Fitness value     : {best.fitness} / {best.max_fitness}")
    print(f"Generations used  : {result.generations}")
    print(f"Time              : {result.elapsed:.3f} s")
    print("=" * 50)
    Visualizer.print_board(best)
    Visualizer.draw_board(best, save_path=f"{prefix}_board.png")
    Visualizer.plot_fitness(result, save_path=f"{prefix}_fitness.png")


def main() -> None:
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
