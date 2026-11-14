"""Algorytmy rojowe (interfejs wsadowy), bez zależności od SUMO i Qt.

evaluate_batch(lista_wektorów) -> lista_wyników
bounds = (lo, hi), każde skalarem albo tablicą o długości dims
"""
import numpy as np


def sparse_perturb(vector, noise, groups, dims):
    """Perturbuje tylko 1-3 losowe skrzyżowania naraz (groups = zakresy współrzędnych skrzyżowań).
    Zmiana wszystkich faz naraz prawie zawsze pogarsza wynik, a poprawa na jednym skrzyżowaniu ginie
    w szumie pozostałych."""
    out = np.array(vector, dtype=float)
    if not groups:
        return out + np.random.uniform(-noise, noise, size=dims)
    k = np.random.randint(1, min(3, len(groups)) + 1)
    for gi in np.random.choice(len(groups), size=k, replace=False):
        g = groups[gi]
        # grupa to zakres (a, b) albo tablica indeksów wszystkich współrzędnych jednego skrzyżowania
        idx = np.arange(g[0], g[1]) if isinstance(g, tuple) else np.asarray(g, dtype=int)
        out[idx] += np.random.uniform(-noise, noise, size=len(idx))
    return out


def seed_population(n_individuals, dims, bounds, start_vector, seed_noise, n_random, groups=None):
    lo, hi = bounds
    population = []
    for i in range(n_individuals):
        if i < n_individuals - n_random:
            ind = sparse_perturb(start_vector, seed_noise, groups, dims)
        else:
            ind = np.random.uniform(lo, hi, size=dims)
        population.append(np.clip(ind, lo, hi))
    return np.array(population)


def should_stop(best_score, previous_score, same_count, patience=4):
    """Zwraca (stop, same_count, previous_score). patience=0 wyłącza wczesne zatrzymanie."""
    if patience and same_count > patience:
        return True, same_count, previous_score
    if previous_score == best_score:
        same_count += 1
    else:
        same_count = 1
        previous_score = best_score
    return False, same_count, previous_score


def project_sum(values, lo, hi, total):
    """Najbliższy (euklidesowo) wektor mieszczący się w [lo, hi] i mający zadaną sumę.
    Służy do utrzymania stałej długości cyklu: suma czasów faz zielonych skrzyżowania się nie zmienia."""
    values, lo, hi = (np.asarray(x, dtype=float) for x in (values, lo, hi))
    total = min(max(float(total), lo.sum()), hi.sum())
    a, b = (lo - values).min() - 1.0, (hi - values).max() + 1.0     # przesunięcie lambda
    for _ in range(60):
        mid = (a + b) / 2.0
        if np.clip(values + mid, lo, hi).sum() < total:
            a = mid
        else:
            b = mid
    return np.clip(values + (a + b) / 2.0, lo, hi)


# ---------- parametry specyficzne dla algorytmów ----------
# Wszystkie są opcjonalne w cfg; wartości domyślne odtwarzają dotychczasowe zachowanie algorytmów.
ALGO_DEFAULTS = {
    "pso_w0": 0.5,             # inercja na początku
    "pso_w1": 0.5,             # inercja na końcu (liniowo od pso_w0 do pso_w1)
    "pso_neighbors": 0,        # promień sąsiedztwa pierścieniowego (0 = topologia globalna)
    "pso_stagnation": 0,       # po ilu iteracjach bez poprawy cząstka dostaje nową losową pozycję (0 = wyłączone)
    "abc_limit": 5,            # ile nieudanych prób źródła, zanim zostanie porzucone
    "abc_scout_random": 0.0,   # % zwiadowców losujących w całym zakresie (reszta wokół punktu startowego)
    "fa_alpha": 5.0,           # początkowa siła losowego kroku
    "fa_decay": 0.97,          # mnożnik alfa na iterację
    "fa_gamma": 0.001,         # pochłanianie światła (większe = bardziej lokalne przyciąganie)
    "aco_q": 0.3,              # większe = mniej zachłanny wybór z archiwum
    "aco_xi": 0.6,             # większe = szersze próbkowanie
    "aco_archive": 0,          # rozmiar archiwum (0 = liczba osobników)
}
ALGO_PARAMS = {
    "PSO": ("pso_w0", "pso_w1", "pso_neighbors", "pso_stagnation"),
    "ABC": ("abc_limit", "abc_scout_random"),
    "FA": ("fa_alpha", "fa_decay", "fa_gamma"),
    "ACO": ("aco_q", "aco_xi", "aco_archive"),
}


def algo_param(cfg, key):
    return cfg.get(key, ALGO_DEFAULTS[key])


def describe_algo_params(name, cfg):
    """Tekst z parametrami wybranego algorytmu (do logów i raportów)."""
    return ", ".join(f"{k}={algo_param(cfg, k):g}" for k in ALGO_PARAMS[name])


def _pso_guides(pbest, pbest_score, gbest, radius):
    """Punkt, do którego przyciągana jest każda cząstka: globalny najlepszy (radius = 0) albo najlepsza
    pozycja własna w sąsiedztwie pierścieniowym o danym promieniu (wolniej zbiega, mniej utyka)."""
    n = len(pbest)
    if radius <= 0 or 2 * radius + 1 >= n:
        return np.tile(gbest, (n, 1))
    offsets = np.arange(-radius, radius + 1)
    guides = np.empty_like(pbest)
    for i in range(n):
        idx = (i + offsets) % n
        guides[i] = pbest[idx[np.argmin(pbest_score[idx])]]
    return guides


def run_pso(evaluate_batch, dims, bounds, start_vector, start_score, cfg, on_iteration):
    lo, hi = bounds
    n = cfg["n"]
    iterations = cfg["iterations"]
    w0, w1 = algo_param(cfg, "pso_w0"), algo_param(cfg, "pso_w1")
    radius = int(algo_param(cfg, "pso_neighbors"))
    stagnation = int(algo_param(cfg, "pso_stagnation"))
    # Populacja startowa zmienia tylko kilka skrzyżowań naraz (sparse_perturb), a rój przyciąga najlepszy
    # znany wynik, łącznie z ustawieniami bazowymi: gdy baza jest już dobra, rój szuka wokół niej.
    particles = seed_population(n, dims, bounds, start_vector, cfg["noise"], cfg["n_random"], cfg.get("groups"))
    velocities = np.zeros((n, dims))
    personal_best = particles.copy()
    personal_best_score = np.full(n, np.inf)
    stale = np.zeros(n, dtype=int)
    global_best, global_best_score = start_vector.copy(), start_score
    previous_score, same_count = np.inf, 1

    for it in range(iterations):
        scores = evaluate_batch(list(particles))
        for i, score in enumerate(scores):
            if score < personal_best_score[i]:
                personal_best[i], personal_best_score[i] = particles[i].copy(), score
                stale[i] = 0
            else:
                stale[i] += 1
            if score < global_best_score:
                global_best, global_best_score = particles[i].copy(), score

        guides = _pso_guides(personal_best, personal_best_score, global_best, radius)
        w = w0 + (w1 - w0) * it / max(iterations - 1, 1)       # inercja zmienia się liniowo
        r1 = np.random.rand(n, dims)
        r2 = np.random.rand(n, dims)
        velocities = (w * velocities
                      + 1.5 * r1 * (personal_best - particles)
                      + 1.5 * r2 * (guides - particles))
        particles = np.clip(particles + velocities, lo, hi)

        if stagnation:
            # cząstki, które od dawna nie poprawiły swojego wyniku, dostają nową losową pozycję;
            # globalny najlepszy jest przechowywany osobno, więc nie ginie
            for i in np.where(stale >= stagnation)[0]:
                particles[i] = np.random.uniform(lo, hi, size=dims)
                velocities[i] = 0.0
                personal_best[i], personal_best_score[i], stale[i] = particles[i].copy(), np.inf, 0

        stop, same_count, previous_score = should_stop(global_best_score, previous_score, same_count,
                                                       cfg.get("patience", 4))
        on_iteration(it + 1, iterations, global_best_score, global_best)
        if stop:
            break
    return global_best, global_best_score


def run_abc(evaluate_batch, dims, bounds, start_vector, start_score, cfg, on_iteration):
    lo, hi = bounds
    n = cfg["n"]
    limit = int(algo_param(cfg, "abc_limit"))
    scout_random = algo_param(cfg, "abc_scout_random") / 100.0
    food = seed_population(n, dims, bounds, start_vector, cfg["noise"], cfg["n_random"], cfg.get("groups"))
    scores = np.array(evaluate_batch(list(food)), dtype=float)
    trials = np.zeros(n, dtype=int)
    best_idx = int(np.argmin(scores))
    if scores[best_idx] < start_score:
        global_best, global_best_score = food[best_idx].copy(), scores[best_idx]
    else:
        global_best, global_best_score = start_vector.copy(), start_score
    previous_score, same_count = np.inf, 1

    for it in range(cfg["iterations"]):
        for phase in ("employed", "onlooker"):
            if phase == "employed":
                indices = np.arange(n)
            else:
                # prawdopodobieństwa znormalizowane do rozrzutu wyników; surowe różnice rzędu
                # setek sekund zamieniłyby wybór pszczół obserwatorek w czysto zachłanny
                rel = (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)
                fitness = 1.0 / (1.0 + 5.0 * rel)
                indices = np.random.choice(n, size=n, p=fitness / fitness.sum())

            candidates = []
            for i in indices:
                k = np.random.choice([j for j in range(n) if j != i])
                phi = np.random.uniform(-1, 1, size=dims)
                candidates.append(np.clip(food[i] + phi * (food[i] - food[k]), lo, hi))
            for i, cand, cs in zip(indices, candidates, evaluate_batch(candidates)):
                if cs < scores[i]:
                    food[i], scores[i], trials[i] = cand, cs, 0
                else:
                    trials[i] += 1

        # zwiadowczynie: porzucone źródła zastępujemy nowymi; część losuje w całym zakresie,
        # reszta wokół punktu startowego
        exhausted = [i for i in range(n) if trials[i] > limit]
        if exhausted:
            fresh = []
            for _ in exhausted:
                if scout_random > 0 and np.random.rand() < scout_random:
                    fresh.append(np.random.uniform(lo, hi, size=dims))
                else:
                    fresh.append(np.clip(sparse_perturb(start_vector, cfg["noise"], cfg.get("groups"), dims), lo, hi))
            for i, vec, s in zip(exhausted, fresh, evaluate_batch(fresh)):
                food[i], scores[i], trials[i] = vec, s, 0

        best_idx = int(np.argmin(scores))
        if scores[best_idx] < global_best_score:
            global_best, global_best_score = food[best_idx].copy(), scores[best_idx]

        stop, same_count, previous_score = should_stop(global_best_score, previous_score, same_count, cfg.get("patience", 4))
        on_iteration(it + 1, cfg["iterations"], global_best_score, global_best)
        if stop:
            break
    return global_best, global_best_score


def run_fa(evaluate_batch, dims, bounds, start_vector, start_score, cfg, on_iteration):
    lo, hi = bounds
    n = cfg["n"]
    alpha, gamma, decay = algo_param(cfg, "fa_alpha"), algo_param(cfg, "fa_gamma"), algo_param(cfg, "fa_decay")
    beta0 = 1.0
    fireflies = seed_population(n, dims, bounds, start_vector, cfg["noise"], cfg["n_random"], cfg.get("groups"))
    scores = np.array(evaluate_batch(list(fireflies)), dtype=float)
    best_idx = int(np.argmin(scores))
    if scores[best_idx] < start_score:
        global_best, global_best_score = fireflies[best_idx].copy(), scores[best_idx]
    else:
        global_best, global_best_score = start_vector.copy(), start_score
    previous_score, same_count = np.inf, 1

    for it in range(cfg["iterations"]):
        # wersja synchroniczna: ruchy liczone ze stanu z początku iteracji, potem jedna wspólna ocena
        old_pos, old_scores = fireflies.copy(), scores.copy()
        moved_idx, moved_pos = [], []
        for i in range(n):
            brighter = np.where(old_scores < old_scores[i])[0]
            if len(brighter) == 0:
                continue   # najjaśniejszy świetlik zostaje w miejscu
            pos = old_pos[i].copy()
            for j in brighter:
                r2 = np.sum((old_pos[i] - old_pos[j]) ** 2)
                pos += beta0 * np.exp(-gamma * r2) * (old_pos[j] - pos)
            pos += alpha * (np.random.rand(dims) - 0.5)
            moved_idx.append(i)
            moved_pos.append(np.clip(pos, lo, hi))
        if moved_pos:
            for i, vec, s in zip(moved_idx, moved_pos, evaluate_batch(moved_pos)):
                fireflies[i], scores[i] = vec, s

        best_idx = int(np.argmin(scores))
        if scores[best_idx] < global_best_score:
            global_best, global_best_score = fireflies[best_idx].copy(), scores[best_idx]
        alpha *= decay

        stop, same_count, previous_score = should_stop(global_best_score, previous_score, same_count, cfg.get("patience", 4))
        on_iteration(it + 1, cfg["iterations"], global_best_score, global_best)
        if stop:
            break
    return global_best, global_best_score


def run_aco(evaluate_batch, dims, bounds, start_vector, start_score, cfg, on_iteration):
    lo, hi = bounds
    n = cfg["n"]                                          # liczba mrówek (nowych rozwiązań na iterację)
    m = max(int(algo_param(cfg, "aco_archive")) or n, 2)  # rozmiar archiwum rozwiązań
    q, xi = algo_param(cfg, "aco_q"), algo_param(cfg, "aco_xi")
    archive = seed_population(m, dims, bounds, start_vector, cfg["noise"], cfg["n_random"], cfg.get("groups"))
    scores = np.array(evaluate_batch(list(archive)), dtype=float)
    order = np.argsort(scores)
    archive, scores = archive[order], scores[order]
    if scores[0] < start_score:
        global_best, global_best_score = archive[0].copy(), scores[0]
    else:
        global_best, global_best_score = start_vector.copy(), start_score
    ranks = np.arange(1, m + 1)
    weights = (1.0 / (q * m * np.sqrt(2 * np.pi))) * np.exp(-((ranks - 1) ** 2) / (2 * q ** 2 * m ** 2))
    weights /= weights.sum()
    previous_score, same_count = np.inf, 1

    for it in range(cfg["iterations"]):
        new_solutions = []
        for _ in range(n):
            chosen = np.random.choice(m, p=weights)
            sigma = xi * np.sum(np.abs(archive - archive[chosen]), axis=0) / (m - 1 + 1e-9)
            new_solutions.append(np.clip(np.random.normal(archive[chosen], sigma + 1e-6), lo, hi))
        new_scores = np.array(evaluate_batch(new_solutions), dtype=float)

        combined = np.vstack([archive, new_solutions])
        combined_scores = np.concatenate([scores, new_scores])
        order = np.argsort(combined_scores)[:m]
        archive, scores = combined[order], combined_scores[order]

        if scores[0] < global_best_score:
            global_best, global_best_score = archive[0].copy(), scores[0]

        stop, same_count, previous_score = should_stop(global_best_score, previous_score, same_count, cfg.get("patience", 4))
        on_iteration(it + 1, cfg["iterations"], global_best_score, global_best)
        if stop:
            break
    return global_best, global_best_score


ALGORITHMS = {"PSO": run_pso, "ABC": run_abc, "FA": run_fa, "ACO": run_aco}