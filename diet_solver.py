from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import random
import sqlite3
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy
import pandas
from cvxopt import glpk, matrix, solvers
from deap import algorithms, base, creator, tools

solvers.options["show_progress"] = False
solvers.options["glpk"] = {"msg_lev": "GLP_MSG_OFF"}
glpk.options["msg_lev"] = "GLP_MSG_OFF"

DEFAULT_SOLVER = "ga"
INFEASIBLE_FITNESS = 9e9
DEFAULT_LIMIT = 1e10
MAX_MILP_CANDIDATES = 96
MAX_GREEDY_CANDIDATES = 160


@dataclass(frozen=True)
class SolverRequest:
    nfoods: int
    exclude_food_ids: Tuple[int, ...]
    metric_nutrients: Tuple[int, ...]
    metric_weights: Tuple[float, ...]
    solver: str = DEFAULT_SOLVER


@dataclass
class SolveResult:
    solver: str
    food_ids: List[int]
    food_amounts: List[float]
    objective_value: float
    feasible: bool
    timings: Dict[str, float]
    eval_count: int


@dataclass(frozen=True)
class BaseData:
    nutrients_df: pandas.DataFrame
    nutrients: numpy.ndarray
    food_ids: numpy.ndarray
    nutrient_ids: numpy.ndarray
    nutrient_lookup: Dict[int, int]
    reqd: numpy.ndarray
    limt: numpy.ndarray
    clusters: numpy.ndarray
    food_desc: pandas.DataFrame
    nutrient_desc: pandas.DataFrame


@dataclass(frozen=True)
class ProblemData:
    nutrients: numpy.ndarray
    food_ids: numpy.ndarray
    reqd: numpy.ndarray
    limt: numpy.ndarray
    clusters: numpy.ndarray
    objective_coeffs: numpy.ndarray
    nfoods: int
    metric_nutrients: Tuple[int, ...]
    metric_weights: Tuple[float, ...]


@dataclass
class BasketEvaluation:
    status: str
    objective: float
    amounts: Optional[numpy.ndarray]


NUTRIENT_SQL = """
select
       a.food_id ,a.nutrient_id,a.amount from  nutrition as a
inner join food as b on
       a.food_id=b.id
where
       b.food_group_id not in (200,300,800,1800,2100,2200,3500,3600)
       and
       a.food_id not in (1045,1046,1047,1048,1050,1072,1112,1114,1163,1185,1188,1189,1190,
1191,1192,1193,1194,1200,1215,1226,9001,9059,9061,9062,9086,
9088,9138,9145,9172,9174,9175,9177,9192,9276,9295,9296,9301,
9311,9312,9313,9314,9315,9321,9334,9426,9427,9428,9434,9448,
9451,10802,10804,10851,10852,10853,10854,10855,10856,10857,11003,11004,
11005,11006,11022,11023,11024,11025,11104,11105,11106,11107,11108,11122,
11123,11141,11142,11145,11149,11150,11151,11152,11154,11157,11158,11190,
11199,11200,11222,11223,11224,11225,11228,11231,11232,11237,11241,11242,
11244,11245,11254,11255,11258,11259,11274,11275,11276,11277,11349,11350,
11351,11416,11417,11418,11419,11437,11438,11448,11503,11504,11505,11506,
11520,11521,11522,11523,11525,11526,11563,11587,11603,11604,11613,11614,
11616,11617,11618,11620,11621,11658,11697,11698,11700,11701,11737,11748,
11763,11766,11767,11786,11787,11788,11789,11793,11794,11802,11827,11847,
11848,11849,11852,11874,11879,11880,11881,11898,11899,11922,11925,11927,
11928,11963,11964,11984,11985,11986,11991,13166,15030,15056,15058,15069,
15098,15109,15113,15189,15190,15193,15194,15195,15198,15199,15206,15208,
15213,15215,15224,15232,15252,17144,17145,17146,17147,17148,17149,17150,
17151,17152,17153,17156,17157,17158,17159,17160,17161,17162,17163,17164,
17165,17166,17167,17168,17169,17170,17171,17172,17173,17174,17175,17176,
17177,17178,17179,17180,17181,17182,17183,17184,17267,17268,17269,17280,
17281,17282,17283,17284,17285,17286,17287,17288,17289,17290,17291,17292,
17293,17294,17295,17296,17297,17298,17299,17300,17301,17302,17303,17304,
17305,17306,17307,17308,17309,17310,17311,17312,17313,17314,17315,17316,
17317,17318,17319,17320,17321,17322,17323,17324,17325,17326,17327,17328,
17329,17330,17331,17332,17333,17334,17335,17336,17337,17338,17339,17340,
17341,17342,17343,17344,17345,17346,17347,17348,42141,42149,42258,43142,
43143,43287)
        and b.long_desc not like '%powder%'
        and b.long_desc not like '%powdered%'
        and b.long_desc not like '%flour,%'
        and b.long_desc not like '%mix%'
        and b.long_desc not like '%Mix%'
        and upper(b.long_desc) not like '%ENSURE,%'
        and upper(b.long_desc) not like '%ENSURE %'
        and b.long_desc not like '%USDA Commodity%'
        and b.long_desc not like '% flower%'
        and b.long_desc not like 'Game meat%'
        and b.long_desc not like 'Bison%'
        and b.long_desc not like '%caribou%'
        and b.long_desc not like '%Formulated bar%'
        and b.long_desc not like '%formulated bar%'
        and b.long_desc not like '%Alaska Native%'
        and b.long_desc not like 'Elk%'
        and upper(b.long_desc) not like 'COFFEE%'
        and b.long_desc not like 'Seaweed%'
        and b.long_desc not like '%Alaska Native%'
        and b.long_desc not like '%, dry'
        and b.long_desc not like '%, dry,$'
        and b.long_desc not like '%, dried'
        and b.long_desc not like '%, dried,%'
        and b.long_desc not like '%, dehydrated%'
        and b.long_desc not like '%, freeze-dried'
        and b.long_desc not like '%, freeze-dried,%'
        and b.long_desc not like 'Formulated bar,%'
        and b.long_desc not like 'Candies, %'
        and b.long_desc not like 'Water, bottled%'
        and b.long_desc not like 'Beverages,%'
        and b.long_desc not like 'Energy drink,%'
        and not ( food_group_id in (100,500,700,1000,1300,1500,1600) and
( long_desc like  '%, raw,%' or long_desc like  '%, raw' or long_desc like  '%, uncooked,%' or long_desc like  '%, uncooked' )  )
"""


def _resolve_path(relative_path: str) -> Path:
    absolute = Path("/") / relative_path
    if absolute.exists():
        return absolute
    repo_path = Path(__file__).resolve().parent / relative_path
    if repo_path.exists():
        return repo_path
    raise FileNotFoundError(relative_path)


def _series_from_csv(csv_path: Path, value_column: str, nutrient_ids: Sequence[int], default_value: float) -> numpy.ndarray:
    frame = pandas.read_csv(csv_path)
    series = pandas.Series(default_value, index=nutrient_ids, dtype="float64")
    series.loc[frame.iloc[:, 0].astype(int).tolist()] = frame[value_column].astype(float).tolist()
    return series.to_numpy(dtype="float64")


@lru_cache(maxsize=1)
def load_base_data() -> BaseData:
    db_path = _resolve_path("data/usda.sql3")
    req_path = _resolve_path("data/human_requirements.csv")
    lim_path = _resolve_path("data/human_limits.csv")
    cluster_path = _resolve_path("clust.pkl")

    conn = sqlite3.connect(str(db_path))
    try:
        tmp = pandas.read_sql(NUTRIENT_SQL, conn)
        nutrients_df = tmp.pivot(index="food_id", columns="nutrient_id", values="amount").fillna(0.0).astype("float64")
        nutrient_ids = nutrients_df.columns.to_numpy(dtype=int)
        reqd = _series_from_csv(req_path, "Requirement", nutrient_ids, 0.0)
        limt = _series_from_csv(lim_path, "Limit", nutrient_ids, DEFAULT_LIMIT)
        food_desc = pandas.read_sql("select id as food_id, long_desc from food", conn, index_col="food_id")
        nutrient_desc = pandas.read_sql("select id,name from nutrient", conn, index_col="id")
    finally:
        conn.close()

    clusters = pandas.read_pickle(cluster_path).astype(int)
    if len(clusters) != nutrients_df.shape[0]:
        raise ValueError("cluster assignment count does not match food count")

    return BaseData(
        nutrients_df=nutrients_df,
        nutrients=nutrients_df.to_numpy(dtype="float64"),
        food_ids=nutrients_df.index.to_numpy(dtype=int),
        nutrient_ids=nutrient_ids,
        nutrient_lookup={int(nutrient_id): idx for idx, nutrient_id in enumerate(nutrient_ids)},
        reqd=reqd,
        limt=limt,
        clusters=numpy.asarray(clusters, dtype=int),
        food_desc=food_desc,
        nutrient_desc=nutrient_desc,
    )


def build_problem(request: SolverRequest) -> ProblemData:
    base = load_base_data()
    excluded = set(request.exclude_food_ids)
    mask = numpy.array([food_id not in excluded for food_id in base.food_ids], dtype=bool)
    if not mask.any():
        raise ValueError("all foods are excluded")

    nutrients = base.nutrients[mask]
    food_ids = base.food_ids[mask]
    clusters = base.clusters[mask]
    objective_coeffs = build_objective_coeffs(base, nutrients, request.metric_nutrients, request.metric_weights)

    if request.nfoods < 1:
        raise ValueError("nfoods must be positive")
    if request.nfoods > len(food_ids):
        raise ValueError("nfoods cannot exceed the filtered food count")

    return ProblemData(
        nutrients=nutrients,
        food_ids=food_ids,
        reqd=base.reqd.copy(),
        limt=base.limt.copy(),
        clusters=clusters,
        objective_coeffs=objective_coeffs,
        nfoods=request.nfoods,
        metric_nutrients=request.metric_nutrients,
        metric_weights=request.metric_weights,
    )


def build_objective_coeffs(
    base: BaseData,
    nutrients: numpy.ndarray,
    metric_nutrients: Sequence[int],
    metric_weights: Sequence[float],
) -> numpy.ndarray:
    column_positions = []
    for nutrient_id in metric_nutrients:
        if nutrient_id not in base.nutrient_lookup:
            raise ValueError(f"unknown nutrient id: {nutrient_id}")
        column_positions.append(base.nutrient_lookup[nutrient_id])
    metric_matrix = nutrients[:, column_positions]
    return metric_matrix.dot(numpy.asarray(metric_weights, dtype="float64"))


def parse_request(data: dict) -> SolverRequest:
    if not isinstance(data, dict):
        raise ValueError("request body must be an object")
    required_keys = {"nfoods", "exclude_food_ids", "metric_nutrients", "metric_weights"}
    missing = required_keys.difference(data)
    if missing:
        raise ValueError(f"missing keys: {sorted(missing)}")

    metric_nutrients = tuple(int(value) for value in data["metric_nutrients"])
    metric_weights = tuple(float(value) for value in data["metric_weights"])
    if len(metric_nutrients) != len(metric_weights):
        raise ValueError("metric_nutrients and metric_weights must have the same length")
    if not metric_nutrients:
        raise ValueError("at least one metric nutrient is required")

    return SolverRequest(
        nfoods=int(data["nfoods"]),
        exclude_food_ids=tuple(sorted({int(value) for value in data["exclude_food_ids"]})),
        metric_nutrients=metric_nutrients,
        metric_weights=metric_weights,
        solver=str(data.get("solver", DEFAULT_SOLVER)).lower(),
    )


def solve_diet(request: SolverRequest) -> SolveResult:
    total_start = time.perf_counter()
    problem_start = time.perf_counter()
    problem = build_problem(request)
    timings = {"problem_build": time.perf_counter() - problem_start}

    solver_name = request.solver
    solve_start = time.perf_counter()
    if solver_name == "ga":
        result = solve_with_ga(problem)
    elif solver_name in {"greedy", "local_search"}:
        result = solve_with_greedy_local_search(problem)
    elif solver_name == "milp":
        result = solve_with_milp(problem)
    else:
        raise ValueError(f"unknown solver: {solver_name}")
    timings["solve"] = time.perf_counter() - solve_start
    timings["total"] = time.perf_counter() - total_start
    result.timings = timings
    return result


def _canonical_positions(positions: Iterable[int]) -> Tuple[int, ...]:
    return tuple(sorted({int(pos) for pos in positions}))


def _food_limit_upper_bounds(problem: ProblemData, positions: Sequence[int]) -> numpy.ndarray:
    finite_limits = numpy.isfinite(problem.limt) & (problem.limt < DEFAULT_LIMIT)
    finite_limit_values = problem.limt[finite_limits]
    subset = problem.nutrients[numpy.asarray(positions, dtype=int)][:, finite_limits]
    bounds = numpy.empty(len(positions), dtype="float64")
    for idx, nutrient_values in enumerate(subset):
        positive = nutrient_values > 0
        if positive.any():
            bounds[idx] = float(numpy.min(finite_limit_values[positive] / nutrient_values[positive]))
        else:
            bounds[idx] = 100.0
    return numpy.clip(bounds, 1.0, 100.0)


def solve_lp(problem: ProblemData, positions: Sequence[int], cache: Optional[Dict[Tuple[int, ...], BasketEvaluation]] = None) -> BasketEvaluation:
    key = _canonical_positions(positions)
    if not key:
        return BasketEvaluation(status="infeasible", objective=INFEASIBLE_FITNESS, amounts=None)
    if cache is not None and key in cache:
        return cache[key]

    subset = problem.nutrients[numpy.asarray(key, dtype=int)]
    if numpy.any((problem.reqd > 0) & (subset.max(axis=0) <= 0)):
        result = BasketEvaluation(status="infeasible", objective=INFEASIBLE_FITNESS, amounts=None)
        if cache is not None:
            cache[key] = result
        return result

    objective_vector = matrix(numpy.repeat(1.0, len(key)))
    g_matrix = numpy.concatenate(
        (subset.transpose(), -subset.transpose(), -numpy.eye(len(key), dtype="float64")),
        axis=0,
    ).astype("float64")
    h_vector = numpy.concatenate((problem.limt, -problem.reqd, numpy.zeros(len(key), dtype="float64"))).astype("float64")

    try:
        solution = solvers.lp(objective_vector, matrix(g_matrix), matrix(h_vector), solver="glpk")
    except Exception:
        solution = {"status": "solver_error"}

    if solution["status"] != "optimal":
        result = BasketEvaluation(status=str(solution["status"]), objective=INFEASIBLE_FITNESS, amounts=None)
    else:
        amounts = numpy.asarray(solution["x"], dtype="float64").reshape(-1)
        objective = float(amounts.dot(problem.objective_coeffs[numpy.asarray(key, dtype=int)]))
        result = BasketEvaluation(status="optimal", objective=objective, amounts=amounts)

    if cache is not None:
        cache[key] = result
    return result


def solve_relaxed_lp(problem: ProblemData, positions: Sequence[int], cache: Optional[Dict[Tuple[int, ...], float]] = None) -> float:
    key = _canonical_positions(positions)
    if not key:
        return INFEASIBLE_FITNESS
    if cache is not None and key in cache:
        return cache[key]

    subset = problem.nutrients[numpy.asarray(key, dtype=int)]
    req_mask = problem.reqd > 0
    lim_mask = numpy.isfinite(problem.limt) & (problem.limt < DEFAULT_LIMIT)
    req_indices = numpy.where(req_mask)[0]
    lim_indices = numpy.where(lim_mask)[0]

    slack_count = len(req_indices) + len(lim_indices)
    total_vars = len(key) + slack_count
    objective = numpy.zeros(total_vars, dtype="float64")
    objective[: len(key)] = problem.objective_coeffs[numpy.asarray(key, dtype=int)]

    req_weights = 1000.0 / numpy.maximum(problem.reqd[req_indices], 1.0)
    lim_weights = 1000.0 / numpy.maximum(problem.limt[lim_indices], 1.0)
    objective[len(key) : len(key) + len(req_indices)] = req_weights
    objective[len(key) + len(req_indices) :] = lim_weights

    rows = []
    rhs = []

    if len(req_indices) > 0:
        req_rows = numpy.zeros((len(req_indices), total_vars), dtype="float64")
        req_rows[:, : len(key)] = -subset[:, req_indices].transpose()
        for offset, _ in enumerate(req_indices):
            req_rows[offset, len(key) + offset] = -1.0
        rows.extend(req_rows)
        rhs.extend((-problem.reqd[req_indices]).tolist())

    if len(lim_indices) > 0:
        lim_rows = numpy.zeros((len(lim_indices), total_vars), dtype="float64")
        lim_rows[:, : len(key)] = subset[:, lim_indices].transpose()
        for offset, _ in enumerate(lim_indices):
            lim_rows[offset, len(key) + len(req_indices) + offset] = -1.0
        rows.extend(lim_rows)
        rhs.extend(problem.limt[lim_indices].tolist())

    nonnegative_rows = -numpy.eye(total_vars, dtype="float64")
    rows.extend(nonnegative_rows)
    rhs.extend([0.0] * total_vars)

    try:
        solution = solvers.lp(matrix(objective), matrix(numpy.asarray(rows, dtype="float64")), matrix(numpy.asarray(rhs, dtype="float64")), solver="glpk")
    except Exception:
        value = INFEASIBLE_FITNESS
    else:
        if solution["status"] != "optimal":
            value = INFEASIBLE_FITNESS
        else:
            values = numpy.asarray(solution["x"], dtype="float64").reshape(-1)
            value = float(objective.dot(values))

    if cache is not None:
        cache[key] = value
    return value


def heuristic_scores(problem: ProblemData) -> numpy.ndarray:
    req_mask = problem.reqd > 0
    lim_mask = numpy.isfinite(problem.limt) & (problem.limt < DEFAULT_LIMIT)

    req_score = numpy.zeros(problem.nutrients.shape[0], dtype="float64")
    if req_mask.any():
        normalized = problem.nutrients[:, req_mask] / numpy.maximum(problem.reqd[req_mask], 1e-9)
        req_score = numpy.clip(normalized, 0.0, 1.0).sum(axis=1)

    lim_penalty = numpy.zeros(problem.nutrients.shape[0], dtype="float64")
    if lim_mask.any():
        normalized = problem.nutrients[:, lim_mask] / numpy.maximum(problem.limt[lim_mask], 1e-9)
        lim_penalty = numpy.clip(normalized, 0.0, None).sum(axis=1)

    objective = problem.objective_coeffs.astype("float64")
    objective_span = objective.max() - objective.min()
    if objective_span > 0:
        objective_score = (objective.max() - objective) / objective_span
    else:
        objective_score = numpy.ones_like(objective)

    return req_score + 0.35 * objective_score - 0.15 * lim_penalty


def candidate_subset(problem: ProblemData, limit: int) -> numpy.ndarray:
    scores = heuristic_scores(problem)
    objective_order = numpy.argsort(problem.objective_coeffs)
    heuristic_order = numpy.argsort(scores)[::-1]

    selected: List[int] = []
    seen = set()

    def add_positions(positions: Iterable[int], per_source_limit: Optional[int] = None) -> None:
        count = 0
        for position in positions:
            position = int(position)
            if position in seen:
                continue
            selected.append(position)
            seen.add(position)
            count += 1
            if len(selected) >= limit:
                return
            if per_source_limit is not None and count >= per_source_limit:
                return

    add_positions(heuristic_order, per_source_limit=min(limit, max(24, limit // 2)))
    add_positions(objective_order, per_source_limit=min(limit, max(24, limit // 3)))

    req_mask = numpy.where(problem.reqd > 0)[0]
    for nutrient_index in req_mask.tolist():
        nutrient_order = numpy.argsort(problem.nutrients[:, nutrient_index])[::-1]
        add_positions(nutrient_order, per_source_limit=8)
        if len(selected) >= limit:
            break

    if len(selected) < limit:
        add_positions(heuristic_order)
    return numpy.asarray(selected[:limit], dtype=int)


def _filtered_cluster_members(problem: ProblemData) -> Dict[int, numpy.ndarray]:
    members: Dict[int, numpy.ndarray] = {}
    for cluster_id in numpy.unique(problem.clusters):
        positions = numpy.where(problem.clusters == cluster_id)[0]
        if len(positions) > 0:
            members[int(cluster_id)] = positions
    return members


def _seed_population(problem: ProblemData, population_size: int) -> List[List[int]]:
    members = _filtered_cluster_members(problem)
    cluster_ids = list(members)
    if not cluster_ids:
        return [random.sample(range(problem.nutrients.shape[0]), problem.nfoods) for _ in range(population_size)]

    population = []
    probabilities = [1.0 / len(cluster_ids)] * len(cluster_ids)
    for _ in range(population_size):
        counts = numpy.random.multinomial(problem.nfoods, probabilities)
        basket: List[int] = []
        for cluster_index, count in enumerate(counts):
            if count == 0:
                continue
            positions = members[cluster_ids[cluster_index]]
            replace = len(positions) < count
            basket.extend(numpy.random.choice(positions, count, replace=replace).astype(int).tolist())
        while len(basket) < problem.nfoods:
            basket.append(random.randrange(problem.nutrients.shape[0]))
        population.append(basket[: problem.nfoods])
    return population


def _ensure_deap_types() -> None:
    if not hasattr(creator, "DietFitnessMin"):
        creator.create("DietFitnessMin", base.Fitness, weights=(-1.0,))
    if not hasattr(creator, "DietIndividual"):
        creator.create("DietIndividual", list, fitness=creator.DietFitnessMin)


def solve_with_ga(problem: ProblemData) -> SolveResult:
    _ensure_deap_types()

    population_size = min(max(96, problem.nfoods * 24), 192)
    generations = 18
    stagnation_limit = 5
    toolbox = base.Toolbox()
    cache: Dict[Tuple[int, ...], BasketEvaluation] = {}
    eval_count = 0

    def evaluate_individual(individual: Sequence[int]) -> Tuple[float]:
        nonlocal eval_count
        eval_count += 1
        return (solve_lp(problem, individual, cache).objective,)

    toolbox.register("attr_foodid", random.randrange, problem.nutrients.shape[0])
    toolbox.register("individual", tools.initRepeat, creator.DietIndividual, toolbox.attr_foodid, problem.nfoods)
    toolbox.register("mate", tools.cxTwoPoint)
    toolbox.register("mutate", tools.mutUniformInt, low=0, up=problem.nutrients.shape[0] - 1, indpb=0.15)
    toolbox.register("select", tools.selTournament, tournsize=4)
    toolbox.register("evaluate", evaluate_individual)

    population = [creator.DietIndividual(values) for values in _seed_population(problem, population_size)]
    invalid = [individual for individual in population if not individual.fitness.valid]
    for individual, fitness in zip(invalid, map(toolbox.evaluate, invalid)):
        individual.fitness.values = fitness

    best = tools.selBest(population, 1)[0]
    best_score = best.fitness.values[0]
    stagnation = 0

    for _ in range(generations):
        offspring = toolbox.select(population, len(population))
        offspring = list(map(toolbox.clone, offspring))
        offspring = algorithms.varAnd(offspring, toolbox, cxpb=0.45, mutpb=0.25)
        invalid = [individual for individual in offspring if not individual.fitness.valid]
        for individual, fitness in zip(invalid, map(toolbox.evaluate, invalid)):
            individual.fitness.values = fitness
        population = offspring
        generation_best = tools.selBest(population, 1)[0]
        generation_score = generation_best.fitness.values[0]
        if generation_score + 1e-9 < best_score:
            best = creator.DietIndividual(generation_best)
            best.fitness.values = generation_best.fitness.values
            best_score = generation_score
            stagnation = 0
        else:
            stagnation += 1
            if stagnation >= stagnation_limit:
                break

    final_eval = solve_lp(problem, best, cache)
    food_positions = list(_canonical_positions(best))
    if final_eval.amounts is None:
        return SolveResult(solver="ga", food_ids=[], food_amounts=[], objective_value=INFEASIBLE_FITNESS, feasible=False, timings={}, eval_count=eval_count)
    return SolveResult(
        solver="ga",
        food_ids=[int(problem.food_ids[pos]) for pos in food_positions],
        food_amounts=[float(round(value, 5)) for value in final_eval.amounts.tolist()],
        objective_value=float(final_eval.objective),
        feasible=True,
        timings={},
        eval_count=eval_count,
    )


def solve_with_greedy_local_search(problem: ProblemData) -> SolveResult:
    cache: Dict[Tuple[int, ...], BasketEvaluation] = {}
    relaxed_cache: Dict[Tuple[int, ...], float] = {}
    eval_count = 0
    shortlist = candidate_subset(problem, MAX_GREEDY_CANDIDATES)

    def evaluate_positions(positions: Sequence[int]) -> BasketEvaluation:
        nonlocal eval_count
        eval_count += 1
        return solve_lp(problem, positions, cache)

    def partial_cost(positions: Sequence[int]) -> float:
        nonlocal eval_count
        eval_count += 1
        return solve_relaxed_lp(problem, positions, relaxed_cache)

    beam_width = 12
    expansion_pool = shortlist[: min(64, len(shortlist))]
    beam: List[List[int]] = [[int(position)] for position in expansion_pool[:beam_width]]
    for _ in range(1, problem.nfoods):
        expanded: List[Tuple[float, List[int]]] = []
        seen = set()
        for basket in beam:
            for candidate in expansion_pool:
                candidate = int(candidate)
                if candidate in basket:
                    continue
                trial = basket + [candidate]
                key = _canonical_positions(trial)
                if key in seen:
                    continue
                seen.add(key)
                expanded.append((partial_cost(trial), trial))
        expanded.sort(key=lambda item: item[0])
        beam = [basket for _, basket in expanded[:beam_width]]

    best_positions: List[int] = []
    best_eval = BasketEvaluation(status="infeasible", objective=INFEASIBLE_FITNESS, amounts=None)
    for basket in beam:
        basket_eval = evaluate_positions(basket)
        if basket_eval.objective < best_eval.objective:
            best_positions = basket
            best_eval = basket_eval

    if not best_positions:
        best_positions = shortlist[: problem.nfoods].astype(int).tolist()
        best_eval = evaluate_positions(best_positions)

    local_pool = shortlist[: min(48, len(shortlist))]
    improved = True
    while improved:
        improved = False
        for index in range(len(best_positions)):
            current_food = best_positions[index]
            for candidate in local_pool:
                candidate = int(candidate)
                if candidate == current_food or candidate in best_positions:
                    continue
                trial = list(best_positions)
                trial[index] = candidate
                trial_eval = evaluate_positions(trial)
                if trial_eval.objective + 1e-9 < best_eval.objective:
                    best_positions = trial
                    best_eval = trial_eval
                    improved = True
                    break
            if improved:
                break

    if best_eval.amounts is None:
        return SolveResult(solver="greedy", food_ids=[], food_amounts=[], objective_value=INFEASIBLE_FITNESS, feasible=False, timings={}, eval_count=eval_count)
    food_positions = list(_canonical_positions(best_positions))
    return SolveResult(
        solver="greedy",
        food_ids=[int(problem.food_ids[pos]) for pos in food_positions],
        food_amounts=[float(round(value, 5)) for value in best_eval.amounts.tolist()],
        objective_value=float(best_eval.objective),
        feasible=True,
        timings={},
        eval_count=eval_count,
    )


def solve_with_milp(problem: ProblemData) -> SolveResult:
    eval_count = 0
    for candidate_limit in (MAX_MILP_CANDIDATES, 144, 192):
        positions = candidate_subset(problem, candidate_limit)
        subset = problem.nutrients[positions]
        nfoods = len(positions)
        x_count = nfoods
        z_offset = x_count
        total_vars = x_count + nfoods
        bounds = _food_limit_upper_bounds(problem, positions)
        eval_count += 1

        c = numpy.concatenate((problem.objective_coeffs[positions], numpy.zeros(nfoods, dtype="float64")))
        rows = []
        rhs = []

        rows.extend(numpy.hstack((subset.transpose(), numpy.zeros((subset.shape[1], nfoods), dtype="float64"))))
        rhs.extend(problem.limt.tolist())
        rows.extend(numpy.hstack((-subset.transpose(), numpy.zeros((subset.shape[1], nfoods), dtype="float64"))))
        rhs.extend((-problem.reqd).tolist())

        link_rows = numpy.zeros((nfoods, total_vars), dtype="float64")
        for idx, bound in enumerate(bounds):
            link_rows[idx, idx] = 1.0
            link_rows[idx, z_offset + idx] = -float(bound)
        rows.extend(link_rows)
        rhs.extend([0.0] * nfoods)

        nonnegative_rows = numpy.zeros((nfoods, total_vars), dtype="float64")
        for idx in range(nfoods):
            nonnegative_rows[idx, idx] = -1.0
        rows.extend(nonnegative_rows)
        rhs.extend([0.0] * nfoods)

        cardinality_row = numpy.zeros((1, total_vars), dtype="float64")
        cardinality_row[0, z_offset:] = 1.0
        rows.extend(cardinality_row)
        rhs.append(float(problem.nfoods))

        g_matrix = matrix(numpy.asarray(rows, dtype="float64"))
        h_vector = matrix(numpy.asarray(rhs, dtype="float64"))
        status, solution = glpk.ilp(matrix(c), g_matrix, h_vector, B=set(range(z_offset, total_vars)))

        if status not in {"optimal", "feasible", "undefined"} or solution is None:
            continue

        values = numpy.asarray(solution, dtype="float64").reshape(-1)
        amounts = values[:x_count]
        selected_mask = amounts > 1e-7
        selected_positions = positions[selected_mask]
        selected_amounts = amounts[selected_mask]
        if len(selected_positions) == 0:
            continue

        objective_value = float(selected_amounts.dot(problem.objective_coeffs[selected_positions]))
        return SolveResult(
            solver="milp",
            food_ids=[int(problem.food_ids[pos]) for pos in selected_positions.tolist()],
            food_amounts=[float(round(value, 5)) for value in selected_amounts.tolist()],
            objective_value=objective_value,
            feasible=True,
            timings={},
            eval_count=eval_count,
        )

    return SolveResult(solver="milp", food_ids=[], food_amounts=[], objective_value=INFEASIBLE_FITNESS, feasible=False, timings={}, eval_count=eval_count)
