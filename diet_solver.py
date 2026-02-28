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
from cvxopt import matrix, solvers
from deap import algorithms, base, creator, tools

solvers.options["show_progress"] = False
solvers.options["glpk"] = {"msg_lev": "GLP_MSG_OFF"}

INFEASIBLE_FITNESS = 9e9
DEFAULT_LIMIT = 1e10
MAX_GA_CANDIDATES = 128


@dataclass(frozen=True)
class SolverRequest:
    nfoods: int
    exclude_food_ids: Tuple[int, ...]
    metric_nutrients: Tuple[int, ...]
    metric_weights: Tuple[float, ...]


@dataclass
class SolveResult:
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
    )


def solve_diet(request: SolverRequest) -> SolveResult:
    total_start = time.perf_counter()
    problem_start = time.perf_counter()
    problem = build_problem(request)
    timings = {"problem_build": time.perf_counter() - problem_start}

    solve_start = time.perf_counter()
    result = solve_with_ga(problem)
    timings["solve"] = time.perf_counter() - solve_start
    timings["total"] = time.perf_counter() - total_start
    result.timings = timings
    return result


def _canonical_positions(positions: Iterable[int]) -> Tuple[int, ...]:
    return tuple(sorted({int(pos) for pos in positions}))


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


def _build_local_complement_graph(problem: ProblemData, shortlist: Sequence[int], top_k: int = 12) -> Dict[int, List[int]]:
    shortlist = numpy.asarray(shortlist, dtype=int)
    req_mask = problem.reqd > 0
    lim_mask = numpy.isfinite(problem.limt) & (problem.limt < DEFAULT_LIMIT)
    req_matrix = numpy.zeros((len(shortlist), 0), dtype="float64")
    lim_matrix = numpy.zeros((len(shortlist), 0), dtype="float64")
    if req_mask.any():
        req_matrix = numpy.clip(problem.nutrients[shortlist][:, req_mask] / numpy.maximum(problem.reqd[req_mask], 1e-9), 0.0, 1.0)
    if lim_mask.any():
        lim_matrix = problem.nutrients[shortlist][:, lim_mask] / numpy.maximum(problem.limt[lim_mask], 1e-9)

    graph: Dict[int, List[int]] = {}
    for idx, position in enumerate(shortlist.tolist()):
        scores = []
        deficits = 1.0 - req_matrix[idx] if req_matrix.size else numpy.zeros(0, dtype="float64")
        base_req = req_matrix[idx] if req_matrix.size else numpy.zeros(0, dtype="float64")
        base_lim = lim_matrix[idx] if lim_matrix.size else numpy.zeros(0, dtype="float64")
        for jdx, neighbor in enumerate(shortlist.tolist()):
            if idx == jdx:
                continue
            complement = float(deficits.dot(req_matrix[jdx])) if req_matrix.size else 0.0
            overlap = float(base_req.dot(req_matrix[jdx])) if req_matrix.size else 0.0
            limit_conflict = float(base_lim.dot(lim_matrix[jdx])) if lim_matrix.size else 0.0
            objective_penalty = float(max(problem.objective_coeffs[neighbor], 0.0))
            score = complement - 0.35 * overlap - 0.1 * limit_conflict - 0.01 * objective_penalty
            scores.append((score, neighbor))
        scores.sort(key=lambda item: item[0], reverse=True)
        graph[position] = [neighbor for _, neighbor in scores[:top_k]]
    return graph


def _basket_totals(problem: ProblemData, positions: Sequence[int]) -> numpy.ndarray:
    if not positions:
        return numpy.zeros(problem.nutrients.shape[1], dtype="float64")
    return problem.nutrients[numpy.asarray(positions, dtype=int)].sum(axis=0)


def _rank_candidate_additions(problem: ProblemData, positions: Sequence[int], pool: Sequence[int], limit: int) -> List[int]:
    totals = _basket_totals(problem, positions)
    deficits = numpy.clip(problem.reqd - totals, 0.0, None)
    limit_slack = numpy.clip(problem.limt - totals, 0.0, None)
    req_mask = problem.reqd > 0
    lim_mask = numpy.isfinite(problem.limt) & (problem.limt < DEFAULT_LIMIT)
    existing = set(int(value) for value in positions)
    scored: List[Tuple[float, int]] = []

    for candidate in pool:
        candidate = int(candidate)
        if candidate in existing:
            continue
        row = problem.nutrients[candidate]
        benefit = 0.0
        if req_mask.any():
            benefit = float(numpy.minimum(deficits[req_mask], row[req_mask]).sum())
        penalty = 0.0
        if lim_mask.any():
            overflow = numpy.clip(row[lim_mask] - limit_slack[lim_mask], 0.0, None)
            penalty = float(overflow.sum())
        score = benefit - 2.0 * penalty - 0.02 * float(problem.objective_coeffs[candidate])
        scored.append((score, candidate))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [candidate for _, candidate in scored[:limit]]


def _filtered_cluster_members(problem: ProblemData) -> Dict[int, numpy.ndarray]:
    members: Dict[int, numpy.ndarray] = {}
    for cluster_id in numpy.unique(problem.clusters):
        positions = numpy.where(problem.clusters == cluster_id)[0]
        if len(positions) > 0:
            members[int(cluster_id)] = positions
    return members


def _seed_population(problem: ProblemData, population_size: int) -> List[List[int]]:
    shortlist = candidate_subset(problem, min(max(32, problem.nfoods * 10), problem.nutrients.shape[0]))
    complement_graph = _build_local_complement_graph(problem, shortlist[: min(64, len(shortlist))], top_k=6)
    population: List[List[int]] = []
    seen = set()

    for start in shortlist[: min(10, len(shortlist))].tolist():
        basket = [int(start)]
        while len(basket) < problem.nfoods:
            neighbor_pool = []
            for selected in basket:
                neighbor_pool.extend(complement_graph.get(int(selected), []))
            neighbor_pool.extend(shortlist[: min(20, len(shortlist))].tolist())
            additions = _rank_candidate_additions(problem, basket, neighbor_pool, 8)
            next_food = next((int(value) for value in additions if int(value) not in basket), None)
            if next_food is None:
                additions = _rank_candidate_additions(problem, basket, shortlist.tolist(), 8)
                next_food = next((int(value) for value in additions if int(value) not in basket), None)
            if next_food is None:
                break
            basket.append(next_food)
        if len(basket) == problem.nfoods:
            key = tuple(basket)
            if key not in seen:
                population.append(basket)
                seen.add(key)
        if len(population) >= min(12, population_size // 6):
            break

    members = _filtered_cluster_members(problem)
    cluster_ids = list(members)
    if not cluster_ids:
        while len(population) < population_size:
            basket = random.sample(range(problem.nutrients.shape[0]), problem.nfoods)
            key = tuple(basket)
            if key in seen:
                continue
            population.append(basket)
            seen.add(key)
        return population

    probabilities = [1.0 / len(cluster_ids)] * len(cluster_ids)
    while len(population) < population_size:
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
        basket = basket[: problem.nfoods]
        key = tuple(basket)
        if key in seen:
            continue
        population.append(basket)
        seen.add(key)
    return population


def _build_pruned_candidate_pool(problem: ProblemData, limit: int) -> numpy.ndarray:
    primary = candidate_subset(problem, min(max(limit, 64), problem.nutrients.shape[0]))
    seed_positions = primary[: min(32, len(primary))]
    complement_graph = _build_local_complement_graph(problem, primary[: min(96, len(primary))], top_k=8)
    selected: List[int] = []
    seen = set()

    def add(values: Iterable[int], count_limit: Optional[int] = None) -> None:
        count = 0
        for value in values:
            value = int(value)
            if value in seen:
                continue
            selected.append(value)
            seen.add(value)
            count += 1
            if len(selected) >= limit:
                return
            if count_limit is not None and count >= count_limit:
                return

    add(primary[: min(48, len(primary))])
    for position in seed_positions.tolist():
        add(complement_graph.get(int(position), []), count_limit=4)
        if len(selected) >= limit:
            break
    if len(selected) < limit:
        add(primary)
    return numpy.asarray(selected[:limit], dtype=int)


def _subproblem(problem: ProblemData, positions: Sequence[int]) -> ProblemData:
    positions = numpy.asarray(positions, dtype=int)
    return ProblemData(
        nutrients=problem.nutrients[positions],
        food_ids=problem.food_ids[positions],
        reqd=problem.reqd,
        limt=problem.limt,
        clusters=problem.clusters[positions],
        objective_coeffs=problem.objective_coeffs[positions],
        nfoods=problem.nfoods,
        metric_nutrients=problem.metric_nutrients,
        metric_weights=problem.metric_weights,
    )


def _ensure_deap_types() -> None:
    if not hasattr(creator, "DietFitnessMin"):
        creator.create("DietFitnessMin", base.Fitness, weights=(-1.0,))
    if not hasattr(creator, "DietIndividual"):
        creator.create("DietIndividual", list, fitness=creator.DietFitnessMin)


def solve_with_ga(problem: ProblemData) -> SolveResult:
    _ensure_deap_types()

    population_size = min(max(84, problem.nfoods * 20), 132)
    generations = 15
    stagnation_limit = 4
    elite_count = min(4, max(2, population_size // 24))
    cache: Dict[Tuple[int, ...], BasketEvaluation] = {}
    eval_count = 0

    def run_ga_over_positions(candidate_positions: numpy.ndarray) -> Tuple[List[int], BasketEvaluation]:
        nonlocal eval_count
        reduced_problem = _subproblem(problem, candidate_positions)
        toolbox = base.Toolbox()

        def evaluate_individual(individual: Sequence[int]) -> Tuple[float]:
            nonlocal eval_count
            eval_count += 1
            actual_positions = candidate_positions[numpy.asarray(individual, dtype=int)]
            return (solve_lp(problem, actual_positions, cache).objective,)

        toolbox.register("attr_foodid", random.randrange, reduced_problem.nutrients.shape[0])
        toolbox.register("individual", tools.initRepeat, creator.DietIndividual, toolbox.attr_foodid, problem.nfoods)
        toolbox.register("mate", tools.cxTwoPoint)
        toolbox.register("mutate", tools.mutUniformInt, low=0, up=reduced_problem.nutrients.shape[0] - 1, indpb=0.15)
        toolbox.register("select", tools.selTournament, tournsize=4)
        toolbox.register("evaluate", evaluate_individual)

        population = [creator.DietIndividual(values) for values in _seed_population(reduced_problem, population_size)]
        invalid = [individual for individual in population if not individual.fitness.valid]
        for individual, fitness in zip(invalid, map(toolbox.evaluate, invalid)):
            individual.fitness.values = fitness

        best = tools.selBest(population, 1)[0]
        best_score = best.fitness.values[0]
        stagnation = 0

        for _ in range(generations):
            elites = [toolbox.clone(individual) for individual in tools.selBest(population, elite_count)]
            offspring = toolbox.select(population, len(population) - elite_count)
            offspring = list(map(toolbox.clone, offspring))
            offspring = algorithms.varAnd(offspring, toolbox, cxpb=0.45, mutpb=0.25)
            invalid = [individual for individual in offspring if not individual.fitness.valid]
            for individual, fitness in zip(invalid, map(toolbox.evaluate, invalid)):
                individual.fitness.values = fitness
            population = elites + offspring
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

        best_actual_positions = candidate_positions[numpy.asarray(best, dtype=int)]
        return list(best_actual_positions), solve_lp(problem, best_actual_positions, cache)

    candidate_pools = [min(MAX_GA_CANDIDATES, problem.nutrients.shape[0])]
    if problem.nutrients.shape[0] > MAX_GA_CANDIDATES:
        candidate_pools.append(min(256, problem.nutrients.shape[0]))
    best_positions: List[int] = []
    final_eval = BasketEvaluation(status="infeasible", objective=INFEASIBLE_FITNESS, amounts=None)

    for pool_size in candidate_pools:
        reduced_positions = _build_pruned_candidate_pool(problem, pool_size)
        trial_positions, trial_eval = run_ga_over_positions(reduced_positions)
        if trial_eval.objective < final_eval.objective:
            best_positions = trial_positions
            final_eval = trial_eval
        if trial_eval.amounts is not None:
            break

    if final_eval.amounts is None:
        full_positions = numpy.arange(problem.nutrients.shape[0], dtype=int)
        best_positions, final_eval = run_ga_over_positions(full_positions)

    food_positions = list(_canonical_positions(best_positions))
    if final_eval.amounts is None:
        return SolveResult(food_ids=[], food_amounts=[], objective_value=INFEASIBLE_FITNESS, feasible=False, timings={}, eval_count=eval_count)
    return SolveResult(
        food_ids=[int(problem.food_ids[pos]) for pos in food_positions],
        food_amounts=[float(round(value, 5)) for value in final_eval.amounts.tolist()],
        objective_value=float(final_eval.objective),
        feasible=True,
        timings={},
        eval_count=eval_count,
    )
