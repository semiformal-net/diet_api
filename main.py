import os

from flask import Flask, jsonify, request

from diet_solver import parse_request, solve_diet

app = Flask(__name__)


@app.route("/foo", methods=["POST"])
def foo():
    return jsonify(request.json)


@app.route("/find_diet", methods=["POST"])
def find_diet():
    try:
        solver_request = parse_request(request.get_json(force=True, silent=False))
        result = solve_diet(solver_request)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        app.logger.exception("diet solve failed")
        return jsonify({"error": "internal server error"}), 500

    return jsonify(
        {
            "food_ids": result.food_ids,
            "food_amounts": result.food_amounts,
            "solver": result.solver,
            "objective_value": result.objective_value,
            "feasible": result.feasible,
            "timings": result.timings,
            "eval_count": result.eval_count,
        }
    )


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=int(os.environ.get("PORT", 8080)))
