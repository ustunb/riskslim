"""RiskSLIM optimizer."""

import time

import numpy as np

from riskslim.loss_computation import get_loss_functions
from riskslim.utils import Stats, validate_settings, print_log
from riskslim.defaults import DEFAULT_INITIALIZATION_SETTINGS, DEFAULT_LCPA_SETTINGS, INTERCEPT_NAME
from riskslim.opt.mip import alpha_name, load, rho_name
from riskslim.solution_pool import SolutionPool, FastSolutionPool
from riskslim.heuristics import discrete_descent, sequential_rounding
from riskslim.bounds import Bounds, chained_updates, compute_loss_bounds
from riskslim.warmstart import (
    run_standard_cpa,
    round_solution_pool,
    sequential_round_solution_pool,
    discrete_descent_solution_pool,
    )


class RiskSLIMOptimizer:
    """RiskSLIM optimizer object.

    Attributes
    ----------
    Z : 2d array of shape (n, n_variables)
        Signed design matrix ``y_i * [1, x_i]``: the intercept column first, then the
        features, each row multiplied by its label in {-1, +1}. C-contiguous float64.
    n_variables : int
        Number of coefficients, the intercept included (``data.d + 1``).
    variable_names : list of str
        ``INTERCEPT_NAME`` followed by the feature names, in the order of ``Z``'s columns.
    coef_set : riskslim.coefficient_set.CoefficientSet
        Constraints on coefficients of input variables
    bounds : riskslim.bounds.Bounds
        Lower and upper bounds on objective value, loss, and model size.
    stats : riskslim.utils.Stats
        Cplex solution statistics.
    mip : riskslim.opt.mip.RiskSLIMMIP
        RiskSLIM MIP on the chosen solver.
    solution : cplex SolutionInterface
        Solved cplex solution.
    solution_info : dict
        Additional solution information.
    pool : riskslim.solution_pool.SolutionPool
        Pool of solutions and associated objective values.
    coefficients, weights : 1d array
        Solved cofficients.
    fitted : bool
        Whether model has be fit.
    """

    def __init__(self, data, coef_set, max_size, c0_value=1e-6, max_abs_offset=None, verbose=True, solver="cplex", constraints=None, **kwargs):
        """
        Parameters
        ----------
        data : riskslim.data.BinaryClassificationDataset
            Training data, without an intercept column; the negative class is ``data.classes[0]``.
        coef_set : riskslim.coefficient_set.CoefficientSet
            Constraints on the coefficients, the intercept included, in the order of
            ``variable_names``.
        max_size : int
            Maximum number of nonzero penalized coefficients.
        c0_value : 1d array or float, optional, default: 1e-6
            L0-penalty for all parameters when an integer or for each parameter
            separately when an array.
        max_abs_offset : float, optional, default: None
            Maximum absolute value of intercept. This may be specificed as the first value
            of min_coef and max_coef. However, if min_coef and max_coef are floats, this parameter
            provides a convenient way to set bounds on the offset.
        verbose : bool, optional, default: True
            Prints out log information if True, supresses if False.
        solver : str, optional, default: "cplex"
            MIP solver. Only "cplex" is available.
        constraints : list of tuple, optional, default: None
            Linear constraints on the model, each ``(var_names, var_type, values, rhs, sense, name)``
            as ``RiskSLIMClassifier.add_constraint`` takes them. With any constraint, rounding,
            polishing, the warmstart and variable dropping are switched off, since none of them
            knows the constraints.
        **kwargs
            May include key value pairs:

            - "coef_set" : riskslim.coefficient_set.CoefficientSet
                Contraints (bounds) on coefficients of input variables.
                If None, this is constructed based on values passed to other initalization kwargs.
                If not None, other kwargs may be overwritten.

            - "vtype" : str or list of str
                Variable types for coefficients.
                Must be either "I" for integers or "C" for floats.

            - **settings : unpacked dict
                Settings for warmstart (keys: 'init_*'), cplex (keys: 'cplex_*'), and lattice CPA.
                Defaults are defined in ``defaults.DEFAULT_LCPA_SETTINGS``.

        """
        # Empty fields
        self.fitted = False
        self.has_warmstart = False

        # solver backend
        self.solver = solver
        self.mip_class = load(solver)

        # attach main inputs
        self.coef_set = coef_set
        if np.ndim(c0_value) > 0:
            # one penalty per feature, or per coefficient with the unpenalized intercept first
            c0_value = np.asarray(c0_value, dtype=np.float64)
            if len(c0_value) == data.d:
                c0_value = np.concatenate([[0.0], c0_value])
            if len(c0_value) != data.d + 1:
                raise ValueError(f"c0_value needs 1, {data.d} or {data.d + 1} values; got {len(c0_value)}")
            if not np.all(c0_value[1:] > 0.0):
                raise ValueError("c0_value should be positive")
        elif not c0_value > 0.0:
            raise ValueError("c0_value should be positive")
        self.c0_value = c0_value

        # design matrix: the intercept is weights[0], so a ones column goes first; data.d does not count it
        X_with_intercept = np.column_stack([np.ones(data.n), data.X])
        y_signed = np.where(data.y == data.classes[0], -1, 1)
        self.n_variables = data.d + 1
        self.variable_names = [INTERCEPT_NAME] + list(data.names.X)
        self.Z = np.ascontiguousarray(X_with_intercept * y_signed[:, None], dtype=np.float64)

        # bounds
        self.min_size = 0

        # coefficient bounds
        self.coef_set.update_intercept_bounds(X = X_with_intercept, y = y_signed, max_offset = max_abs_offset, max_L0_value = max_size)
        self.min_coef = self.coef_set.lb
        self.max_coef = self.coef_set.ub

        # logging
        self.verbose = verbose
        self.log = lambda msg: print_log(msg, print_flag=self.verbose)

        # settings
        kwargs.setdefault('display_cplex_progress', self.verbose)
        settings = validate_settings(kwargs, DEFAULT_LCPA_SETTINGS)
        self.constraints = [self.validate_constraint(*c) for c in (constraints or [])]
        if self.constraints:
            # rounding, polishing and the warmstart propose solutions without knowing the constraints,
            # and dropping variables can delete an alpha that a constraint names
            switched_off = ("round_flag", "polish_flag", "initialization_flag", "drop_variables")
            self.log(f"constraints given: switching off {', '.join(k for k in switched_off if settings[k])}")
            settings.update(dict.fromkeys(switched_off, False))
        parsed = {
            'warmstart': {k[5:]: settings[k] for k in settings if k.startswith("init_")},
            'cplex':{k[6:]: settings[k] for k in settings if k.startswith("cplex_")},
            'lcpa':{k: settings[k] for k in settings if settings if not k.startswith(("init_", "cplex_"))}
            }
        self.warmstart_settings = validate_settings(parsed['warmstart'], DEFAULT_INITIALIZATION_SETTINGS)
        self.cplex_settings = parsed['cplex']
        mip_settings = {
            "C_0": self.c0_value,
            "coef_set": self.coef_set,
            "tight_formulation": settings["tight_formulation"],
            "drop_variables": settings["drop_variables"],
            "include_auxillary_variable_for_L0_norm": settings["include_auxillary_variable_for_L0_norm"],
            "include_auxillary_variable_for_objval": settings["include_auxillary_variable_for_objval"],
            }

        # vectorized regularization parameters
        self.L0_reg_ind = self.coef_set.penalized_indices()
        self.integer_ind = np.array(self.coef_set.vtype) == "I"
        self.max_size = np.minimum(max_size, np.count_nonzero(self.L0_reg_ind))
        # c0_value fills in the coefficients whose c0 is not set in coef_set
        self.C_0 = self.coef_set.c0
        c0_unset = np.isnan(self.C_0)
        self.C_0[c0_unset] = self.c0_value[c0_unset] if np.ndim(self.c0_value) > 0 else self.c0_value
        self.C_0_nnz = self.C_0[self.L0_reg_ind]

        # loss functions
        handles = get_loss_functions(self.Z)
        for name, handle in handles.items():
            self.__setattr__(f"compute_{name}", handle)

        # other handles
        self.get_L0_norm = lambda weights: np.count_nonzero(weights[self.L0_reg_ind])
        self.get_L0_penalty = lambda weights: np.sum(self.C_0_nnz * (weights[self.L0_reg_ind] != 0.0))
        self.get_alpha = lambda weights: np.array(abs(weights[self.L0_reg_ind]) > 0.0, dtype=np.float64)
        self.get_L0_penalty_from_alpha = lambda alpha: np.sum(self.C_0_nnz * alpha)
        self.get_objval = lambda weights: self.compute_loss(weights) + np.sum(self.C_0_nnz * (weights[self.L0_reg_ind] != 0.0))

        # set up bounds
        bounds = Bounds(min_size = self.min_size, max_size=self.max_size)
        bounds.loss_min, bounds.loss_max = compute_loss_bounds(self.Z, self.coef_set, self.max_size)

        # solution pool
        pool = SolutionPool(self.n_variables)

        # Check if trivial solution is feasible, if so add it to the pool and update bounds
        trivial_solution = np.zeros(self.n_variables, dtype=np.float64)
        if self.is_feasible(trivial_solution):
            trivial_objval = self.compute_loss(trivial_solution)
            if settings["initial_bound_updates"]:
                bounds.objval_max = min(bounds.objval_max, trivial_objval)
                bounds.loss_max = min(bounds.loss_max, trivial_objval)
                bounds = chained_updates(bounds, self.C_0_nnz)
            pool.add(objvals=trivial_objval, solutions=trivial_solution)

        # Attach
        self.pool = pool
        self.bounds = bounds
        self.cut_queue = FastSolutionPool(self.n_variables)
        self.polish_queue = FastSolutionPool(self.n_variables)
        self.stats = Stats(incumbent = np.full(self.n_variables, np.nan), bounds=self.bounds)

        # warmstart procedure
        initial_cuts = None
        if settings["initialization_flag"] :
            initial_cuts, pool, bounds = self.warmstart(self.pool, self.bounds, mip_settings, **parsed['warmstart'])
            self.pool.append(pool)
            self.bounds = bounds


        # create the RiskSLIM MIP
        mip_settings.update(bounds.asdict())
        mip = self.mip_class()
        indices = mip.build(coef_set=self.coef_set, settings=mip_settings)
        indices.update({"C_0_nnz": self.C_0_nnz, "L0_reg_ind": self.L0_reg_ind,
                        "integer_ind": self.integer_ind})
        self.mip = mip
        self.mip_indices = indices

        # user constraints
        for c in self.constraints:
            to_mip_name = rho_name if c["var_type"] == "rho" else alpha_name
            mip.add_constraint([to_mip_name(j) for j in c["idx"]], c["values"], c["sense"], c["rhs"], c["name"])

        # polishing and rounding handles for the heuristic callback
        polisher = None
        rounder = None
        if settings["round_flag"] or settings["polish_flag"]:
            active_set_flag = self.max_size <= self.n_variables
            polisher = lambda weights: discrete_descent(
                    weights,
                    self.Z,
                    self.C_0,
                    self.coef_set.ub,
                    self.coef_set.lb,
                    self.get_L0_penalty,
                    self.compute_loss_from_scores,
                    active_set_flag=active_set_flag,
                    )

            rounder = lambda weights, cutoff: sequential_rounding(
                    weights,
                    self.Z,
                    self.C_0,
                    self.compute_loss_from_scores,
                    self.get_L0_penalty,
                    cutoff,
                    )

        # loss cut callback, plus heuristic callback if rounding or polishing
        loss_cb, heuristic_cb = mip.register_callbacks(
                stats=self.stats,
                settings=settings,
                compute_loss_cut=self.compute_loss_cut,
                get_alpha=self.get_alpha,
                get_L0_penalty_from_alpha=self.get_L0_penalty_from_alpha,
                cut_queue=self.cut_queue,
                polish_queue=self.polish_queue,
                initial_cuts=initial_cuts,
                get_objval=self.get_objval,
                get_L0_norm=self.get_L0_norm,
                is_feasible=self.is_feasible,
                polishing_handle=polisher,
                rounding_handle=rounder,
                verbose=self.verbose,
                )
        if heuristic_cb is not None:
            self.heuristic_callback = heuristic_cb

        # initialize solution pool
        if len(self.pool) > 0:
            if settings["polish_flag"]:
                self.polish_queue.add(self.pool.objvals[0], self.pool.solutions[0])
            else:
                mip.add_mip_starts(self.pool)
            if settings["add_cuts_at_heuristic_solutions"] and len(self.pool) > 1:
                self.cut_queue.add(self.pool.objvals[1:], self.pool.solutions[1:])

        # finalize
        mip.set_parameters(parsed['cplex'], display_progress=settings["display_cplex_progress"])
        self.mip_settings = mip_settings
        self.loss_callback = loss_cb
        self.heuristic_cb = heuristic_cb
        self.settings = settings

    def warmstart(self, pool, bounds, mip_settings, **kwargs):
        """Run an initialization routine to speed up RiskSLIM.

        Parameters
        ----------
        warmstart_settings : dict
            Warmstart settings to overwrite settings passed on initalization.
        """
        settings = validate_settings(kwargs, self.warmstart_settings)
        settings["type"] = "cvx"

        # Construct LP relaxation
        lp_settings = dict(mip_settings)
        lp_settings["relax_integer_variables"] = True
        lp = self.mip_class()
        lp.build(coef_set=self.coef_set, settings=lp_settings)
        lp.set_parameters(self.cplex_settings, display_progress=settings["display_cplex_progress"])

        # Solve RiskSLIM LP using standard CPA
        stats, cuts, pool = run_standard_cpa(
                mip=lp,
                compute_loss=self.compute_loss,
                compute_loss_cut=self.compute_loss_cut,
                settings=settings,
                print_flag=self.verbose,
                )

        # Update cuts
        self.log(f"warmstart CPA produced {len(cuts['coefs'])} cuts")

        # Update bounds
        bounds = chained_updates(bounds, self.C_0_nnz, new_objval_at_relaxation=stats["lowerbound"])

        constraints = {
            "coef_set": self.coef_set,
            "min_size": self.min_size,
            "max_size": self.max_size,
            }

        # todo move into factory function
        def rounded_model_size_is_ok(weights):
            zero_idx_weights_ceil = np.equal(np.ceil(weights), 0)
            zero_idx_weights_floor = np.equal(np.floor(weights), 0)
            cannot_round_to_zero = np.logical_not(np.logical_or(zero_idx_weights_ceil, zero_idx_weights_floor))
            rounded_min_coef_size = np.count_nonzero(cannot_round_to_zero[self.L0_reg_ind])
            rounded_max_coef_size = np.count_nonzero(weights[self.L0_reg_ind])
            return (
                    rounded_min_coef_size >= self.min_size >= 0
                    and rounded_max_coef_size <= self.max_size
            )

        pool = pool.remove_infeasible(rounded_model_size_is_ok).distinct().sort()

        if len(pool) == 0:
            self.log("all CPA solutions are infeasible")

        # Round CPA solutions
        if settings["use_rounding"] and len(pool) > 0:
            self.log(f"running naive rounding on {len(pool)} solutions")
            self.log("best objective value: {:04f}".format(np.min(pool.objvals)))
            rnd_pool, _, _ = round_solution_pool(
                    pool,
                    constraints,
                    max_runtime=settings["rounding_max_runtime"],
                    max_solutions=settings["rounding_max_solutions"],
                    )
            rnd_pool = rnd_pool.compute_objvals(self.get_objval).remove_infeasible(self.is_feasible)
            self.log(f"rounding produced {len(rnd_pool)} integer solutions")
            if len(rnd_pool) > 0:
                pool.append(rnd_pool)
            self.log("best objective value: {:04f}".format(np.min(pool.objvals)))

        # Sequentially Round CPA solutions
        if settings["use_sequential_rounding"] and len(pool) > 0:
            self.log(f"running sequential rounding on {len(pool)} solutions")
            self.log("best objective value: {:04f}".format(np.min(pool.objvals)))
            sqrnd_pool, _, _ = sequential_round_solution_pool(
                    pool=pool,
                    Z=self.Z,
                    C_0=self.C_0,
                    compute_loss_from_scores=self.compute_loss_from_scores,
                    get_L0_penalty=self.get_L0_penalty,
                    max_runtime=settings["sequential_rounding_max_runtime"],
                    max_solutions=settings["sequential_rounding_max_solutions"],
                    objval_cutoff=bounds.objval_max,
                    )

            sqrnd_pool = sqrnd_pool.remove_infeasible(self.is_feasible)
            self.log(f"sequential rounding produced {len(sqrnd_pool)} integer solutions")

            if len(sqrnd_pool) > 0:
                pool = pool.append(sqrnd_pool)
                self.log("best objective value: {:04f}".format(np.min(pool.objvals)))

        # Polish rounded solutions
        if settings["polishing_after"] and len(pool) > 0:
            self.log(f"polishing {len(pool)} solutions")
            self.log("best objective value: %1.4f" % np.min(pool.objvals))
            dcd_pool, _, _ = discrete_descent_solution_pool(
                    pool=pool,
                    Z=self.Z,
                    C_0=self.C_0,
                    constraints=constraints,
                    compute_loss_from_scores=self.compute_loss_from_scores,
                    get_L0_penalty=self.get_L0_penalty,
                    max_runtime=settings["polishing_max_runtime"],
                    max_solutions=settings["polishing_max_solutions"],
                    )
            dcd_pool = dcd_pool.remove_infeasible(self.is_feasible)
            if len(dcd_pool) > 0:
                self.log(f"polishing produced {len(dcd_pool)} integer solutions")
                pool.append(dcd_pool)

        # Remove solutions that are not feasible, not integer
        if len(pool) > 0:
            pool = pool.remove_nonintegral().distinct().sort()

        # Update upper and lower bounds
        self.log(f"initialization produced {len(pool)} feasible solutions")

        if len(pool) > 0:
            bounds = chained_updates(bounds, self.C_0_nnz, new_objval_at_feasible=np.min(pool.objvals))
            self.log("best objective value: {:04f}".format(np.min(pool.objvals)))

        return cuts, pool, bounds

    def optimize(self):
        """Solve the RiskSLIM MIP built at initialization, within the max_runtime setting."""

        # Set runtime
        self.mip.set_time_limit(self.settings["max_runtime"])
        start_time = time.time()
        self.mip.solve()
        self.stats.total_run_time = time.time() - start_time
        self.fitted = True

    def validate_constraint(self, var_names, var_type, values, rhs, sense, name=None):
        """Check one user constraint and return it with variable names resolved to positions."""
        if var_type not in ("rho", "alpha"):
            raise ValueError(f"var_type must be 'rho' or 'alpha'; got {var_type!r}")
        if sense not in ("L", "G", "E"):
            raise ValueError(f"sense must be 'L' (<=), 'G' (>=) or 'E' (==); got {sense!r}")
        if len(var_names) != len(values):
            raise ValueError("var_names and values must be the same length")
        unknown = [v for v in var_names if v not in self.variable_names]
        if unknown:
            raise ValueError(f"constraint names variables that are not in the model: {unknown}")
        if var_type == "alpha" and INTERCEPT_NAME in var_names:
            raise ValueError(f"{INTERCEPT_NAME} has no alpha variable: it is always in the model")
        return {
            "idx": [self.variable_names.index(v) for v in var_names],
            "var_type": var_type,
            "values": np.array(values, dtype=np.float64),
            "rhs": float(rhs),
            "sense": sense,
            "name": name,
        }

    #### properties ####
    @property
    def solution(self):
        """Returns CPLEX solution.

        Returns
        -------
        cplex SolutionInterface
        """
        # todo add wrapper if solution does not exist
        return self.mip.cpx.solution

    @property
    def coefficients(self):
        """
        Returns
        -------
        coefs : np.ndarray
            C
            oefficients of the linear classifier
        """
        if self.mip.has_solution():
            coefs = np.array(self.mip.get_values(self.mip_indices["rho"]), dtype=np.float64)
            # CPLEX reports integers within a tolerance (2.9999999)
            coefs[self.integer_ind] = np.rint(coefs[self.integer_ind]) + 0.0  # + 0.0 turns -0.0 into 0.0
        else:
            coefs = np.repeat(np.nan, self.n_variables)
        return coefs

    @property
    def solution_info(self):
        """Returns information associated with the current best solution for the mip.

        Returns
        -------
        info : dict
            Contains best solution info.
        """
        # Record mip solution statistics
        mip = self.mip

        if mip.has_solution():
            self.stats.incumbent = mip.get_values(self.mip_indices["rho"])
            self.stats.upperbound = mip.objective_value()
            self.stats.lowerbound = mip.best_bound()
            self.stats.relative_gap = mip.relative_gap()
            self.stats.found_solution = True
        else:
            self.stats.found_solution = False

        self.stats.cplex_status = mip.status_string()
        self.stats.total_callback_time = (
                self.stats.total_cut_callback_time
                + self.stats.total_heuristic_callback_time
        )
        self.stats.total_solver_time = (
                self.stats.total_run_time - self.stats.total_callback_time
        )
        self.stats.total_data_time = (
                self.stats.total_cut_time
                + self.stats.total_polish_time
                + self.stats.total_round_time
                + self.stats.total_round_then_polish_time
        )

        # Output for Model
        info = {
            "c0_value": self.c0_value,
            "solution": self.stats.incumbent,
            "objective_value": float("inf"),
            "loss_value":  float("inf"),
            "optimality_gap": float("inf"),
            "run_time": self.stats.total_run_time,
            "solver_time": self.stats.total_solver_time,
            "callback_time": self.stats.total_callback_time,
            "data_time": self.stats.total_data_time,
            "nodes_processed": self.stats.nodes_processed,
            }

        if self.stats.found_solution:
            info.update({
                "objective_value": self.get_objval(self.stats.incumbent),
                "loss_value": self.compute_loss(self.stats.incumbent),
                "optimality_gap": self.stats.relative_gap
                })

        return info

    # helper functions
    def is_feasible(self, weights):
        """Ensure constraints are obeyed.

        Parameters
        ----------
        """
        flag = np.greater_equal(self.coef_set.ub, weights).all() and np.less_equal(self.coef_set.lb, weights).all()
        flag = flag and (self.min_size <= np.count_nonzero(weights[self.L0_reg_ind]) <= self.max_size)
        return flag and all(self.satisfies_constraint(weights, c) for c in self.constraints)

    @staticmethod
    def satisfies_constraint(weights, constraint, tolerance=1e-9):
        """Whether weights meet one user constraint (alpha_j is 1 when weights[j] is nonzero)."""
        x = weights[constraint["idx"]]
        if constraint["var_type"] == "alpha":
            x = x != 0.0
        gap = float(np.dot(constraint["values"], x)) - constraint["rhs"]
        return {"L": gap <= tolerance, "G": gap >= -tolerance, "E": abs(gap) <= tolerance}[constraint["sense"]]
