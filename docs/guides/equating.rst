Test equating and linking
=========================

Link separately calibrated forms onto a common scale using anchor items.

Legacy helper
-------------

.. code-block:: python

   import mirt

   result = mirt.equate(
       model_old,
       model_new,
       anchor_items_old,
       anchor_items_new,
       method="stocking_lord",
   )
   theta_on_old_scale = mirt.utils.transform_theta(theta_new, result)

The deprecated ``equate`` delegates to :func:`mirt.equating.link` and reports
the inverse constants, ``theta_new = A * theta_old + B``; ``transform_theta``
maps new-form scores onto the old scale as ``(theta - B) / A``.

Preferred API
-------------

Prefer :func:`mirt.equating.link` for unidimensional dichotomous linking with
Stocking-Lord, Haebara, mean/sigma, mean/mean, and additional regression methods.
Curve matching includes the lower and upper asymptotes of 3PL and 4PL items and
the 5PL asymmetry. Other dichotomous families, such as CLL, NLL, ULL, and
zero-inflated models, and subclasses that override a built-in response
function, are matched through their own response functions.
Use :func:`mirt.equating.link_grm`, :func:`mirt.equating.link_gpcm`, and
:func:`mirt.equating.link_nrm` for polytomous models, or
:func:`mirt.equating.link_mirt` for multidimensional models. Like ``link``,
the polytomous linkers accept ``compute_se=True`` for paired-anchor bootstrap
standard errors (``n_bootstrap`` replicates seeded by ``random_state``).

Population-weighted linking
---------------------------

``link`` accepts nonnegative ``weights`` on its reference-scale theta grid.
These weights define the population for curve matching and fit statistics.
Bootstrap uncertainty and anchor purification use the same weights and linking
method as the point estimate. ``robust=True`` also applies to moment-linking
iterations during purification.

.. code-block:: python

   import numpy as np
   from mirt.equating import link

   theta = np.linspace(-4, 4, 61)
   weights = np.exp(-0.5 * ((theta - 0.8) / 1.2) ** 2)
   result = link(
       model_old, model_new, anchor_items_old, anchor_items_new,
       weights=weights, compute_se=True, n_bootstrap=200,
       purify_anchors=True, random_state=42,
   )

Multiple administrations and grade levels
-----------------------------------------

:func:`mirt.equating.chain_link` estimates adjacent-form links and composes
them into transformations from each calibration onto ``reference_index``.
Paired anchor lists may use different item positions on each form.
``pairwise_results[t]`` maps model ``t + 1`` onto model ``t``; the cumulative
constants map each model onto the selected reference. Adjacent GRM, GPCM/PCM,
or NRM forms are linked with the matching polytomous linker, and
``transform_to_reference`` transforms GRM, GPCM, and NRM category parameters
(PCM discriminations are fixed at 1, so PCM models cannot be rescaled). NRM
anchors report robust drift statistics but no difficulty changes, because their
category-intercept contrasts are not on the theta metric.

.. code-block:: python

   from mirt.equating import chain_link, transform_to_reference

   result = chain_link(
       [model_t0, model_t1, model_t2],
       [([0, 1, 2], [4, 5, 6]), ([7, 8, 9], [0, 1, 2])],
       reference_index=1,
   )
   model_t2_on_reference = transform_to_reference(model_t2, result, time_index=2)

The standalone :func:`mirt.equating.accumulate_constants` instead accepts
forward coordinate maps ``theta[t + 1] = A[t] * theta[t] + B[t]``.
Invert pairwise ``link`` constants before passing them to that helper.

Pass each calibration's parameter covariance as ``vcovs`` (matrices or
``FitResult`` objects, as for :func:`mirt.equating.delta_method_se`) to obtain
delta-method standard errors. Each pairwise result receives ``A_se`` and
``B_se``, and ``cumulative_A_se``, ``cumulative_B_se``, and
``cumulative_covariance`` propagate them through the composition. The
calibrations are independent samples, but a form in two adjacent links
contributes to both; the propagation differentiates every link with respect to
that form's anchor parameters, so the covariance this induces between adjacent
links is included.

.. code-block:: python

   fits = [fit_t0, fit_t1, fit_t2]
   result = chain_link(
       [fit.model for fit in fits],
       [([0, 1, 2], [4, 5, 6]), ([7, 8, 9], [0, 1, 2])],
       vcovs=fits,
   )
   result.cumulative_A_se, result.cumulative_B_se

:func:`mirt.equating.concurrent_link` fits all form transformations jointly.
Its connected anchor design can include adjacent and nonadjacent forms.
``reference_index`` fixes the chosen calibration at ``(A, B) = (1, 0)`` and
defines the population-weighting grid used during optimization. Stocking-Lord
and TCC match summed expected-score curves; Haebara matches paired item curves
and the full category probabilities of polytomous items. The criterion is
minimized by bounded trust-region least squares in each form's ``(log A, B)``,
with derivatives from the theta slopes of the form's own curves. ``tol`` is the
relative tolerance on the change in those parameters; the default ``1e-10``
recovers exactly linkable forms to rounding accuracy, as ``chain_link`` does,
and ``max_iter`` bounds the number of criterion evaluations. An exhausted or
failed optimization raises an error instead of returning unconverged
constants.

``vertical_scale(..., method="concurrent")`` performs the same simultaneous
curve matching for an adjacent-grade design, using ``reference_grade`` as the
fixed calibration. Its adjacent-pair diagnostics describe the transformations
implied by the final joint solution, using each family's own curves for
dichotomous, GRM, GPCM/PCM, and NRM grades; other polytomous families are
matched without per-pair diagnostics. ``linking_method`` supports
``"stocking_lord"``, ``"tcc"``, and ``"haebara"`` for concurrent scaling.
Set ``enforce_monotonicity=False`` to inspect the calibrated grade means;
enabling it shifts grade locations to enforce increasing mean ability.

Joint vertical anchor calibration
---------------------------------

``vertical_scale`` also calibrates responses jointly with
``method="fixed_anchor"`` or ``method="floating_anchor"``. Explicit adjacent
anchor mappings identify the same physical item in different forms. Each grade
may administer a different number of items in a different order; unadministered
physical items are treated as missing responses in the joint item bank. Every
adjacent pair needs at least two anchors with responses in both grades.

Both methods estimate grade-specific Gaussian ability distributions, fixing the
reference grade at mean zero and variance one. Floating-anchor calibration
estimates all physical item parameters while requiring shared items to have
identical parameters across grades. Fixed-anchor calibration freezes shared
items administered in the reference grade at that model's values. Anchors that
bridge later grades are estimated jointly on the identified scale. It estimates
unique items and nonreference grade distributions from the response likelihood.
The joint EM integrates every grade on one grid, by default 61 points equally
spaced on ``[-6, 6]`` of the reference grade's scale and weighted by each
grade's own normal density, as in R's ``multipleGroup``. Grades several
standard deviations above the reference grade are therefore integrated as
accurately as the reference grade, and the grid grows to cover grades whose
distributions reach beyond ``[-6, 6]``; ``n_quadpts`` sets the number of
points.

.. code-block:: python

   from mirt.equating import GradeData, vertical_scale

   grades = [
       GradeData("G3", responses_g3, anchor_items_above=[4, 5, 6]),
       GradeData("G4", responses_g4, anchor_items_below=[0, 1, 2]),
   ]
   result = vertical_scale(
       grades,
       models=[model_g3, model_g4],
       method="fixed_anchor",
       reference_grade=0,
       enforce_monotonicity=True,
       max_iter=500,
       tol=1e-4,
   )
   model_g4_on_scale = result.calibrated_models["G4"]
   theta_g4 = result.scores["G4"].theta
   population_g4 = result.latent_distributions["G4"]
   global_item_columns_g4 = result.item_maps["G4"]

Supplied fitted models provide starting values; fixed-anchor calibration also
uses the reference model's anchor values. The models must share one built-in
unidimensional family: 1PL, 2PL, 3PL, 4PL, GRM, GPCM, PCM, or NRM. Shared
polytomous items must have matching category counts. Without supplied models,
both methods fit a 2PL bank; fixed-anchor calibration first fits the reference
grade to obtain its anchor values. ``linking_method`` does not determine the
response calibration.

``grade_means`` and ``grade_sds`` describe the fitted population distributions.
``scores`` contains EAP estimates and posterior standard errors using those
distributions as priors. ``calibrated_models`` retains each grade's original
item order. ``calibration_result`` provides the full joint model, likelihood,
effective parameter count, and convergence diagnostics. Recalibration changes
item curves, so ``grade_transformations`` is empty; use the returned models and
scores for subsequent analysis.

``free_parameter_masks[grade]`` supplies the effective local item masks for
the joint calibration, including fixed-anchor restrictions and category
padding. The returned built-in models carry these same masks, so diagnostics
that inspect the model's free parameters account for fixed anchors. Copies
preserve the restrictions. Call ``model.set_free_parameter_masks(None)`` to
restore its family masks before an unrestricted subsequent fit. Parameters
shared between grades are counted once in the joint result; local diagnostic
masks describe the items administered in that grade.

With ``enforce_monotonicity=True``, population means are constrained to be
nondecreasing during Gaussian density estimation. The reference distribution
remains fixed, and the returned models and scores use the fitted constrained
distributions. Set it to ``False`` to estimate unrestricted grade means;
``monotonicity_violations`` then records decreasing adjacent fitted means.
Calibration raises an error if the reference fit or joint EM fit does not
converge.

Multidimensional linking
------------------------

:func:`mirt.equating.link_mirt` places a source calibration on a target
metric from the anchors' slopes and intercepts. ``rotation="orthogonal"``
fits the orthogonal Procrustes rotation, optionally with a uniform dilation;
``rotation="oblique"`` fits a general nonsingular transformation by least
squares, the oblique Procrustes linking of Li and Lissitz (2000), which
recovers any exact linear metric difference. ``gamma`` below 1 ridges the
oblique transformation toward the orthogonal solution (``gamma=0`` returns
it). The ridge can stabilize nearly collinear anchors but biases a genuine
oblique difference, so it is opt-in. The translation is the least-squares fit
of every anchor intercept. Multidimensional GRM and GPCM models are supported
alongside slope-intercept models and the multidimensional 2PL: each category
intercept ``-sum(a) * b_k`` transforms as ``d_k - (a @ R) @ t``, and polytomous
anchors must have the same number of categories on both forms.
:func:`mirt.equating.transform_mirt_parameters` and
:func:`mirt.equating.transform_mirt_theta` apply a transformation while
preserving every category probability.

:func:`mirt.equating.target_rotation` rotates loadings toward a fully specified
target. Its orthogonal mode is the orthogonal Procrustes solution
(GPArotation's ``targetT``); its oblique mode is the oblique target rotation of
Browne (2001), GPArotation's ``targetQ``, whose rotated factors keep unit
variance, so the implied factor correlation matrix
``inv(rotation) @ inv(rotation).T`` has a unit diagonal.

Score conversions across calibrations
-------------------------------------

Linking constants map abilities from the new calibration onto the reference
scale: ``theta_old = A * theta_new + B``. Both true-score and observed-score
equating accept this result and evaluate the new form at
``(theta_old - B) / A``.

.. code-block:: python

   import numpy as np
   from mirt.equating import link, observed_score_equating, true_score_equating

   linking = link(model_old, model_new, anchor_items_old, anchor_items_new)
   true_scores = true_score_equating(
       model_old, model_new, linking_result=linking,
   )

   theta = np.linspace(-4, 4, 101)
   population_mass = np.exp(-0.5 * theta**2)
   observed_scores = observed_score_equating(
       model_old, model_new,
       linking_result=linking,
       theta_grid=theta,
       theta_distribution=population_mass,
       batch_size=32,
       smoothing="kernel",
   )

True-score equating solves the old form's test characteristic curve for the
ability at each score by bracketed root finding, then evaluates the new form
at that ability. ``theta_range`` sets the reporting grid in ``result.theta``
and seeds the search; abilities outside it are still found. Local inverse
interpolation of the curve on that grid starts each root, so equated scores
usually reach rounding accuracy after one further curve evaluation per score.
Scores at or below the sum of the old form's lower asymptotes (for example the
3PL guessing parameters) have no true-score ability. Following Kolen and
Brennan (2014, sec. 6.5), they map linearly from ``(0, 0)`` to the two forms'
lower-asymptote sums. Scores at or above the old upper-asymptote sum map
linearly to the maximum scores, so a perfect score on the old form equates to a
perfect score on the new form. The asymptote sums are evaluated numerically
from each test characteristic curve far outside ``theta_range``, so custom
models must return valid probabilities at extreme abilities.

Observed-score equating integrates conditional score probabilities with
Lord-Wingersky recursion, then applies equipercentile equating as defined by
Kolen and Brennan (2014, eqs. 2.14 to 2.18). Each integer score is spread
uniformly over ``[x - 0.5, x + 0.5]``. An old score's percentile rank is
inverted within the new score interval that contains it, skipping new scores
with zero probability. Equated scores therefore range over
``[-0.5, K_Y + 0.5]``, where ``K_Y`` is the new maximum score.
:func:`mirt.equating.equipercentile_equating` exposes the same calculation for
score distributions.
The default population uses normal-density weights on the reference grid.
For observed equating, ``theta_distribution`` supplies probability masses on
the reference-scale grid. These same masses weight both forms; transforming
the grid does not change them. Custom grids can be unevenly spaced; supply
appropriate integration weights when approximating a continuous distribution.
Dichotomous asymptotes, item-specific ordinal category counts, and item subsets
are supported. Score recursion evaluates bounded theta batches
and retains only the marginal score distribution across batches. Omit
``batch_size`` to choose a memory bound from the form size. Custom probability
curves use the Python path even when Rust is installed.

Use ``smoothing="none"`` for the original score distributions,
``"loglinear"`` for the maximum-likelihood log-linear presmoother of kernel
equating (degree 4, which preserves the first four moments, or the highest
degree a short distribution supports), or ``"kernel"`` for Gaussian
smoothing before percentile matching. The ``"kernel"`` option
smooths the discrete distributions; it is not kernel equating, which is
described below.

The ``score-equating`` benchmark suite records timing and peak Python/NumPy
allocations for 2PL, 3PL, GRM, and GPCM recursion. For this suite, ``--persons``
sets the number of integration-grid points:

.. code-block:: bash

   uv run --no-sync python benchmarks/run_benchmarks.py \
       --suite score-equating --backend numpy --persons 3000 --items 150 \
       --repeats 5 --warmups 1 --json score-equating.json

Kernel equating
---------------

:func:`mirt.equating.kernel_equating` implements the Gaussian kernel method of
von Davier, Holland, and Thayer (2004) for an equivalent-groups design. Each
score distribution is continuized with a Gaussian kernel that preserves its
mean and variance, and each old score ``x`` maps to ``G_h^{-1}(F_h(x))``.
By default each bandwidth minimizes the squared difference between the score
probabilities and the continuized density at the score points (``PEN1``).
A positive ``kappa`` adds ``kappa`` times the second penalty, ``PEN2``, which
counts score points around which the density is U-shaped. The default
``kappa=0`` matches the default of R's kequate. ``bandwidth="linear"`` uses
1000 times each score standard deviation, which reproduces linear equating. A
number or an ``(old, new)`` pair fixes the bandwidths.

.. code-block:: python

   from mirt.equating import kernel_equating

   result = kernel_equating(
       frequencies_old, frequencies_new,
       presmoothing=4,
       n_old=int(frequencies_old.sum()), n_new=int(frequencies_new.sum()),
   )
   result.new_scores, result.standard_errors
   result.bandwidth_old, result.bandwidth_new

``presmoothing`` fits a polynomial log-linear model of the given degree by
maximum likelihood before continuization. It preserves that many moments of
each observed distribution and must be less than the number of observed
scores. Pass an ``(old, new)`` pair for different degrees, using None to leave
one form unsmoothed.
With sample sizes, ``standard_errors`` holds delta-method standard errors of
equating from the multinomial or log-linear sampling covariance, with the
bandwidths held fixed.

:func:`mirt.equating.irt_kernel_equating` is the IRT observed-score variant
(Andersson and Wiberg, 2017). It continuizes the model-implied score
distributions from Lord-Wingersky recursion, using the same population,
linking, and item-subset arguments as ``observed_score_equating``. It does not
report standard errors because they depend on the item parameter covariance.

.. code-block:: python

   from mirt.equating import irt_kernel_equating

   result = irt_kernel_equating(model_old, model_new, linking_result=linking)

Parallel linking uncertainty
----------------------------

Curve-based and response-refit bootstrap replicates can run concurrently with
``n_jobs``. Seeded results are identical across worker counts, so a sequential
analysis can be scaled up without changing its samples.

.. code-block:: python

   from mirt.equating import bootstrap_linking_se

   se_a, se_b, a_samples, b_samples = bootstrap_linking_se(
       model_old,
       model_new,
       responses_old=None,
       responses_new=None,
       anchors_old=anchor_items_old,
       anchors_new=anchor_items_new,
       method="stocking_lord",
       n_bootstrap=500,
       seed=42,
       n_jobs=4,
   )

Closed-form anchor bootstraps are already evaluated as vectorized batches and
do not need multiple workers.

Both this bootstrap and the delta method below accept GRM, GPCM/PCM, and NRM
forms with the methods of their family's linker.

:func:`mirt.equating.delta_method_se` instead propagates each calibration's
parameter covariance. It accepts ``FitResult`` objects directly, mapping
``FitResult.vcov`` through its labels and taking the models from the results,
or matrices over either the free parameters (``FitResult.vcov`` order) or every
stored coordinate. A result without ``vcov``, such as one fitted with
``se_method="complete_data"``, falls back to its squared standard errors with a
warning, so the standard errors then ignore covariances between estimates.
Only the anchors' rows and columns are read and validated. Fixed coordinates
and ``NaN`` rows, such as asymptotes held at an optimizer bound, have zero
variance. Native curve families propagate
every per-item parameter of the anchors, including zero-inflation
probabilities. Polytomous anchors propagate their discriminations (NRM category
slopes) and every active threshold, step, or category intercept; Stocking-Lord
and Haebara constants are differentiated through the criterion's first-order
condition with its analytic gradient, so no re-optimization is needed.

.. code-block:: python

   from mirt import fit_mirt
   from mirt.equating import delta_method_se, link

   fit_old = fit_mirt(responses_old, model="3PL")
   fit_new = fit_mirt(responses_new, model="3PL")
   result = link(fit_old.model, fit_new.model, anchor_items_old, anchor_items_new)
   se_a, se_b = delta_method_se(
       result, fit_old, fit_new, anchor_items_old, anchor_items_new
   )

Fixed-item calibration
----------------------

Fixed-item parameter calibration (FIPC) places new items on the scale of
previously calibrated anchor items without a separate linking step.
:func:`mirt.fixed_item_calibration` holds the anchor parameters at their known
values while EM estimates the new items together with the mean and covariance
of the calibration population. It supports every dichotomous and polytomous
item family, and responses to new items given to only part of the sample may be
coded as missing:

.. code-block:: python

   import mirt

   # Columns 0-4 hold anchor items whose parameters are stored in anchor_model.
   calibration = mirt.fixed_item_calibration(
       responses,
       mirt.GradedResponseModel(responses.shape[1], n_categories=4),
       anchor_items=[0, 1, 2, 3, 4],
       anchor_parameters=anchor_model,
   )
   print(calibration.latent_mean, calibration.latent_cov)
   new_items = calibration.new_item_parameters
   # The fit result carries the estimated population for scoring.
   scores = mirt.fscores(calibration.fit_result, responses)

``anchor_parameters`` may be a model or fit result containing exactly the
anchor items, in ``anchor_items`` order, or a mapping from parameter names to
anchor rows. Anchor parameters report zero standard errors, and the new items'
standard errors are conditional on the estimated population. Parameters shared
by all items, such as rating-scale thresholds, belong to the anchored scale and
stay fixed. :func:`mirt.fixed_calib` is a 2PL wrapper of the same estimator
that holds the population at the standard normal, like R mirt's
``fixedCalib(PAU = "NWU")``. :doc:`mixed_format` shows how to calibrate
mixed-format tests against fixed anchors.

See ``examples/equating.py``.
