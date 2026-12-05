Quick start guide
=================

This guide walks through a minimal end-to-end IRT workflow with MIRT.

Basic usage
-----------

1. **Prepare your data**: Response data should be a 2D NumPy array or data
   frame where rows are respondents and columns are items.

2. **Fit a model**: Use ``fit_mirt()`` with an appropriate model type.

3. **Score respondents**: Use ``fscores()`` to estimate person abilities.

4. **Analyze fit**: Use item and person fit diagnostics.

Explore the sample datasets without loading response-matrix copies:

.. code-block:: python

   import mirt

   print(mirt.list_datasets())
   print(mirt.describe_dataset("LSAT7"))

``LSAT6`` and ``LSAT7`` are the published Bock and Lieberman (1970) tables,
identical to R mirt's. The other datasets are simulated stand-ins, not the R
mirt data of the same name. Their sizes and coding differ, their
``description`` starts with "Simulated stand-in", and their metadata carry
``"simulated": True``.

For repeated read-only workflows, ``load_dataset(name, copy=False)`` returns
arrays backed by the process-local cache. Those arrays are intentionally
read-only; omit the argument when writable, independent arrays are needed.

2PL model example
-----------------

.. code-block:: python

   import mirt

   dataset = mirt.load_dataset("LSAT7")
   responses = dataset["data"]

   result = mirt.fit_mirt(responses, model="2PL", max_iter=200)
   print(result.summary())

   print("Discrimination:", result.model.parameters["discrimination"])
   print("Difficulty:", result.model.parameters["difficulty"])

   scores = mirt.fscores(result, responses, method="EAP")
   print("Theta estimates:", scores.theta[:5])
   print("SE estimates:", scores.standard_error[:5])

Graded Response Model example
-----------------------------

For polytomous items (Likert scales, etc.):

.. code-block:: python

   import mirt

   data = mirt.load_dataset("verbal_aggression")
   responses = data["data"]

   result = mirt.fit_mirt(responses, model="GRM", n_categories=3)
   print(result.summary())

For items with different response scales, pass one category count per item,
such as ``n_categories=[2, 3, 4]`` for a three-item response matrix. Omitting
``n_categories`` infers each item's count separately from its largest observed
code, with a minimum of two. Explicit counts retain categories absent from the
sample and are required for wholly unobserved items. A scalar count applies
to every item. As in R, an item whose observed responses all fall in one
category cannot be estimated and raises ``MirtDataError``. A category that is
never used below an item's highest observed code (say codes 0, 2 and 3) leaves
the thresholds next to it unidentified; ``fit_mirt`` warns, and the warning
shows the ``mirt.utils.recode_responses`` call that renumbers the item to
consecutive categories, as R does before fitting. GRM EM calibration
constrains adjacent thresholds to remain ordered, including free thresholds
next to fixed ones.

Data frames and missing responses
---------------------------------

``fit_mirt`` and ``fit_multigroup`` also accept pandas and polars data frames.
Unique column names become the item names unless ``item_names`` is given.
``NaN`` (R's ``NA``), pandas' ``pd.NA`` and polars nulls mark missing
responses, as do negative codes. ``fscores``, ``ability_posterior``,
``personfit``, ``itemfit``, ``compute_m2`` and the residual and local
dependence diagnostics read the same data the same way, so a frame scores
exactly like its ``-1``-coded array:

.. code-block:: python

   import numpy as np
   import pandas as pd
   import mirt

   data = mirt.load_dataset("LSAT7")["data"].astype(float)
   data[:3, 0] = np.nan
   frame = pd.DataFrame(data, columns=["Q1", "Q2", "Q3", "Q4", "Q5"])

   result = mirt.fit_mirt(frame, model="2PL")
   print(result.model.item_names)  # ['Q1', 'Q2', 'Q3', 'Q4', 'Q5']

   scores = mirt.fscores(result, frame)
   coded = np.where(np.isnan(data), -1, data).astype(int)
   assert np.array_equal(scores.theta, mirt.fscores(result, coded).theta)

Infinite, non-integer and text codes are rejected.

Scoring
-------

After fitting a model, you can score new respondents:

.. code-block:: python

   import mirt

   dataset = mirt.load_dataset("LSAT7")
   responses = dataset["data"]
   result = mirt.fit_mirt(responses, model="2PL")

   new_responses = responses[:10]
   score_result = mirt.fscores(result, new_responses, method="MAP")
   print(score_result.theta)

EAP scoring automatically evaluates large respondent sets in memory-bounded
batches. It detects repetition-heavy response matrices and reuses posterior
calculations when pattern compression is expected to improve throughput. Use
``batch_size`` when a deployment needs an explicit upper bound on the number of
response rows evaluated at once:

.. code-block:: python

   score_result = mirt.fscores(
       result,
       new_responses,
       method="EAP",
       batch_size=5_000,
   )

Smaller batches reduce peak working memory; larger batches can improve throughput
on systems with ample memory. Compressed rows are expanded back to their original
respondent order without changing estimates or standard errors.

Simulating data
---------------

``simdata`` draws response matrices from built-in generating models, or from a
fitted model or ``FitResult``. Built-in dichotomous and polytomous item models
also simulate responses at given abilities:

.. code-block:: python

   import numpy as np

   new_sample = mirt.simdata(result, n_persons=500, seed=1)
   draws = result.model.simulate(np.linspace(-2.0, 2.0, 5), seed=1)

Model fit
---------

Evaluate model fit with various diagnostics:

.. note::

   ``itemfit()`` and ``personfit()`` return DataFrame objects. Install either
   pandas or polars (for example, ``pip install mirt[pandas]``) to use these
   outputs.

.. code-block:: python

   import mirt

   dataset = mirt.load_dataset("LSAT7")
   responses = dataset["data"]
   result = mirt.fit_mirt(responses, model="2PL")

   item_stats = mirt.itemfit(
       result,
       responses,
       statistics=["infit", "outfit", "S_X2"],
       p_adjust="fdr_bh",
   )
   person_stats = mirt.personfit(
       result,
       responses,
       statistics=["infit", "outfit", "Zh"],
       p_adjust="holm",
   )
   print(item_stats.head())
   print(person_stats.head())

Conditional S-X2 item fit
~~~~~~~~~~~~~~~~~~~~~~~~~

``S_X2`` compares item category counts within each exact total-score group.
Expected proportions follow the `Orlando-Thissen derivation
<https://doi.org/10.1177/01466216000241003>`_. For item :math:`j`, category
:math:`k` and total score :math:`s`,

.. math::

   E_{jsk} =
   \frac{\int P_j(k\mid\theta)\,P(S_{-j}=s-k\mid\theta)\,f(\theta)\,d\theta}
        {\int P(S=s\mid\theta)\,f(\theta)\,d\theta}.

Score recursion integrates these probabilities without scoring each respondent.
The Pearson statistic uses observed counts and :math:`N_s E_{jsk}`. The legacy
``n_groups`` argument is deprecated and ignored; exact scores define the groups.

Binary items pool sparse adjacent score rows. Ordinal items follow
`Kang and Chen's generalized S-X2
<https://files.eric.ed.gov/fulltext/ED510479.pdf>`_. It excludes zero and perfect
total scores, pool incomplete tail score rows, then combine sparse adjacent
response categories within each row. ``min_expected=1.0`` is the default;
zero disables sparse-cell pooling. When two adjacent groups are eligible,
pooling chooses the one with the smaller expected count. Category counts may
differ across items; category scores must be consecutive integers starting at
zero.

The ``df`` column counts retained category contrasts minus the number of
estimated parameters for that item. Fixed parameters and padded ordinal
thresholds are excluded using the model's free parameter masks. Supply
``item_parameter_counts`` explicitly for models with shared parameters, including
RSM, GRSM, explanatory item-feature models, and testlet models. A global array
whose length happens to equal the item count still requires this explicit
allocation. For externally known item parameters, supply one zero per item.
Given a fit with equality ``constraints`` (or ``CONSTRAIN``), ``itemfit()``,
``compute_m2()`` and ``compute_fit_indices()`` read them from the
``FitResult``. A group of ``k`` tied coordinates is one parameter, of which
each of its items counts ``1/k``, and M2 projects out one direction per group.
Pass ``constraints`` explicitly with a bare item model, or ``constraints=[]``
to count every free coordinate separately.
Nonpositive degrees of freedom appear as ``df=0`` and ``p_value=NaN``; a
remaining expected cell below the requested minimum also gives ``NaN``.
An ordinal item whose maximum score exceeds the remaining test's maximum
has no full-category score group and returns ``S_X2=NaN``, ``df=0``.

By default, S-X2 integrates over independent standard-normal factors, or over
the estimated ``latent_covariance`` of a ``FitResult`` that has one, and
assumes conditionally independent items. Its default grid has 41 quadrature
points per factor for one or two factors and fewer for more (21 for three, 9
for four, 7 for five, 5 for six or seven), at most 100,000 points in all.
``prior_mean`` and ``prior_cov`` choose another normal population.
``MixtureIRT`` and ``HigherOrderCDM`` need joint integration over their shared
latent classes or mastery patterns and are rejected. Testlet and bifactor
models remain conditionally independent when all their factors are specified.
Full-factor testlet curves take standardized testlet effects and scale them
by the stored testlet standard deviations, so the default independent
standard normals are the population of a fitted testlet model.
Other fitted nonstandard factor distributions, such as an empirical
histogram, are not selected automatically.
For a different fitted latent distribution,
supply both its grid and nonnegative probability masses:

.. code-block:: python

   item_stats = mirt.itemfit(
       result,
       responses,
       statistics=["S_X2"],
       quadrature_points=latent_grid,
       quadrature_weights=latent_masses,
       p_adjust="holm",
   )

Weights are normalized automatically. Person abilities supplied to
``compute_itemfit`` affect infit/outfit; S-X2 always integrates the latent
distribution. Complete responses are required for S-X2. ``na_rm=True``
explicitly removes persons with any negative or NaN response from S-X2.
Infit/outfit continue using available responses under the negative missing-code
convention. Complete-case inference pertains to the retained sample; its latent
distribution must remain appropriate. Out-of-range categories, noninteger codes,
invalid model probabilities, and observed scores with zero model probability
raise descriptive errors.

Standardized and ability-grouped item fit
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``z_infit`` and ``z_outfit`` (items and persons) are Wilson-Hilferty
standardized mean squares. Their variances use the second and fourth central
moments of each modeled score (Wright and Masters, 1982). They are
approximately standard normal only when the abilities are known or do not
depend on the tested responses, for example ``theta=`` estimates from an
independent calibration. With the default EAP abilities, item z statistics
are strongly biased toward overfit (about half of well-fitting items fall
below -1.96 on a 20-item test), so ``itemfit()`` warns and they are only
descriptive; person z statistics are mildly conservative. The item-level
``Zh`` of Drasgow, Levine and Williams (1985), R's
``itemfit(fit_stats = "Zh")``, standardizes the item's summed response
log-likelihood. It has the same reference distribution and the same EAP bias,
in the other direction. About half of well-fitting items exceed 1.96.
``compute_outfit_infit`` reports them with ``include_standardized=True`` and
follows the same mean-square rules as ``itemfit()`` and ``personfit()``.

``X2`` (Bock/Yen Q1) and ``G2`` group respondents into ``n_groups`` quantiles
of their abilities (default 10) and compare category counts with the model at
each group's mean ability. Because the abilities are estimates, their p-values
are approximate and liberal, severely so on short tests; prefer ``S_X2`` or
``PV_Q1`` for inference there. ``PV_Q1`` (Chalmers and Ng, 2017)
recomputes ``X2`` on ``n_plausible`` posterior draws and reports the median,
with ``seed`` for reproducibility. These statistics require unidimensional
models. Unknown statistic names raise ``MirtValidationError``.

.. code-block:: python

   grouped = mirt.itemfit(
       result,
       responses,
       statistics=["z_infit", "z_outfit", "X2", "PV_Q1"],
       n_plausible=50,
       seed=1,
   )

Overall model fit
~~~~~~~~~~~~~~~~~

For overall fit, pass the fit result or its item model:

.. code-block:: python

   overall = mirt.compute_fit_indices(result, responses, n_quadpts=31)
   print(overall)

``compute_m2()`` tests binary items with M2 and ordinal items with the collapsed
M2* statistic. Both use first-order scores and pairwise score products, their
model-implied sampling covariance, and a projection that removes estimated
parameter directions. This follows `Maydeu-Olivares and Joe (2006)
<https://doi.org/10.1007/s11336-005-1295-9>`_ and `Cai and Hansen (2013)
<https://doi.org/10.1111/j.2044-8317.2012.02050.x>`_. The ordinal statistic assumes
the category codes 0, 1, ... have meaningful order and spacing; it does not test
every category-specific univariate and bivariate margin.

``type="C2"`` selects the C2 statistic of Cai and Monroe (2014), R's
``M2(type = "C2")``, which tests the proportion of every category above the
lowest instead of the item score means and keeps the pairwise score products.
An item with ``K`` categories adds ``K - 1`` moments instead of one, so C2
can be tested where M2* cannot. A graded model of six five-category items has
30 parameters, 21 M2* moments and 39 C2 moments (9 degrees of freedom). When
M2* has no degrees of freedom, the default ``type=None`` reports C2 with a
``UserWarning``, and ``compute_fit_indices`` computes RMSEA, CFI and TLI from
it, against a C2 independence baseline. For binary items all three
statistics coincide.

The default null model has independent standard normal latent factors and
conditionally independent item responses. A ``FitResult`` with an estimated
``latent_covariance`` replaces the standard normal with that population, and
its estimated correlations and variances are projected out like the item
parameters; ``prior_mean`` and ``prior_cov`` give a known normal population
instead. ``MixtureIRT`` and ``HigherOrderCDM``
are not supported because averaging their shared latent classes or mastery patterns
before forming joint moments would violate this assumption. For testlet and
bifactor models, integration conditions on all factors, and the stated
standard-normal distribution must match the intended null for every factor.
Full-factor testlet curves scale the standardized testlet effects by the
stored testlet standard deviations, so it does for a fitted testlet model.
The default grid has 21 points per factor for up to three
factors and fewer for more (9 for four, 7 for five, 5 for six or seven), at
most 100,000 nodes; grids above ``21 ** 5`` nodes are rejected.
Increase ``n_quadpts`` and check
stability for steep item curves. If ``theta`` is supplied, it defines a fixed
person ability design, with conditional expectations and covariance for each
person. Ability estimates obtained from the same responses do not satisfy that
fixed-design assumption, so their chi-square p-values are not calibrated by
this calculation.

Negative response codes and NaNs are missing. Available-case item and pair
moments retain their own observation counts; the covariance also retains
overlap between moments. With quadrature, validity requires missingness
independent of the responses and latent abilities. With a fixed ability
design, observation masks may depend on that design, but not on the random
responses after conditioning on it. Response-dependent missingness requires
an explicit missingness model.

Degrees of freedom use the numerical ranks of the covariance and free
parameter tangent. Too few observable moments, especially with short ordinal
tests, can leave zero testable dimensions. ``M2``, its p-value, and inferential
fit indices then return NaN, unless C2 has degrees of freedom and replaces M2*
(see above). SRMSR remains available as a descriptive score
correlation residual. Deterministic moments are removed from the stochastic
rank; an observed response impossible under the model yields an infinite
statistic when testable dimensions remain. CFI and TLI use a covariance-weighted
independence baseline with estimated item means. Chi-square calibration is
asymptotic and assumes regular, consistent parameter estimation.

Probability and response calculations run in bounded blocks. The dense
moment covariance itself requires space proportional to the fourth power of
the item count; this is a computational consideration for very long tests.

Next steps
----------

* :doc:`guides/estimation` covers starting values, fixed parameters, item
  priors, SQUAREM acceleration, rating-scale and bifactor models, and MHRM.
* :doc:`guides/model_syntax` fits confirmatory models with correlated factors.
* :doc:`guides/mixed_format` combines item families in one test.
* :doc:`guides/uncertainty` explains standard errors, parameter draws,
  plausible values, and bootstrap tests.
* :doc:`guides/dif`, :doc:`guides/multigroup` and :doc:`guides/equating` compare
  groups and link forms.
* :doc:`guides/cat` runs adaptive tests and simulation studies.
