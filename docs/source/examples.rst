Examples
--------
For beginners, we recommend to look at the following examples.

.. toctree::
  :maxdepth: 2

  auto_examples/tutorials/index.rst
  auto_examples/swissmetro/index.rst


There are also examples associated with published documentation. The documentation
is written for the version of Biogeme at the time of publication. The online examples are updated for the latest
version.

Bayesian estimation
%%%%%%%%%%%%%%%%%%%
All the Swissmetro examples are provided in a version using Bayesian estimation. We refer the interested user to
`Bierlaire (2025a) <https://transp-or.epfl.ch/documents/technicalReports/Bier25_bayes_a.pdf>`_ and
`Bierlaire (2025b) <https://transp-or.epfl.ch/documents/technicalReports/Bier25_bayes_b.pdf>`_.

.. toctree::
  :maxdepth: 2

  auto_examples/bayesian_swissmetro/index.rst

Calculating indicators
%%%%%%%%%%%%%%%%%%%%%%
After the parameters of a model have been estimated, the model can be used to derive various indicators, such as
market shares, or elasticities, that are used by policy makers.
This is explained in details in `Bierlaire (2018a) <https://transp-or.epfl.ch/documents/technicalReports/Bier18a.pdf>`_

.. toctree::
  :maxdepth: 2

  auto_examples/indicators/index.rst

Timing function evaluation
%%%%%%%%%%%%%%%%%%%%%%%%%%
Provides some timing information about the calculation of the log likelihood function of some mpdels.

.. toctree::
  :maxdepth: 2

  auto_examples/timing/index.rst

Monte-Carlo integration
%%%%%%%%%%%%%%%%%%%%%%%
It is possible to calculate complex integrals using Monte-Carlo integration in Biogeme. This is explained in details
in `Bierlaire (2019) <http://transp-or.epfl.ch/documents/technicalReports/Bier19.pdf>`_

.. toctree::
  :maxdepth: 2

  auto_examples/montecarlo/index.rst

Choice models with latent variables
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
Hybrid choice models, that is, choice models involving latent variables, can be estimated with Biogeme.

.. toctree::
  :maxdepth: 2

  auto_examples/hybrid_choice_models/index.rst
  auto_examples/hybrid_choice_specs/index.rst
  hybrid_estimation.rst

Assisted specification algorithm
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
An assisted specification algorithm is available in Biogeme. Its usage is detailed in
`Bierlaire and Ortelli (2023) <https://transp-or.epfl.ch/documents/technicalReports/BierOrte23.pdf>`_

.. toctree::
  :maxdepth: 2

  auto_examples/assisted/index.rst

Estimation with samples of alternatives
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
It is possible to estimate choice models using only a sample of alternatives. The implementation is still experimental,
and continues to be test. It is described in `Bierlaire and Paschalidis (2023) <https://transp-or.epfl.ch/documents/technicalReports/BierPasc23.pdf>`_

.. toctree::
  :maxdepth: 2

  auto_examples/sampling/index.rst

Multiple Discrete Continuous Extreme Value models
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
It is possible to estimate the parameters of Multiple Discrete Continuous Extreme Value (MDCEV) models with Biogeme,
and to use the estimated model for forecasting. This is described in `Bierlaire and Wang (2024) <https://transp-or.epfl.ch/documents/technicalReports/BierWang24.pdf>`_


.. toctree::
  :maxdepth: 2

  auto_examples/mdcev_no_outside_good/index.rst

Examples for programmers
%%%%%%%%%%%%%%%%%%%%%%%%
It illustrates the use of various classes and functions

.. toctree::
  :maxdepth: 2

  auto_examples/programmers/index.rst

