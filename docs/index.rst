SEF: StableEMRIFisher
==============================

.. image:: _static/Default.png
   :align: center
   :alt: Default
   :width: 400px

Stable EMRI Fisher Matrix Calculator
------------------------------------

..
   Sections pulled in with ``.. include:: ../README.md`` come from README.md at build
   time, so the README is the single source for them. Edit them there.

.. include:: ../README.md
   :parser: myst_parser.sphinx_
   :start-after: <!-- overview-start: this section is also included in docs/index.rst -->
   :end-before: <!-- overview-end -->

The Fisher information matrix has elements: 

.. math::

   \Gamma_{ij} := \Bigg(\partial_i h(t;\boldsymbol{\theta})\Bigg|\partial_j h(t;\boldsymbol{\theta})\Bigg)
   
where 

.. math::

   \partial_i h(t;\boldsymbol{\theta}) := \frac{\partial h(t;\boldsymbol{\theta})}{\partial \theta^i}.
   
We calculate this derivative for a given parameter :math:`\theta^i` using a stable numerical derivative scheme.

Stable Numerical Derivatives
----------------------------

A gravitational waveform from an EMRI system at infinity is given by

.. math::

   h(t;\boldsymbol{\theta}) = h_+ - ih_\times = \sum_{l,m,n,k} A_{lmnk}(t;\boldsymbol{\theta}) \exp(-i\Phi_{mnk}(t;\boldsymbol{\theta}))

Here :math:`A_{lmnk}` are the slowly varying amplitudes and :math:`\Phi_{mnk}` are the slowly evolving phases.
Parameter derivatives are given by

.. math::

   \partial_{i}h(t;\boldsymbol{\theta}) &= \sum_{lmnk} (\partial_{i}A_{lmnk} -i A_{lmnk}\partial_{i}\Phi_{mnk})\exp(-i\Phi_{mnk}(t;\boldsymbol{\theta})) \\
   \partial_{i}h(t;\boldsymbol{\theta}) &= \sum_{lmnk} A_{lmnk}^{\prime}\exp(-i\Phi_{mnk}(t;\boldsymbol{\theta}))

with effective amplitudes :math:`A_{lmnk}^{\prime} = \partial_{i}A_{lmnk}(t;\boldsymbol{\theta}) -i A_{lmnk}\partial_{i}\Phi_{mnk}`.

These effective amplitudes are constructed using finite differences and then splined. The oscillatory waveform is then built using the 
effective amplitudes :math:`A^{\prime}_{lmnk}` and the original phases :math:`\Phi_{mnk}`. This method avoids direct finite differencing of the oscillatory waveform,
resulting in more stable numerical derivatives. 

.. note::
   This package requires FastEMRIWaveforms (FEW) v2.2.1 or later.
   Installing StableEMRIFisher will install FastEMRIWaveforms by default (for both CPU and GPU).
   See the :doc:`installation` guide for details.

.. toctree::
   :maxdepth: 2
   :caption: Contents:

   api/index
   installation
   Quick Start <examples/quick_start_tutorial>
   examples
   validation/validation
   contribution
   citation


Key Features
------------

- **Stable Numerical Derivatives**: Robust finite difference methods for parameter derivatives of EMRI waveforms.
- **Stability Checks**: Careful validation of the numerical stability and convergence of the derivatives.
- **GPU Acceleration**: Efficient computation on both CPU (NumPy) and NVIDIA GPU (CuPy / CUDA 12) backends.
- **EMRI Waveforms**: Integration with `FastEMRIWaveforms <https://github.com/BlackHolePerturbationToolkit/FastEMRIWaveforms>`_ for accurate EMRI modelling.
- **Fisher Information Matrix Analysis**: Complete parameter estimation uncertainty analysis.
- **Response Function**: Uses `fastlisaresponse <https://github.com/mikekatz04/lisa-on-gpu>`_ to efficiently compute the response of the LISA detector to EMRI waveforms.
- **LISA Noise Models**: Built-in support for LISA detector noise, from an analytic sensitivity curve to TDI noise PSDs (including correlated noise matrices) from LISAanalysistools.
- **Validated**: Compared against MCMC parameter estimation studies.

Getting Help
------------

- **Getting started**: Follow the :doc:`Quick Start guide <examples/quick_start_tutorial>` for a detailed walkthrough, and see the :doc:`examples`
- **API**: See the :doc:`API Reference <api/index>` for complete documentation of every function and class
- **Questions**: Open a `GitHub Discussion <https://github.com/perturber/StableEMRIFisher/discussions>`_
- **Bug Reports**: Submit a `GitHub Issue <https://github.com/perturber/StableEMRIFisher/issues>`_

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
