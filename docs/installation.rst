Installation
============

..
   The installation and test sections below are pulled in from README.md at build time,
   so the README is the single source for them. Edit them there.

.. include:: ../README.md
   :parser: myst_parser.sphinx_
   :start-after: <!-- install-start: this section is also included in docs/installation.rst -->
   :end-before: <!-- install-end -->

Run the Tests
~~~~~~~~~~~~~

.. include:: ../README.md
   :parser: myst_parser.sphinx_
   :start-after: <!-- tests-start: this section is also included in docs/installation.rst -->
   :end-before: <!-- tests-end -->

Building Documentation Locally
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Install the documentation dependencies, then build the docs with Sphinx. The example notebooks are rendered with ``nbsphinx``, which also needs `pandoc <https://pandoc.org/installing.html>`_, a program that ``pip`` does not install:

.. code-block:: bash

   # Install documentation dependencies
   pip install -e ".[docs]"
   conda install -c conda-forge pandoc  # or see pandoc.org/installing.html

   # Build documentation
   cd docs
   make clean
   make html

   # View documentation
   open _build/html/index.html  # macOS
   # or
   xdg-open _build/html/index.html  # Linux

The generated documentation is in ``docs/_build/html``; open ``index.html`` in a web browser.
