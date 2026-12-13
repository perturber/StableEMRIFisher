Contributing and Development
=============================

We welcome contributions! Please:

1. **Report bugs** via `GitHub Issues <https://github.com/perturber/StableEMRIFisher/issues>`_
2. **Suggest features** through issue discussions
3. **Submit pull requests** with improvements
4. **Improve documentation** and examples
5. **Validate results** by sharing your comparison studies

For development, install StableEMRIFisher in editable mode with the development and documentation dependencies (add ``cuda12x`` if you are using NVIDIA GPUs):

.. code-block:: bash

   git clone https://github.com/perturber/StableEMRIFisher.git
   cd StableEMRIFisher
   pip install -e ".[dev,docs]"
