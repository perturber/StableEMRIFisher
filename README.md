# StableEMRIFisher (SEF)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/_static/Default%20reversed.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/_static/Default.png">
    <img src="docs/_static/Default.png" alt="StableEMRIFisher Logo" width="300"/>
  </picture>
</p>

<p align="center">
  <a href="https://doi.org/10.5281/zenodo.23449875"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.23449875.svg" alt="DOI"></a>
  <a href="https://stableemrifisher.readthedocs.io"><img src="https://readthedocs.org/projects/stableemrifisher/badge/?version=latest" alt="Documentation"></a>
  <a href="https://github.com/perturber/StableEMRIFisher/releases"><img src="https://img.shields.io/github/v/release/perturber/StableEMRIFisher" alt="Latest release"></a>
  <img src="https://img.shields.io/badge/python-3.12%2B-blue" alt="Python 3.12+">
  <a href="https://github.com/BlackHolePerturbationToolkit/FastEMRIWaveforms"><img src="https://img.shields.io/badge/FEW-2.2.1.post1-blueviolet" alt="FastEMRIWaveforms 2.2.1.post1"></a>
  <img src="https://img.shields.io/badge/GPU-CUDA%2012-76B900" alt="GPU: CUDA 12">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="License: MIT"></a>
</p>

<!-- overview-start: this section is also included in docs/index.rst -->
**StableEMRIFisher** (SEF) is a Python package for computing stable Fisher information matrices for Extreme Mass Ratio Inspiral (EMRI) gravitational wave sources, on both CPUs and GPUs. It computes robust numerical derivatives of EMRI waveforms using finite differencing, and returns Fisher matrices that can be used for accelerated parameter estimation analyses or population inference.
<!-- overview-end -->

StableEMRIFisher is built on [FastEMRIWaveforms](https://github.com/BlackHolePerturbationToolkit/FastEMRIWaveforms) (FEW). See the [documentation](https://stableemrifisher.readthedocs.io) and [Quick Start Tutorial](https://stableemrifisher.readthedocs.io/en/latest/examples/quick_start_tutorial.html) to get started.

## Installation

<!-- install-start: this section is also included in docs/installation.rst -->
Requires **Python 3.12+**. Installing StableEMRIFisher installs **FastEMRIWaveforms (FEW) v2.2.1.post1** automatically.

First, create a fresh conda environment and clone the repository:

```bash
conda create -n sef_env python=3.12
conda activate sef_env
git clone https://github.com/perturber/StableEMRIFisher.git
cd StableEMRIFisher
```

Next, select your platform and options below:

<details>
<summary><strong>Linux</strong></summary>

<blockquote>

<details>
<summary><strong>CPU</strong></summary>

<blockquote>

<details>
<summary>Without LISA response</summary>

```bash
pip install -e .
```

</details>

<details>
<summary>With LISA response (<code>lisaanalysistools==1.2.0</code> &amp; <code>fastlisaresponse==1.1.17</code>)</summary>

```bash
pip install -e ".[response]"
```

</details>

</blockquote>

</details>

<details>
<summary><strong>NVIDIA GPU — CUDA 12</strong></summary>

> **Do not install CuPy with conda** (`conda install cupy`). The `cuda12x` extra installs pip's `cupy-cuda12x` automatically; mixing conda's `cupy` breaks it.

<blockquote>

<details>
<summary>Without LISA response</summary>

```bash
pip install -e ".[cuda12x]"
```

</details>

<details>
<summary>With LISA response (<code>lisaanalysistools-cuda12x==1.2.0</code> &amp; <code>fastlisaresponse-cuda12x==1.1.17</code>)</summary>

```bash
pip install -e ".[cuda12x,response-cuda12x]"
```

</details>

</blockquote>

</details>

<details>
<summary>Building FEW from source with CUDA (advanced)</summary>

If you need a custom source build of FEW rather than the PyPI CUDA wheel, build FEW first and install StableEMRIFisher *without* the `cuda12x` extra:

```bash
conda create -n sef_env -c conda-forge --override-channels cxx-compiler python=3.12 pkgconfig
conda activate sef_env

# 1. Build FEW v2.2.1.post1 with GPU support
git clone https://github.com/BlackHolePerturbationToolkit/FastEMRIWaveforms.git
cd FastEMRIWaveforms && git checkout v2.2.1.post1
pip install -e . --config-settings=cmake.define.FEW_WITH_GPU=ON

# 2. CuPy and CUDA runtime (match the CUDA version reported by nvidia-smi)
pip install cupy-cuda12x 'nvidia-cuda-runtime-cu12==12.4.*'
python -c "import few; print(few.get_backend('cuda12x'))"

# 3. StableEMRIFisher
cd .. && git clone https://github.com/perturber/StableEMRIFisher.git
cd StableEMRIFisher && pip install -e .
```

</details>

</blockquote>

</details>

<details>
<summary><strong>macOS (Apple Silicon / Intel)</strong></summary>

<blockquote>

<details>
<summary><strong>Without LISA response (CPU)</strong></summary>

```bash
pip install -e .
```

</details>

<details>
<summary><strong>With LISA response (build from source)</strong></summary>

The pre-built macOS PyPI wheels of `lisaanalysistools` and `fastlisaresponse` bundle separate copies of the GCC C++ runtime and crash when loaded together, so build `lisaanalysistools==1.2.0` and `fastlisaresponse==1.1.17` from source. You need a C++ compiler (e.g. `conda install -c conda-forge cxx-compiler`, then re-activate `sef_env`):

```bash
# 1. Build lisaanalysistools v1.2.0 (fetch its LATW submodule over HTTPS)
GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0='url.https://github.com/.insteadOf' GIT_CONFIG_VALUE_0='git@github.com:' \
    pip install "lisaanalysistools @ git+https://github.com/mikekatz04/LISAanalysistools.git@v1.2.0"

# 2. Build fastlisaresponse v1.1.17 against the installed lisaanalysistools
pip install scikit-build-core setuptools-scm cython "astropy<8" cmake ninja
pip install --no-build-isolation \
    "fastlisaresponse @ git+https://github.com/mikekatz04/lisa-on-gpu.git@v1.1.17"

# 3. Install StableEMRIFisher
pip install -e .
```

</details>

</blockquote>

</details>

*Note: The LISA response packages (`lisaanalysistools` and `fastlisaresponse`) are optional and can also be added later without reinstalling StableEMRIFisher. Without `lisaanalysistools`, `write_psd_file` and `load_psd` are unavailable, so pass your own `noise_model` or load a saved PSD with `load_psd_from_file`.*
<!-- install-end -->

## Run the Tests

<!-- tests-start: this section is also included in docs/installation.rst -->
Run the test suite from the root of the repository to verify your installation (the first run downloads FEW's data files):

```bash
pytest            # fast tests (~1 minute on a laptop CPU)
pytest -m slow    # full suite: adds step-size search, plots, and the LISA response
```

See the [tests README](https://github.com/perturber/StableEMRIFisher/blob/main/tests/README.md) for what each test checks.
<!-- tests-end -->

## Documentation

Full documentation is available at [stableemrifisher.readthedocs.io](https://stableemrifisher.readthedocs.io):

- [Installation Guide](https://stableemrifisher.readthedocs.io/en/latest/installation.html)
- [Quick Start Tutorial](https://stableemrifisher.readthedocs.io/en/latest/examples/quick_start_tutorial.html)
- [Examples](https://stableemrifisher.readthedocs.io/en/latest/examples.html) ([notebooks & scripts on GitHub](https://github.com/perturber/StableEMRIFisher/tree/main/examples))
- [API Reference](https://stableemrifisher.readthedocs.io/en/latest/api/index.html)
- [Validation Studies](https://stableemrifisher.readthedocs.io/en/latest/validation/validation.html)

## Citation

<!-- citation-start: this section is also included in docs/citation.rst -->
If you use StableEMRIFisher in your research, please cite the Zenodo DOI ([10.5281/zenodo.23449875](https://doi.org/10.5281/zenodo.23449875)) together with the exact version you used (`stableemrifisher.__version__`). Metadata is also available in `CITATION.cff`.

> Kejriwal, S., Burke, O., Chapman-Bird, C., & J. K. Chua, A. (2026). StableEMRIFisher (Version v2.1.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.23449875

```bibtex
@software{Kejriwal_StableEMRIFisher_2026,
  author       = {Kejriwal, Shubham and Burke, Ollie and Chapman-Bird, Christian and J. K. Chua, Alvin},
  title        = {StableEMRIFisher},
  version      = {v2.1.0},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.23449875},
  url          = {https://doi.org/10.5281/zenodo.23449875}
}
```

Please also cite [FastEMRIWaveforms](https://github.com/BlackHolePerturbationToolkit/FastEMRIWaveforms) and other dependencies as appropriate.

<details>
<summary>FastEMRIWaveforms BibTeX entries</summary>

```bibtex
@article{Chua:2020stf,
   author = "Chua, Alvin J. K. and Katz, Michael L. and Warburton, Niels and Hughes, Scott A.",
   title = "{Rapid generation of fully relativistic extreme-mass-ratio-inspiral waveform templates for LISA data analysis}",
   eprint = "2008.06071",
   archivePrefix = "arXiv",
   primaryClass = "gr-qc",
   doi = "10.1103/PhysRevLett.126.051102",
   journal = "Phys. Rev. Lett.",
   volume = "126",
   number = "5",
   pages = "051102",
   year = "2021"
}

@article{Katz:2021yft,
   author = "Katz, Michael L. and Chua, Alvin J. K. and Speri, Lorenzo and Warburton, Niels and Hughes, Scott A.",
   title = "{Fast extreme-mass-ratio-inspiral waveforms: New tools for millihertz gravitational-wave data analysis}",
   eprint = "2104.04582",
   archivePrefix = "arXiv",
   primaryClass = "gr-qc",
   doi = "10.1103/PhysRevD.104.064047",
   journal = "Phys. Rev. D",
   volume = "104",
   number = "6",
   pages = "064047",
   year = "2021"
}

@article{Speri:2023jte,
   author = "Speri, Lorenzo and Katz, Michael L. and Chua, Alvin J. K. and Hughes, Scott A. and Warburton, Niels and Thompson, Jonathan E. and Chapman-Bird, Christian E. A. and Gair, Jonathan R.",
   title = "{Fast and Fourier: Extreme Mass Ratio Inspiral Waveforms in the Frequency Domain}",
   eprint = "2307.12585",
   archivePrefix = "arXiv",
   primaryClass = "gr-qc",
   doi = "10.3389/fams.2023.1266739",
   journal = "Front. Appl. Math. Stat.",
   volume = "9",
   year = "2024"
}

@article{Chapman-Bird:2025xtd,
   author = "Chapman-Bird, Christian E. A. and others",
   title = "{The Fast and the Frame-Dragging: Efficient waveforms for asymmetric-mass eccentric equatorial inspirals into rapidly-spinning black holes}",
   eprint = "2506.09470",
   archivePrefix = "arXiv",
   primaryClass = "gr-qc",
   month = "6",
   year = "2025"
}
```

</details>
<!-- citation-end -->

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

## Acknowledgments

<!-- acknowledgments-start: this section is also included in docs/citation.rst -->
StableEMRIFisher development has been supported by:
- **National University of Singapore**: IT Research and Computing Group
- **Institute for Mathematical Science, National University of Singapore**: Workshop on Mathematical Methods for the General Relativistic Two-Body Problem
- **Centre National de la Recherche Scientifique (CNRS)**: Laboratoire des 2 Infinis - Toulouse scientific computing
- **European Research Council**: ERC Consolidator Grant "NewNear" (Grant No. 864035)
- **European Research Council**: ERC Synergy Grant "GWSky" (Grant No. 101167314), funded by the European Union
- **Max Planck Institute for Gravitational Physics (Albert Einstein Institute), Potsdam**

Special thanks to the FastEMRIWaveforms development team and the LISA Consortium.

Claude (Anthropic) and Gemini (Google) were used as AI assistants in the development, testing and debugging of StableEMRIFisher. All changes were reviewed by the developers.
<!-- acknowledgments-end -->
