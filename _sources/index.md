---
github_url: https://github.com/hbmep/hbmep/docs
---

# onMEP

onMEP is a Python library for online acquisition of neural recruitment curves.

[![](https://img.shields.io/badge/stats.AP-arXiv.2610.15000-B31B1B.svg)](https://doi.org/10.48550/arXiv.2610.15000)
[![](https://github.com/hbmep/onmep/actions/workflows/documentation.yaml/badge.svg)](https://github.com/hbmep/onmep/actions/workflows/documentation.yaml)
[![](https://github.com/hbmep/onmep/actions/workflows/pages/pages-build-deployment/badge.svg)](https://github.com/hbmep/onmep/actions/workflows/pages/pages-build-deployment)

## How to use this guide

To begin, you can follow the {ref}`installation` guide to install onMEP on your computer.
After that, you can learn most of what you need from the tutorials below.
We recommend starting with {ref}`getting_started` and going from there.

We welcome bug reports, patches, feature requests, and other comments via [the GitHub issue tracker](https://github.com/hbmep/onmep/issues).

```{toctree}
:caption: User Guide
:maxdepth: 2

user/installation
```

```{toctree}
:caption: Examples
:maxdepth: 1

examples/getting_started
examples/protocol
examples/configuration
examples/remote
```

```{toctree}
:caption: Running an experiment
:maxdepth: 1

apps/run_agent
apps/run_viewer
apps/run_simulator
```

```{toctree}
:caption: Agents
:maxdepth: 1

agents/base_agent
agents/eig
agents/focused_eig
agents/evr
agents/pest
```

```{toctree}
:caption: Scheduler
:maxdepth: 1

scheduler
```

```{toctree}
:caption: Data structures
:maxdepth: 1

data/observation
data/posterior
data/checkpoint
```
