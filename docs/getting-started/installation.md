# Installation

## Install the package { #how-to-install-the-package }

=== "pip"

    ```bash
    pip install teachable-machine
    ```

=== "uv"

    ```bash
    uv add teachable-machine
    ```

=== "Poetry"

    ```bash
    poetry add teachable-machine
    ```

=== "PDM"

    ```bash
    pdm add teachable-machine
    ```

=== "Pipenv"

    ```bash
    pipenv install teachable-machine
    ```

=== "pixi"

    ```bash
    pixi add python
    pixi add --pypi teachable-machine
    ```

Except for pip, run these inside a project you have already created with that tool.

This also installs TensorFlow, which is large, so the first installation takes a while.

!!! tip "Use a virtual environment"

    It keeps TensorFlow and its dependencies separate from your other projects:

    === "Windows"

        ```powershell
        python -m venv .venv
        .venv\Scripts\activate
        pip install teachable-machine
        ```

    === "Linux and macOS"

        ```bash
        python -m venv .venv
        source .venv/bin/activate
        pip install teachable-machine
        ```

The webcam examples also need OpenCV. Its package is called `opencv-python`; install it the same way:

```bash
pip install opencv-python
```

## Install with conda

The package isn't on conda-forge yet. Create a conda environment, then use pip inside it:

```bash
conda create -n teachable-machine python=3.13 pip
conda activate teachable-machine
pip install teachable-machine
```

## Intel Macs { #intel-macs }

Use Python 3.12 or earlier. TensorFlow no longer releases versions for Intel Macs, and the last one
that works with this package doesn't support Python 3.13. Macs with Apple silicon aren't affected.

## Check the installation

```bash
python -c "from teachable_machine import TeachableMachine; print('Ready')"
```

TensorFlow may print some informational messages first.

## Next step

[Export your model](export-model.md), then follow the [Quick Start](quickstart.md).
