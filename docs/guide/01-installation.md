# 1. Installation

SEQUOIA is a Python program with a Qt desktop interface. It runs on macOS, Windows and Linux and
needs Python 3.12 or newer. The recommended way to install it is with
[uv](https://docs.astral.sh/uv/), which also downloads a suitable Python if you do not have one.

## Install uv

macOS and Linux:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Windows (PowerShell):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Open a new terminal afterwards so that the `uv` command is found.

## Get the code

With git:

```bash
git clone https://github.com/borankilic/SEQUOIA.git
cd SEQUOIA
```

Without git, download the ZIP file from the GitHub page (Code > Download ZIP), unpack it and open
a terminal in the unpacked folder.

## Install the dependencies

```bash
uv sync --all-extras
```

This creates a virtual environment in the project folder and installs everything, including the
two optional extras:

| Extra | Package | Used for |
|---|---|---|
| `gaussian` | thewalrus | an independent check of the Gaussian engine in the tests |
| `perceval` | perceval-quandela | the Perceval backend of the Photon counts tab |

`uv sync` without `--all-extras` is enough to run the program; the native engines need neither
extra.

## Start the program

```bash
uv run sequoia
```

The start screen opens (see [First steps](02-first-steps.md)). To open a setup file directly:

```bash
uv run sequoia setups/hbt_heralded.yaml
```

The first start takes longer because Python compiles the modules; later starts are faster.

## Check the installation

```bash
uv run pytest
```

runs the test suite (about 2000 tests, a few minutes). `uv run sequoia run
setups/laser_fiber_coupling.yaml` is a quick check without the interface: it prints the light on
every link of a fiber-coupling setup.

## Updating

```bash
git pull
uv sync --all-extras
```

## Common problems

**macOS: the window opens but loading a setup hangs, or Qt cannot find its plugins.** A `.venv`
folder inside a synced folder (Desktop or Documents with iCloud) can get its files flagged as
hidden. Python then ignores the editable-install `.pth` file. Keep the environment outside the
flagged folder name, for example:

```bash
rm -rf .venv && UV_PROJECT_ENVIRONMENT=venv uv sync --all-extras && ln -s venv .venv
```

**Linux: `qt.qpa.plugin: Could not load the Qt platform plugin "xcb"`.** Install the X11 libraries
Qt needs, for example on Ubuntu `sudo apt install libxcb-cursor0 libxkbcommon-x11-0`.

**Windows: `uv` is not recognised.** Open a new terminal after installing uv, or log out and in
again so that the updated `PATH` is read.

**No window on a remote machine.** The interface needs a display. On a server use the command line
(`sequoia run`, see [Command line and Python](07-command-line.md)); the tests run without a display
because they set `QT_QPA_PLATFORM=offscreen`.
