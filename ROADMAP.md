# Roadmap

Written 27 December 2026, against v1.3.3. Items marked **(tested)** were tried while writing this
plan; see [What was checked](#what-was-checked).

## Summary

1. **uv, Poetry, PDM, Pipenv and pixi can already use the package**, because they install from
   PyPI. They only need documentation.
2. **conda is the one real gap.** Linux and macOS are straightforward. Windows is blocked, because
   conda-forge's newest TensorFlow for Windows is 1.14 and the package needs 2.16 or later.
3. **Making TensorFlow optional removes that block.** The current code already runs a real Teachable
   Machine model on Keras with PyTorch and no TensorFlow **(tested)**.
4. **The best new feature is loading a model from its Teachable Machine share link**, with no
   Keras export and no files to unzip.

## Teachable Machine today

The site is online (release 2.4.19) with three project types: image, sound and pose. It promises
more model types, but shows no new ones.

| Project | Exports | Supported here |
|---|---|---|
| Image | TensorFlow.js, Keras `.h5`, SavedModel, TFLite, quantized TFLite, Edge TPU | Keras only. TFLite is in Teachable Machine Lite |
| Sound | TensorFlow.js, TFLite | No |
| Pose | TensorFlow.js | No |

Users' problems in Google's community repository:

- **Exports fail on Google's side.** People reported "Something went wrong while converting" for
  the TensorFlow and TFLite downloads
  ([#466](https://github.com/googlecreativelab/teachablemachine-community/issues/466),
  [#467](https://github.com/googlecreativelab/teachablemachine-community/issues/467)). Share links
  skip that conversion step.
- **Exported models don't load in recent TensorFlow**
  ([#429](https://github.com/googlecreativelab/teachablemachine-community/issues/429)). This package
  already solves that, which is worth saying at the top of the README.
- **Sound models in Python** are a long-standing request
  ([#36](https://github.com/googlecreativelab/teachablemachine-community/issues/36),
  [#197](https://github.com/googlecreativelab/teachablemachine-community/issues/197)).

## Releases

Sizes are relative: **S** is a small change, **M** is several connected changes, **L** is a project
of its own.

### 1.3.4: easier to find and install

**Status:** implemented, not released yet.

| Change | Why | Size |
|---|---|---|
| Add install instructions for uv, Poetry, PDM, Pipenv and pixi | They already worked, but nothing said so | S |
| Run the tests on Windows and macOS, and on Python 3.14 | CI was Linux only, yet recent fixes were for Windows bugs | S |
| Run the tests weekly as well as on each push | New TensorFlow or Keras releases can break loading without any change here | S |
| Test with a real Teachable Machine model | The other tests build look-alike models. Google's repository has a sample under Apache 2.0 | S |
| Improve the PyPI page: keywords, documentation and changelog links, a one-sentence summary, Python 3.14 | It only linked to GitHub, and the summary contained a run of stray spaces | S |
| Declare `h5py` as a dependency | The code imports it, but relied on TensorFlow to install it | S |
| Document the Intel Mac limit | Installation fails on Python 3.13, but works on 3.12 **(tested)** | S |

### 1.4.0: a better everyday API

| Change | Why | Size |
|---|---|---|
| Accept OpenCV frames, NumPy arrays and PIL images as well as paths | Webcam programs must save every frame to disk first. Teachable Machine Lite already accepts frames | M |
| Make TensorFlow replaceable: import `keras` directly and select an installed backend | Needed for conda on Windows. Keras doesn't look for PyTorch by itself **(tested)**, so the package must select it | M |
| Show the real cause when a model doesn't load | Every such failure says "Model file not found", even when the file is there | S |
| Add a `label` value without the number (`"Cat"`, not `"0 Cat"`) | Every user has to strip it. A new key keeps old code working | S |
| Stop printing on load and on every prediction, and stop changing NumPy's global print settings | A library should leave the user's console alone | S |
| Add type hints and `teachable_machine.__version__` | Better editor support. The version file isn't in the installed package | S |

`pip install teachable-machine` keeps installing TensorFlow, so beginners see no change.

For colour order, treat arrays as BGR, as OpenCV provides them, with an option for RGB. Check that
this matches Teachable Machine Lite before release.

### 1.5.0: load from anywhere

| Change | Why | Size |
|---|---|---|
| `TeachableMachine.from_url("https://teachablemachine.withgoogle.com/models/...")` | No export or labels file, and it avoids Google's failing converter. Feasible **(tested)** | M |
| Open the downloaded `.zip` directly, in Keras or TensorFlow.js format | Removes the unzip step and mismatched label files | M |
| A command: `teachable-machine photo.jpg --model model.zip` | Usable without writing Python, and lets `uvx` run it | S |
| Classify several images in one call | Faster for folders of images | S |

Rules for `from_url`: accept only Google's Teachable Machine address, limit the download size, keep a
local copy, and allow only the layer types Teachable Machine uses. A share link is someone else's
file. The link format is also not a documented Google API, so local files must always keep working.

### Later

- **Sound models (L), in Teachable Machine Lite first.** Google exports them as TFLite, which that
  package already runs. Here it would mean rebuilding the audio processing.
- **Version 2.0**, only when there is a reason to break compatibility, such as dropping Python 3.9 or
  no longer installing TensorFlow by default.

### Not planned

- **Pose models.** The only export is TensorFlow.js, and it also needs PoseNet running in Python.
  Reconsider if users ask.
- **Homebrew, apt, Chocolatey and similar.** They distribute applications, not Python libraries.
- **Training models.** That is what the Teachable Machine site is for.

## Package managers

| Tool | Today | What to do |
|---|---|---|
| pip | Works | Nothing |
| uv | Resolves on Windows, Linux and macOS **(tested)** | Document `uv add teachable-machine` |
| Poetry, PDM, Pipenv | Resolve **(tested)** | Document `poetry add`, `pdm add`, `pipenv install` |
| pixi | Installs from PyPI | Document `pixi add --pypi teachable-machine` |
| piwheels (Raspberry Pi) | Already listed | Point Pi users to Teachable Machine Lite |
| **conda, mamba, pixi with conda packages** | **Not available** | Publish on conda-forge |

### conda-forge

| Platform | TensorFlow on conda-forge | Enough (2.16+)? |
|---|---|---|
| Linux x86-64 | 2.21.0 | Yes |
| macOS Apple silicon | 2.21.0 | Yes |
| Linux ARM | 2.19.1 | Yes |
| macOS Intel | 2.18.0 | Yes |
| **Windows** | **1.14.0** | **No** |

Windows is about 44% of this package's PyPI downloads that report an operating system, over the last
180 days. PyTorch, Keras, Pillow and NumPy are all current on conda-forge for Windows.

**Recommendation: submit after 1.4.0**, using TensorFlow on Linux and macOS and PyTorch on Windows.
Submitting now would work on Linux and macOS, but leave Windows users with a confusing install error.

Steps:

1. Release 1.4.0 on PyPI. The source file must include the license, and it already does.
2. Fork [conda-forge/staged-recipes](https://github.com/conda-forge/staged-recipes) and create a branch.
3. In `recipes/`, generate the recipe:
   `rattler-build generate-recipe pypi teachable-machine --write`
4. Mark it `noarch: python`, list yourself as maintainer, add an import test, and set the backend for
   each system:

   ```yaml
   # Draft, not built yet
   run:
     - python >=${{ python_min }}
     - keras >=3
     - h5py
     - numpy
     - pillow
     - if: win
       then:
         - __win
         - pytorch
       else:
         - __unix
         - tensorflow >=2.16
   ```

5. Open the pull request and ask reviewers to confirm the Windows setup. The PyPI version still lists
   TensorFlow as required, so the `pip check` test has to be turned off for the Windows build.
6. After it is merged, conda-forge creates a repository that you maintain. Its bot opens a pull request
   for each new PyPI release, and you review and merge it.

Then add `conda install -c conda-forge teachable-machine` to the README and documentation, and do the
same for Teachable Machine Lite. Its main dependency, `ai-edge-litert`, isn't on conda-forge, so that
one has to be solved first.

## Reaching more people

- **A Google Colab notebook** linked from the README: try the package with nothing installed. (S)
- **A README that starts with the problem**: "Load your Teachable Machine model in Python, on current
  TensorFlow", then a five-line image example before the webcam one. (S)
- **A comparison table** for this package and Teachable Machine Lite, in both READMEs. (S)
- **A pull request to Google's community repository** that mentions the package near its Keras example.
  Its code was last updated in March 2026, so a reply may be slow. (S)
- **A short Arabic quick start.** Arabic class names work since 1.3.3. (S)

## Order of work

1. 1.3.4: tests and documentation, so later changes are safer.
2. 1.4.0: camera frames and replaceable TensorFlow.
3. conda-forge, on every platform.
4. 1.5.0: share links, `.zip` files and the command.
5. Sound models in Teachable Machine Lite.

## What was checked

- **Running without TensorFlow, and loading a share link.** One public image model was downloaded from
  its share link, repacked as `.h5`, and loaded with the unmodified 1.3.3 code on Python 3.13,
  Keras 3.16 and PyTorch 2.16. All its weights loaded, and it classified three generated test images.
- **PyTorch and TensorFlow predictions.** On Google's sample model, PyTorch matched TensorFlow 2.3.0 to
  within 0.000005 on four test images. Compare a few more models before releasing 1.4.0.
- **Installing.** uv could resolve 1.3.3 on Python 3.9, 3.12 and 3.14 for Windows, Linux and Apple
  silicon Macs. Poetry, PDM and Pipenv could also resolve it on Windows. This checks versions only, and
  nothing was installed. pixi wasn't run.
- **Export formats** come from Google's converter code and FAQ. No model was trained and exported.
