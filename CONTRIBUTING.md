# Contributing

Pull requests are welcome.

## Development setup

You need Python 3.10 or newer, a C++17 compiler and CMake 3.18 or newer.

```sh
uv sync --extra viz                  # or, with pip: python -m pip install -e ".[dev,viz]"
```

`uv sync` installs the `dev` group (pytest, h5py, ruff, mypy) along with the package, and
rebuilds the compiled core when the C++ sources or the build files change; pip rebuilds
it on every `pip install -e .`.

## Checks

CI runs the tests on Linux, macOS (Apple silicon and Intel) and Windows and ruff and
mypy on Linux, and its logs are kept free of warnings, not only of errors (with uv, put
`uv run` in front of each):

```sh
ruff check .
ruff format --check .
mypy
python tools/catalog.py check
pytest -W error
```

mypy checks every module but those `pyproject.toml` lists with `ignore_errors`, which did
not pass when the check began: a module leaves that list once it passes, and a new
module is checked from the start. CI pins mypy's version, so a new release of it does
not fail a pull request.

CI also measures the tests' coverage of the Python code (on Linux with Python 3.14; the
report is the run's `coverage` artifact) and runs the tests on a build of the native
module with AddressSanitizer and UndefinedBehaviorSanitizer, where a read or write out
of bounds or of freed memory, or undefined behaviour, stops them. To run those on Linux
with GCC:

```sh
python -m pip install ".[test]" -C cmake.build-type=RelWithDebInfo -C cmake.define.ACOUSTIC_SPACES_SANITIZE=ON
ASAN_OPTIONS=detect_leaks=0 LD_PRELOAD="$(gcc -print-file-name=libasan.so) $(gcc -print-file-name=libubsan.so)" pytest -W error
```

CI runs them in four parts side by side: `pytest --shard K/N` runs the K-th of N parts,
every N-th test from the K-th on.

A red job is a failure to look at, with two exceptions that CI heals by running the job
again, up to twice per run (`.github/workflows/rerun.yml`, with the rules in
`tools/ci_rerun.py`): a job whose runner GitHub lost (a step that never ended, and no
log), and a job that failed in a step that only fetches system packages.

On the Intel Mac a pull request runs the tests with Python 3.10 only: five macOS jobs
run at a time, and those are the slowest. The tests with Python 3.14, the editor's tests
and the wheels there run on main and on tags. There and on Windows the tests run in two
parts side by side, a job each, as under the sanitizers (`parts` in the test job's
`include`).

Text the editor or the command line shows is marked for translation and goes into the
catalogs with `python tools/catalog.py update`, translated; `check` fails otherwise. See
[docs/translating.md](docs/translating.md).

Tests that draw with OpenGL carry the `render` marker; without a display, run them with
`VTK_DEFAULT_OPENGL_WINDOW=vtkOSOpenGLRenderWindow` (Linux, with OSMesa installed).

The editor's tests (`tests/test_gui.py`, with the `gui` extra installed:
`uv sync --extra gui`) use Qt's off-screen platform unless `QT_QPA_PLATFORM` says
otherwise; there the 3D view shows a note instead and its click tests are skipped. To
run those too on Linux without a display:
`QT_QPA_PLATFORM=xcb xvfb-run -a uv run pytest -W error tests/test_gui.py`.

Example scenes live in `examples/<name>/scene.yaml`, with a comment at the top that
`acoustic-spaces examples` shows; wheels carry them as `acoustic_spaces/example_scenes`.

## Documentation

```sh
python -m pip install -e ".[docs]"     # or: uv sync --extra docs
python -m sphinx -W -b html docs docs/_build/html
python docs/print_pdf.py manual.pdf    # the user manual as one PDF; needs Chrome or Chromium
```

`print_pdf.py` prints the pages of the User manual and Reference sections of
`docs/index.md`, in that order, with a title page, the contents with page numbers and
bookmarks; links to the other pages go to the website. `--chrome` (or `CHROME`) names
the browser when it is not `google-chrome`. CI builds both on every pull request and, from
`main`, publishes the website with the PDF on GitHub Pages
(<https://naelolaiz.github.io/acoustic-spaces/>).

The front page is the README, a short summary that links to the user guide's pages in
`docs/` (getting started, the editor, scene files, simulation and so on); new features
get their details there and a line on the front page if they deserve one.
`docs/manual.md`, the user manual, orders those pages from a first simulation to the
advanced workflows and links to them without repeating them; a new page or a new
workflow gets its place there.
`docs/validation.md` is the validation report and
`docs/api.md` the API reference, generated from the docstrings.

`docs/screenshots.py` draws most of the documentation's pictures into `docs/images` from the
example scenes, with fixed seeds but for the editor's map; run it again after a change
that shows in them. The 3D pictures and the editor need a display with OpenGL
(`xvfb-run` gives one):

```sh
xvfb-run -a -s "-screen 0 1920x1080x24" python docs/screenshots.py --bras path/to/BRAS
```

## Validation scripts

`validation/` holds the longer checks behind the validation report. They are not part of
the test suite:

```sh
python -m pip install pyroomacoustics matplotlib
python validation/pyroomacoustics_crosscheck.py --json results.json --plots docs/validation
python validation/convolver_benchmark.py
python validation/wave_solver.py --plot docs/images/wave.png
```

The full list, with what each script checks and how long it takes, is under
*Reproducing* at the end of `docs/validation.md`.

## Releasing

The version is written in one place, `src/acoustic_spaces/_version.py`.

1. Set the version there and add its section to `CHANGELOG.md` (`## X.Y.Z`).
2. Merge to `main`, then tag that commit `vX.Y.Z`: push the tag
   (`git tag vX.Y.Z && git push origin vX.Y.Z`), or on GitHub's Releases page draft a new
   release, create the tag `vX.Y.Z` on `main` there and publish it.
3. CI builds and tests the wheels for every platform and Python version, checks that the
   tag matches the version, and attaches the wheels, the source distribution and the user
   manual's PDF to the GitHub release. A release made by CI takes that version's changelog section as its
   notes; one made on the Releases page keeps its own notes, or gets the changelog's
   when it has none.

Pull requests build the wheels for the oldest and the newest CPython only, so a tag can
still fail on the others. Nothing is published unless every job passes; after the fix is
merged, move the tag to the new `main` (`git tag -f vX.Y.Z origin/main && git push -f
origin vX.Y.Z`), which runs the release again and keeps a release made on the Releases
page.

The Intel Mac wheels come from GitHub's `macos-26-intel` runner, the last Intel macOS
image GitHub offers; GitHub has not announced when it goes. Once it does, build them on
`macos-latest` (Apple silicon) by setting `CIBW_ARCHS_MACOS: x86_64` for that job, which
cross-compiles them; cibuildwheel tests them under Rosetta 2 where the runner has it.

A release tag also uploads the wheels and the source distribution to PyPI, through PyPI's
trusted publishing, with no token stored anywhere. That needs, set up once by a
maintainer:

1. On PyPI, a trusted publisher for the project `acoustic-spaces`: owner `naelolaiz`,
   repository `acoustic-spaces`, workflow `ci.yml`, environment `pypi`. PyPI checks the
   repository's name, so a renamed repository needs the publisher changed too.
2. In the repository settings, the environment `pypi` (optionally requiring an approval)
   and the repository variable `PYPI_PUBLISH` set to `true`. Without it, a tag makes the
   GitHub release only.

PyPI takes each version once: a release that went wrong there gets a new version number.

The description on PyPI is the README with its relative links made absolute (see
`[tool.hatch.metadata.hooks.fancy-pypi-readme]` in `pyproject.toml`); CI checks the
source distribution's copy. Link from the README to the documentation as `docs/....md`, as
for the Sphinx front page, and to other files in the repository with their full GitHub
address.
