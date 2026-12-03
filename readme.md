# PyTorch Lab

Learn PyTorch in small exercises. Predict the shape of each result, run the code, and explain what happened in your own words.

## Setup

From the repository root on macOS or Linux, create a virtual environment if you need one, then install the dependencies.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Lesson 1 · Tensor shapes

1. Launch Jupyter with `python -m notebook 01_tensor_shapes.ipynb`. Run one cell at a time to read a synthetic discharge hydrograph, select a gauge, handle a missing measurement, and estimate volume above a flow threshold.
2. Run `python 01_tensor_shapes.py` for a terminal walkthrough. Edit the input tensor or try the prompts at the bottom, then rerun it to see what changes.

## Lesson 2 · Supervised learning and discharge forecasts

Open `02_discharge_baselines.ipynb` to turn a discharge series into next-day forecasts. Try each short task before expanding its solution. Run `python 02_discharge_baselines.py` to explore how changing the test flows affects the scores.

## Lesson 3 · Autograd and the training loop

Open `03_autograd.ipynb` to calculate one gradient and parameter update by hand, then reproduce it with PyTorch. The notebook imports the regression model and training steps from `pytorch_lab/` and connects those files to DROP's `RunoffNet`.

## Lessons 4–9 · Build, train and validate a runoff and routing model

Use the lab environment with the harmonized Zarr store available under `../drop-ch/drop_ch_data`. Complete each task cell before running its check. Hints and solutions start collapsed. Every task cell begins with a `# TASK: name` line, so the solutions can be tested automatically (see [Checking the lessons](#checking-the-lessons)).

The lab never imports DROP. Lessons 6–9 read DROP's source files and run small probes with DROP's own interpreter (`../drop-ch/.venv/bin/python`) as subprocesses. Nothing is written into the `drop-ch` folder.

1. `04_feedforward_runoff.ipynb` builds two encoders and a prediction head, then trains a feed-forward model on PREVAH runoff.
2. `05_sequences_and_rnn.ipynb` builds a batched training pipeline, tests that a model can use earlier weather, and debugs its updates by fitting one batch.
3. `06_lstm_runoff.ipynb` starts from a bucket storage model, tests whether an ANN, RNN or LSTM can imitate it, works through one LSTM step by hand, trains the three models on 12 PREVAH HRUs with training-only scaling, gradient clipping and different context lengths, saves and restores a checkpoint, and traces the same stages in DROP's code.
4. `07_devices_and_inference.ipynb` covers CPU, CUDA and MPS: device selection, batch placement, a training update on a device, honest timing, inference, loading a checkpoint on another device, and what DROP's environment can do on this computer.
5. `08_routing_and_mass_balance.ipynb` turns runoff in mm/day into flow in m³/s, builds DROP's routing step (transport matrices and the daily loop) with a water-balance check, and compares it with DROP's `RoutingModel` through a probe.
6. `09_run_and_validate_drop.ipynb` runs DROP's tests, implements KGE and checks it against DROP's metric code, and recomputes the median KGE of the lumped, instant and routed models from the published predictions.

## Checking the lessons

`tools/run_with_solutions.py` fills every `# TASK:` stub of a notebook with the solution from its collapsed block, runs the notebook from top to bottom and reports the first failing cell. Your own notebook file is not changed.

```bash
python tools/run_with_solutions.py 06_lstm_runoff.ipynb
python tools/run_with_solutions.py 09_run_and_validate_drop.ipynb --keep /tmp/solved_09.ipynb
```

Lesson 6 trains small models and takes a few minutes on a CPU. Lessons 8 and 9 need `../drop-ch/.venv` with DROP's dependencies and, for the published-prediction check in lesson 9, the data under `../drop-ch/drop_ch_data/outputs`.

## Later · Discharge observations

We'll use the floodwater-harvesting project's existing loader to read its processed discharge observations. We'll inspect the returned data and repeat the shape and indexing exercises without rerunning preprocessing.
