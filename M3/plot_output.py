import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import sys

# get file 
file_path = sys.argv[1]
print(f"Reading file: {file_path}")



# Adjust this path if res_lake1.pkl is in a different folder
pkl_path = os.path.join(os.path.dirname(__file__), file_path, "res_lake1.pkl")

if not os.path.exists(pkl_path):
    raise FileNotFoundError(
        f"Could not find '{pkl_path}'. Update pkl_path."
    )

try:
    with open(pkl_path, "rb") as f:
        res = pickle.load(f)
except TypeError as err:
    if "StringDtype" in str(err) or "pandas" in str(err):
        try:
            res = pd.read_pickle(pkl_path)
        except Exception as err2:
            raise RuntimeError(
                "Failed to load the pickle file with both pickle.load and pandas.read_pickle. "
                "This often happens when the file was created with a different pandas version."
            ) from err2
    else:
        raise

if isinstance(res, dict):
    print("Loaded dict with keys:", list(res.keys()))
else:
    print("Loaded object type:", type(res))

temp=  res['temp']
o2=  res['o2']
docr=  res['docr']
docl =  res['docl']
pocr=  res['pocr']
pocl=  res['pocl']

volume=  res['volume']
time=  res['time']
depth=  res['depth']

# Convert to numpy array if needed
def to_numpy(arr):
    if isinstance(arr, pd.DataFrame):
        return arr.values
    elif isinstance(arr, pd.Series):
        return arr.to_numpy()
    else:
        return np.asarray(arr)

temp = to_numpy(temp)
o2 = to_numpy(o2)
docl = to_numpy(docl)
docr = to_numpy(docr)
pocl = to_numpy(pocl)
pocr = to_numpy(pocr)
volume = to_numpy(volume)

if temp.ndim != 2:
    raise ValueError(f"Expected 2D temperature array, got shape {temp.shape}")

# Parse time labels (don't validate length yet)
time_labels = None
if isinstance(res, dict):
    for key in ["times", "timelabels", "time", "dates"]:
        if key in res:
            time_labels = res[key]
            break
else:
    for key in ["times", "timelabels", "time", "dates"]:
        if hasattr(res, key):
            time_labels = getattr(res, key)
            break

if time_labels is not None:
    try:
        if isinstance(time_labels, (list, np.ndarray)):
            time_labels = pd.to_datetime(time_labels)
        elif isinstance(time_labels, pd.Series):
            time_labels = pd.to_datetime(time_labels.values)
    except Exception:
        time_labels = None

# Parse depth labels (don't validate length yet)
depth_labels = None
if isinstance(res, dict):
    for key in ["depth", "z", "depths", "levels"]:
        if key in res:
            depth_labels = res[key]
            break
else:
    for key in ["depth", "z", "depths", "levels"]:
        if hasattr(res, key):
            depth_labels = getattr(res, key)
            break

if depth_labels is not None:
    try:
        depth_labels = np.asarray(depth_labels)
    except Exception:
        depth_labels = None

# Auto-detect orientation: prefer rows=time, cols=depth. If labels indicate swapped axes, transpose.
sh0, sh1 = temp.shape
transpose = False
if time_labels is not None:
    if len(time_labels) == sh1 and len(time_labels) != sh0:
        transpose = True
elif depth_labels is not None:
    if isinstance(depth_labels, np.ndarray) and len(depth_labels) == sh0 and len(depth_labels) != sh1:
        transpose = True

if transpose:
    temp = temp.T
    o2 = o2.T
    docl = docl.T
    docr = docr.T
    pocl = pocl.T
    pocr = pocr.T

n_time, n_depth = temp.shape
print(f"Temperature array shape: {temp.shape} (time steps x depth levels)")

# Now validate labels against final shape and build tick labels
x_ticks = None
x_labels = None
if time_labels is not None and len(time_labels) == n_time:
    x_ticks = np.linspace(0, n_time - 1, min(10, n_time), dtype=int)
    x_labels = [time_labels[i].strftime("%Y-%m-%d") for i in x_ticks]
else:
    time_labels = None

# Use depth labels if they match the depth dimension
y = None
if depth_labels is not None and isinstance(depth_labels, np.ndarray) and depth_labels.ndim == 1 and len(depth_labels) == n_depth:
    y = depth_labels
else:
    depth_labels = None

fig, axes = plt.subplots(3, 3, figsize=(18, 15))
axes = axes.flatten()  # make indexing easier

data_list = [
    (temp, "Temperature", "Temperature"),
    (o2 / volume, "DO (g/m3)", "Dissolved oxygen"),
    (docl / volume, "DOCL (g/m3)", "DOC-L"),
    (docr / volume, "DOCR (g/m3)", "DOC-R"),
    (pocl / volume, "POCL (g/m3)", "POC-L"),
    (pocr / volume, "POCR (g/m3)", "POC-R"),
]

# loop through datasets and axes
for i, (data, cbar_label, title) in enumerate(data_list):
    ax = axes[i]
    
    # Plot with time on the x-axis and depth on the y-axis.
    # `data` has shape (n_time, n_depth) so transpose for pcolormesh.
    mesh = ax.pcolormesh(
        np.arange(n_time + 1),
        -np.arange(n_depth + 1),
        data.T,
        cmap=plt.cm.get_cmap('Spectral_r'),
        shading="auto",
    )

    fig.colorbar(mesh, ax=ax, label=cbar_label)

    ax.set_title(title)
    ax.set_xlabel("Time step")
    ax.set_ylabel("Depth level")

    # X (time) ticks
    if time_labels is not None:
        ax.set_xticks(x_ticks)
        ax.set_xticklabels(x_labels, rotation=45, ha="right")

    # Y (depth) ticks: positions must match the negative depth coordinates
    if depth_labels is not None:
        ytick_pos = -np.arange(n_depth)
        ax.set_yticks(ytick_pos)
        ax.set_yticklabels(depth_labels)

# Hide unused subplots (since you only have 6 plots but 9 slots)
for j in range(len(data_list), len(axes)):
    axes[j].axis("off")

plt.tight_layout()
plt.show()
