##### Author      : Francesco Massimo (Laboratoire de Physique des Gaz et des Plasmas, CNRS)
##### Purpose     : extract and visualize all data from all runs in the current working directory

import matplotlib.pyplot as plt
import os
import pandas as pd
import seaborn as sns

plt.rcParams.update({"font.size":16})

##### Read the optimization runs, i.e. all the directories that contain an optimization history
history_filename       = "optimization_history.csv"
runs_to_read           = sorted([directory for directory in os.listdir() if os.path.isfile(os.path.join(directory,history_filename))])

data_optimizations     = []
for run in runs_to_read:
    history            = pd.read_csv(os.path.join(run,history_filename))
    history.insert(0,"run",run)
    data_optimizations.append(history)
data_optimizations     = pd.concat(data_optimizations,ignore_index=True)

##### Save all the data in a single file
data_optimizations.to_csv("data_optimizations.csv",index=False)

##### Plot the positions and function values
columns                = list(data_optimizations.columns)
input_parameters_names = columns[columns.index("sample")+1:columns.index("function_value")]
data_to_plot           = data_optimizations[input_parameters_names+["function_value"]].dropna(axis=0)

plt.ion()
sns.pairplot(data_to_plot,kind="scatter",height=2,plot_kws=dict(hue=data_to_plot["function_value"],palette="blend:gold,dodgerblue",s=5))
