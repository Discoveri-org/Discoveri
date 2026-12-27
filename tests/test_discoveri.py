##### Purpose     : automatic tests, launched by GitHub at each push (see .github/workflows/tests.yml).
#####               They can also be launched with the command: python3 -m pytest tests

import os,sys,subprocess,glob,json
import numpy as np
import pandas as pd
import pytest

path_discoveri = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0,path_discoveri)

from discoveriMain import createOptimizationRun

search_interval        = [[-5.,5.],[10.,20.]]
input_parameters_names = ["x","y"]

# all the optimization methods, with their number of samples per iteration, number of iterations and hyperparameters
optimization_methods   = [("Random Search"                       ,10, 8,{}),
                          ("Grid Search"                         ,10, 8,{"samples_per_dimension":[8,10]}),
                          ("Bayesian Optimization"               , 2,10,{"length_scale":0.3}),
                          ("Particle Swarm Optimization"         ,10,20,{"c1":1.5,"c2":1.5,"w":0.7}),
                          ("Particle Swarm Optimization"         ,12,20,{"use_multiple_swarms":True,"subswarm_size":4,"subswarm_regrouping":True}),
                          ("Adaptive Particle Swarm Optimization",10,20,{}),
                          ("FST-PSO"                             ,10,20,{}),
                          ("Genetic Algorithm"                   ,10,20,{}),
                          ("CMA-ES"                              ,10,20,{})]

def paraboloid(position): # maximum equal to 3 in (2,13)
    return 3.-(position[0]-2.)**2-(position[1]-13.)**2

def executeOptimizationRun(directory,optimization_method,number_of_samples_per_iteration,number_of_iterations,hyperparameters,**kwargs):
    # execute an optimization run in the given directory
    os.makedirs(directory,exist_ok=True)
    os.chdir(directory)
    optimization_run = createOptimizationRun(optimization_method=optimization_method,search_interval=search_interval,
                                             input_parameters_names=input_parameters_names,test_function=paraboloid,
                                             number_of_samples_per_iteration=number_of_samples_per_iteration,
                                             number_of_iterations=number_of_iterations,**hyperparameters,**kwargs)
    optimization_run.execute()
    return optimization_run,pd.read_csv("optimization_history.csv")

@pytest.mark.parametrize("optimization_method,number_of_samples_per_iteration,number_of_iterations,hyperparameters",optimization_methods)
def test_optimization_methods(tmp_path,optimization_method,number_of_samples_per_iteration,number_of_iterations,hyperparameters):
    parameters               = (optimization_method,number_of_samples_per_iteration,number_of_iterations,hyperparameters)
    optimization_run,history = executeOptimizationRun(tmp_path/"run_0",*parameters,random_seed=1)

    # all the evaluations are written, and their positions are in the search interval
    assert len(history)==number_of_samples_per_iteration*number_of_iterations
    for name,interval in zip(input_parameters_names,search_interval):
        assert history[name].between(interval[0],interval[1]).all()

    # the file contains the same numbers used by the optimizer
    history_optimizer        = optimization_run.optimizer.history_samples_positions_and_function_values.reshape(len(history),3)
    assert np.allclose(history[["x","y","function_value"]].to_numpy(),history_optimizer)
    assert np.isclose(optimization_run.optimizer.optimum_function_value,history["function_value"].max())

    # the optimizer gets near the maximum
    assert history["function_value"].max()>1.5

    # the same seed gives the same results, a different seed does not
    _,history_same_seed      = executeOptimizationRun(tmp_path/"run_1",*parameters,random_seed=1)
    _,history_other_seed     = executeOptimizationRun(tmp_path/"run_2",*parameters,random_seed=2)
    assert history["function_value"].equals(history_same_seed["function_value"])
    if (optimization_method!="Grid Search"):
        assert not history["function_value"].equals(history_other_seed["function_value"])

def prepareSimulationFiles(directory):
    # files of a "simulation" that writes the function value in a file
    with open(directory/"namelist.py","w") as file:
        file.write("# Configuration to simulate\n")
        file.write("function_value = 3.-(configuration['x']-2.)**2-(configuration['y']-13.)**2\n")
        file.write("with open('result.txt','w') as file:\n    file.write(repr(function_value))\nprint('END')\n")
    with open(directory/"launch.sh","w") as file:
        file.write(sys.executable+" namelist.py > simulation.log 2>&1 &\n")

def readResult():
    with open("result.txt","r") as file:
        return float(file.read())

def executeRunWithSimulations(tmp_path,**kwargs):
    prepareSimulationFiles(tmp_path)
    os.makedirs(tmp_path/"run")
    os.chdir(tmp_path/"run")
    optimization_run         = createOptimizationRun(input_parameters_names=input_parameters_names,
                                                     simulation_postprocessing_function=readResult,command_to_launch_jobs="sh launch.sh",
                                                     name_log_file_simulations="simulation.log",word_marking_end_of_simulation_in_log_file="END",
                                                     path_input_namelist=str(tmp_path/"namelist.py"),name_input_namelist="namelist.py",
                                                     path_submission_script=str(tmp_path/"launch.sh"),time_to_wait_for_iteration_results=0.2,**kwargs)
    optimization_run.execute()
    return pd.read_csv("optimization_history.csv")

def test_optimization_of_simulations(tmp_path):
    history                  = executeRunWithSimulations(tmp_path,optimization_method="Particle Swarm Optimization",search_interval=search_interval,
                                                         number_of_samples_per_iteration=4,number_of_iterations=3)
    assert sorted(history["configuration"])==list(range(0,12))
    assert np.allclose(history["function_value"],3.-(history["x"]-2.)**2-(history["y"]-13.)**2)

    # the link must lead to the folder of the best simulation
    best_configuration       = history.loc[history["function_value"].idxmax(),"configuration"]
    assert os.readlink("best_configuration")=="Config_id_"+str(best_configuration).zfill(7)

positions_user_defined_samples = np.array([[1.,11.],[2.,13.],[2.,13.],[4.,12.],[-3.,20.],[0.,15.],[2.5,13.]])

@pytest.mark.parametrize("number_of_samples_per_iteration,number_of_iterations",[(None,1),(3,3),(7,1),(10,1)])
def test_user_defined_samples(tmp_path,number_of_samples_per_iteration,number_of_iterations):
    # the maximum is in the first iteration, while the last iteration can have fewer samples than the others
    os.chdir(tmp_path)
    optimization_run         = createOptimizationRun(optimization_method="User-Defined Samples",positions=positions_user_defined_samples.tolist(),
                                                     input_parameters_names=input_parameters_names,test_function=paraboloid,
                                                     number_of_samples_per_iteration=number_of_samples_per_iteration)
    optimization_run.execute()
    history                  = pd.read_csv("optimization_history.csv")
    assert np.array_equal(history[["x","y"]].to_numpy(),positions_user_defined_samples)
    assert np.allclose(history["function_value"],[paraboloid(position) for position in positions_user_defined_samples])
    assert list(history["configuration"])==list(range(0,7))
    assert history["iteration"].max()==number_of_iterations
    assert optimization_run.optimizer.optimum_function_value==3.
    runScript(os.path.join(path_discoveri,"postprocessing_scripts","readAndPlotOptimizationHistory.py"),tmp_path)

@pytest.mark.parametrize("parameters",[{},{"positions":[1.,2.]},{"positions":[]},{"positions":[[1.,float("nan")]]},
                                       {"positions":[[1.,2.]],"search_interval":[[5.,6.],[0.,3.]]},{"positions":[[1.,2.],[3.,4.]],"number_of_iterations":5}])
def test_wrong_user_defined_samples(tmp_path,parameters):
    os.chdir(tmp_path)
    with pytest.raises(ValueError):
        createOptimizationRun(optimization_method="User-Defined Samples",test_function=paraboloid,**parameters)

def test_user_defined_samples_with_simulations(tmp_path):
    history                  = executeRunWithSimulations(tmp_path,optimization_method="User-Defined Samples",positions=positions_user_defined_samples,
                                                         number_of_samples_per_iteration=3)
    history                  = history.sort_values("configuration")
    assert np.array_equal(history[["x","y"]].to_numpy(),positions_user_defined_samples)
    assert np.allclose(history["function_value"],[paraboloid(position) for position in positions_user_defined_samples])
    assert os.readlink("best_configuration") in ["Config_id_0000001","Config_id_0000002"]

def runScript(path_script,directory):
    # run a script without opening the figures
    environment              = dict(os.environ,MPLBACKEND="Agg",PYTHONPATH=path_discoveri)
    result                   = subprocess.run([sys.executable,path_script],cwd=directory,env=environment,capture_output=True,text=True)
    assert result.returncode==0,result.stderr

@pytest.mark.parametrize("path_example",sorted(glob.glob(path_discoveri+"/examples/input*.py")),ids=os.path.basename)
def test_examples(tmp_path,path_example):
    runScript(path_example,tmp_path)

@pytest.mark.parametrize("path_tutorial",sorted(glob.glob(path_discoveri+"/examples/tutorials/*.ipynb")),ids=os.path.basename)
def test_tutorials(tmp_path,path_tutorial):
    # run the code cells of the notebook as a script
    with open(path_tutorial,encoding="utf-8") as file:
        cells                = json.load(file)["cells"]
    with open(tmp_path/"tutorial.py","w",encoding="utf-8") as file:
        file.write("\n".join("".join(cell["source"]) for cell in cells if cell["cell_type"]=="code"))
    runScript(tmp_path/"tutorial.py",tmp_path)

@pytest.mark.parametrize("optimization_method,script",[("FST-PSO","readAndPlotFSTPSOHistoryHyperparameters.py"),
                                                       ("Adaptive Particle Swarm Optimization","readAndPlotAdaptiveParticleSwarmOptimizationHistoryHyperparameters.py")])
def test_postprocessing_scripts(tmp_path,optimization_method,script):
    for run in ["run_0","run_1"]:
        executeOptimizationRun(tmp_path/run,optimization_method,6,5,{})
    path_scripts             = os.path.join(path_discoveri,"postprocessing_scripts")
    runScript(os.path.join(path_scripts,script),tmp_path/"run_0")
    runScript(os.path.join(path_scripts,"readAndPlotOptimizationHistory.py"),tmp_path/"run_0")
    runScript(os.path.join(path_scripts,"compareOptimizationHistories.py"),tmp_path)
