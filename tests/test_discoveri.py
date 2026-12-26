##### Purpose     : automatic tests, to be launched with the command: pytest tests

import os,sys,subprocess,glob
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
                          ("Particle Swarm Optimization"         ,10,20,{"boundary_conditions":"damping"}),
                          ("Particle Swarm Optimization"         ,12,20,{"use_multiple_swarms":True,"subswarm_size":4,"subswarm_regrouping":True}),
                          ("Adaptive Particle Swarm Optimization",10,20,{}),
                          ("FST-PSO"                             ,10,20,{}),
                          ("FST-PSO"                             ,12,20,{"use_multiple_swarms":True,"subswarm_size":4,"subswarms_distribution":"search_space_subdomains"})]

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
    return optimization_run,pd.read_csv("optimization_history.csv",float_precision="round_trip")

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
    assert np.array_equal(history[["x","y","function_value"]].to_numpy(),history_optimizer)
    assert optimization_run.optimizer.optimum_function_value==history["function_value"].max()

    # the optimizer gets near the maximum
    assert history["function_value"].max()>1.5

    # the same seed gives the same results, a different seed does not
    _,history_same_seed      = executeOptimizationRun(tmp_path/"run_1",*parameters,random_seed=1)
    _,history_other_seed     = executeOptimizationRun(tmp_path/"run_2",*parameters,random_seed=2)
    assert history["function_value"].equals(history_same_seed["function_value"])
    if (optimization_method!="Grid Search"):
        assert not history["function_value"].equals(history_other_seed["function_value"])

def test_subswarm_regrouping(tmp_path):
    # the particles must change subswarm only every 5 iterations, without superposing their positions
    hyperparameters          = {"use_multiple_swarms":True,"subswarm_size":4,"subswarm_regrouping":True,"iterations_beween_subswarm_regrouping":5}
    _,history                = executeOptimizationRun(tmp_path,"Particle Swarm Optimization",12,16,hyperparameters,random_seed=1)
    subswarm_index           = np.load("optimizer_history.npz")["subswarm_index"]
    iterations_with_changes  = np.flatnonzero(np.any(np.diff(subswarm_index,axis=0)!=0,axis=1))+1
    assert list(iterations_with_changes)==[5,10,15]
    assert (np.sort(subswarm_index,axis=1)==np.repeat([0,1,2],4)).all()
    assert not history.duplicated(["iteration","x","y"]).any()

def test_messages_at_screen(tmp_path,capfd):
    executeOptimizationRun(tmp_path,"Random Search",2,7,{},iterations_between_prints=3,print_samples_coordinates=True)
    output                   = capfd.readouterr().out
    for iteration in range(1,8):
        assert (("Iteration "+str(iteration)+" / 7") in output)==(iteration in [3,6,7])
    assert output.count("Best case")==4

@pytest.mark.parametrize("wrong_arguments",[{"number_of_dimensions":3},
                                            {"input_parameters_names":["x"]},
                                            {"test_function":None},
                                            {"unknown_hyperparameter":1.}])
def test_errors_for_wrong_arguments(wrong_arguments):
    arguments                = {"optimization_method":"FST-PSO","search_interval":search_interval,"number_of_samples_per_iteration":5,"test_function":paraboloid}
    arguments.update(wrong_arguments)
    with pytest.raises(ValueError):
        createOptimizationRun(**arguments)

def prepareSimulationFiles(directory,line_for_configuration="# Configuration to simulate"):
    # files of a "simulation" that writes the function value in a file
    with open(directory/"namelist.py","w") as file:
        file.write(line_for_configuration+"\n")
        file.write("function_value = 3.-(configuration['x']-2.)**2-(configuration['y']-13.)**2\n")
        file.write("with open('result.txt','w') as file:\n    file.write(repr(function_value))\nprint('END')\n")
    with open(directory/"launch.sh","w") as file:
        file.write(sys.executable+" namelist.py > simulation.log 2>&1 &\n")

def readResult():
    with open("result.txt","r") as file:
        return float(file.read())

def argumentsForSimulations(directory):
    return {"optimization_method":"Particle Swarm Optimization","search_interval":search_interval,"input_parameters_names":input_parameters_names,
            "number_of_samples_per_iteration":4,"number_of_iterations":3,"simulation_postprocessing_function":readResult,
            "command_to_launch_jobs":"sh launch.sh","name_log_file_simulations":"simulation.log","word_marking_end_of_simulation_in_log_file":"END",
            "path_input_namelist":str(directory/"namelist.py"),"name_input_namelist":"namelist.py","path_submission_script":str(directory/"launch.sh"),
            "time_to_wait_for_iteration_results":0.2,"starting_directory":str(directory/"run")}

def test_optimization_of_simulations(tmp_path):
    prepareSimulationFiles(tmp_path)
    os.makedirs(tmp_path/"run")
    os.chdir(tmp_path/"run")
    createOptimizationRun(**argumentsForSimulations(tmp_path)).execute()
    history                  = pd.read_csv("optimization_history.csv")
    assert sorted(history["configuration"])==list(range(0,12))
    assert np.allclose(history["function_value"],3.-(history["x"]-2.)**2-(history["y"]-13.)**2)

    # the link must lead to the folder of the best simulation
    best_configuration       = history.loc[history["function_value"].idxmax(),"configuration"]
    assert os.readlink("best_configuration")=="Config_id_"+str(best_configuration).zfill(7)

    # the results of simulations are not overwritten
    with pytest.raises(FileExistsError):
        createOptimizationRun(**argumentsForSimulations(tmp_path)).execute()

def test_errors_for_simulation_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        createOptimizationRun(**argumentsForSimulations(tmp_path))
    prepareSimulationFiles(tmp_path,line_for_configuration="# another comment")
    with pytest.raises(ValueError):
        createOptimizationRun(**argumentsForSimulations(tmp_path))

def runScript(path_script,directory):
    # run a script without opening the figures
    environment              = dict(os.environ,MPLBACKEND="Agg",PYTHONPATH=path_discoveri)
    result                   = subprocess.run([sys.executable,path_script],cwd=directory,env=environment,capture_output=True,text=True)
    assert result.returncode==0,result.stderr

@pytest.mark.parametrize("path_example",sorted(glob.glob(path_discoveri+"/examples/input*.py")),ids=os.path.basename)
def test_examples(tmp_path,path_example):
    runScript(path_example,tmp_path)

@pytest.mark.parametrize("optimization_method,script",[("FST-PSO","readAndPlotFSTPSOHistoryHyperparameters.py"),
                                                       ("Adaptive Particle Swarm Optimization","readAndPlotAdaptiveParticleSwarmOptimizationHistoryHyperparameters.py")])
def test_postprocessing_scripts(tmp_path,optimization_method,script):
    for run in ["run_0","run_1"]:
        executeOptimizationRun(tmp_path/run,optimization_method,6,5,{})
    path_scripts             = os.path.join(path_discoveri,"postprocessing_scripts")
    runScript(os.path.join(path_scripts,script),tmp_path/"run_0")
    runScript(os.path.join(path_scripts,"readAndPlotOptimizationHistory.py"),tmp_path/"run_0")
    runScript(os.path.join(path_scripts,"compareOptimizationHistories.py"),tmp_path)
