##### Purpose     : automatic tests, launched by GitHub at each push (see .github/workflows/tests.yml).
#####               They can also be launched with the command: python3 -m pytest tests

import os,sys,subprocess,shutil,glob,json
import numpy as np
import pandas as pd
import pytest

path_discoveri = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0,path_discoveri)

from discoveri import createOptimizationRun
from discoveri.searchSpaceManagerClass import searchSpaceManager

search_interval        = [[-5.,5.],[10.,20.]]
input_parameters_names = ["x","y"]

# all the optimization methods, with their number of samples per iteration, number of iterations and hyperparameters
optimization_methods   = [("Random Search"                       ,10, 8,{}),
                          ("Grid Search"                         ,10, 8,{"samples_per_dimension":[8,10]}),
                          ("Bayesian Optimization"               , 2,10,{"length_scale":0.3}),
                          ("Bayesian Optimization"               , 1,15,{"length_scale":0.3,"number_of_initial_random_samples":5,"use_Halton_sequence":False}),
                          ("Particle Swarm Optimization"         ,10,20,{"c1":1.5,"c2":1.5,"w":0.7}),
                          ("Particle Swarm Optimization"         ,12,20,{"use_multiple_swarms":True,"subswarm_size":4,"subswarm_regrouping":True}),
                          ("Adaptive Particle Swarm Optimization",10,20,{}),
                          ("FST-PSO"                             ,10,20,{}),
                          ("Genetic Algorithm"                   ,10,20,{}),
                          ("CMA-ES"                              ,10,20,{})]

# the same methods, where x is an integer and y has values with different distances
discrete_inputs        = {"x":range(-5,6),"y":[10.,11.5,13.,13.5,14.,14.5,15.,17.,18.,20.]}
optimization_methods_with_discrete_inputs = [(*parameters[0:3],{**parameters[3],"discrete_inputs_and_allowed_values":discrete_inputs}) for parameters in optimization_methods]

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

def test_search_space_manager():
    search_space_manager = searchSpaceManager(search_interval)
    assert search_space_manager.number_of_dimensions==2

    # conversion between physical and normalized positions
    positions            = np.array([[-5.,10.],[0.,12.5],[5.,20.]])
    normalized_positions = np.array([[0.,0.],[0.5,0.25],[1.,1.]])
    assert np.allclose(search_space_manager.normalizePositions(positions),normalized_positions)
    assert np.allclose(search_space_manager.denormalizePositions(normalized_positions),positions)
    assert np.isclose(search_space_manager.normalizedDistance(positions[0],positions[2]),np.sqrt(2.))

    # positions inside and outside the search space
    assert search_space_manager.isInside(np.array([[-5.,20.],[-6.,15.],[0.,21.]])).tolist()==[True,False,False]
    assert search_space_manager.moveInside(np.array([-6.,15.])).tolist()==[-5.,15.]
    for use_Halton_sequence in [True,False]:
        random_positions = search_space_manager.drawRandomPositions(100,use_Halton_sequence=use_Halton_sequence)
        assert random_positions.shape==(100,2)
        assert search_space_manager.isInside(random_positions).all()

@pytest.mark.parametrize("wrong_search_interval,parameters",[([[1.,0.]],{}),([[0.,np.inf]],{}),([[0.,1.]],{"number_of_dimensions":2}),([[0.,1.]],{"input_parameters_names":["x","y"]})])
def test_wrong_search_space(wrong_search_interval,parameters):
    with pytest.raises(ValueError):
        searchSpaceManager(wrong_search_interval,**parameters)

@pytest.mark.parametrize("optimization_method,number_of_samples_per_iteration,number_of_iterations,hyperparameters",optimization_methods)
def test_optimization_methods(tmp_path,optimization_method,number_of_samples_per_iteration,number_of_iterations,hyperparameters):
    parameters               = (optimization_method,number_of_samples_per_iteration,number_of_iterations,hyperparameters)
    optimization_run,history = executeOptimizationRun(tmp_path/"run_0",*parameters,random_seed=1)

    # all the evaluations are written, and their positions are in the search interval
    number_of_initial_samples = hyperparameters.get("number_of_initial_random_samples",number_of_samples_per_iteration)
    assert len(history)==number_of_initial_samples+number_of_samples_per_iteration*(number_of_iterations-1)
    assert (history["configuration"]==np.arange(len(history))).all()
    for name,interval in zip(input_parameters_names,search_interval):
        assert history[name].between(interval[0],interval[1]).all()

    # the file contains the same numbers used by the optimizer, whose history is not defined
    # where an iteration has less samples than the others
    history_optimizer        = optimization_run.optimizer.history_samples_positions_and_function_values.reshape(-1,3)
    history_optimizer        = history_optimizer[~np.isnan(history_optimizer[:,2])]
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

def test_print_output(tmp_path,capsys):
    # without print_output, nothing is printed for all the methods, and the results are the same
    for index_run,parameters in enumerate(optimization_methods):
        _,history            = executeOptimizationRun(tmp_path/("printed_"+str(index_run)),*parameters,random_seed=1)
        assert "Start of the optimization run" in capsys.readouterr().out
        _,history_not_printed= executeOptimizationRun(tmp_path/("not_printed_"+str(index_run)),*parameters,random_seed=1,print_output=False)
        assert capsys.readouterr().out==""
        assert history["function_value"].equals(history_not_printed["function_value"])

    # warnings are always printed
    executeOptimizationRun(tmp_path/"run_1","CMA-ES",10,5,{},random_seed=1,print_output=False)
    executeOptimizationRun(tmp_path/"run_2","CMA-ES",10,6,{"initial_step_size":0.1},restart_from=str(tmp_path/"run_1"),print_output=False)
    output                   = capsys.readouterr().out
    assert "WARNING" in output
    assert "Restart from iteration" not in output

def test_import_without_installation(tmp_path):
    # input files can also import the library from its folder, with the name of its main file
    with open(tmp_path/"input.py","w") as file:
        file.write("import sys\nsys.path.insert(0,"+repr(path_discoveri)+")\nfrom discoveriMain import createOptimizationRun\n")
    runScript(tmp_path/"input.py",tmp_path)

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

def executeRunWithSimulations(tmp_path,name_directory="run_1",postprocessing_function=readResult,**kwargs):
    prepareSimulationFiles(tmp_path)
    os.makedirs(tmp_path/name_directory)
    os.chdir(tmp_path/name_directory)
    optimization_run         = createOptimizationRun(input_parameters_names=input_parameters_names,
                                                     simulation_postprocessing_function=postprocessing_function,command_to_launch_jobs="sh launch.sh",
                                                     name_log_file_simulations="simulation.log",word_marking_end_of_simulation_in_log_file="END",
                                                     path_input_namelist=str(tmp_path/"namelist.py"),name_input_namelist="namelist.py",
                                                     path_submission_script=str(tmp_path/"launch.sh"),time_to_wait_for_iteration_results=0.2,**kwargs)
    optimization_run.execute()
    return pd.read_csv("optimization_history.csv")

def checkBestSample(history):
    # best_sample.csv must contain the row of the best sample, and lead to the folder of its simulation, if any
    best_sample              = pd.read_csv("best_sample.csv")
    assert len(best_sample)==1
    best_sample              = best_sample.iloc[0]
    assert best_sample.equals(history.loc[history["configuration"]==best_sample["configuration"]].iloc[0])
    assert best_sample["function_value"]==history["function_value"].max()
    if ("folder" in history):
        with open(os.path.join(best_sample["folder"],"result.txt")) as file:
            assert np.isclose(float(file.read()),best_sample["function_value"],rtol=1.e-14)

def test_optimization_of_simulations(tmp_path):
    history                  = executeRunWithSimulations(tmp_path,optimization_method="Particle Swarm Optimization",search_interval=search_interval,
                                                         number_of_samples_per_iteration=4,number_of_iterations=3)
    assert sorted(history["configuration"])==list(range(0,12))
    assert np.allclose(history["function_value"],3.-(history["x"]-2.)**2-(history["y"]-13.)**2)

    # the folders of the simulations
    assert list(history["folder"])==["Config_id_"+str(configuration).zfill(7) for configuration in history["configuration"]]
    checkBestSample(history)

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
    checkBestSample(history)

class Interruption(Exception):
    pass

def executeInterruptedRun(directory,optimization_method,number_of_samples_per_iteration,number_of_iterations,hyperparameters,number_of_evaluations,**kwargs):
    # execute an optimization run that stops after number_of_evaluations
    os.makedirs(directory,exist_ok=True)
    os.chdir(directory)
    evaluations              = []
    def interruptedFunction(position):
        if (len(evaluations)==number_of_evaluations):
            raise Interruption()
        evaluations.append(position)
        return paraboloid(position)
    with pytest.raises(Interruption):
        createOptimizationRun(optimization_method=optimization_method,search_interval=search_interval,
                              input_parameters_names=input_parameters_names,test_function=interruptedFunction,
                              number_of_samples_per_iteration=number_of_samples_per_iteration,
                              number_of_iterations=number_of_iterations,**hyperparameters,**kwargs).execute()

columns_to_compare           = ["configuration","iteration","sample","x","y","function_value"]

@pytest.mark.parametrize("optimization_method,number_of_samples_per_iteration,number_of_iterations,hyperparameters",
                         optimization_methods+optimization_methods_with_discrete_inputs+[("Random Search",10,8,{"use_Halton_sequence":False})])
def test_restart(tmp_path,optimization_method,number_of_samples_per_iteration,number_of_iterations,hyperparameters):
    parameters               = (optimization_method,number_of_samples_per_iteration,number_of_iterations,hyperparameters)
    # a run interrupted during iteration 7
    number_of_initial_samples = hyperparameters.get("number_of_initial_random_samples",number_of_samples_per_iteration)
    number_of_evaluations    = number_of_initial_samples+5*number_of_samples_per_iteration+1
    # all the samples are evaluated, to know when the run is interrupted
    executeInterruptedRun(tmp_path/"run_1",*parameters,number_of_evaluations=number_of_evaluations,random_seed=1,reuse_results_of_identical_samples=False)
    files_run_1              = {name:open(tmp_path/"run_1"/name,"rb").read() for name in os.listdir(tmp_path/"run_1")}

    # with the same parameters, the results are identical to those of a run without interruption
    reference_run,reference  = executeOptimizationRun(tmp_path/"reference",*parameters,random_seed=1)
    for restart_iteration in [None,1,4]:
        directory            = tmp_path/("restart_"+str(restart_iteration))
        optimization_run,history = executeOptimizationRun(directory,*parameters,restart_from=str(tmp_path/"run_1"),restart_iteration=restart_iteration)
        assert history[columns_to_compare].equals(reference[columns_to_compare])
        assert optimization_run.optimizer.optimum_function_value==reference_run.optimizer.optimum_function_value
        with np.load(directory/"optimizer_history.npz") as quantities, np.load(tmp_path/"reference"/"optimizer_history.npz") as quantities_reference:
            assert quantities.files==quantities_reference.files
            for name in quantities.files:
                if (name!="restart_parameters"):
                    assert np.array_equal(quantities[name],quantities_reference[name],equal_nan=(quantities[name].dtype==float))

    # restart from a run that already comes from a restart
    _,history                = executeOptimizationRun(tmp_path/"second_restart",*parameters,restart_from=str(tmp_path/"restart_4"),restart_iteration=6)
    assert history[columns_to_compare].equals(reference[columns_to_compare])

    # the previous run is not modified
    assert files_run_1=={name:open(tmp_path/"run_1"/name,"rb").read() for name in os.listdir(tmp_path/"run_1")}

@pytest.mark.parametrize("optimization_method,number_of_samples_per_iteration,number_of_iterations,hyperparameters",
                         [parameters for parameters in optimization_methods if parameters[0]!="Grid Search"])
@pytest.mark.parametrize("new_search_interval",[[[0.,4.],[11.,15.]],[[-10.,10.],[0.,30.]]])
def test_restart_with_different_parameters(tmp_path,optimization_method,number_of_samples_per_iteration,number_of_iterations,hyperparameters,new_search_interval):
    _,history_run_1          = executeOptimizationRun(tmp_path/"run_1",optimization_method,number_of_samples_per_iteration,number_of_iterations,hyperparameters,random_seed=1)
    # for the variants of Particle Swarm Optimization, the number of samples per iteration cannot change
    new_number_of_samples    = number_of_samples_per_iteration
    if (optimization_method in ["Random Search","Bayesian Optimization","Genetic Algorithm","CMA-ES"]):
        new_number_of_samples= number_of_samples_per_iteration+3
    os.makedirs(tmp_path/"run_2")
    os.chdir(tmp_path/"run_2")
    optimization_run         = createOptimizationRun(optimization_method=optimization_method,search_interval=new_search_interval,
                                                     input_parameters_names=input_parameters_names,test_function=paraboloid,
                                                     number_of_samples_per_iteration=new_number_of_samples,number_of_iterations=number_of_iterations+2,
                                                     restart_from="../run_1",restart_iteration=5,random_seed=2,**hyperparameters)
    optimization_run.execute()
    history                  = pd.read_csv("optimization_history.csv")
    previous,new             = history[history["iteration"]<=5],history[history["iteration"]>5]
    assert previous.equals(history_run_1[history_run_1["iteration"]<=5])
    assert len(new)==(number_of_iterations+2-5)*new_number_of_samples
    assert list(history["configuration"])==list(range(0,len(history)))
    is_inside                = pd.Series(True,index=history.index)
    for name,interval in zip(input_parameters_names,new_search_interval):
        assert new[name].between(interval[0],interval[1]).all()
        is_inside            = is_inside & history[name].between(interval[0],interval[1])
    # the optimum is the best sample in the new search interval
    assert np.isclose(optimization_run.optimizer.optimum_function_value,history["function_value"][is_inside].max())
    assert np.isclose(optimization_run.output_manager.best_function_value,history["function_value"][is_inside].max())
    runScript(os.path.join(path_discoveri,"postprocessing_scripts","readAndPlotOptimizationHistory.py"),tmp_path/"run_2")

@pytest.mark.parametrize("parameters",[{"restart_iteration":7},{"restart_iteration":0},{"number_of_iterations":5},{"restart_from":"nothing"},
                                       {"optimization_method":"FST-PSO"},{"number_of_samples_per_iteration":6},{"input_parameters_names":["x","z"]},
                                       {"starting_directory":"run_1"},{"search_interval":[[4.99,5.],[19.99,20.]]},{"restart_from":None,"restart_iteration":3}])
def test_wrong_restart(tmp_path,parameters):
    executeOptimizationRun(tmp_path/"run_1","Particle Swarm Optimization",5,6,{},random_seed=1)
    os.chdir(tmp_path)
    default_parameters       = {"optimization_method":"Particle Swarm Optimization","search_interval":search_interval,"input_parameters_names":input_parameters_names,
                                "number_of_samples_per_iteration":5,"number_of_iterations":10,"starting_directory":"run_2","restart_from":"run_1"}
    with pytest.raises((ValueError,FileNotFoundError)):
        createOptimizationRun(test_function=paraboloid,**{**default_parameters,**parameters})

def test_initial_directory_after_simulations(tmp_path):
    # after the optimization, or an error in the postprocessing, the present directory is the initial one
    def wrongPostprocessingFunction():
        raise KeyboardInterrupt()
    prepareSimulationFiles(tmp_path)
    os.chdir(tmp_path)
    for name_directory,postprocessing_function in [("run_1",readResult),("run_2",wrongPostprocessingFunction)]:
        optimization_run     = createOptimizationRun(starting_directory=name_directory,optimization_method="Random Search",search_interval=search_interval,
                                                     input_parameters_names=input_parameters_names,number_of_samples_per_iteration=2,number_of_iterations=1,
                                                     simulation_postprocessing_function=postprocessing_function,command_to_launch_jobs="sh launch.sh",
                                                     name_log_file_simulations="simulation.log",word_marking_end_of_simulation_in_log_file="END",
                                                     path_input_namelist="namelist.py",name_input_namelist="namelist.py",
                                                     path_submission_script="launch.sh",time_to_wait_for_iteration_results=0.2)
        if (name_directory=="run_1"):
            optimization_run.execute()
        else:
            with pytest.raises(KeyboardInterrupt):
                optimization_run.execute()
        assert os.path.realpath(os.getcwd())==os.path.realpath(tmp_path)

def test_maximum_number_of_simulations_in_parallel(tmp_path):
    parameters               = {"optimization_method":"Particle Swarm Optimization","search_interval":search_interval,
                                "number_of_samples_per_iteration":5,"number_of_iterations":2,"random_seed":1}
    history_no_limit         = executeRunWithSimulations(tmp_path,**parameters).sort_values("configuration",ignore_index=True)

    # number of simulations launched and not postprocessed yet, counted at the end of each simulation
    numbers_of_simulations   = []
    def countSimulationsAndReadResult():
        launched             = len([name for name in os.listdir("..") if name.startswith("Config_id_")])
        numbers_of_simulations.append(launched-len(numbers_of_simulations))
        return readResult()

    for maximum_number in [1,2]:
        numbers_of_simulations.clear()
        history              = executeRunWithSimulations(tmp_path,"limit_"+str(maximum_number),postprocessing_function=countSimulationsAndReadResult,
                                                         maximum_number_of_simulations_in_parallel=maximum_number,**parameters)
        assert max(numbers_of_simulations)==maximum_number
        # the limit does not change the results
        history              = history.sort_values("configuration",ignore_index=True)
        assert history[columns_to_compare].equals(history_no_limit[columns_to_compare])

    for wrong_value in [0,-1,2.5]:
        with pytest.raises(ValueError):
            executeRunWithSimulations(tmp_path,"wrong_"+str(wrong_value),maximum_number_of_simulations_in_parallel=wrong_value,**parameters)

def test_restart_with_simulations(tmp_path):
    parameters               = {"optimization_method":"Particle Swarm Optimization","search_interval":search_interval,"number_of_samples_per_iteration":4}
    history_run_1            = executeRunWithSimulations(tmp_path,number_of_iterations=3,**parameters)
    history                  = executeRunWithSimulations(tmp_path,number_of_iterations=4,name_directory="run_2",restart_from="../run_1",restart_iteration=2,**parameters)
    assert len(history)==16
    assert np.allclose(history["function_value"],3.-(history["x"]-2.)**2-(history["y"]-13.)**2)
    # only the simulations of the new iterations are launched, the others are in the folder of the previous run
    checkFolders             = lambda history,folders_previous_runs: [folder.replace("\\","/") for folder in history.sort_values("configuration")["folder"]]==\
                                                                     folders_previous_runs+["Config_id_"+str(configuration).zfill(7) for configuration in range(len(folders_previous_runs),len(history))]
    folders_run_1            = ["../run_1/Config_id_"+str(configuration).zfill(7) for configuration in range(0,8)]
    assert checkFolders(history,folders_run_1)
    assert sorted(name for name in os.listdir() if name.startswith("Config_id"))==["Config_id_"+str(configuration).zfill(7) for configuration in range(8,16)]
    checkBestSample(history)

    # a second restart, from a directory in a different position
    history                  = executeRunWithSimulations(tmp_path,number_of_iterations=5,name_directory="other/run_3",restart_from="../../run_2",restart_iteration=3,**parameters)
    assert checkFolders(history,["../"+folder for folder in folders_run_1]+["../../run_2/Config_id_"+str(configuration).zfill(7) for configuration in range(8,12)])
    checkBestSample(history)

    # there are no symbolic links, which are not preserved by all the programs that copy files.
    # The folders remain valid if all the runs are copied together
    assert not any([os.path.islink(os.path.join(directory,name)) for directory,names_directories,names_files in os.walk(tmp_path) for name in names_directories+names_files])
    shutil.copytree(tmp_path,tmp_path.parent/(tmp_path.name+"_copy"))
    os.chdir(tmp_path.parent/(tmp_path.name+"_copy")/"other"/"run_3")
    shutil.rmtree(tmp_path)
    for folder,function_value in zip(history["folder"],history["function_value"]):
        with open(os.path.join(folder,"result.txt")) as file:
            assert np.isclose(float(file.read()),function_value,rtol=1.e-14)

def paraboloidWithFailures(position):
    # approximately one evaluation out of four fails
    if (int(1000.*abs(position[0]+position[1]))%4==0):
        return float("nan")
    return paraboloid(position)

@pytest.mark.parametrize("optimization_method,number_of_samples_per_iteration,number_of_iterations,hyperparameters",optimization_methods)
def test_failed_evaluations(tmp_path,optimization_method,number_of_samples_per_iteration,number_of_iterations,hyperparameters):
    parameters               = {"optimization_method":optimization_method,"search_interval":search_interval,"input_parameters_names":input_parameters_names,
                                "test_function":paraboloidWithFailures,"number_of_samples_per_iteration":number_of_samples_per_iteration,
                                "number_of_iterations":number_of_iterations,"random_seed":4,**hyperparameters}
    os.chdir(tmp_path)
    optimization_run         = createOptimizationRun(starting_directory="run_1",**parameters)
    optimization_run.execute()
    history                  = pd.read_csv("run_1/optimization_history.csv")
    failed                   = (history["status"]=="failed")
    assert 0<failed.sum()<len(history)
    assert (history["function_value"].isna()==failed).all()
    assert np.isclose(optimization_run.optimizer.optimum_function_value,history["function_value"].max())

    # the optimizer uses the worst function value found until each iteration
    history_optimizer        = optimization_run.optimizer.history_samples_positions_and_function_values
    for configuration in history.index[failed]:
        iteration,isample    = history.loc[configuration,["iteration","sample"]].astype(int)
        worst_function_value = history.loc[history["iteration"]<=iteration,"function_value"].min()
        assert np.isclose(history_optimizer[iteration-1,isample,2],worst_function_value)

    # the results are the same after a restart
    optimization_run         = createOptimizationRun(starting_directory="run_2",restart_from="run_1",restart_iteration=4,**parameters)
    optimization_run.execute()
    assert pd.read_csv("run_2/optimization_history.csv")[columns_to_compare].equals(history[columns_to_compare])

def test_stop_after_failures(tmp_path):
    parameters               = {"search_interval":search_interval,"test_function":lambda position: float("nan")}
    os.chdir(tmp_path)
    # number of evaluations before stopping
    for optimization_method,number_of_samples_per_iteration,stop_if_a_simulation_fails,number_of_evaluations in [("CMA-ES",6,False,6),("CMA-ES",6,True,1),
                                                                                         ("Bayesian Optimization",1,False,1),("Random Search",1,False,5)]:
        with pytest.raises(RuntimeError):
            createOptimizationRun(optimization_method=optimization_method,number_of_samples_per_iteration=number_of_samples_per_iteration,number_of_iterations=10,
                                  stop_if_a_simulation_fails=stop_if_a_simulation_fails,**parameters).execute()
        assert len(pd.read_csv("optimization_history.csv"))==number_of_evaluations

def test_failed_simulations(tmp_path,capsys):
    # simulations that fail in different ways, depending on the value of x
    namelist                 = """import os,sys,time
# Configuration to simulate
x = configuration['x']
print("start",flush=True)
if (x==1.): sys.exit("ERROR: the simulation diverged")
if (x==2.): time.sleep(30)
if (x==4. and "attempt" not in os.getcwd()): sys.exit("ERROR: problem of the cluster")
if (x!=3.): open("result.txt","w").write(repr(x))
print("END")
"""
    prepareSimulationFiles(tmp_path)
    with open(tmp_path/"namelist.py","w") as file:
        file.write(namelist)
    os.chdir(tmp_path)
    parameters               = {"optimization_method":"User-Defined Samples","input_parameters_names":["x"],"simulation_postprocessing_function":readResult,
                                "command_to_launch_jobs":"sh launch.sh","path_submission_script":"launch.sh","path_input_namelist":"namelist.py",
                                "name_input_namelist":"namelist.py","name_log_file_simulations":"simulation.log","word_marking_end_of_simulation_in_log_file":"END",
                                "word_marking_error_in_log_file":"ERROR","maximum_duration_of_simulation_before_failed_label":6.,
                                "time_to_wait_for_iteration_results":0.2}
    createOptimizationRun(starting_directory="run_1",positions=[[0.],[1.],[2.],[3.],[4.]],number_of_new_attempts_for_failed_simulation=1,**parameters).execute()
    output                   = capsys.readouterr().out
    history                  = pd.read_csv("run_1/optimization_history.csv").sort_values("configuration")
    assert list(history["status"])==["finished","failed","failed","failed","finished"]
    assert np.array_equal(history["function_value"],[0.,np.nan,np.nan,np.nan,4.],equal_nan=True)
    for failure_reason in ["contains 'ERROR'","did not finish in 6.0 s","FileNotFoundError"]:
        assert output.count(failure_reason)==(3 if failure_reason=="contains 'ERROR'" else 2)

    # the simulations that failed were launched again in a new folder
    directories              = [name for name in os.listdir("run_1") if name.startswith("Config_id")]
    assert len(directories)==9
    assert list(history["folder"])==["Config_id_0000000"]+["Config_id_000000"+str(configuration)+"_attempt_2" for configuration in range(1,5)]
    assert pd.read_csv("run_1/best_sample.csv")["folder"][0]=="Config_id_0000004_attempt_2"

    # the errors can be written in a different file
    with open(tmp_path/"launch.sh","w") as file:
        file.write(sys.executable+" namelist.py > simulation.log 2> simulation.err &\n")
    createOptimizationRun(starting_directory="run_3",positions=[[0.],[1.]],name_error_file_simulations="simulation.err",**parameters).execute()
    assert "simulation.err contains 'ERROR'" in capsys.readouterr().out
    assert sorted(pd.read_csv("run_3/optimization_history.csv")["status"])==["failed","finished"]

    # the command to launch the simulation returns an error
    parameters["command_to_launch_jobs"] = "exit 1"
    with pytest.raises(RuntimeError):
        createOptimizationRun(starting_directory="run_2",positions=[[0.]]*5,**parameters).execute()

def test_search_space_with_discrete_inputs():
    search_space_manager     = searchSpaceManager([[-5.,5.],[50,200]],input_parameters_names=["x","focal_length"],
                                                  discrete_inputs_and_allowed_values={"focal_length":np.array([200,50,75,100])})
    # each allowed value has the same probability, also if their distances are different
    positions                = search_space_manager.getAllowedPositions(search_space_manager.drawRandomPositions(4000))
    values,numbers_of_values = np.unique(positions[:,1],return_counts=True)
    assert values.tolist()==[50.,75.,100.,200.] and np.allclose(numbers_of_values,1000,atol=20)
    assert len(np.unique(positions[:,0]))==4000
    assert search_space_manager.getAllowedPositions(np.array([1.5,50.])).tolist()==[1.5,50.]
    assert search_space_manager.getAllowedPositions(np.array([1.5,200.])).tolist()==[1.5,200.]
    # conversion in the opposite direction
    assert np.array_equal(search_space_manager.getAllowedPositions(search_space_manager.getInternalPositions(positions)),positions)
    with pytest.raises(ValueError):
        search_space_manager.getInternalPositions(np.array([1.5,60.]))
    # integers remain integers
    assert repr(search_space_manager.getCoordinatesToWrite(np.array([1.,75.])))=="[1.0, 75]"

@pytest.mark.parametrize("wrong_discrete_inputs",[{"z":[1,2]},{"x":[1]},{"x":[]},{"x":[1,2,2.]},{"x":[1,6]},{"x":["hydrogen","helium"]},{"x":[1,float("nan")]},["x"]])
def test_wrong_discrete_inputs(wrong_discrete_inputs):
    with pytest.raises(ValueError):
        searchSpaceManager(search_interval,input_parameters_names=input_parameters_names,discrete_inputs_and_allowed_values=wrong_discrete_inputs)

@pytest.mark.parametrize("optimization_method,number_of_samples_per_iteration,number_of_iterations,hyperparameters",optimization_methods_with_discrete_inputs)
def test_optimization_with_discrete_inputs(tmp_path,optimization_method,number_of_samples_per_iteration,number_of_iterations,hyperparameters):
    optimization_run,history = executeOptimizationRun(tmp_path,optimization_method,number_of_samples_per_iteration,number_of_iterations,hyperparameters,random_seed=1)
    for name in input_parameters_names:
        assert set(history[name])<=set(discrete_inputs[name])
    assert np.array_equal(history["function_value"],paraboloid([history["x"],history["y"]]))
    assert np.array_equal(history["status"]=="reused",history.duplicated(input_parameters_names))
    best_sample              = history.loc[history["function_value"].idxmax()]
    assert optimization_run.optimizer.optimum_position.tolist()==[best_sample["x"],best_sample["y"]]
    if (optimization_method not in ["Random Search","Grid Search"]):
        assert best_sample["x"]==2 and best_sample["y"] in [13.,13.5]

def test_grid_search_with_discrete_inputs(tmp_path):
    parameters               = ("Grid Search",11,10)
    _,history                = executeOptimizationRun(tmp_path,*parameters,{"samples_per_dimension":[11,10],"discrete_inputs_and_allowed_values":discrete_inputs})
    assert len(history.drop_duplicates(input_parameters_names))==110
    with pytest.raises(ValueError):
        executeOptimizationRun(tmp_path,*parameters,{"samples_per_dimension":[10,11],"discrete_inputs_and_allowed_values":discrete_inputs})

@pytest.mark.parametrize("optimization_method,number_of_samples_per_iteration,number_of_iterations,hyperparameters",
                         [parameters for parameters in optimization_methods if parameters[0]!="Grid Search"])
def test_stop_when_all_combinations_are_evaluated(tmp_path,capsys,optimization_method,number_of_samples_per_iteration,number_of_iterations,hyperparameters):
    parameters               = (optimization_method,number_of_samples_per_iteration,60,{**hyperparameters,"discrete_inputs_and_allowed_values":{"x":[2,3],"y":[12,13]}})
    optimization_run,history = executeOptimizationRun(tmp_path/"run_1",*parameters,random_seed=1)
    number_of_iterations     = history["iteration"].max()
    assert number_of_iterations<60 and "all the 4 combinations of the parameters have been evaluated" in capsys.readouterr().out
    assert len(history[["x","y"]].drop_duplicates())==4 and len(history[history["iteration"]<number_of_iterations][["x","y"]].drop_duplicates())<4
    assert len(optimization_run.optimizer.history_samples_positions_and_function_values)==number_of_iterations
    assert optimization_run.optimizer.optimum_position.tolist()==[2.,13.]
    # after a restart, there is nothing to evaluate
    _,history_restart        = executeOptimizationRun(tmp_path/"run_2",*parameters,restart_from="../run_1")
    assert history_restart[columns_to_compare].equals(history[columns_to_compare])

    # if the results are not reused, all the iterations are executed
    _,history                = executeOptimizationRun(tmp_path/"run_3",*parameters[0:2],15,parameters[3],reuse_results_of_identical_samples=False)
    assert history["iteration"].max()==15

def test_bayesian_optimization_with_discrete_inputs(tmp_path):
    # x is discrete, y is a real number: the prediction is the same for all the internal positions that give the same allowed value
    parameters               = ("Bayesian Optimization",2,8,{"length_scale":0.3,"number_of_initial_random_samples":5,"discrete_inputs_and_allowed_values":{"x":[-5,0,1,2,5]}})
    optimization_run,history = executeOptimizationRun(tmp_path/"run_1",*parameters,random_seed=1)
    optimizer                = optimization_run.optimizer
    predictions              = optimizer.model.predict(optimizer.getPositionsForModel(np.array([[1.1,13.],[2.9,13.],[3.1,13.]])))
    assert predictions[0]==predictions[1] and predictions[1]!=predictions[2]
    assert np.allclose(optimizer.model.X_train_*optimizer.search_space_manager.search_interval_size,np.unique(history[["x","y"]].to_numpy(),axis=0))

    # all the parameters are discrete: after the initial samples, no sample is chosen twice
    parameters               = ("Bayesian Optimization",3,12,{"length_scale":0.3,"number_of_initial_random_samples":5,"discrete_inputs_and_allowed_values":discrete_inputs})
    for number_of_tests in [4000,50]: # with and without the evaluation of the model for all the combinations
        _,history            = executeOptimizationRun(tmp_path/("run_"+str(number_of_tests)),*parameters[0:3],{**parameters[3],"number_of_tests":number_of_tests},random_seed=1)
        assert np.all(history["status"][5:]=="finished")

    # noisy function evaluated again at the same positions: the model uses the average of its values
    os.makedirs(tmp_path/"run_noise")
    os.chdir(tmp_path/"run_noise")
    optimization_run         = createOptimizationRun(optimization_method="Bayesian Optimization",number_of_samples_per_iteration=2,number_of_iterations=10,random_seed=1,
                                                     test_function=lambda X:paraboloid(X)+np.random.normal(scale=0.1),reuse_results_of_identical_samples=False,
                                                     search_interval=search_interval,input_parameters_names=input_parameters_names,
                                                     discrete_inputs_and_allowed_values={"x":[2,3],"y":[12,13]})
    optimization_run.execute()
    history                  = pd.read_csv("optimization_history.csv")
    averages                 = history.groupby(["x","y"])["function_value"].mean()
    model                    = optimization_run.optimizer.model
    assert len(history)==20 and len(averages)==4
    assert np.allclose(model.predict(averages.index.to_frame().to_numpy()/optimization_run.search_space_manager.search_interval_size),averages,atol=1e-3)

def test_restart_with_different_discrete_inputs(tmp_path):
    parameters               = ("Particle Swarm Optimization",10,10)
    executeOptimizationRun(tmp_path/"run_1",*parameters,{"discrete_inputs_and_allowed_values":discrete_inputs})
    # new allowed values can be added, but those already explored cannot be removed
    new_discrete_inputs      = {"x":np.arange(-5.,5.5,0.5),"y":discrete_inputs["y"]}
    _,history                = executeOptimizationRun(tmp_path/"run_2",*parameters,{"discrete_inputs_and_allowed_values":new_discrete_inputs},restart_from="../run_1",restart_iteration=5)
    assert set(history["x"][0:50])<=set(discrete_inputs["x"]) and set(history["x"])<=set(new_discrete_inputs["x"])
    for wrong_discrete_inputs in [{"x":[4,5],"y":discrete_inputs["y"]},{"x":discrete_inputs["x"]},{}]:
        with pytest.raises(ValueError):
            executeOptimizationRun(tmp_path/"run_3",*parameters,{"discrete_inputs_and_allowed_values":wrong_discrete_inputs},restart_from="../run_1",restart_iteration=5)

def test_discrete_inputs_with_simulations(tmp_path):
    # the allowed values determine the search interval, and the integers are written as integers
    parameters               = {"optimization_method":"User-Defined Samples","positions":[[1,12.5],[3,13.]],"discrete_inputs_and_allowed_values":{"x":[0,1,2,3]}}
    history                  = executeRunWithSimulations(tmp_path,**parameters).sort_values("configuration")
    assert np.issubdtype(history["x"].dtype,np.integer)
    assert np.allclose(history["function_value"],[paraboloid(position) for position in parameters["positions"]])
    with open("Config_id_0000001/namelist.py") as file:
        assert "configuration = { 'x':3, 'y':13.0 }" in file.read()
    with pytest.raises(ValueError):
        executeRunWithSimulations(tmp_path,name_directory="run_2",**{**parameters,"positions":[[1.5,12.5]]})

def getConfigurationsWithLargeFiles(directory="."):
    # in these tests, launch.sh is considered a large file
    return sorted([int(name.split("_")[2]) for name in os.listdir(directory) if os.path.isfile(os.path.join(directory,name,"launch.sh"))])

@pytest.mark.parametrize("number_of_best_samples,number_of_worst_samples,expected_configurations",[(1,0,[1]),(2,1,[1,4,6]),(0,2,[4,5]),(0,0,[]),(10,1,[0,1,3,4,5,6])])
def test_delete_large_files(tmp_path,number_of_best_samples,number_of_worst_samples,expected_configurations):
    # the function values are [-2,3,3 (reused),-2,-71,-5,2.75]
    history                  = executeRunWithSimulations(tmp_path,optimization_method="User-Defined Samples",positions=positions_user_defined_samples,
                                                         reuse_results_of_identical_samples=True,maximum_number_of_simulations_in_parallel=1,
                                                         files_to_delete_after_postprocessing=["*"] if (number_of_best_samples==2) else ["*.sh","nothing.h5"],
                                                         number_of_best_samples_kept_with_all_files=number_of_best_samples,
                                                         number_of_worst_samples_kept_with_all_files=number_of_worst_samples)
    assert len(history)==7
    assert getConfigurationsWithLargeFiles()==expected_configurations
    # the namelist and the log file are never deleted
    for folder in set(history["folder"]):
        assert os.path.isfile(folder+"/namelist.py") and os.path.isfile(folder+"/simulation.log")

def test_delete_large_files_after_restart(tmp_path):
    parameters               = {"optimization_method":"User-Defined Samples","positions":[[2.,13.],[2.,14.],[2.,15.],[2.,13.5],[2.,17.]],"number_of_samples_per_iteration":1}
    executeRunWithSimulations(tmp_path,**parameters)
    # the best sample is in the previous run, whose files are not deleted
    executeRunWithSimulations(tmp_path,name_directory="run_2",restart_from="../run_1",restart_iteration=2,files_to_delete_after_postprocessing="*.sh",
                              number_of_best_samples_kept_with_all_files=2,**parameters)
    assert getConfigurationsWithLargeFiles()==[3]
    assert getConfigurationsWithLargeFiles("../run_1")==[0,1,2,3,4]

def test_delete_large_files_of_failed_simulations_and_cases(tmp_path):
    # a failed simulation keeps its files
    def readResultWithFailure():
        return float("nan") if ("Config_id_0000001" in os.getcwd()) else readResult()
    executeRunWithSimulations(tmp_path,optimization_method="User-Defined Samples",positions=[[2.,13.],[2.,14.],[2.,15.]],postprocessing_function=readResultWithFailure,
                              files_to_delete_after_postprocessing=["*.sh"])
    assert getConfigurationsWithLargeFiles()==[0,1]

    # the cases of a sample keep, or lose, their files together
    with open(tmp_path/"namelist.py","w") as file:
        file.write("# Configuration to simulate\nopen('result.txt','w').write(repr(configuration['x']*configuration['t']+configuration['y']))\nprint('END')\n")
    os.chdir(tmp_path)
    createOptimizationRun(starting_directory="run_2",optimization_method="User-Defined Samples",positions=[[1.,13.],[2.,13.]],input_parameters_names=["x","y"],
                          cases_for_each_sample=cases_line,case_postprocessing_function=readResult,postprocessing_function_combining_multiple_cases=compareWithMeasurements,
                          command_to_launch_jobs="sh launch.sh",path_submission_script="launch.sh",path_input_namelist="namelist.py",name_input_namelist="namelist.py",
                          name_log_file_simulations="simulation.log",word_marking_end_of_simulation_in_log_file="END",time_to_wait_for_iteration_results=0.1,
                          files_to_delete_after_postprocessing=["*.sh"]).execute()
    for configuration,has_large_files in enumerate([False,True]):
        for case in ["case_1","case_2","case_3"]:
            assert os.path.isfile("run_2/Config_id_000000"+str(configuration)+"/"+case+"/launch.sh")==has_large_files

@pytest.mark.parametrize("wrong_parameters",[{"files_to_delete_after_postprocessing":["../*.h5"]},{"files_to_delete_after_postprocessing":["/home/*.h5"]},{"files_to_delete_after_postprocessing":[""]},
                                             {"number_of_best_samples_kept_with_all_files":-1},{"number_of_worst_samples_kept_with_all_files":1.5}])
def test_wrong_files_to_delete(tmp_path,wrong_parameters):
    with pytest.raises(ValueError):
        executeRunWithSimulations(tmp_path,optimization_method="User-Defined Samples",positions=[[2.,13.]],**wrong_parameters)

positions_with_repetitions   = [[1.,11.],[2.,13.],[2.,13.],[1.,11.],[2.,13.],[4.,12.]]

@pytest.mark.parametrize("reuse_results,number_of_calls",[(None,6),(False,6),(True,3)])
def test_reuse_of_results(tmp_path,capsys,reuse_results,number_of_calls):
    os.chdir(tmp_path)
    positions_evaluated      = []
    def paraboloidWithCounter(position):
        positions_evaluated.append(position)
        return paraboloid(position)
    createOptimizationRun(optimization_method="User-Defined Samples",positions=positions_with_repetitions,input_parameters_names=input_parameters_names,
                          test_function=paraboloidWithCounter,number_of_samples_per_iteration=3,reuse_results_of_identical_samples=reuse_results).execute()
    history                  = pd.read_csv("optimization_history.csv")
    assert len(positions_evaluated)==number_of_calls
    assert np.array_equal(history[["x","y"]].to_numpy(),positions_with_repetitions)
    assert np.array_equal(history["function_value"],[paraboloid(position) for position in positions_with_repetitions])
    assert list(history["status"]=="reused")==([False,False,True,True,True,False] if reuse_results else [False]*6)
    assert ("6 evaluations (3 with a reused result)" in capsys.readouterr().out)==(reuse_results==True)

def test_reuse_of_results_by_optimizers(tmp_path):
    # the particles often reach the boundary of this narrow search interval, where they find the same positions again
    os.chdir(tmp_path)
    parameters               = {"optimization_method":"Particle Swarm Optimization","search_interval":[[0.,1.e-2],[11.,15.]],"max_speed":[10.,10.],"w":0.9,
                                "boundary_conditions":"damping","number_of_samples_per_iteration":5,"number_of_iterations":40,"random_seed":1,"test_function":paraboloid}
    createOptimizationRun(starting_directory="run_1",**parameters).execute()
    createOptimizationRun(starting_directory="run_2",reuse_results_of_identical_samples=False,**parameters).execute()
    history_1,history_2      = [pd.read_csv(name_run+"/optimization_history.csv") for name_run in ["run_1","run_2"]]
    names_coordinates        = list(history_1.columns[3:5])
    assert np.array_equal(history_1["status"]=="reused",history_1.duplicated(names_coordinates))
    assert (history_1["status"]=="reused").any() and not (history_2["status"]=="reused").any()
    # the optimization does not change
    assert history_1[names_coordinates+["function_value"]].equals(history_2[names_coordinates+["function_value"]])

def test_reuse_of_results_of_simulations(tmp_path):
    parameters               = {"optimization_method":"User-Defined Samples","positions":positions_with_repetitions+[[2.,13.],[4.,12.],[0.,15.]],
                                "number_of_samples_per_iteration":3,"reuse_results_of_identical_samples":True}
    getFolders               = lambda: sorted([name for name in os.listdir() if name.startswith("Config_id")])
    history                  = executeRunWithSimulations(tmp_path,**parameters).sort_values("configuration")
    assert list(history["status"])==["finished","finished","reused","reused","reused","finished","reused","reused","finished"]
    folders                  = ["Config_id_000000"+str(configuration) for configuration in [0,1,1,0,1,5,1,5,8]]
    assert list(history["folder"])==folders
    assert np.allclose(history["function_value"],[paraboloid(position) for position in parameters["positions"]])
    assert getFolders()==sorted(set(folders))

    # the results of the previous run are reused after a restart
    history                  = executeRunWithSimulations(tmp_path,name_directory="run_2",restart_from="../run_1",restart_iteration=1,**parameters).sort_values("configuration")
    assert list(history["status"])==["finished","finished","reused","reused","reused","finished","reused","reused","finished"]
    assert list(history["folder"])==["../run_1/Config_id_000000"+str(configuration) for configuration in [0,1,1,0,1]]+["Config_id_0000005","../run_1/Config_id_0000001","Config_id_0000005","Config_id_0000008"]
    assert getFolders()==["Config_id_0000005","Config_id_0000008"]

def test_failed_results_are_not_reused(tmp_path):
    # the simulation fails, except in the third directory
    def readResultOfThirdSimulation():
        return float("nan") if (os.path.basename(os.getcwd())!="Config_id_0000002") else readResult()
    history                  = executeRunWithSimulations(tmp_path,postprocessing_function=readResultOfThirdSimulation,optimization_method="User-Defined Samples",
                                                         positions=[[2.,13.]]*5,reuse_results_of_identical_samples=True).sort_values("configuration")
    assert list(history["status"])==["failed","failed","finished","reused","reused"]
    assert list(history["folder"])==["Config_id_000000"+str(configuration) for configuration in [0,1,2,2,2]]

def lineWithCases(position,case):
    # straight line, computed at the value of t given by the case
    return position[0]*case["t"]+position[1]

def compareWithMeasurements(results):
    # the line that reproduces these values has position = [2,13]
    return -np.mean((np.array(results)-np.array([13.,15.,17.]))**2)

cases_line                   = [{"t":0.},{"t":1.},{"t":2.}]

def test_cases_with_test_function(tmp_path):
    os.chdir(tmp_path)
    optimization_run         = createOptimizationRun(optimization_method="CMA-ES",search_interval=search_interval,test_function=lineWithCases,
                                                     cases_for_each_sample=cases_line,postprocessing_function_combining_multiple_cases=compareWithMeasurements,
                                                     number_of_samples_per_iteration=10,number_of_iterations=30,random_seed=1)
    optimization_run.execute()
    history                  = pd.read_csv("optimization_history.csv")
    assert len(history)==300
    checkBestSample(history)
    assert np.allclose(optimization_run.optimizer.optimum_position,[2.,13.],atol=1.e-2)

@pytest.mark.parametrize("parameters",[{"cases_for_each_sample":[]},{"cases_for_each_sample":[1.,2.]},{"cases_for_each_sample":[{"t":1.},{"u":1.}]},
                                       {"cases_for_each_sample":[{"x":1.}]},{"postprocessing_function_combining_multiple_cases":None},
                                       {"simulation_postprocessing_function":readResult},{"cases_for_each_sample":None}])
def test_wrong_cases(tmp_path,parameters):
    default_parameters       = {"optimization_method":"Random Search","search_interval":search_interval,"input_parameters_names":input_parameters_names,
                                "test_function":lineWithCases,"cases_for_each_sample":cases_line,"starting_directory":str(tmp_path),
                                "postprocessing_function_combining_multiple_cases":compareWithMeasurements}
    with pytest.raises(ValueError):
        createOptimizationRun(**{**default_parameters,**parameters})

def test_cases_with_simulations(tmp_path,capsys):
    # with x=3, the second case always fails; with x=1, it fails only the first time
    namelist                 = """import os,sys
# Configuration to simulate
x,y,t = configuration['x'],configuration['y'],configuration['t']
if (t==1. and (x==3. or (x==1. and "attempt" not in os.getcwd()))): sys.exit("ERROR: the simulation failed")
open("result.txt","w").write(repr(x*t+y))
print("END")
"""
    prepareSimulationFiles(tmp_path)
    with open(tmp_path/"namelist.py","w") as file:
        file.write(namelist)
    os.chdir(tmp_path)
    parameters               = {"optimization_method":"User-Defined Samples","positions":[[1.,13.],[2.,13.],[3.,13.]],"input_parameters_names":["x","y"],
                                "number_of_samples_per_iteration":1,
                                "cases_for_each_sample":cases_line,"case_postprocessing_function":readResult,
                                "postprocessing_function_combining_multiple_cases":compareWithMeasurements,
                                "command_to_launch_jobs":"sh launch.sh","path_submission_script":"launch.sh","path_input_namelist":"namelist.py",
                                "name_input_namelist":"namelist.py","name_log_file_simulations":"simulation.log","word_marking_end_of_simulation_in_log_file":"END",
                                "word_marking_error_in_log_file":"ERROR","number_of_new_attempts_for_failed_simulation":1,
                                "maximum_number_of_simulations_in_parallel":1,"time_to_wait_for_iteration_results":0.1}
    createOptimizationRun(starting_directory="run_1",**parameters).execute()
    history                  = pd.read_csv("run_1/optimization_history.csv")
    assert list(history["status"])==["finished","finished","failed"]
    assert np.allclose(history["function_value"][0:2],[-5./3.,0.])

    # one directory for each case. After the failure of a case, the following ones are not launched
    getCases                 = lambda directory: sorted([name for name in os.listdir(directory) if name.startswith("case")])
    assert getCases("run_1/Config_id_0000000")==["case_1","case_2","case_2_attempt_2","case_3"]
    assert list(history["folder"])==["Config_id_0000000","Config_id_0000001","Config_id_0000002"]
    assert pd.read_csv("run_1/best_sample.csv")["folder"][0]=="Config_id_0000001"
    assert getCases("run_1/Config_id_0000001")==["case_1","case_2","case_3"]
    assert getCases("run_1/Config_id_0000002")==["case_1","case_2","case_2_attempt_2"]

    # restart with the same cases
    createOptimizationRun(starting_directory="run_2",restart_from="run_1",restart_iteration=2,**parameters).execute()
    assert pd.read_csv("run_2/optimization_history.csv")["function_value"].equals(history["function_value"])
    parameters["cases_for_each_sample"] = cases_line[0:2]
    with pytest.raises(ValueError):
        createOptimizationRun(starting_directory="run_3",restart_from="run_1",restart_iteration=2,**parameters)

def runScript(path_script,directory):
    # run a script without opening the figures
    environment              = dict(os.environ,MPLBACKEND="Agg",PYTHONPATH=path_discoveri)
    result                   = subprocess.run([sys.executable,path_script],cwd=directory,env=environment,capture_output=True,text=True)
    assert result.returncode==0,result.stderr

@pytest.mark.parametrize("path_example",sorted(glob.glob(path_discoveri+"/examples/example_scripts/*.py")),ids=os.path.basename)
def test_examples(tmp_path,path_example):
    # this example restarts from the results of another one
    if (os.path.basename(path_example)=="Bayesian_Optimization_with_restart.py"):
        runScript(os.path.join(os.path.dirname(path_example),"Bayesian_Optimization.py"),tmp_path)
    runScript(path_example,tmp_path)

@pytest.mark.parametrize("path_tutorial",sorted(glob.glob(path_discoveri+"/examples/tutorials/*.ipynb")),ids=os.path.basename)
def test_tutorials(tmp_path,path_tutorial):
    # run the code cells of the notebook as a script
    with open(path_tutorial,encoding="utf-8") as file:
        cells                = json.load(file)["cells"]
    with open(tmp_path/"tutorial.py","w",encoding="utf-8") as file:
        file.write("\n".join("".join(cell["source"]) for cell in cells if cell["cell_type"]=="code"))
    # files of the simulation launched by one of the tutorials
    name_directory           = "electron_beam_simulation"
    shutil.copytree(os.path.join(os.path.dirname(path_tutorial),name_directory),tmp_path/name_directory)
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
