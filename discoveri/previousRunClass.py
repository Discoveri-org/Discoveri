##### Purpose     : definition of the class that reads the results of a previous optimization run, to restart from one of its iterations

import os,csv,json
import numpy as np

from .generalUtilities import printMessage,replaceFailedFunctionValues,getNameOfLastAttempt

class previousRun:
    def __init__(self,directory="",restart_iteration=None):

        self.directory              = os.path.abspath(directory)
        name_history_file           = os.path.join(self.directory,"optimization_history.csv")
        name_optimizer_history_file = os.path.join(self.directory,"optimizer_history.npz")

        if (os.path.isfile(name_history_file)==False):
            raise FileNotFoundError("restart_from: "+self.directory+" does not contain an optimization run.")

        # quantities of the optimizer, saved only for the iterations that are completely finished
        self.quantities             = {}
        if (os.path.isfile(name_optimizer_history_file)==True):
            with np.load(name_optimizer_history_file) as optimizer_history:
                self.quantities     = {name:optimizer_history[name] for name in optimizer_history.files}
        if ("restart_parameters" not in self.quantities):
            raise ValueError("restart_from: "+self.directory+" does not contain the data to restart. Either its first iteration was not completed, or it was created with an older version of Discoveri.")

        # parameters of the previous run
        self.parameters             = json.loads(str(self.quantities["restart_parameters"]))

        # choose the iteration
        last_completed_iteration    = len(self.quantities["restart_random_state_integers"])
        first_iteration             = self.parameters["restart_iteration"]+1
        if (restart_iteration is None):
            restart_iteration       = last_completed_iteration
        if ( (restart_iteration<1) or (restart_iteration>last_completed_iteration) ):
            raise ValueError("restart_iteration must be between "+str(first_iteration)+" and "+str(last_completed_iteration)+", the last iteration saved in "+self.directory+".")
        if (restart_iteration<first_iteration):
            raise ValueError("the first "+str(first_iteration-1)+" iterations of "+self.directory+" come from "+self.parameters["restart_from"]+": use that folder in restart_from.")
        self.number_of_iterations   = restart_iteration

        self.readOptimizationHistory(name_history_file)

    def readOptimizationHistory(self,name_history_file):
        # read the evaluations until the chosen iteration.
        # The last row can be incomplete if the run was interrupted while writing it
        with open(name_history_file,"r",newline="") as history_file:
            rows                    = list(csv.reader(history_file))
        self.columns                = rows[0]
        index_iteration             = self.columns.index("iteration")
        index_sample                = self.columns.index("sample")
        index_function_value        = self.columns.index("function_value")
        self.input_parameters_names = self.columns[index_sample+1:index_function_value]
        self.rows                   = [row for row in rows[1:] if ( (len(row)==len(self.columns)) and (int(row[index_iteration])<=self.number_of_iterations) )]

        # for each iteration, array with a row for each sample, containing its position and its function value
        self.positions_and_function_values = []
        for iteration in range(1,self.number_of_iterations+1):
            rows_of_this_iteration  = sorted([row for row in self.rows if int(row[index_iteration])==iteration],key=lambda row:int(row[index_sample]))
            self.positions_and_function_values.append(np.array([row[index_sample+1:index_function_value+1] for row in rows_of_this_iteration],dtype=float))

        # as in the previous run, the failed evaluations have the worst function value found until their iteration
        self.failed_evaluations     = []
        self.worst_function_value   = float('inf')
        for samples_of_this_iteration in self.positions_and_function_values:
            self.failed_evaluations.append(np.isnan(samples_of_this_iteration[:,-1]))
            self.worst_function_value = replaceFailedFunctionValues(samples_of_this_iteration,self.worst_function_value)

    def useInternalPositions(self,search_space_manager,parameters):
        # with discrete parameters, the optimizer needs the internal positions, which are not in optimization_history.csv
        if (search_space_manager.has_discrete_inputs==False):
            return
        number_of_dimensions        = search_space_manager.number_of_dimensions
        names                       = ["search_interval","discrete_inputs_and_allowed_values"]
        search_space_is_the_same    = all([parameters[name]==self.parameters[name] for name in names])
        for iteration,samples_of_this_iteration in enumerate(self.positions_and_function_values):
            if (search_space_is_the_same==True):
                internal_positions  = self.quantities["restart_internal_positions"][iteration,0:len(samples_of_this_iteration)]
            else: # an error is raised if a value already explored is not allowed any more
                internal_positions  = search_space_manager.getInternalPositions(samples_of_this_iteration[:,0:number_of_dimensions])
            samples_of_this_iteration[:,0:number_of_dimensions] = internal_positions

    def getDirectoryOfSimulation(self,values):
        # values is a dictionary with the values of a row. The simulations can come from a run before the previous one
        folder                      = values.get("folder")
        if (folder is None): # the column "folder" is not present in the runs of older versions
            folder                  = getNameOfLastAttempt(self.directory,int(values["configuration"]))
        return os.path.realpath(os.path.join(self.directory,folder))

    def checkParameters(self,parameters):
        # check that the parameters of the new run are compatible with the previous results, print those that change
        previous_parameters         = self.parameters
        optimization_method         = parameters["optimization_method"]

        if (parameters["number_of_iterations"]<=self.number_of_iterations):
            raise ValueError("number_of_iterations includes the iterations of the previous run: it must be larger than "+str(self.number_of_iterations)+", the iteration from which the run restarts.")

        # parameters that cannot change
        fixed_parameters            = ["optimization_method","input_parameters_names"]
        if ( (optimization_method=="Grid Search") or (optimization_method=="User-Defined Samples") ):
            fixed_parameters       += ["search_interval","number_of_samples_per_iteration","hyperparameters"]
        if (optimization_method in ["Particle Swarm Optimization","Adaptive Particle Swarm Optimization","FST-PSO"]):
            fixed_parameters       += ["number_of_samples_per_iteration"]
        for name in fixed_parameters:
            if (parameters[name]!=previous_parameters[name]):
                raise ValueError(name+" cannot change at restart with "+previous_parameters["optimization_method"]+".")
        if (parameters.get("cases_for_each_sample")!=previous_parameters.get("cases_for_each_sample")):
            raise ValueError("cases_for_each_sample cannot change at restart.")
        allowed_values              = parameters.get("discrete_inputs_and_allowed_values",{})
        previous_allowed_values     = previous_parameters.get("discrete_inputs_and_allowed_values",{})
        if (allowed_values.keys()!=previous_allowed_values.keys()):
            raise ValueError("the names of the discrete inputs cannot change at restart.")
        if ( (allowed_values!=previous_allowed_values) and (optimization_method in ["Grid Search","User-Defined Samples"]) ):
            raise ValueError("discrete_inputs_and_allowed_values cannot change at restart with "+optimization_method+".")
        hyperparameters             = parameters["hyperparameters"]
        previous_hyperparameters    = previous_parameters["hyperparameters"]
        for name in ["use_multiple_swarms","subswarm_size"]:
            if (hyperparameters.get(name)!=previous_hyperparameters.get(name)):
                raise ValueError(name+" cannot change at restart.")

        # print the parameters that change
        printMessage("Restart from iteration "+str(self.number_of_iterations)+" of "+self.directory)
        for name in ["search_interval","number_of_samples_per_iteration","number_of_iterations"]:
            if (parameters[name]!=previous_parameters[name]):
                printMessage("  "+name+" changed from "+str(previous_parameters[name])+" to "+str(parameters[name]))
        for name in allowed_values:
            if (allowed_values[name]!=previous_allowed_values[name]):
                printMessage("  the allowed values of "+name+" changed from "+str(previous_allowed_values[name])+" to "+str(allowed_values[name]))
        hyperparameters_used_only_at_the_start     = ["initial_step_size","subswarms_distribution"]
        if (optimization_method=="Bayesian Optimization"):
            hyperparameters_used_only_at_the_start+= ["number_of_initial_random_samples","use_Halton_sequence"]
        if ( (optimization_method=="Adaptive Particle Swarm Optimization") and (self.number_of_iterations>1) ):
            hyperparameters_used_only_at_the_start+= ["c1","c2","w"]
        for name in sorted(set(hyperparameters)|set(previous_hyperparameters)):
            if (hyperparameters.get(name)!=previous_hyperparameters.get(name)):
                printMessage("  "+name+" changed from "+str(previous_hyperparameters.get(name,"default"))+" to "+str(hyperparameters.get(name,"default")))
                if (name in hyperparameters_used_only_at_the_start):
                    print("  WARNING: "+name+" is used only at the start of an optimization, this change has no effect.")
        printMessage("")
