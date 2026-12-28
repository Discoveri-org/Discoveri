##### Purpose     : definition of the classes that evaluate the function to optimize

import os,time,traceback
import numpy as np

class functionEvaluation:
    # an evaluation of the function to optimize at a given position.
    # The optimizer, the evaluation manager and the output manager exchange objects of this class
    def __init__(self,configuration_id,iteration,isample,position):
        self.configuration_id = configuration_id  # number of the evaluation, from the start of the optimization run
        self.iteration        = iteration         # iteration of the evaluation, starting from 0
        self.isample          = isample           # index of the sample in its iteration
        self.position         = position.copy()   # values of the parameters
        self.status           = "waiting"         # "waiting", "running", "finished" or "failed"
        self.function_value   = None              # result, available when the status is "finished". It is nan if the status is "failed"
        self.directory        = None              # directory of the simulation, if the function is the result of a simulation
        self.attempt          = 1                 # number of times that the simulation was launched
        self.time_start       = None              # time when the log file of the simulation was found for the first time
        self.failure_reason   = ""                # explanation of the failure, if the status is "failed"

    def setResult(self,function_value):
        # an evaluation without a finite result is considered failed
        function_value = float(function_value)
        if (np.isfinite(function_value)==False):
            self.setFailed("the function value is "+str(function_value))
        else:
            self.function_value = function_value
            self.status         = "finished"

    def setFailed(self,failure_reason):
        self.function_value = float("nan")
        self.status         = "failed"
        self.failure_reason = failure_reason

class evaluationManager:
    def __init__(self,test_function=None,simulation_postprocessing_function=None,job_manager=None,
                 time_to_wait_for_iteration_results=1.,maximum_number_of_simulations_in_parallel=None,
                 number_of_new_attempts_for_failed_simulation=0,maximum_duration_of_simulation_before_failed_label=None):

        self.test_function                             = test_function
        self.simulation_postprocessing_function        = simulation_postprocessing_function
        self.job_manager                               = job_manager # None if the function to optimize is test_function
        self.time_to_wait_for_iteration_results        = time_to_wait_for_iteration_results

        if (maximum_number_of_simulations_in_parallel is None): # no limit
            maximum_number_of_simulations_in_parallel  = float("inf")
        elif ( (maximum_number_of_simulations_in_parallel<1) or (int(maximum_number_of_simulations_in_parallel)!=maximum_number_of_simulations_in_parallel) ):
            raise ValueError("maximum_number_of_simulations_in_parallel must be an integer larger than 0, or None to have no limit.")
        self.maximum_number_of_simulations_in_parallel = maximum_number_of_simulations_in_parallel

        if ( (number_of_new_attempts_for_failed_simulation<0) or (int(number_of_new_attempts_for_failed_simulation)!=number_of_new_attempts_for_failed_simulation) ):
            raise ValueError("number_of_new_attempts_for_failed_simulation must be an integer equal to 0 or larger.")
        self.number_of_new_attempts_for_failed_simulation = number_of_new_attempts_for_failed_simulation

        if (maximum_duration_of_simulation_before_failed_label is None): # no limit
            maximum_duration_of_simulation_before_failed_label = float("inf")
        elif (maximum_duration_of_simulation_before_failed_label<=0.):
            raise ValueError("maximum_duration_of_simulation_before_failed_label must be larger than 0, or None to have no limit.")
        self.maximum_duration_of_simulation_before_failed_label = maximum_duration_of_simulation_before_failed_label

    def performEvaluations(self,evaluations):
        # give back each evaluation as soon as its result is available, to be used in a for loop
        if (self.job_manager is None):
            return self.evaluateTestFunction(evaluations)
        return self.evaluateWithSimulations(evaluations)

    def evaluateTestFunction(self,evaluations):
        for evaluation in evaluations:
            evaluation.setResult(self.test_function(evaluation.position.copy()))
            if (evaluation.status=="failed"):
                print("WARNING: evaluation "+str(evaluation.configuration_id)+" failed: "+evaluation.failure_reason+".",flush=True)
            yield evaluation

    def evaluateWithSimulations(self,evaluations):
        # the order in which the simulations finish is not known in advance
        waiting_evaluations = list(evaluations)
        running_evaluations = []

        while (len(waiting_evaluations)+len(running_evaluations)>0):
            # launch new simulations, without exceeding the maximum number in parallel
            while ( (len(waiting_evaluations)>0) and (len(running_evaluations)<self.maximum_number_of_simulations_in_parallel) ):
                evaluation = waiting_evaluations.pop(0)
                self.launchSimulation(evaluation)
                running_evaluations.append(evaluation)
            # periodically sleep and then check if the simulations finished
            time.sleep(self.time_to_wait_for_iteration_results)
            # loop on a copy, because the finished evaluations are removed from the original
            for evaluation in list(running_evaluations):
                self.updateStatus(evaluation)
                if (evaluation.status=="running"):
                    continue
                running_evaluations.remove(evaluation)
                if (evaluation.status=="failed"):
                    warning = "WARNING: the simulation in "+evaluation.directory+" failed: "+evaluation.failure_reason+"."
                    if (evaluation.attempt<=self.number_of_new_attempts_for_failed_simulation):
                        print(warning+" It will be launched again.",flush=True)
                        evaluation.attempt = evaluation.attempt+1
                        evaluation.status  = "waiting"
                        waiting_evaluations.insert(0,evaluation)
                        continue
                    print(warning,flush=True)
                yield evaluation

    def launchSimulation(self,evaluation):
        evaluation.time_start          = None
        evaluation.status              = "running"
        evaluation.directory,exit_code = self.job_manager.launchSimulation(evaluation.configuration_id,evaluation.position,evaluation.attempt)
        if (exit_code!=0):
            evaluation.setFailed("the command to launch it returned an error")

    def updateStatus(self,evaluation):
        # check if a running simulation has finished or failed. If it has finished, compute the function value
        if (evaluation.status=="failed"): # it could not be launched
            return
        status_simulation = self.job_manager.getStatusOfSimulation(evaluation.directory)
        if (status_simulation=="finished"):
            self.postprocessSimulation(evaluation)
        elif (status_simulation=="failed"):
            evaluation.setFailed("its file "+self.job_manager.name_error_file_simulations+" contains '"+self.job_manager.word_marking_error_in_log_file+"'")
        elif (status_simulation=="running"):
            # the duration does not include the time spent waiting in the queue of a cluster, without a log file
            if (evaluation.time_start is None):
                evaluation.time_start = time.time()
            if (time.time()-evaluation.time_start>self.maximum_duration_of_simulation_before_failed_label):
                evaluation.setFailed("it did not finish in "+str(self.maximum_duration_of_simulation_before_failed_label)+" s")

    def postprocessSimulation(self,evaluation):
        # the postprocessing function provided by the user is called inside the directory of the simulation
        os.chdir(evaluation.directory)
        try:
            evaluation.setResult(self.simulation_postprocessing_function())
        except Exception as error:
            line_of_error = traceback.extract_tb(error.__traceback__)[-1]
            evaluation.setFailed("error in its postprocessing, "+type(error).__name__+": "+str(error)+" ("+line_of_error.filename+", line "+str(line_of_error.lineno)+")")
        finally:
            os.chdir(self.job_manager.starting_directory)
