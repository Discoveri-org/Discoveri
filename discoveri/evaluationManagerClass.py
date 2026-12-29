##### Purpose     : definition of the classes that evaluate the function to optimize

import os,time,traceback
import numpy as np

class functionEvaluation:
    # an evaluation of the function to optimize at a given position.
    # The optimizer, the evaluation manager and the output manager exchange objects of this class
    def __init__(self,configuration_id,iteration,isample,position,coordinates_to_write=None):
        self.configuration_id = configuration_id  # number of the evaluation, from the start of the optimization run
        self.iteration        = iteration         # iteration of the evaluation, starting from 0
        self.isample          = isample           # index of the sample in its iteration
        self.position         = position.copy()   # values of the parameters
        # list of the values of the parameters, as they are written in the files: some of them can be integers
        self.coordinates_to_write = [float(coordinate) for coordinate in position] if (coordinates_to_write is None) else coordinates_to_write
        self.status           = "waiting"         # "waiting", "running", "finished", "reused" or "failed"
        self.function_value   = None              # result, available when the status is "finished" or "reused". It is nan if the status is "failed"
        self.failure_reason   = ""                # explanation of the failure, if the status is "failed"
        self.cases            = []                # simulations necessary for this evaluation, if any
        self.directory        = None              # directory with the results of its simulations, if any
        self.reused_from      = None              # number of the evaluation that gave the result, if the status is "reused"

    def setResult(self,function_value):
        # an evaluation without a finite result is considered failed
        function_value = float(function_value)
        if (np.isfinite(function_value)==False):
            self.setFailed("the function value is "+str(function_value))
        else:
            self.function_value = function_value
            self.status         = "finished"

    def reuseResult(self,function_value,directory,configuration_id):
        # result of a previous evaluation at the same position
        self.function_value = function_value
        self.directory      = directory
        self.reused_from    = configuration_id
        self.status         = "reused"

    def setFailed(self,failure_reason):
        self.function_value = float("nan")
        self.status         = "failed"
        self.failure_reason = failure_reason

class simulationCase:
    # One of the simulations necessary to evaluate the function at a given position.
    # Without cases_for_each_sample, each evaluation has only one case, without additional parameters
    def __init__(self,evaluation,index_case,parameters):
        self.evaluation       = evaluation        # evaluation to which the case belongs
        self.index_case       = index_case        # index of the case, None if the evaluation has only one case
        self.parameters       = parameters        # dictionary of the parameters that depend on the case
        self.status           = "waiting"         # "waiting", "running", "finished", "failed" or "skipped"
        self.result           = None              # what the postprocessing function of the case returns
        self.directory        = None              # directory of the simulation
        self.attempt          = 1                 # number of times that the simulation was launched
        self.time_start       = None              # time when the log file of the simulation was found for the first time
        self.failure_reason   = ""                # explanation of the failure, if the status is "failed"

    def setFailed(self,failure_reason):
        self.status           = "failed"
        self.failure_reason   = failure_reason

class evaluationManager:
    def __init__(self,test_function=None,simulation_postprocessing_function=None,job_manager=None,
                 cases_for_each_sample=None,postprocessing_function_combining_multiple_cases=None,
                 time_to_wait_for_iteration_results=1.,maximum_number_of_simulations_in_parallel=None,
                 number_of_new_attempts_for_failed_simulation=0,maximum_duration_of_simulation_before_failed_label=None,
                 reuse_results_of_identical_samples=True):

        self.test_function                             = test_function
        # function called in the directory of each simulation
        self.simulation_postprocessing_function        = simulation_postprocessing_function
        # list of dictionaries with the parameters of each case, None if each evaluation has only one case
        self.cases_for_each_sample                     = cases_for_each_sample
        self.postprocessing_function_combining_multiple_cases = postprocessing_function_combining_multiple_cases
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

        # results available, used to avoid evaluating the function again at the same position.
        # The key is the position, the value contains function value, directory and number of the evaluation
        self.reuse_results_of_identical_samples = reuse_results_of_identical_samples
        self.available_results                  = {}

    def getKey(self,position):
        return tuple(float(coordinate) for coordinate in position)

    def storeResult(self,position,function_value,directory,configuration_id):
        self.available_results[self.getKey(position)] = (function_value,directory,configuration_id)

    def getNumberOfAvailableResults(self):
        # number of different positions where the function has been evaluated, without the failed evaluations
        return len(self.available_results)

    def performEvaluations(self,evaluations):
        # give back each evaluation as soon as its result is available, to be used in a for loop
        if (self.reuse_results_of_identical_samples==False):
            yield from self.evaluateFunction(evaluations)
        elif (self.job_manager is None): # test_function is called for one evaluation at a time
            for evaluation in evaluations:
                yield from self.performOnlyNewEvaluations([evaluation])
        else:
            yield from self.performOnlyNewEvaluations(evaluations)

    def performOnlyNewEvaluations(self,evaluations):
        # reuse the results of the previous evaluations at the same positions, evaluate the function at the other positions
        evaluations_to_perform = {} # the key is the position
        identical_evaluations  = {} # for each of these positions, other evaluations of the same iteration, which wait for its result
        for evaluation in evaluations:
            position           = self.getKey(evaluation.position)
            if (position in self.available_results):
                evaluation.reuseResult(*self.available_results[position])
                yield evaluation
            elif (position in evaluations_to_perform):
                identical_evaluations[position].append(evaluation)
            else:
                evaluations_to_perform[position] = evaluation
                identical_evaluations[position]  = []

        evaluations_still_to_perform = []
        for evaluation in self.evaluateFunction(list(evaluations_to_perform.values())):
            position           = self.getKey(evaluation.position)
            yield evaluation
            if (evaluation.status=="failed"): # the failure could be due to the computer: its result is not reused
                evaluations_still_to_perform += identical_evaluations[position]
                continue
            self.storeResult(evaluation.position,evaluation.function_value,evaluation.directory,evaluation.configuration_id)
            for identical_evaluation in identical_evaluations[position]:
                identical_evaluation.reuseResult(*self.available_results[position])
                yield identical_evaluation
        if (len(evaluations_still_to_perform)>0):
            yield from self.performOnlyNewEvaluations(evaluations_still_to_perform)

    def evaluateFunction(self,evaluations):
        if (self.job_manager is None):
            return self.evaluateTestFunction(evaluations)
        return self.evaluateWithSimulations(evaluations)

    def evaluateTestFunction(self,evaluations):
        for evaluation in evaluations:
            if (self.cases_for_each_sample is None):
                evaluation.setResult(self.test_function(evaluation.position.copy()))
            else:
                results = [self.test_function(evaluation.position.copy(),parameters.copy()) for parameters in self.cases_for_each_sample]
                evaluation.setResult(self.postprocessing_function_combining_multiple_cases(results))
            if (evaluation.status=="failed"):
                print("WARNING: evaluation "+str(evaluation.configuration_id)+" failed: "+evaluation.failure_reason+".",flush=True)
            yield evaluation

    def createCases(self,evaluation):
        if (self.cases_for_each_sample is None):
            return [simulationCase(evaluation,None,{})]
        return [simulationCase(evaluation,index_case,parameters) for index_case,parameters in enumerate(self.cases_for_each_sample)]

    def evaluateWithSimulations(self,evaluations):
        for evaluation in evaluations:
            evaluation.cases = self.createCases(evaluation)
        # the order in which the simulations finish is not known in advance
        waiting_cases = [case for evaluation in evaluations for case in evaluation.cases]
        running_cases = []

        while (len(waiting_cases)+len(running_cases)>0):
            # launch new simulations, without exceeding the maximum number in parallel
            while ( (len(waiting_cases)>0) and (len(running_cases)<self.maximum_number_of_simulations_in_parallel) ):
                case = waiting_cases.pop(0)
                self.launchSimulation(case)
                running_cases.append(case)
            # periodically sleep and then check if the simulations finished
            time.sleep(self.time_to_wait_for_iteration_results)
            # loop on a copy, because the finished cases are removed from the original
            for case in list(running_cases):
                self.updateStatus(case)
                if (case.status=="running"):
                    continue
                running_cases.remove(case)
                if (case.status=="failed"):
                    warning = "WARNING: the simulation in "+case.directory+" failed: "+case.failure_reason+"."
                    if (case.attempt<=self.number_of_new_attempts_for_failed_simulation):
                        print(warning+" It will be launched again.",flush=True)
                        case.attempt = case.attempt+1
                        case.status  = "waiting"
                        waiting_cases.insert(0,case)
                        continue
                    print(warning,flush=True)
                    # the evaluation is failed too: its cases that are still waiting are not necessary
                    for other_case in case.evaluation.cases:
                        if (other_case.status=="waiting"):
                            other_case.status = "skipped"
                            waiting_cases.remove(other_case)
                if any([other_case.status in ["waiting","running"] for other_case in case.evaluation.cases]):
                    continue
                self.combineCases(case.evaluation)
                yield case.evaluation

    def launchSimulation(self,case):
        case.evaluation.status   = "running"
        case.time_start          = None
        case.status              = "running"
        case.directory,exit_code = self.job_manager.launchSimulation(case.evaluation.configuration_id,case.evaluation.coordinates_to_write,case.attempt,case.index_case,case.parameters)
        if (exit_code!=0):
            case.setFailed("the command to launch it returned an error")

    def updateStatus(self,case):
        # check if a running simulation has finished or failed. If it has finished, postprocess it
        if (case.status=="failed"): # it could not be launched
            return
        status_simulation = self.job_manager.getStatusOfSimulation(case.directory)
        if (status_simulation=="finished"):
            self.postprocessSimulation(case)
        elif (status_simulation=="failed"):
            case.setFailed("its file "+self.job_manager.name_error_file_simulations+" contains '"+self.job_manager.word_marking_error_in_log_file+"'")
        elif (status_simulation=="running"):
            # the duration does not include the time spent waiting in the queue of a cluster, without a log file
            if (case.time_start is None):
                case.time_start = time.time()
            if (time.time()-case.time_start>self.maximum_duration_of_simulation_before_failed_label):
                case.setFailed("it did not finish in "+str(self.maximum_duration_of_simulation_before_failed_label)+" s")

    def callInDirectory(self,function,arguments,directory):
        # call a function provided by the user inside a directory. If it stops with an error, describe it
        os.chdir(directory)
        try:
            return function(*arguments),""
        except Exception as error:
            line_of_error = traceback.extract_tb(error.__traceback__)[-1]
            return None,type(error).__name__+": "+str(error)+" ("+line_of_error.filename+", line "+str(line_of_error.lineno)+")"
        finally:
            os.chdir(self.job_manager.starting_directory)

    def postprocessSimulation(self,case):
        case.result,error = self.callInDirectory(self.simulation_postprocessing_function,[],case.directory)
        if (error!=""):
            case.setFailed("error in its postprocessing, "+error)
        elif (self.isFinite(case.result)==False):
            name_result = "function value" if (case.index_case is None) else "result of the case"
            case.setFailed("the "+name_result+" is "+str(case.result))
        else:
            case.status   = "finished"

    def isFinite(self,result):
        # the result of a case can be any object: if it does not contain only numbers, it is not checked
        try:
            return bool(np.all(np.isfinite(np.asarray(result,dtype=float))))
        except (TypeError,ValueError):
            return True

    def combineCases(self,evaluation):
        # compute the function value from the results of the cases
        evaluation.directory = evaluation.cases[0].directory
        if (self.cases_for_each_sample is not None): # it contains the directories of the cases
            evaluation.directory = os.path.dirname(evaluation.directory)
        for case in evaluation.cases:
            if (case.status=="failed"):
                evaluation.setFailed("the simulation in "+case.directory+" failed, "+case.failure_reason)
                return
        if (self.cases_for_each_sample is None):
            function_value,error = self.callInDirectory(float,[evaluation.cases[0].result],evaluation.directory)
        else:
            results              = [case.result for case in evaluation.cases]
            function_value,error = self.callInDirectory(self.postprocessing_function_combining_multiple_cases,[results],evaluation.directory)
        if (error==""):
            evaluation.setResult(function_value)
        else:
            evaluation.setFailed("error in the calculation of its function value, "+error)
        if (evaluation.status=="failed"):
            print("WARNING: evaluation "+str(evaluation.configuration_id)+" failed: "+evaluation.failure_reason+".",flush=True)
