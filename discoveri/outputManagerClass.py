##### Purpose     : definition of the class that manages the messages printed at screen and the output files

import os,time,csv
import numpy as np

from .generalUtilities import *

class outputManager:
    def __init__(self,starting_directory="",input_parameters_names=[],number_of_iterations=1,number_of_samples_per_iteration=1,\
                 use_test_function=True,iterations_between_prints=1,print_samples_coordinates=False):

        self.starting_directory              = starting_directory
        self.input_parameters_names          = input_parameters_names
        self.number_of_iterations            = number_of_iterations
        self.number_of_samples_per_iteration = number_of_samples_per_iteration
        self.use_test_function               = use_test_function
        self.iterations_between_prints       = iterations_between_prints
        self.print_samples_coordinates       = print_samples_coordinates

        self.starting_time                   = 0.
        self.number_of_evaluations           = 0
        self.number_of_failed_evaluations    = 0
        self.number_of_reused_results        = 0
        # first iteration of this run and its first configuration, different from 0 after a restart
        self.first_iteration                 = 0
        self.first_configuration_id          = 0
        self.previous_run                    = None

        # best sample found until now
        self.best_function_value             = float('-inf')
        self.best_position                   = None
        self.best_iteration                  = None
        self.best_row                        = None # its row in optimization_history.csv
        self.best_sample_changed             = False # True if the best sample changed after the last time it was printed

        self.width_line                      = 78
        self.width_names                     = max([len(name) for name in self.input_parameters_names+["function_value"]])
        self.name_history_file               = os.path.join(self.starting_directory,"optimization_history.csv")
        self.name_best_sample_file           = os.path.join(self.starting_directory,"best_sample.csv")
        self.name_optimizer_history_file     = os.path.join(self.starting_directory,"optimizer_history.npz")

        # columns of optimization_history.csv and best_sample.csv
        self.columns                         = ["configuration","iteration","sample"]+self.input_parameters_names+["function_value","status","time_s"]
        if (self.use_test_function==False):
            self.columns                     = self.columns+["folder"]

    def start(self):
        os.makedirs(self.starting_directory,exist_ok=True)
        self.starting_time = time.time()
        # do not overwrite the results of simulations
        if ( (self.use_test_function==False) and (os.path.isfile(self.name_history_file)) ):
            raise FileExistsError(self.starting_directory+" already contains an optimization run.")
        self.writeRowInFile(self.columns,self.name_history_file,mode="w")
        if os.path.isfile(self.name_best_sample_file):
            os.remove(self.name_best_sample_file)
        self.printTitle("Start of the optimization run in "+self.starting_directory)
        if (self.previous_run is not None):
            self.copyResultsOfPreviousRun()

    def restartFromPreviousRun(self,previous_run,optimizer):
        self.previous_run                 = previous_run
        self.first_iteration              = previous_run.number_of_iterations
        self.rows_of_previous_run         = []
        starting_directory                = os.path.realpath(self.starting_directory)
        for row in previous_run.rows:
            values                        = dict(zip(previous_run.columns,row))
            if (self.use_test_function==False):
                # the folders of the previous simulations are not copied: write their relative path
                values["folder"]          = os.path.relpath(previous_run.getDirectoryOfSimulation(values),starting_directory)
            self.rows_of_previous_run.append([values[column] for column in self.columns])
            self.number_of_evaluations         += 1
            self.number_of_failed_evaluations  += (values["status"]=="failed")
            self.number_of_reused_results      += (values["status"]=="reused")
            self.first_configuration_id   = max(self.first_configuration_id,int(values["configuration"])+1)

            # find the best sample, without the positions outside the search interval
            position                      = np.array([values[name] for name in self.input_parameters_names],dtype=float)
            function_value                = float(values["function_value"])
            if ( optimizer.search_space_manager.isInside(position.reshape(1,-1))[0] and (function_value>self.best_function_value) ):
                self.updateBestSample(int(values["iteration"])-1,position,function_value,self.rows_of_previous_run[-1])

    def copyResultsOfPreviousRun(self):
        self.printLine(" Restart from iteration "+str(self.first_iteration)+" of "+self.previous_run.directory)
        for row in self.rows_of_previous_run:
            self.writeRowInFile(row,self.name_history_file,mode="a")
        if (self.best_row is not None):
            self.writeBestSampleFile()
        # the time continues from the last evaluation of the previous run
        self.starting_time = self.starting_time-max([float(row[self.columns.index("time_s")]) for row in self.rows_of_previous_run])

    def updateBestSample(self,iteration,position,function_value,row):
        self.best_function_value   = function_value
        self.best_position         = np.array(position)
        self.best_iteration        = iteration
        self.best_row              = row
        self.best_sample_changed   = True

    def printLine(self,line=""):
        # the text is written immediately, also when the output is redirected to a file
        printMessage(line,flush=True)

    def printTitle(self,title):
        self.printLine()
        self.printLine("="*self.width_line)
        self.printLine(" "+title)
        self.printLine("="*self.width_line)

    def printQuantity(self,name,value,number_of_spaces):
        self.printLine(" "*number_of_spaces+name.ljust(self.width_names)+" = "+value)

    def printCoordinates(self,position,number_of_spaces):
        for name,coordinate in zip(self.input_parameters_names,position):
            self.printQuantity(name,"{:.6g}".format(coordinate),number_of_spaces)

    def elapsedTimeToPrint(self):
        # hours:minutes:seconds from the start of the optimization run
        elapsed_seconds = int(time.time()-self.starting_time)
        return "{:02d}:{:02d}:{:02d}".format(elapsed_seconds//3600,(elapsed_seconds//60)%60,elapsed_seconds%60)

    def isIterationToPrint(self,iteration):
        # the last iteration is always printed
        return ( ((iteration+1)%self.iterations_between_prints==0) or (iteration+1==self.number_of_iterations) )

    def printStartOfIteration(self,iteration):
        if self.isIterationToPrint(iteration):
            self.printTitle("Iteration "+str(iteration+1)+" / "+str(self.number_of_iterations))

    def recordEvaluation(self,evaluation):
        # called after each evaluation of the function to optimize
        configuration_name = getConfigurationName(evaluation.configuration_id)
        result             = "function_value = {:.6g}".format(evaluation.function_value)
        if (evaluation.status=="failed"):
            result         = "FAILED"
            self.number_of_failed_evaluations += 1
        elif (evaluation.status=="reused"):
            result        += "   (reused from "+getConfigurationName(evaluation.reused_from)+")"
            self.number_of_reused_results     += 1

        if self.isIterationToPrint(evaluation.iteration):
            self.printLine("  "+self.elapsedTimeToPrint()+"   "+configuration_name+"   "+result)
            if (self.print_samples_coordinates==True):
                self.printCoordinates(evaluation.position,number_of_spaces=13)
                self.printLine()

        # repr is used to write all the digits of the numbers
        coordinates = [repr(coordinate) for coordinate in evaluation.coordinates_to_write]
        time_s      = round(time.time()-self.starting_time,3)
        row         = [evaluation.configuration_id,evaluation.iteration+1,evaluation.isample]+coordinates+[repr(float(evaluation.function_value)),evaluation.status,time_s]
        if (self.use_test_function==False):
            row     = row+[os.path.relpath(evaluation.directory,self.starting_directory)]
        self.writeRowInFile(row,self.name_history_file,mode="a")

        self.number_of_evaluations += 1

        if (evaluation.function_value>self.best_function_value):
            self.updateBestSample(evaluation.iteration,evaluation.position,evaluation.function_value,row)
            self.writeBestSampleFile()

    def writeBestSampleFile(self):
        # best_sample.csv contains only the best sample found until now, with the same columns of optimization_history.csv.
        # Write a temporary file first, to always have a complete file
        name_temporary_file = self.name_best_sample_file.replace(".csv","_temporary.csv")
        self.writeRowInFile(self.columns,name_temporary_file,mode="w")
        self.writeRowInFile(self.best_row,name_temporary_file,mode="a")
        os.replace(name_temporary_file,self.name_best_sample_file)

    def printBestSample(self):
        self.printQuantity("function_value","{:.6g}".format(self.best_function_value),number_of_spaces=3)
        if (self.use_test_function==True):
            self.printQuantity("configuration",getConfigurationName(int(self.best_row[0])),number_of_spaces=3)
        else:
            self.printQuantity("folder",os.path.normpath(os.path.join(self.starting_directory,self.best_row[-1])),number_of_spaces=3)
        self.printCoordinates(self.best_position,number_of_spaces=3)

    def printEndOfIteration(self,iteration):
        if (self.isIterationToPrint(iteration) and (self.best_position is not None)):
            title = " Best sample up to iteration "+str(iteration+1)
            if (self.best_sample_changed==True):
                title = title+"  (NEW)"
            self.printLine()
            self.printLine(title)
            self.printBestSample()
            self.best_sample_changed = False

    def writeRowInFile(self,row,name_file,mode):
        with open(name_file,mode,newline="") as file:
            csv.writer(file,lineterminator="\n").writerow(row)

    def writeOptimizerHistoryFile(self,quantities):
        # quantities is a dictionary of arrays.
        # Write a temporary file first, to always have a complete file if the run is interrupted
        name_temporary_file = self.name_optimizer_history_file.replace(".npz","_temporary.npz")
        np.savez(name_temporary_file,**quantities)
        os.replace(name_temporary_file,self.name_optimizer_history_file)

    def stopBeforeIteration(self,iteration,reason):
        self.printLine()
        self.printLine(" The optimization stops after iteration "+str(iteration)+": "+reason)
        self.number_of_iterations = iteration

    def end(self):
        number_of_evaluations = str(self.number_of_evaluations)+" evaluations"
        details               = []
        if (self.number_of_failed_evaluations>0):
            details.append(str(self.number_of_failed_evaluations)+" failed")
        if (self.number_of_reused_results>0):
            details.append(str(self.number_of_reused_results)+" with a reused result")
        if (len(details)>0):
            number_of_evaluations += " ("+", ".join(details)+")"
        self.printTitle("End of the optimization | "+str(self.number_of_iterations)+" iterations, "+number_of_evaluations+" | "+self.elapsedTimeToPrint())
        if (self.best_position is not None):
            self.printLine(" Best sample, found at iteration "+str(self.best_iteration+1))
            self.printBestSample()
        self.printLine("="*self.width_line)
