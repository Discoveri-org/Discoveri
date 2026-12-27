##### Author      : Francesco Massimo (Laboratoire de Physique des Gaz et des Plasmas, CNRS)
##### Purpose     : definition of the class that manages the jobs

import os,sys,time,shutil

from optimizerClasses import *
#from toolsSmileiAnalysis import *
from generalUtilities import *

class jobManager:
    def __init__(self, \
                 starting_directory                         = "",           \
                 home_directory                             = "",           \
                 command_to_launch_jobs                     = "",           \
                 name_log_file_simulations                  = "smilei.log", \
                 word_marking_end_of_simulation_in_log_file = "END",        \
                 path_executable                            = "smilei",     \
                 path_input_namelist                        = "",           \
                 name_input_namelist                        = "",           \
                 path_submission_script                     = "",           \
                 path_second_submission_script              = "",           \
                 time_to_wait_for_iteration_results         = 1.,           \
                 input_parameters_names                     = [],           \
                 use_test_function                          = True,         \
                 test_function                              = None,         \
                 simulation_postprocessing_function         = None,         \
                 iterations_between_outputs                 = 1,            \
                 maximum_number_of_simulations_in_parallel  = None          ):
                 
                 
                 self.home_directory                             = home_directory
                 self.starting_directory                         = starting_directory
                 self.command_to_launch_jobs                     = command_to_launch_jobs
                 self.name_log_file_simulations                  = name_log_file_simulations
                 self.word_marking_end_of_simulation_in_log_file = word_marking_end_of_simulation_in_log_file
                 self.path_executable                            = path_executable
                 self.path_input_namelist                        = path_input_namelist
                 self.name_input_namelist                        = name_input_namelist
                 self.path_submission_script                     = path_submission_script
                 self.path_second_submission_script              = path_second_submission_script
                 self.time_to_wait_for_iteration_results         = time_to_wait_for_iteration_results
                 self.input_parameters_names                     = input_parameters_names
                 self.use_test_function                          = use_test_function
                 self.test_function                              = test_function
                 self.simulation_postprocessing_function         = simulation_postprocessing_function
                 self.iterations_between_outputs                 = iterations_between_outputs

                 if (maximum_number_of_simulations_in_parallel is None): # no limit
                     maximum_number_of_simulations_in_parallel   = float("inf")
                 elif ( (maximum_number_of_simulations_in_parallel<1) or (int(maximum_number_of_simulations_in_parallel)!=maximum_number_of_simulations_in_parallel) ):
                     raise ValueError("maximum_number_of_simulations_in_parallel must be an integer larger than 0, or None to have no limit.")
                 self.maximum_number_of_simulations_in_parallel  = maximum_number_of_simulations_in_parallel

                 if (self.use_test_function==False):
                     # use absolute paths, because the simulations are prepared from their own directory
                     self.path_executable                        = self.absolutePath(self.path_executable)
                     self.path_input_namelist                    = self.absolutePath(self.path_input_namelist)
                     self.path_submission_script                 = self.absolutePath(self.path_submission_script)
                     self.path_second_submission_script          = self.absolutePath(self.path_second_submission_script)
                     self.checkFilesNeededBySimulations()

    def absolutePath(self,path_file):
        # paths that are not provided remain empty
        if (path_file=="") or (path_file==None):
            return ""
        return os.path.abspath(path_file)

    def checkFilesNeededBySimulations(self):
        # check before launching any simulation that all the files to copy in the simulation directories exist
        for path_file in [self.path_input_namelist,self.path_submission_script,self.path_second_submission_script,self.path_executable]:
            if (path_file!="") and (os.path.isfile(path_file)==False):
                raise FileNotFoundError("the file "+path_file+" does not exist.")
        if (self.path_input_namelist==""):
            raise ValueError("path_input_namelist is not provided.")
        # check that the parameters of each simulation can be written in the namelist
        with open(self.path_input_namelist, "r") as file:
            if ("# Configuration to simulate" not in file.read()):
                raise ValueError("the namelist "+self.path_input_namelist+" must contain a line with '# Configuration to simulate'.")

    def prepareOneSimulationDirectory( self, config_id, input_parameters, number_of_dimensions ):
        # create and fill directory with simulation
        directory = os.path.join(self.starting_directory,getConfigurationName(config_id))
        os.makedirs(directory)
        if (self.use_test_function==False):
            os.chdir(directory)
            for path_file in [self.path_executable,self.path_submission_script,self.path_input_namelist,self.path_second_submission_script]:
                if (path_file!=""):
                    shutil.copy(path_file,directory)
        
            # prepare namelist writing the parameter configuration 
            line_to_write_in_namelist = self.generateConfigurationToWriteOnNamelist(input_parameters,number_of_dimensions)
            self.writeConfigurationDictionaryInNamelist(line_to_write_in_namelist)
        else:
            line_to_write_in_namelist = ""
        
        return directory,line_to_write_in_namelist
        
    def launchSimulation( self, config_id, input_parameters):
        
        # prepare the simulation directory
        new_simulation_directory, configuration_parameters = self.prepareOneSimulationDirectory( config_id,input_parameters,np.size(input_parameters) )
        
        if (self.use_test_function==False):
            # launch the simulation
            exit_code = os.system(self.command_to_launch_jobs)
            if (exit_code!=0):
                print("WARNING: the command to launch the simulation in "+new_simulation_directory+" returned an error.",flush=True)
            # go back to the starting directory
            os.chdir(self.starting_directory)
        
        return new_simulation_directory, configuration_parameters
        
    def generateConfigurationToWriteOnNamelist(self,input_parameters,number_of_dimensions):
        # generate the line to insert in the input namelist to select the configuration to explore
        write_to_namelist = "configuration = { "
        
        if (len(self.input_parameters_names)==0):
            self.input_parameters_names = ["dimension_"+str(idim) for idim in range(0,number_of_dimensions)]
        input_params_names = self.input_parameters_names
        
        for i_parameter in range(0,len(input_params_names)):
            write_to_namelist = write_to_namelist + "'" + self.input_parameters_names[i_parameter]+  "':"
            write_to_namelist = write_to_namelist + str(input_parameters[i_parameter]) 
            if (i_parameter == len(self.input_parameters_names)-1):
                write_to_namelist = write_to_namelist + " }"
            else:
                write_to_namelist = write_to_namelist + ", "
        return write_to_namelist
        
    def writeConfigurationDictionaryInNamelist(self,line_to_write_in_namelist):
        # create an input namelist file identical to the one in the path_input_namelist
        # the only difference will be a line with the parameters of the configuration to explore
        # this line will be written after the line containng "# Configuration to simulate"
        # after this line, a dictionary with the sample parameters will be written
        # you need to ensure that the input file of your namelist uses this dictionary
        with open(self.path_input_namelist, "r") as file:
    	       namelist_file_content = file.readlines()
        # insert in the original namelist file dictionary with parameters after the line "configuration" 
        with open(self.name_input_namelist, 'w') as namelist:
            for line in namelist_file_content:
                newline = line
                if "# Configuration to simulate" in line:
                    #print(line)
                    newline = newline + "\n" + line_to_write_in_namelist + "\n"
                namelist.write(newline)


    def isSimulationFinished(self):
        # check the log file of the simulation in the present directory
        if (os.path.isfile(self.name_log_file_simulations)==False):
            return False
        with open(self.name_log_file_simulations, 'r') as simulation_log_file:
            for line in simulation_log_file:
                if (self.word_marking_end_of_simulation_in_log_file in line):
                    return True
        return False

    def performFunctionEvaluations(self,optimizer,output_manager,first_configuration_id,iteration):
        # first_configuration_id is the configuration number of the first sample of this iteration
        if (self.use_test_function==True): # just evaluate a test function
            for isample in range(0,optimizer.number_of_samples_per_iteration):
                # analyse the result, i.e. compute function value at new sample position
                function_value = self.test_function(optimizer.samples[isample].position)
                # update history array, and if function_value is better, update sample's best function_value and positon
                optimizer.updateHistoryAndCheckIfFunctionValueIsBetter(iteration,isample,function_value)
                output_manager.recordEvaluation(iteration,isample,optimizer.samples[isample].position,function_value)
        else: # function evaluations are made by postprocessing of simulations
            samples_to_launch     = list(range(0,optimizer.number_of_samples_per_iteration))
            # simulations launched and not finished yet, i.e. a dictionary with the directory of the simulation of each sample.
            # The order in which the simulations finish is not known in advance
            directories_running_simulations = {}

            while (len(samples_to_launch)+len(directories_running_simulations)>0):
                # launch new simulations, without exceeding the maximum number in parallel
                while ( (len(samples_to_launch)>0) and (len(directories_running_simulations)<self.maximum_number_of_simulations_in_parallel) ):
                    isample       = samples_to_launch.pop(0)
                    directory,_   = self.launchSimulation(first_configuration_id+isample,optimizer.samples[isample].position)
                    directories_running_simulations[isample] = directory
                # periodically sleep and then check if the simulations finished
                time.sleep(self.time_to_wait_for_iteration_results)
                # loop on a copy, because the finished simulations are removed from the original
                for isample,directory in list(directories_running_simulations.items()):
                    os.chdir(directory)
                    if (self.isSimulationFinished()==True):
                        del directories_running_simulations[isample]
                        # analyse the result, i.e. compute function value at new sample position
                        function_value = self.simulation_postprocessing_function()
                        # update history array, and if function_value is better, update sample's best function_value and positon
                        optimizer.updateHistoryAndCheckIfFunctionValueIsBetter(iteration,isample,function_value)
                        output_manager.recordEvaluation(iteration,isample,optimizer.samples[isample].position,function_value)
                    # return to starting folder
                    os.chdir(self.starting_directory)

        #### here running_simulations = 0
        # update the optimizer optimum, which is the optimum among the optima of the individual samples
        optimizer.updateOptimumFunctionValueAndPosition()

        
                 