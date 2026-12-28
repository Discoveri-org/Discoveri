##### Author      : Francesco Massimo (Laboratoire de Physique des Gaz et des Plasmas, CNRS)
##### Purpose     : definition of the class that prepares, launches and checks the simulations

import os,shutil

from .generalUtilities import getConfigurationName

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
                 input_parameters_names                     = []            ):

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
                 self.input_parameters_names                     = input_parameters_names

                 # use absolute paths, because the simulations are prepared from their own directory
                 self.path_executable                            = self.absolutePath(self.path_executable)
                 self.path_input_namelist                        = self.absolutePath(self.path_input_namelist)
                 self.path_submission_script                     = self.absolutePath(self.path_submission_script)
                 self.path_second_submission_script              = self.absolutePath(self.path_second_submission_script)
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

    def prepareOneSimulationDirectory(self,configuration_id,position):
        # create the directory of the simulation and copy its files
        directory = os.path.join(self.starting_directory,getConfigurationName(configuration_id))
        os.makedirs(directory)
        os.chdir(directory)
        for path_file in [self.path_executable,self.path_submission_script,self.path_input_namelist,self.path_second_submission_script]:
            if (path_file!=""):
                shutil.copy(path_file,directory)
        # write in the namelist the configuration to simulate
        self.writeConfigurationDictionaryInNamelist(self.generateConfigurationToWriteOnNamelist(position))
        return directory

    def launchSimulation(self,configuration_id,position):
        directory = self.prepareOneSimulationDirectory(configuration_id,position)
        exit_code = os.system(self.command_to_launch_jobs)
        if (exit_code!=0):
            print("WARNING: the command to launch the simulation in "+directory+" returned an error.",flush=True)
        # go back to the starting directory
        os.chdir(self.starting_directory)
        return directory

    def generateConfigurationToWriteOnNamelist(self,position):
        # line of the namelist with the dictionary of the parameters and their values
        parameters = ["'"+name+"':"+str(value) for name,value in zip(self.input_parameters_names,position)]
        return "configuration = { "+", ".join(parameters)+" }"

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

    def isSimulationFinished(self,directory):
        # search in the log file of the simulation the word that marks its end
        path_log_file = os.path.join(directory,self.name_log_file_simulations)
        if (os.path.isfile(path_log_file)==False):
            return False
        with open(path_log_file,'r') as simulation_log_file:
            for line in simulation_log_file:
                if (self.word_marking_end_of_simulation_in_log_file in line):
                    return True
        return False
