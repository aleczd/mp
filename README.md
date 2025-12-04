~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~    
    
    - In order to use the change_instrument.py, you must first create the environment with all the requirements/dependencies
    - Run the command below to create an anaconda environment from the .yaml file specifying the dependencies
        - <env_name> should be the name of your environment

    conda env create -n <env_name> -f .\env.yaml

    - Note: this may take a few minutes


~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~    

    - Now activate the new environment:

    conda activate <env_name>


~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~    


    - The change_instrument.py program can be run in the new environment with the command below:

    python change_instrument.py <file_path> <instrument_code>

    - where:
        - <file_path> ........... is the relative path to the .wav piano recording to be changed
        - <instrument_code> ..... is the MIDI Instrument code you wish to hear the recording in (0-127)

    - Here is a link to the MIDI Instrument Codes: https://fmslogo.sourceforge.io/manual/midi-instrument.html


~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~    