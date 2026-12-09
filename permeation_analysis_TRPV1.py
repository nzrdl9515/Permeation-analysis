#!/usr/bin/env python3

import os
import sys
import subprocess
import argparse
import numpy as np
import json
from typing import List, Optional, Union
from sklearn.cluster import KMeans

# --- 1. Directory Management ---

def setup_directory(path: str) -> None:
    try:
        if not os.path.exists(path):
            os.makedirs(path)
            print(f"Directory created: {path}")
        else:
            print(f"Directory already exists: {path}")
    except OSError as e:
        print(f"Error creating directory {path}: {e}")

# --- 2. Running Terminal Commands ---
    
def run_command(command: Union[List[str], str], cwd: Optional[str] = None) -> Optional[int]:
    if isinstance(command, str):
        command_list = command.split()
    else:
        command_list = command

    print(f"\n--- Running Command: {' '.join(command_list)} ---")
    try:
        result = subprocess.run(
            command_list,
            cwd=cwd,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding='utf-8'
        )
        print("Command Output:\n" + result.stdout)
        print(f"--- Command Finished with Return Code: {result.returncode} ---")
        return result.returncode

    except subprocess.CalledProcessError as e:
        print(f"ERROR: Command failed with return code {e.returncode}\n{e.output}")
        return e.returncode
    except FileNotFoundError:
        print(f"ERROR: Command not found. Command: {command_list[0]}")
        return 1
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        return 1

# --- 3. Making Interactive Selections ---

def run_interactive_command(command: Union[List[str], str], input_selections: str, cwd: Optional[str] = None) -> Optional[int]:
    if isinstance(command, str):
        command_list = command.split()
    else:
        command_list = command

    print(f"\n--- Running Interactive Command: {' '.join(command_list)} ---")
    print(f"Feeding the following input:\n---\n{input_selections.strip()}\n---")
    try:
        process = subprocess.Popen(
            command_list,
            cwd=cwd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding='utf-8'
        )
        stdout_output, _ = process.communicate(input=input_selections)
        print("Command Output:\n" + stdout_output)
        print(f"--- Interactive Command Finished with Return Code: {process.returncode} ---")
        return process.returncode

    except subprocess.CalledProcessError as e:
        print(f"ERROR: Interactive command failed with return code {e.returncode}\n{e.output}")
        return e.returncode
    except FileNotFoundError:
        print(f"ERROR: Command not found. Command: {command_list[0]}")
        return 1
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        return 1
        
# ====================================================================
# MAIN EXECUTION
# ====================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Automated GROMACS Analysis Script.")
    parser.add_argument('-f', '--input-file', type=str, required=True, help="The name of the .xtc and .tpr files for the analysis.")
    parser.add_argument('-g', '--tpr-file', type=str, required=False, default="not_provided", help="The name of the .tpr file if different to the name of the .xtc file.")
    parser.add_argument('-s', '--skip', type=int, required=False, default=1, help="The number of lines to skip when running trjconv.")
    
    args = parser.parse_args()

    output_dir = "analysis"
    setup_directory(output_dir)
    
    # Run gmx trjconv to correct pbc and centre the trajectory, if this hasn't already been done
    if not os.path.exists(f"{args.input_file}_fit.xtc"):
        if not os.path.exists(f"{args.input_file}_comp.xtc"):
            if args.tpr_file == "not_provided":
                run_interactive_command(
                    f"gmx trjconv -s {args.input_file}.tpr -f {args.input_file}.xtc -o {args.input_file}_comp.xtc -pbc mol -ur compact -skip {args.skip}", 
                    "0\n"
                )
            else:
                run_interactive_command(
                    f"gmx trjconv -s {args.tpr_file}.tpr -f {args.input_file}.xtc -o {args.input_file}_comp.xtc -pbc mol -ur compact -skip {args.skip}", 
                    "0\n"
                )
        
        if args.tpr_file == "not_provided":
            run_interactive_command(
                f"gmx trjconv -s {args.input_file}.tpr -f {args.input_file}_comp.xtc -o {args.input_file}_fit.xtc -fit rot+trans", 
                "1\n0\n"
            )
        else:
            run_interactive_command(
                f"gmx trjconv -s {args.tpr_file}.tpr -f {args.input_file}_comp.xtc -o {args.input_file}_fit.xtc -fit rot+trans", 
                "1\n0\n"
            )
        
    
    # Indices of the carbonyl O atoms of GLY644 in the pore, used as a reference point
    pore_O_indices = [7183, 16210, 25238, 34267]
    
    # Generate a .gro structure from the trajectory
    if not os.path.exists("analysis/md.gro"):
        #run_command(['gmx', 'trjconv', '-f', f'{args.input_file}_c.xtc', '-s', f'{args.input_file}.tpr', '-o', 'analysis/md.gro', '-dump', '0'])
        if args.tpr_file == "not_provided":
            run_interactive_command(
                f"gmx trjconv -s {args.input_file}.tpr -f {args.input_file}_fit.xtc -o analysis/md.gro -dump 0", 
                "0\n"
            )
        else:
            run_interactive_command(
                f"gmx trjconv -s {args.tpr_file}.tpr -f {args.input_file}_fit.xtc -o analysis/md.gro -dump 0", 
                "0\n"
            )
            
    Na_indices = []
    # The lipid O atoms will be used to delineate the upper and lower water bulks
    POPC_O_indices = []
    
    # Get the indices of the all the Na+ ions in the .gro structure
    with open('analysis/md.gro', 'r') as md_gro:
        for i, line in enumerate(md_gro, start=0):
            if(len(line) > 15 and "SOD    SOD" in line):
                Na_indices.append(i-1)
            
            if(len(line) > 15 and "POPC   O32" in line):
                POPC_O_indices.append(i-1)
    
    # Save an index file
    with open('analysis/index.ndx', 'w') as index_file:
        index_file.write('[ pore_O ]\n')
        index_file.write("  ".join(str(i) for i in pore_O_indices))
        index_file.write('\n[ all_Na ]\n')
        index_file.write("  ".join(str(i) for i in Na_indices))
        index_file.write('\n[ POPC_O ]\n')
        index_file.write("  ".join(str(i) for i in POPC_O_indices))
        index_file.write('\n')
    
    # Extract the trajectory of the pore O atoms
    if not os.path.exists("analysis/pore_O_coords.xvg"):
        if args.tpr_file == "not_provided":
            run_command(['gmx', 'trajectory', '-f', f'{args.input_file}_fit.xtc', '-s', f'{args.input_file}.tpr', '-n', 'analysis/index.ndx', '-ox', 'analysis/pore_O_coords.xvg', '-select', 'group "pore_O"', '-x', '-y', '-z'])
        else:
            run_command(['gmx', 'trajectory', '-f', f'{args.input_file}_fit.xtc', '-s', f'{args.tpr_file}.tpr', '-n', 'analysis/index.ndx', '-ox', 'analysis/pore_O_coords.xvg', '-select', 'group "pore_O"', '-x', '-y', '-z'])
        
    # Extract the trajectory of the Na+ ions
    if not os.path.exists("analysis/all_Na_coords.xvg"):
        if args.tpr_file == "not_provided":
            run_command(['gmx', 'trajectory', '-f', f'{args.input_file}_fit.xtc', '-s', f'{args.input_file}.tpr', '-n', 'analysis/index.ndx', '-ox', 'analysis/all_Na_coords.xvg', '-select', 'group "all_Na"', '-x', '-y', '-z'])
        else:
            run_command(['gmx', 'trajectory', '-f', f'{args.input_file}_fit.xtc', '-s', f'{args.tpr_file}.tpr', '-n', 'analysis/index.ndx', '-ox', 'analysis/all_Na_coords.xvg', '-select', 'group "all_Na"', '-x', '-y', '-z'])
        
    # Extract the trajectory of the lipid O atoms
    if not os.path.exists("analysis/POPC_O_coords.xvg"):
        if args.tpr_file == "not_provided":
            run_command(['gmx', 'trajectory', '-f', f'{args.input_file}_fit.xtc', '-s', f'{args.input_file}.tpr', '-n', 'analysis/index.ndx', '-ox', 'analysis/POPC_O_coords.xvg', '-select', 'group "POPC_O"', '-x', '-y', '-z'])
        else:
            run_command(['gmx', 'trajectory', '-f', f'{args.input_file}_fit.xtc', '-s', f'{args.tpr_file}.tpr', '-n', 'analysis/index.ndx', '-ox', 'analysis/POPC_O_coords.xvg', '-select', 'group "POPC_O"', '-x', '-y', '-z'])
    
    
    pore_atoms = []
    Na_ions = []
    POPC_atoms = []
    
    # Load the trajectories extracted above
    with open('analysis/pore_O_coords.xvg', 'r') as f:
        for line in f:
            elements = line.strip().split()
            try:
                pore_atoms.append([float(x) for x in elements])
            except ValueError:
                continue
                
    with open('analysis/all_Na_coords.xvg', 'r') as f:
        for line in f:
            elements = line.strip().split()
            try:
                Na_ions.append([float(x) for x in elements])
            except ValueError:
                continue
                
    with open('analysis/POPC_O_coords.xvg', 'r') as f:
        for line in f:
            elements = line.strip().split()
            try:
                POPC_atoms.append([float(x) for x in elements])
            except ValueError:
                continue
    
    
    # Use the position of the reference pore O atoms to calculate the position of everything relative to the pore of the protein
    relative_pos_Na = []
    relative_pos_POPC_O = []
    relative_avg_z_POPC = []
    
    for O, Na, O_POPC in zip(pore_atoms, Na_ions, POPC_atoms):
        # The first index is the timestamp (divide by 1000 to ensure the units are in ns)
        new_row_Na = [O[0]/1000]
        
        # Calculate average position of the pore oxygen atoms
        avg_Ox = sum([O[1], O[4], O[7], O[10]]) / 4
        avg_Oy = sum([O[2], O[5], O[8], O[11]]) / 4
        avg_Oz = sum([O[3], O[6], O[9], O[12]]) / 4
        
        # Calculate the position of the Na+ ions relative to the average position of the pore oxygen atoms
        for i in range(1, len(Na), 3):
            new_row_Na.append(round((Na[i] - avg_Ox), 5))
            new_row_Na.append(round((Na[i+1] - avg_Oy), 5))
            new_row_Na.append(round((Na[i+2] - avg_Oz), 5))
        
        relative_pos_Na.append(new_row_Na)
        
        # The first index is the timestamp (divide by 1000 to ensure the units are in ns)
        new_row_POPC = [O[0]/1000]
        
        # Calculate the position of the lipid O atoms relative to the average position of the pore oxygen atoms
        for i in range(1, len(O_POPC), 3):
            new_row_POPC.append(round((O_POPC[i] - avg_Ox), 5))
            new_row_POPC.append(round((O_POPC[i+1] - avg_Oy), 5))
            new_row_POPC.append(round((O_POPC[i+2] - avg_Oz), 5))

        relative_pos_POPC_O.append(new_row_POPC)
        
        # Get the lipid O atom z-coordinates, split into upper and lower leaflets using KMeans
        # Then get the average z-coordinates for the upper and lower leaflets
        POPC_O_z = []
        for i in range(1, len(new_row_POPC), 3):
            POPC_O_z.append(new_row_POPC[i+2])
            
        data_reshaped = np.array(POPC_O_z).reshape(-1, 1)
        
        kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
        kmeans.fit(data_reshaped)
        
        centroids = kmeans.cluster_centers_.flatten()

        relative_avg_z_POPC.append([O[0]/1000, round(float(centroids.min()), 5), round(float(centroids.max()), 5)])
    
    # Write the relative position of the Na+ ions to a file
    with open('analysis/all_Na_coords_relative.xvg', 'w') as z_file:
        z_file.write('# Coordinates of Na+ ions relative to the average coordinate of 4 carbonyl oxygens of GLY644 in the selection filter\n')
        for row in relative_pos_Na:
            z_file.write("  ".join(str(i) for i in row) + '\n')
    
    # Write the relative position of the lipid O atoms to a file
    with open('analysis/POPC_O_coords_relative.xvg', 'w') as z_file:
        z_file.write('# Coordinates of O31 atoms in POPC molecules relative to the average coordinate of 4 carbonyl oxygens of GLY644 in the selection filter\n')
        for row in relative_pos_POPC_O:
            z_file.write("  ".join(str(i) for i in row) + '\n')
    
    # Write the relative average z-coordinates of the upper and lower leaflets to a file
    with open('analysis/POPC_O_coords_relative_avg.xvg', 'w') as z_file:
        z_file.write('# Average z coordinates of O31 atoms in POPC molecules relative to the average coordinate of 4 carbonyl oxygens of GLY644 in the selection filter\n')
        for row in relative_avg_z_POPC:
            z_file.write("  ".join(str(i) for i in row) + '\n')
    
    # Define a series of arrays to track the position of every Na+ ion
    
    # The last water bulk that the ion was present in : 0 = lower bulk, 1 = upper bulk
    last_bulk = [-1] * (len(relative_pos_Na[0]) - 1)
    
    # The current position of the ion :                 0 = lower bulk, 1 = upper bulk, 2 = pore cylinder, 3 = elsewhere
    current_pos = [-1] * (len(relative_pos_Na[0]) - 1)
    
    # The position of the ion in the previous frame :   0 = lower bulk, 1 = upper bulk, 2 = pore cylinder
    prev_pos = [-1] * (len(relative_pos_Na[0]) - 1)
    
    # List of the times at which a permeation event occurred
    times = []
    # List of notable ion movements to be printed to the console 
    ion_events = []
    
    init_ion_events = True
    
    # Loop through each Na+ ion one at a time, tracking it's location and identifying any permeation events
    for Na, O in zip(relative_pos_Na, relative_avg_z_POPC):
        for c in range(1, len(Na), 3):
            i = int((c-1)/3)
            
            # Calculate the radial distance from the centre of the pore
            r = np.sqrt(Na[c]**2 + Na[c+1]**2)
            
            # Initialise the list (only on the first iteration)
            if init_ion_events == True:
                ion_events.append([f"Ion {i}"])
            
            # Move the current position (i.e., the position calculated on the previous frame) to the previous position
            prev_pos[i] = current_pos[i]
            
            # Check if the ion is in the pore
            if r < 0.6 and abs(Na[c+2] + 1) < 0.6:
                if prev_pos[i] != 2:
                    # If the ion was not in the pore previously, record an event
                    ion_events[i].append(f"{prev_pos[i]}/{last_bulk[i]} --> pore at {Na[0]}")
                current_pos[i] = 2
            
            # Check if the ion is in the UPPER water bulk
            elif Na[c+2] > O[2]:
                current_pos[i] = 1
                
                if last_bulk[i] == 0 and prev_pos[i] == 2:
                    # If the ion was previously in the pore, and before that in the LOWER water bulk, a permeation event has occurred
                    ion_events[i].append(f"Transit at {Na[0]}")
                    times.append(Na[0])
                elif last_bulk[i] == 1 and prev_pos[i] == 2:
                    # If the ion was previously in the pore, and before that in the UPPER water bulk, it has entered the pore and returned to the same bulk
                    ion_events[i].append(f"Revert at {Na[0]}")
                    
                if last_bulk[i] == 0 and prev_pos[i] == 3:
                    # If somehow the ions has switched water bulk without travelling through the pore, record an event
                    ion_events[i].append(f"Transit WITHOUT entering pore at {Na[0]}")
                    
                last_bulk[i] = 1
                
            # Check if the ion is in the LOWER water bulk
            elif Na[c+2] < O[1]:
                current_pos[i] = 0
                
                if last_bulk[i] == 1 and prev_pos[i] == 2:
                    # If the ion was previously in the pore, and before that in the UPPER water bulk, a permeation event has occurred
                    ion_events[i].append(f"Transit at {Na[0]}")
                    times.append(Na[0])
                elif last_bulk[i] == 0 and prev_pos[i] == 2:
                    # If the ion was previously in the pore, and before that in the LOWER water bulk, it has entered the pore and returned to the same bulk
                    ion_events[i].append(f"Revert at {Na[0]}")
                    
                if last_bulk[i] == 1 and prev_pos[i] == 3:
                    # If somehow the ions has switched water bulk without travelling through the pore, record an event
                    ion_events[i].append(f"Transit WITHOUT entering pore at {Na[0]}")
                
                last_bulk[i] = 0
            
            # Otherwise the ion is somewhere else
            else:
                # This is expected as the ion traverses the pore as the pore cylinder does not comprise the entire pore
                if not prev_pos[i] == 2:
                    current_pos[i] = 3
        
        init_ion_events = False
    
    # Print the recorded events to the console
    for ion in ion_events:
        if len(ion) > 1:
            print(ion)
    
    # Write the list of times of permeation events to a file
    with open('analysis/ion_flux.csv', 'w') as flux_file:
        flux_file.write('Time\n')
        for i in times:
            flux_file.write(f"{i}\n")
    
    sys.exit(1)
