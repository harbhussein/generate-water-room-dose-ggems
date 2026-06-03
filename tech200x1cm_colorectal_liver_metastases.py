# ************************************************************************
# * This file is part of GGEMS.                                          *
# *                                                                      *
# * GGEMS is free software: you can redistribute it and/or modify        *
# * it under the terms of the GNU General Public License as published by *
# * the Free Software Foundation, either version 3 of the License, or    *
# * (at your option) any later version.                                  *
# *                                                                      *
# * GGEMS is distributed in the hope that it will be useful,             *
# * but WITHOUT ANY WARRANTY; without even the implied warranty of       *
# * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the        *
# * GNU General Public License for more details.                         *
# *                                                                      *
# * You should have received a copy of the GNU General Public License    *
# * along with GGEMS.  If not, see <https://www.gnu.org/licenses/>.      *
# *                                                                      *
# ************************************************************************

"""
GGEMS Tech Medical Imaging Simulation with Dynamic Beam Plate Generation

This simulation includes:
- 5 water phantom boxes around a patient for comprehensive dose measurement
- Dynamic beam plate mask generation that automatically follows source changes
- X-ray source with configurable position, rotation, and aperture
- Dosimetry calculation for all phantom components

BEAM PLATE FEATURES:
- Automatically generates 3D binary mask representing beam geometry
- Dynamically adapts to any changes in source position, rotation, or aperture
- Outputs beam_plate_mask.mhd/.raw files for visualization and analysis
- Perfect geometric representation of cone beam path through simulation space

To modify source parameters, edit the SOURCE_* variables in STEP 9.
The beam plate mask will automatically update to match any changes.
"""

import argparse
import os
from pathlib import Path
from ggems import *
import spekpy as sp
from anode_heel_effect_model import get_phi_distribution 


# ------------------------------------------------------------------------------
# Read arguments
parser = argparse.ArgumentParser(
  prog='tech.py',
  description='''-->> 9 - new tech HARB with Dynamic Beam Plate Generation <<--''',
  epilog='''''',
  formatter_class=argparse.ArgumentDefaultsHelpFormatter)

parser.add_argument('-v', '--verbose', required=False, type=int, default=0, help='Set level of verbosity')
parser.add_argument('-e', '--nogl', required=False, action='store_false', help='Disable OpenGL')
parser.add_argument('-w', '--wdims', required=False, default=[800, 800], type=int, nargs=2, help='OpenGL window dimensions')
parser.add_argument('-m', '--msaa', required=False, type=int, default=8, help='MSAA factor (1x, 2x, 4x or 8x)')
parser.add_argument('-a', '--axis', required=False, action='store_true', help='Drawing axis in OpenGL window')
parser.add_argument('-p', '--nparticlesgl', required=False, type=int, default=256, help='Number of displayed primary particles on OpenGL window (max: 65536)')
parser.add_argument('-b', '--drawgeom', required=False, action='store_true', help='Draw geometry only on OpenGL window')
parser.add_argument('-c', '--wcolor', required=False, type=str, default='black', help='Background color of OpenGL window')
parser.add_argument('-d', '--device', required=False, type=str, default='0', help="OpenCL device running visualization")
parser.add_argument('-n', '--nparticles', required=False, type=int, default=1000000, help="Number of particles")
parser.add_argument('-s', '--seed', required=False, type=int, default=777, help="Seed of pseudo generator number")
parser.add_argument('--patient_id', required=False, type=int, default=50, help="Patient ID number from colorectal_liver_metastases dataset")
parser.add_argument('--energy', required=False, type=int, default=100, help="X-ray source energy in keV (50-120 in 5 keV steps)")
parser.add_argument('--global_x', required=False, type=float, default=0.0, help="Global X position offset for all volumes (cm)")
parser.add_argument('--global_y', required=False, type=float, default=0.0, help="Global Y position offset for all volumes (cm)")
parser.add_argument('--global_z', required=False, type=float, default=0.0, help="Global Z position offset for all volumes (cm)")
parser.add_argument('--rot_x', required=False, type=float, default=0.0, help="Global X rotation offset for all volumes (degrees)")
parser.add_argument('--rot_y', required=False, type=float, default=0.0, help="Global Y rotation offset for all volumes (degrees)")
parser.add_argument('--rot_z', required=False, type=float, default=0.0, help="Global Z rotation offset for all volumes (degrees)")

args = parser.parse_args()

# Getting arguments
verbosity_level = args.verbose
seed = args.seed
device = args.device
number_of_particles = args.nparticles
number_of_displayed_particles = args.nparticlesgl
is_axis = args.axis
msaa = args.msaa
window_color = args.wcolor
window_dims = args.wdims
is_draw_geom = args.drawgeom
is_gl = args.nogl
patient_id = args.patient_id
energy = args.energy

# Global position and rotation offsets
global_x = args.global_x
global_y = args.global_y
global_z = args.global_z
rot_x = args.rot_x
rot_y = args.rot_y
rot_z = args.rot_z

print(f"🌍 Global position offset: ({global_x}, {global_y}, {global_z}) cm")
print(f"🔄 Global rotation offset: ({rot_x}, {rot_y}, {rot_z}) degrees")

# ------------------------------------------------------------------------------
# STEP 0.5: Setup patient-specific output directory
script_dir = Path(__file__).resolve().parent
# Prefer GGEMS_DATA_ROOT for a single canonical data root. Fallback to
# GGEMS_EXAMPLE_ROOT (older convention) and finally to the script directory.
base_dir = Path(
  os.environ.get(
    "GGEMS_DATA_ROOT",
    os.environ.get("GGEMS_EXAMPLE_ROOT", str(script_dir)),
  )
)
data_dir = base_dir / "data"
# Allow overriding only the output location independently
output_dir = Path(os.environ.get("GGEMS_OUTPUT_DIR", str(base_dir / "output")))

base_output_path = output_dir / "colorectal_liver_metastases" / f"patient_{patient_id}"
print(f"📁 Patient-specific output directory: {base_output_path}")

# Create patient output directory if it doesn't exist
os.makedirs(base_output_path, exist_ok=True)
print(f"✓ Output directory created/verified: {base_output_path}")

# ------------------------------------------------------------------------------
# STEP 0: Level of verbosity during computation
GGEMSVerbosity(verbosity_level)

# ------------------------------------------------------------------------------
# STEP 1: Calling C++ singleton
opencl_manager = GGEMSOpenCLManager()
materials_database_manager = GGEMSMaterialsDatabaseManager()
processes_manager = GGEMSProcessesManager()
range_cuts_manager = GGEMSRangeCutsManager()
volume_creator_manager = GGEMSVolumeCreatorManager()

# ------------------------------------------------------------------------------
# STEP 2: Params for visualization
if is_gl:
  opengl_manager = GGEMSOpenGLManager()
  opengl_manager.set_window_dimensions(window_dims[0], window_dims[1])
  opengl_manager.set_msaa(msaa)
  opengl_manager.set_background_color(window_color)
  opengl_manager.set_draw_axis(is_axis)
  opengl_manager.set_world_size(3.0, 3.0, 3.0, 'm')
  opengl_manager.set_image_output(str(data_dir / "axis"))
  opengl_manager.set_displayed_particles(number_of_displayed_particles)
  opengl_manager.set_particle_color('gamma', 152, 251, 152)
  # opengl_manager.set_particle_color('gamma', color_name='red') # Using registered color
  opengl_manager.initialize()

# ------------------------------------------------------------------------------
# STEP 3: Choosing an OpenCL device
opencl_manager.set_device_to_activate(device)

# ------------------------------------------------------------------------------
# STEP 4: Setting GGEMS materials
materials_database_manager.set_materials(str(data_dir / "materials.txt"))

# ------------------------------------------------------------------------------
# STEP 5: World Tracking Setup (Optimized for Memory)
# Creating world for tracking particles throughout the simulation space
world = GGEMSWorld()
world.set_dimensions(50, 50, 50)  # Reduced: 50×50×50 = 125k voxels (was 1M)
world.set_element_sizes(4.0, 4.0, 4.0, 'cm')  # 4cm resolution = 2m×2m×2m total
world.set_output_basename(f'{base_output_path}/world_tracking')

# Enable only essential tracking (reduced memory usage)
world.energy_tracking(True)        # Track energy deposition in world
# world.energy_squared_tracking(True)  # Disabled to save memory
# world.momentum(True)               # Disabled to save memory  
world.photon_tracking(True)        # Disabled to save memory

# ------------------------------------------------------------------------------
# STEP 6: Simple Medical Setup - Patient on Table with X-ray Source

# ## ==================================================================
# ## Table positioned in the middle (using voxelized phantom)
# ## ==================================================================
# table_voxelized = GGEMSVoxelizedPhantom('table')
# table_voxelized.set_phantom('data/table_one_voxel.mhd', 'data/range_phantom_CT.txt')
# table_voxelized.set_rotation(0.0, 270.0, 90.0, 'deg')
# table_voxelized.set_position(0.0, 0.0, 0.0, 'cm')  # Position table in middle
# table_voxelized.set_visible(True)
# table_voxelized.set_material_color('Aluminium', color_name='gray')

## ==================================================================
## Patient - Load dynamically based on patient_id parameter
## ==================================================================
patient = GGEMSVoxelizedPhantom('patient')
# Validate patient_id range for colorectal_liver_metastases dataset
if patient_id < 1 or patient_id > 197:
    print(f"Error: Patient ID {patient_id} is out of range. Valid range is 1-197 for colorectal_liver_metastases dataset.")
    exit(1)

# Load patient based on patient_id parameter from colorectal_liver_metastases dataset
patient_file = str(data_dir / "colorectal_liver_metastases" / f"{patient_id}.mhd")
print(f"Loading patient {patient_id} from colorectal_liver_metastases dataset: {patient_file}")
patient.set_phantom(patient_file, str(data_dir / "range_phantom_CT.txt"))
patient.set_rotation(0.0, 0.0, 0.0, 'deg')
patient.set_position(0.0 + global_x, -14.0 + global_y, 0.0 + global_z, 'cm')  # Position patient on top of table
patient.set_visible(True)
patient.set_material_color('Water', color_name='blue')

# Optional: Add dosimetry to patient
# Note: CT is 128x128x128 voxels at 2mm spacing = 25.6cm physical size
# Using exactly matching 2mm (0.2cm) dosels for 1:1 correspondence with CT
dosimetry_patient = GGEMSDosimetryCalculator()
dosimetry_patient.attach_to_navigator('patient')
dosimetry_patient.set_output_basename(f'{base_output_path}/patient_dose')
dosimetry_patient.set_dosel_size(0.2, 0.2, 0.2, 'cm')  # Match CT voxel size (2mm)
dosimetry_patient.water_reference(False)
dosimetry_patient.minimum_density(0.1, 'g/cm3')
dosimetry_patient.uncertainty(True)
dosimetry_patient.edep(True)

## ==================================================================
## Water Box - Direct creation without air container
## ==================================================================
# Create a simple water box directly
volume_creator_manager.set_dimensions(88, 200, 70) # Extended Y from 250 to 290 (+20cm downward)
volume_creator_manager.set_element_sizes(1, 1, 1, 'cm')  # 0.5cm per voxel = 56×145×70 cm total
volume_creator_manager.set_output(str(data_dir / "first_box.mhd"))
volume_creator_manager.set_range_output(str(data_dir / "range_first_box.txt"))
volume_creator_manager.set_material('Water')  # Direct water material, no air background
volume_creator_manager.set_data_type('MET_INT')
volume_creator_manager.initialize()
volume_creator_manager.write()

# Load the water box as a voxelized phantom
water_phantom = GGEMSVoxelizedPhantom('first_box')
water_phantom.set_phantom(str(data_dir / "first_box.mhd"), str(data_dir / "range_first_box.txt"))
water_phantom.set_rotation(0.0 + rot_x, 0.0 + rot_y, 0.0 + rot_z, 'deg')
water_phantom.set_position(56.45 + global_x, -10.0 + global_y, 0.0 + global_z, 'cm')  # Position adjusted down by 10cm (was -20.0)
water_phantom.set_visible(True)
water_phantom.set_material_color('Water', color_name='cyan')

# Add dosimetry to water box  
dosimetry_water = GGEMSDosimetryCalculator()
dosimetry_water.attach_to_navigator('first_box')
dosimetry_water.set_output_basename(f'{base_output_path}/first_box_dose')
dosimetry_water.set_dosel_size(1, 1, 1, 'cm')  # 1cm dosels (same as 1cm voxel size)
dosimetry_water.water_reference(False)
dosimetry_water.minimum_density(0.1, 'g/cm3')
dosimetry_water.uncertainty(True)  # Disabled for memory
dosimetry_water.edep(True)

## ==================================================================
## Second Box - Direct creation without air container
## ==================================================================
# Create second box directly
volume_creator_manager.set_output(str(data_dir / "second_box.mhd"))
volume_creator_manager.set_range_output(str(data_dir / "range_second_box.txt"))
volume_creator_manager.set_dimensions(88, 200, 70)  # Extended Y from 250 to 290 (+20cm downward)
volume_creator_manager.set_element_sizes(1, 1, 1, 'cm')  # 0.5cm per voxel = 56×145×70 cm total
volume_creator_manager.set_material('Water')  # Direct water material, no air background
volume_creator_manager.set_data_type('MET_INT')
volume_creator_manager.initialize()
volume_creator_manager.write()

# Load the second box as a voxelized phantom
second_phantom = GGEMSVoxelizedPhantom('second_box')
second_phantom.set_phantom(str(data_dir / "second_box.mhd"), str(data_dir / "range_second_box.txt"))
second_phantom.set_rotation(0.0 + rot_x, 0.0 + rot_y, 0.0 + rot_z, 'deg')
second_phantom.set_position(-56.45 + global_x, -10.0 + global_y, 0.0 + global_z, 'cm')  # Position adjusted down by 10cm (was -20.0)
second_phantom.set_visible(True)
second_phantom.set_material_color('Water', color_name='cyan')

# Add dosimetry to second box
dosimetry_second = GGEMSDosimetryCalculator()
dosimetry_second.attach_to_navigator('second_box')
dosimetry_second.set_output_basename(f'{base_output_path}/second_box_dose')
dosimetry_second.set_dosel_size(1, 1, 1, 'cm')  # 1cm dosels (same as 1cm voxel size)
dosimetry_second.water_reference(False)
dosimetry_second.minimum_density(0.1, 'g/cm3')
dosimetry_second.uncertainty(True)  # Disabled for memory
dosimetry_second.edep(True)

## ==================================================================
## Third Box - Above patient (between the two side boxes)
## ==================================================================
# Create third box directly - positioned above patient
volume_creator_manager.set_output(str(data_dir / "third_box.mhd"))
volume_creator_manager.set_range_output(str(data_dir / "range_third_box.txt"))
volume_creator_manager.set_dimensions(25, 83, 26)  # Third box: 51×110×52 voxels (was 8×10×14)
volume_creator_manager.set_element_sizes(1, 1, 1, 'cm')  # 1cm per voxel = 29×55×70 cm total (same physical size)
volume_creator_manager.set_material('Water')  # Direct water material, no air background
volume_creator_manager.set_data_type('MET_INT')
volume_creator_manager.initialize()
volume_creator_manager.write()

# Load the third box as a voxelized phantom
third_phantom = GGEMSVoxelizedPhantom('third_box')
third_phantom.set_phantom(str(data_dir / "third_box.mhd"), str(data_dir / "range_third_box.txt"))
third_phantom.set_rotation(0.0 + rot_x, 0.0 + rot_y, 0.0 + rot_z, 'deg')
third_phantom.set_position(0.0 + global_x, -68.5 + global_y, 0.0 + global_z, 'cm')  # Above patient, between the two side boxes
third_phantom.set_visible(True)
third_phantom.set_material_color('Water', color_name='yellow')

# Add dosimetry to third box
dosimetry_third = GGEMSDosimetryCalculator()
dosimetry_third.attach_to_navigator('third_box')
dosimetry_third.set_output_basename(f'{base_output_path}/third_box_dose')
dosimetry_third.set_dosel_size(1, 1, 1, 'cm')  # 1cm dosels (same as 1cm voxel size)
dosimetry_third.water_reference(False)
dosimetry_third.minimum_density(0.1, 'g/cm3')
dosimetry_third.uncertainty(True)  # Disabled for memory
dosimetry_third.edep(True)

## ==================================================================
## Fourth Box - To the side of patient's head
## ==================================================================
# Create fourth box directly - positioned beside patient's head
volume_creator_manager.set_output(str(data_dir / "fourth_box.mhd"))
volume_creator_manager.set_range_output(str(data_dir / "range_fourth_box.txt"))
volume_creator_manager.set_dimensions(200, 200, 65) # Extended Y from 250 to 290 (+20cm downward)
volume_creator_manager.set_element_sizes(1, 1, 1, 'cm')  # 1cm per voxel = 140×145×50 cm total
volume_creator_manager.set_material('Water')  # Direct water material, no air background
volume_creator_manager.set_data_type('MET_INT')
volume_creator_manager.initialize()
volume_creator_manager.write()

# Load the fourth box as a voxelized phantom
fourth_phantom = GGEMSVoxelizedPhantom('fourth_box')
fourth_phantom.set_phantom(str(data_dir / "fourth_box.mhd"), str(data_dir / "range_fourth_box.txt"))
fourth_phantom.set_rotation(0.0 + rot_x, 0.0 + rot_y, 0.0 + rot_z, 'deg')
fourth_phantom.set_position(0.0 + global_x, -10.0 + global_y, 67.5 + global_z, 'cm')  # Position adjusted down by 10cm (was -20.0)
fourth_phantom.set_visible(True)
fourth_phantom.set_material_color('Water', color_name='yellow')

# Add dosimetry to fourth box
dosimetry_fourth = GGEMSDosimetryCalculator()
dosimetry_fourth.attach_to_navigator('fourth_box')
dosimetry_fourth.set_output_basename(f'{base_output_path}/fourth_box_dose')
dosimetry_fourth.set_dosel_size(1, 1, 1, 'cm')  # 1cm dosels (same as 1cm voxel size)
dosimetry_fourth.water_reference(False)
dosimetry_fourth.minimum_density(0.1, 'g/cm3')
dosimetry_fourth.uncertainty(True)  # Disabled for memory
dosimetry_fourth.edep(True)

## ==================================================================
## Fifth Box - Opposite to the fourth box
## ==================================================================
# Create fifth box directly - positioned opposite to fourth box
volume_creator_manager.set_output(str(data_dir / "fifth_box.mhd"))
volume_creator_manager.set_range_output(str(data_dir / "range_fifth_box.txt"))
volume_creator_manager.set_dimensions(200, 200, 65)  # Extended Y from 250 to 290 (+20cm downward)
volume_creator_manager.set_element_sizes(1, 1, 1, 'cm')  # 1cm per voxel = 140×145×50 cm total
volume_creator_manager.set_material('Water')  # Direct water material, no air background
volume_creator_manager.set_data_type('MET_INT')
volume_creator_manager.initialize()
volume_creator_manager.write()

# Load the fifth box as a voxelized phantom
fifth_phantom = GGEMSVoxelizedPhantom('fifth_box')
fifth_phantom.set_phantom(str(data_dir / "fifth_box.mhd"), str(data_dir / "range_fifth_box.txt"))
fifth_phantom.set_rotation(0.0 + rot_x, 0.0 + rot_y, 0.0 + rot_z, 'deg')
fifth_phantom.set_position(0.0 + global_x, -10.0 + global_y, -67.5 + global_z, 'cm') # Position adjusted down by 10cm (was -20.0)
fifth_phantom.set_visible(True)
fifth_phantom.set_material_color('Water', color_name='yellow')

# Add dosimetry to fifth box
dosimetry_fifth = GGEMSDosimetryCalculator()
dosimetry_fifth.attach_to_navigator('fifth_box')
dosimetry_fifth.set_output_basename(f'{base_output_path}/fifth_box_dose')
dosimetry_fifth.set_dosel_size(1, 1, 1, 'cm')  # 1cm dosels (same as 1cm voxel size)
dosimetry_fifth.water_reference(False)
dosimetry_fifth.minimum_density(0.1, 'g/cm3')
dosimetry_fifth.uncertainty(True)  # Disabled for memory
dosimetry_fifth.edep(True)

## ==================================================================
## Sixth Box - Between patient and fourth box (positive Z side)
## ==================================================================
# Create sixth box directly - positioned between patient and fourth box
volume_creator_manager.set_output(str(data_dir / "sixth_box.mhd"))
volume_creator_manager.set_range_output(str(data_dir / "range_sixth_box.txt"))
volume_creator_manager.set_dimensions(25, 200, 22)   # Extended Y from 250 to 290 (+20cm downward)
volume_creator_manager.set_element_sizes(1, 1, 1, 'cm')  # 1cm per voxel = 140×145×50 cm total
volume_creator_manager.set_material('Water')  # Direct water material, no air background
volume_creator_manager.set_data_type('MET_INT')
volume_creator_manager.initialize()
volume_creator_manager.write()

# Load the sixth box as a voxelized phantom
sixth_phantom = GGEMSVoxelizedPhantom('sixth_box')
sixth_phantom.set_phantom(str(data_dir / "sixth_box.mhd"), str(data_dir / "range_sixth_box.txt"))
sixth_phantom.set_rotation(0.0 + rot_x, 0.0 + rot_y, 0.0 + rot_z, 'deg')
sixth_phantom.set_position(0.0 + global_x, -10.0 + global_y, 23.9 + global_z, 'cm')  # Halfway between patient (Z=0) and fourth box (Z=60)
sixth_phantom.set_visible(True)
sixth_phantom.set_material_color('Water', color_name='white')

# Add dosimetry to sixth box
dosimetry_sixth = GGEMSDosimetryCalculator()
dosimetry_sixth.attach_to_navigator('sixth_box')
dosimetry_sixth.set_output_basename(f'{base_output_path}/sixth_box_dose')
dosimetry_sixth.set_dosel_size(1, 1, 1, 'cm')  # 1cm dosels (same as 1cm voxel size)
dosimetry_sixth.water_reference(False)
dosimetry_sixth.minimum_density(0.1, 'g/cm3')
dosimetry_sixth.uncertainty(True)  # Disabled for memory
dosimetry_sixth.edep(True)

## ==================================================================
## Seventh Box - Between patient and fifth box (negative Z side)
## ==================================================================
# Create seventh box directly - positioned between patient and fifth box
volume_creator_manager.set_output(str(data_dir / "seventh_box.mhd"))
volume_creator_manager.set_range_output(str(data_dir / "range_seventh_box.txt"))
volume_creator_manager.set_dimensions(25, 200, 22)   # Extended Y from 250 to 290 (+20cm downward)
volume_creator_manager.set_element_sizes(1, 1, 1, 'cm')  # 1cm per voxel = 140×145×50 cm total
volume_creator_manager.set_material('Water')  # Direct water material, no air background
volume_creator_manager.set_data_type('MET_INT')
volume_creator_manager.initialize()
volume_creator_manager.write()

# Load the seventh box as a voxelized phantom
seventh_phantom = GGEMSVoxelizedPhantom('seventh_box')
seventh_phantom.set_phantom(str(data_dir / "seventh_box.mhd"), str(data_dir / "range_seventh_box.txt"))
seventh_phantom.set_rotation(0.0 + rot_x, 0.0 + rot_y, 0.0 + rot_z, 'deg')
seventh_phantom.set_position(0.0 + global_x, -10.0 + global_y, -23.9 + global_z, 'cm')  # Halfway between patient (Z=0) and fifth box (Z=-60)
seventh_phantom.set_visible(True)
seventh_phantom.set_material_color('Water', color_name='white')

# Add dosimetry to seventh box
dosimetry_seventh = GGEMSDosimetryCalculator()
dosimetry_seventh.attach_to_navigator('seventh_box')
dosimetry_seventh.set_output_basename(f'{base_output_path}/seventh_box_dose')
dosimetry_seventh.set_dosel_size(1, 1, 1, 'cm')  # 1cm dosels (same as 1cm voxel size)
dosimetry_seventh.water_reference(False)
dosimetry_seventh.minimum_density(0.1, 'g/cm3')
dosimetry_seventh.uncertainty(True)  # Disabled for memory
dosimetry_seventh.edep(True)

# ------------------------------------------------------------------------------
# STEP 7: Physics
processes_manager.add_process('Compton', 'gamma', 'all')
processes_manager.add_process('Photoelectric', 'gamma', 'all')
processes_manager.add_process('Rayleigh', 'gamma', 'all')

# Optional options, the following are by default
processes_manager.set_cross_section_table_number_of_bins(220)
processes_manager.set_cross_section_table_energy_min(1.0, 'keV')
processes_manager.set_cross_section_table_energy_max(1.0, 'MeV')

# ------------------------------------------------------------------------------
# STEP 8: Cuts, by default but are 1 um
range_cuts_manager.set_cut('gamma', 0.1, 'mm', 'all')

# ------------------------------------------------------------------------------
# STEP 9: X-ray Source Configuration
# Define source parameters in one place for consistency
SOURCE_POSITION_X = 0.0   # cm
SOURCE_POSITION_Y = 0.0   # cm  
SOURCE_POSITION_Z = 20 #50.0  # cm
SOURCE_ROTATION_X = rot_x # degrees (rotation - from command line argument)
SOURCE_ROTATION_Y = 0.0   # degrees
SOURCE_ROTATION_Z = rot_z # degrees (tilting - from command line argument)
BEAM_APERTURE = 17.4 #7         # degrees (half-angle)
SOURCE_ENERGY = energy    # keV (from command line argument, default 100)

point_source = GGEMSXRaySource('point_source')
point_source.set_source_particle_type('gamma')
point_source.set_number_of_particles(number_of_particles)
point_source.set_position(SOURCE_POSITION_X, SOURCE_POSITION_Y, SOURCE_POSITION_Z, 'cm')
point_source.set_rotation(270 + SOURCE_ROTATION_X, SOURCE_ROTATION_Y, SOURCE_ROTATION_Z, 'deg')
point_source.set_direction_type('isotropic')
point_source.set_beam_aperture(BEAM_APERTURE, 'deg')
point_source.set_focal_spot_size(0.0, 0.0, 0.0, 'mm')
point_source.set_monoenergy(SOURCE_ENERGY, 'keV')

# ------------------------------------------------------------------------------
# STEP 9: Generate Beam Plate Mask (7-degree cone beam geometry)
# ------------------------------------------------------------------------------
import numpy as np
import struct

def create_beam_plate_mask(source_position, source_rotation, beam_aperture_deg):
    """
    Create a 3D mask representing the cone beam geometry.
    The mask will be 1 where the beam passes through and 0 elsewhere.
    
    Args:
        source_position: [x, y, z] position in cm
        source_rotation: [rx, ry, rz] rotation in degrees  
        beam_aperture_deg: half-angle of beam cone in degrees
    """
    #print(f"🔥 Creating beam plate mask for {beam_aperture_deg}° cone beam...")
    
    # Beam parameters from actual source configuration
    source_pos = np.array(source_position)
    source_rot = np.array(source_rotation)
    
    # Define mask volume dimensions and origin based on actual geometry
    # The mask should encompass all geometry and be properly positioned relative to source
    # Source is at (0, 0, 50)
    # Geometry spans approximately:
    # X: -100 to +100 cm (centered at 0)
    # Y: -110 to +90 cm (to include all phantoms from -68.5 down to -110, and source effects)
    # Z: -100 to +100 cm (centered at 0, source is at +50, so beam extends down)
    
    mask_dims = [200, 200, 200]  # [z, y, x] voxels - 200cm cube (consistent with other volumes)
    voxel_size = [1.0, 1.0, 1.0]  # cm per voxel
    
    # Mask origin: place the mask to encompass the source and all geometry
    # Source at (0, 0, 50), so mask should be centered around this:
    # X: -100 to +100 (centered at 0) → origin_x = -100
    # Y: -110 to +90 (source at 0, geometry below at -10) → origin_y = -110  
    # Z: -100 to +100 (source at +50, well within) → origin_z = -100
    mask_origin = [-100.0, -100.0, -100.0]  # cm
    
    # Create coordinate grids
    z_coords = np.arange(mask_dims[0]) * voxel_size[2] + mask_origin[2]
    y_coords = np.arange(mask_dims[1]) * voxel_size[1] + mask_origin[1]
    x_coords = np.arange(mask_dims[2]) * voxel_size[0] + mask_origin[0]
    
    # Create 3D coordinate meshgrids
    Z, Y, X = np.meshgrid(z_coords, y_coords, x_coords, indexing='ij')
    
    # Calculate beam direction based on source rotation
    # Start with default beam direction along +Y axis (GGEMS convention)
    # After 270° X rotation, this will point downward (-Z direction)
    default_beam_dir = np.array([0.0, 1.0, 0.0])
    
    # Apply rotations in order (X, then Y, then Z)
    # Convert degrees to radians
    rx, ry, rz = np.radians(source_rot)
    
    # Rotation matrices
    Rx = np.array([[1, 0, 0],
                   [0, np.cos(rx), -np.sin(rx)],
                   [0, np.sin(rx), np.cos(rx)]])
    
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)],
                   [0, 1, 0],
                   [-np.sin(ry), 0, np.cos(ry)]])
    
    Rz = np.array([[np.cos(rz), -np.sin(rz), 0],
                   [np.sin(rz), np.cos(rz), 0],
                   [0, 0, 1]])
    
    # Combined rotation matrix (applied in order: Z, then Y, then X)
    # This order allows Z rotation to have effect before X rotation points beam down
    R_combined = Rx @ Ry @ Rz
    
    # Apply rotation to default beam direction
    beam_direction = R_combined @ default_beam_dir
    
    #print(f"  Computed beam direction: [{beam_direction[0]:.3f}, {beam_direction[1]:.3f}, {beam_direction[2]:.3f}]")
    
    # Calculate vectors from source to each voxel
    dx = X - source_pos[0]
    dy = Y - source_pos[1]
    dz = Z - source_pos[2]
    
    # Calculate distance from source
    distances = np.sqrt(dx**2 + dy**2 + dz**2)
    
    # Avoid division by zero by adding small epsilon where distance is zero
    epsilon = 1e-10
    distances = np.where(distances < epsilon, epsilon, distances)
    
    # Normalize direction vectors
    dir_x = dx / distances
    dir_y = dy / distances
    dir_z = dz / distances
    
    # Calculate angle between beam direction and each voxel direction
    # Using dot product: cos(angle) = beam_direction · voxel_direction
    cos_angles = (beam_direction[0] * dir_x + 
                  beam_direction[1] * dir_y + 
                  beam_direction[2] * dir_z)
    
    # Convert to angles in degrees
    angles = np.arccos(np.clip(cos_angles, -1.0, 1.0)) * 180.0 / np.pi
    
    # Create mask: 1 where angle <= beam_aperture_deg, 0 elsewhere
    beam_mask = (angles <= beam_aperture_deg).astype(np.uint8)
    
    # Only include voxels in the forward direction of the beam
    # Check if voxel direction has positive dot product with beam direction
    forward_direction = cos_angles > 0  # Positive dot product = same general direction
    beam_mask = beam_mask & forward_direction
    
    # print(f"  Mask dimensions: {mask_dims[2]}×{mask_dims[1]}×{mask_dims[0]} voxels")
    # print(f"  Voxel size: {voxel_size[0]}×{voxel_size[1]}×{voxel_size[2]} cm")
    # print(f"  Physical size: {mask_dims[2]*voxel_size[0]}×{mask_dims[1]*voxel_size[1]}×{mask_dims[0]*voxel_size[2]} cm")
    # print(f"  Beam aperture: {beam_aperture_deg}° half-angle ({2*beam_aperture_deg}° full cone)")
    # print(f"  Source position: {source_pos} cm")
    # print(f"  Source rotation: {source_rot} degrees")
    # print(f"  Voxels in beam: {np.sum(beam_mask):,} / {beam_mask.size:,}")
    # print(f"  Beam coverage: {100.0 * np.sum(beam_mask) / beam_mask.size:.2f}%")
    
    return beam_mask, mask_dims, voxel_size, mask_origin

def write_mhd_mask(filename, mask_data, dims, spacing, origin):
    """
    Write mask data in MHD format.
    """
    # Create header file
    header_lines = [
        "ObjectType = Image",
        "NDims = 3", 
        "BinaryData = True",
        "BinaryDataByteOrderMSB = False",
        "CompressedData = False",
        "TransformMatrix = 1 0 0 0 1 0 0 0 1",
        f"Offset = {origin[0]} {origin[1]} {origin[2]}",
        "CenterOfRotation = 0 0 0",
        "AnatomicalOrientation = RAI",
        f"ElementSpacing = {spacing[0]} {spacing[1]} {spacing[2]}",
        f"DimSize = {dims[2]} {dims[1]} {dims[0]}",  # MHD uses x,y,z order
        "ElementType = MET_UCHAR",
        f"ElementDataFile = {os.path.basename(filename).replace('.mhd', '.raw')}"
    ]
    
    # Write header
    with open(filename, 'w') as f:
        for line in header_lines:
            f.write(line + '\n')
    
    # Write binary data
    raw_filename = filename.replace('.mhd', '.raw')
    with open(raw_filename, 'wb') as f:
        f.write(mask_data.tobytes())

# Generate the beam plate mask using centralized source parameters
# IMPORTANT: Must include the 270° base rotation to match actual X-ray source direction
source_position = [SOURCE_POSITION_X, SOURCE_POSITION_Y, SOURCE_POSITION_Z]
source_rotation = [270 + SOURCE_ROTATION_X, SOURCE_ROTATION_Y, SOURCE_ROTATION_Z]  # Match actual source rotation

beam_mask, mask_dims, voxel_size, mask_origin = create_beam_plate_mask(source_position, source_rotation, BEAM_APERTURE)

# Save beam plate mask
beam_mask_filename = f'{base_output_path}/beam_plate_mask.mhd'
write_mhd_mask(beam_mask_filename, beam_mask, mask_dims, voxel_size, mask_origin)
print(f"✅ Beam plate mask saved: {beam_mask_filename}")

# ------------------------------------------------------------------------------
# STEP 10: GGEMS simulation
ggems = GGEMS()
ggems.opencl_verbose(True)
ggems.material_database_verbose(False)
ggems.navigator_verbose(False)
ggems.source_verbose(True)
ggems.memory_verbose(True)
ggems.process_verbose(True)
ggems.range_cuts_verbose(True)
ggems.random_verbose(True)
ggems.profiling_verbose(True)
ggems.tracking_verbose(False, 0)

# Initializing the GGEMS simulation
ggems.initialize(seed)

if is_draw_geom and is_gl: # Draw only geometry and do not run GGEMS
  opengl_manager.display()
else: # Running GGEMS and draw particles
  ggems.run()

# ------------------------------------------------------------------------------
# STEP 11: Exit safely
clean_safely()
exit()
