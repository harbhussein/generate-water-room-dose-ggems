#!/usr/bin/env python3
"""
Combine all water box dose MHD files (7 water boxes) into a single combined MHD file.
Patient dose is kept SEPARATE at its native 2mm resolution to preserve full CT detail.

Each water box is placed in its correct position in the combined volume.
The patient dose file is NOT resampled or modified - it stays at 128x128x128 @ 2mm.

Box positions and dimensions (updated for extended boxes + new boxes):
- Patient:    (0.0, -14.0, 0.0) cm, 128×128×128 voxels @ 2mm = 25.6×25.6×25.6 cm [KEPT SEPARATE]
- First box:  (56.45, -10.0, 0.0) cm, 88×200×70 voxels @ 1cm
- Second box: (-56.45, -10.0, 0.0) cm, 88×200×70 voxels @ 1cm
- Third box:  (0.0, -68.5, 0.0) cm, 25×83×26 voxels @ 1cm
- Fourth box: (0.0, -10.0, 67.5) cm, 200×200×65 voxels @ 1cm
- Fifth box:  (0.0, -10.0, -67.5) cm, 200×200×65 voxels @ 1cm
- Sixth box:  (0.0, -10.0, 23.9) cm, 25×200×22 voxels @ 1cm
- Seventh box:(0.0, -10.0, -23.9) cm, 25×200×22 voxels @ 1cm

Output files:
- combined_waterboxes_dose_<patient_id>.mhd - 7 water boxes combined at 1cm resolution
- patient_dose_dose.mhd - Patient dose at native 2mm resolution (unchanged)

Voxel sizes:
- Water boxes: 1 cm per voxel (combined together)
- Patient: 0.2 cm (2mm) per voxel (kept separate, matches CT resolution)
"""

# =============================================================================
# DATASET CONFIGURATION - CHANGE THIS TO PROCESS DIFFERENT DATASETS
# =============================================================================
DATASET = 'lungct_diagnosis'  # Change this to process different datasets

# Available datasets:
# - 'c4kc_kits' 
# - 'stageii_colorectal_ct'
# - 'colorectal_liver_metastases'
# - 'ct_lymph_nodes'
# - 'lungct_diagnosis'
# - 'mediastinal_lymph_node_seg'
# =============================================================================

import numpy as np
import struct
import os
import re

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def get_output_root():
    data_root = os.environ.get("GGEMS_DATA_ROOT")
    return os.environ.get("GGEMS_OUTPUT_DIR") or (
        os.path.join(data_root, "output_energy") if data_root else os.path.join(SCRIPT_DIR, "output_energy")
    )


OUTPUT_ROOT = get_output_root()

def read_mhd_file(mhd_path):
    """Read MHD file and return header info and data array."""
    # Read header
    header = {}
    raw_file = None
    
    with open(mhd_path, 'r') as f:
        for line in f:
            line = line.strip()
            if ' = ' in line:
                key, value = line.split(' = ', 1)
                header[key] = value
                if key == 'ElementDataFile':
                    raw_file = value
    
    # Get dimensions
    dims = [int(x) for x in header['DimSize'].split()]
    
    # Read raw data
    raw_path = os.path.join(os.path.dirname(mhd_path), raw_file)
    
    # Determine data type
    element_type = header.get('ElementType', 'MET_FLOAT')
    if element_type == 'MET_FLOAT':
        dtype = np.float32
    elif element_type == 'MET_DOUBLE':
        dtype = np.float64
    elif element_type == 'MET_INT':
        dtype = np.int32
    else:
        dtype = np.float32  # default
    
    # Read binary data
    with open(raw_path, 'rb') as f:
        data = np.fromfile(f, dtype=dtype)
    
    # Reshape to proper dimensions (note: MHD uses [z, y, x] order)
    data = data.reshape(dims[::-1])  # Reverse dims for numpy [z, y, x]
    
    return header, data, dims

def write_mhd_file(mhd_path, data, voxel_size=(0.5, 0.5, 0.5), origin=(0, 0, 0)):
    """Write MHD file with data array."""
    dims = data.shape[::-1]  # Convert from [z, y, x] to [x, y, z] for MHD
    
    # Create header
    header_lines = [
        "ObjectType = Image",
        "NDims = 3",
        f"BinaryData = True",
        f"BinaryDataByteOrderMSB = False",
        f"CompressedData = False",
        f"TransformMatrix = 1 0 0 0 1 0 0 0 1",
        f"Offset = {origin[0]} {origin[1]} {origin[2]}",
        f"CenterOfRotation = 0 0 0",
        f"AnatomicalOrientation = RAI",
        f"ElementSpacing = {voxel_size[0]} {voxel_size[1]} {voxel_size[2]}",
        f"DimSize = {dims[0]} {dims[1]} {dims[2]}",
        f"ElementType = MET_FLOAT",
        f"ElementDataFile = {os.path.basename(mhd_path).replace('.mhd', '.raw')}"
    ]
    
    # Write header
    with open(mhd_path, 'w') as f:
        for line in header_lines:
            f.write(line + '\n')
    
    # Write raw data
    raw_path = mhd_path.replace('.mhd', '.raw')
    data_float = data.astype(np.float32)
    with open(raw_path, 'wb') as f:
        data_float.tobytes('C')
        f.write(data_float.tobytes())

def cm_to_voxels(cm, voxel_size_cm=0.5):
    """Convert cm to voxel indices."""
    return int(cm / voxel_size_cm)

def combine_dose_files(patient_id, dataset=None, energy=None, patient_folder=None):
    """Combine all dose files (7 water boxes) into a single MHD file for a specific patient.
    Patient dose is kept separate at its native 2mm resolution to preserve detail."""
    if dataset is None:
        dataset = DATASET

    if patient_folder is None:
        patient_folder = f'patient_{patient_id}' if energy is None else f'patient_{patient_id}_energy{energy}'

    patient_label = f"Patient {patient_id}" if energy is None else f"Patient {patient_id} (energy {energy})"
    
    # Patient-specific input directory
    patient_dir = os.path.join(OUTPUT_ROOT, dataset, patient_folder)
    
    # Patient dose specification - KEPT SEPARATE at native 2mm resolution
    patient_info = {
        'file': f'{patient_dir}/patient_dose_dose.mhd', 
        'position': (0.0, -14.0, 0.0),  # From tech.py
        'dims': (128, 128, 128),  # 128x128x128 voxels at 2mm
        'size_cm': (25.6, 25.6, 25.6),  # 128 * 0.2cm = 25.6 cm
        'voxel_size': 0.2  # 2mm voxels - native CT resolution
    }
    
    # Water box specifications (position in cm, dimensions in voxels) - EXACT VALUES FROM TECH.PY
    # These will be combined at 1cm resolution
    boxes = {
        'first_box': {
            'file': f'{patient_dir}/first_box_dose_dose.mhd',
            'position': (56.45, -10.0, 0.0),  # From tech.py: water_phantom.set_position(56.45 + global_x, -10.0 + global_y, 0.0 + global_z, 'cm')
            'dims': (88, 200, 70),  # From tech.py: set_dimensions(88, 200, 70)
            'size_cm': (88.0, 200.0, 70.0),  # 88×200×70 voxels × 1.0cm = 88×200×70 cm
            'voxel_size': 1.0  # From tech.py: set_element_sizes(1, 1, 1, 'cm')
        },
        'second_box': {
            'file': f'{patient_dir}/second_box_dose_dose.mhd',
            'position': (-57, -10.0, 0.0),  # From tech.py: second_phantom.set_position(-56.45 + global_x, -10.0 + global_y, 0.0 + global_z, 'cm')
            'dims': (88, 200, 70),  # From tech.py: set_dimensions(88, 200, 70)
            'size_cm': (88.0, 200.0, 70.0),  # 88×200×70 voxels × 1.0cm = 88×200×70 cm
            'voxel_size': 1.0  # From tech.py: set_element_sizes(1, 1, 1, 'cm')
        },
        'third_box': {
            'file': f'{patient_dir}/third_box_dose_dose.mhd',
            'position': (0.0, -69, 0.0),  # From tech.py: third_phantom.set_position(0.0 + global_x, -68.5 + global_y, 0.0 + global_z, 'cm')
            'dims': (25, 83, 26),  # From tech.py: set_dimensions(25, 83, 26)
            'size_cm': (25.0, 83.0, 26.0),  # 25×83×26 voxels × 1.0cm = 25×83×26 cm
            'voxel_size': 1.0  # From tech.py: set_element_sizes(1, 1, 1, 'cm')
        },
        'fourth_box': {
            'file': f'{patient_dir}/fourth_box_dose_dose.mhd',
            'position': (0.0, -10.0, 68),  # From tech.py: fourth_phantom.set_position(0.0 + global_x, -10.0 + global_y, 67.5 + global_z, 'cm')
            'dims': (200, 200, 65),  # From tech.py: set_dimensions(200, 200, 65)
            'size_cm': (200.0, 200.0, 65.0),  # 200×200×65 voxels × 1.0cm = 200×200×65 cm
            'voxel_size': 1.0  # From tech.py: set_element_sizes(1, 1, 1, 'cm')
        },
        'fifth_box': {
            'file': f'{patient_dir}/fifth_box_dose_dose.mhd',
            'position': (0.0, -10.0, -67.5),  # From tech.py: fifth_phantom.set_position(0.0 + global_x, -10.0 + global_y, -67.5 + global_z, 'cm')
            'dims': (200, 200, 65),  # From tech.py: set_dimensions(200, 200, 65)
            'size_cm': (200.0, 200.0, 65.0),  # 200×200×65 voxels × 1.0cm = 200×200×65 cm
            'voxel_size': 1.0  # From tech.py: set_element_sizes(1, 1, 1, 'cm')
        },
        'sixth_box': {
            'file': f'{patient_dir}/sixth_box_dose_dose.mhd',
            'position': (0.0, -10.0, 24.5),  # From tech.py: sixth_phantom.set_position(0.0 + global_x, -10.0 + global_y, 23.9 + global_z, 'cm')
            'dims': (25, 200, 22),  # From tech.py: set_dimensions(25, 200, 22)
            'size_cm': (25.0, 200.0, 22.0),  # 25×200×22 voxels × 1.0cm = 25×200×22 cm
            'voxel_size': 1.0  # From tech.py: set_element_sizes(1, 1, 1, 'cm')
        },
        'seventh_box': {
            'file': f'{patient_dir}/seventh_box_dose_dose.mhd',
            'position': (0.0, -10.0, -23.9),  # From tech.py: seventh_phantom.set_position(0.0 + global_x, -10.0 + global_y, -23.9 + global_z, 'cm')
            'dims': (25, 200, 22),  # From tech.py: set_dimensions(25, 200, 22)
            'size_cm': (25.0, 200.0, 22.0),  # 25×200×22 voxels × 1.0cm = 25×200×22 cm
            'voxel_size': 1.0  # From tech.py: set_element_sizes(1, 1, 1, 'cm')
        }
    }
    
    # Use unified voxel size for the combined volume
    voxel_size = 1 # cm per voxel - Unified across all volumes
    
    # Calculate combined volume bounds
    min_x = min_y = min_z = float('inf')
    max_x = max_y = max_z = float('-inf')
    
    valid_files_found = 0
    
    for box_name, box_info in boxes.items():
        print(f"\nAnalyzing {box_name} for bounds calculation...")
        
        # Check if file exists
        if not os.path.exists(box_info['file']):
            print(f"  WARNING: File not found: {box_info['file']}, skipping bounds calculation")
            continue
            
        valid_files_found += 1
        pos = box_info['position']
        size = box_info['size_cm']
        
        print(f"  {box_name} position: {pos} cm")
        print(f"  {box_name} size: {size} cm")
        print(f"  {box_name} dimensions: {box_info['dims']} voxels")
        print(f"  {box_name} voxel size: {box_info['voxel_size']} cm")
        
        # Box bounds (center position ± half size)
        box_min_x = pos[0] - size[0]/2
        box_max_x = pos[0] + size[0]/2
        box_min_y = pos[1] - size[1]/2  
        box_max_y = pos[1] + size[1]/2
        box_min_z = pos[2] - size[2]/2
        box_max_z = pos[2] + size[2]/2
        
        print(f"  {box_name} bounds: X[{box_min_x:.1f}, {box_max_x:.1f}] Y[{box_min_y:.1f}, {box_max_y:.1f}] Z[{box_min_z:.1f}, {box_max_z:.1f}]")
        
        min_x = min(min_x, box_min_x)
        max_x = max(max_x, box_max_x) 
        min_y = min(min_y, box_min_y)
        max_y = max(max_y, box_max_y)
        min_z = min(min_z, box_min_z)
        max_z = max(max_z, box_max_z)
    
    # Check if we found any valid files
    if valid_files_found == 0:
        print(f"\n❌ No dose files found for {patient_label} in {dataset}")
        print(f"   Expected files should be in: {patient_dir}")
        print(f"   This usually means the simulation hasn't completed or failed.")
        raise FileNotFoundError(f"No dose files found for {patient_label}")
    
    print(f"\n✅ Found {valid_files_found} valid dose files out of {len(boxes)} expected")
    
    # Add padding
    padding = 0  # cm - No padding needed
    min_x -= padding
    max_x += padding
    min_y -= padding 
    max_y += padding
    min_z -= padding
    max_z += padding
    
    # Calculate combined volume dimensions
    combined_size_x = max_x - min_x
    combined_size_y = max_y - min_y
    combined_size_z = max_z - min_z
    
    combined_dims_x = int(combined_size_x / voxel_size)
    combined_dims_y = int(combined_size_y / voxel_size) 
    combined_dims_z = int(combined_size_z / voxel_size)
    
    print(f"\nCombined volume (7 water boxes + patient):")
    print(f"  Bounds: ({min_x:.1f}, {min_y:.1f}, {min_z:.1f}) to ({max_x:.1f}, {max_y:.1f}, {max_z:.1f}) cm")
    print(f"  Size: {combined_size_x:.1f} × {combined_size_y:.1f} × {combined_size_z:.1f} cm")
    print(f"  Voxels: {combined_dims_x} × {combined_dims_y} × {combined_dims_z}")
    print(f"  Total voxels: {combined_dims_x * combined_dims_y * combined_dims_z:,}")
    print(f"  Unified voxel size: {voxel_size} cm")
    
    # Initialize combined volume
    combined_volume = np.zeros((combined_dims_z, combined_dims_y, combined_dims_x), dtype=np.float32)
    
    # Process each box
    for box_name, box_info in boxes.items():
        print(f"\nProcessing {box_name}...")
        
        # Check if file exists
        if not os.path.exists(box_info['file']):
            print(f"  WARNING: File not found: {box_info['file']}")
            continue
            
        try:
            # Read dose file
            header, dose_data, dims = read_mhd_file(box_info['file'])
            print(f"  Loaded: {dose_data.shape} voxels")
            print(f"  Dose range: {dose_data.min():.12e} to {dose_data.max():.12e}")
            print(f"  Non-zero voxels: {np.count_nonzero(dose_data)}")
            print(f"  Mean dose: {dose_data.mean():.12e}")
            
            # Only process if there's actually dose data
            if dose_data.max() > 0:
                # Calculate position in combined volume
                pos = box_info['position']
                size = box_info['size_cm']
                
                # Box bounds relative to combined volume origin
                box_min_x = pos[0] - size[0]/2 - min_x
                box_min_y = pos[1] - size[1]/2 - min_y
                box_min_z = pos[2] - size[2]/2 - min_z
                
                # Convert to voxel indices using unified voxel size
                start_x = int(box_min_x / voxel_size)
                start_y = int(box_min_y / voxel_size)
                start_z = int(box_min_z / voxel_size)
                
                end_x = start_x + dose_data.shape[2]  # [z, y, x]
                end_y = start_y + dose_data.shape[1] 
                end_z = start_z + dose_data.shape[0]
                
                print(f"  Position in combined volume: [{start_x}:{end_x}, {start_y}:{end_y}, {start_z}:{end_z}]")
                
                # Check bounds
                if (start_x >= 0 and end_x <= combined_dims_x and 
                    start_y >= 0 and end_y <= combined_dims_y and
                    start_z >= 0 and end_z <= combined_dims_z):
                    
                    # Copy dose data to combined volume
                    combined_volume[start_z:end_z, start_y:end_y, start_x:end_x] += dose_data
                    print(f"  Successfully placed in combined volume")
                else:
                    print(f"  ERROR: Box extends outside combined volume bounds")
            else:
                print(f"  No dose data in this box (all zeros)")
                
        except Exception as e:
            print(f"  ERROR reading {box_name}: {e}")
    
    # Write combined water boxes file
    output_file = f'{patient_dir}/combined_dose_{patient_id}.mhd'
    origin = (min_x, min_y, min_z)
    
    print(f"\nWriting combined dose file for {patient_label}: {output_file}")
    print(f"Origin: {origin}")
    print(f"Combined dose range: {combined_volume.min():.12e} to {combined_volume.max():.12e}")
    print(f"Non-zero voxels in combined: {np.count_nonzero(combined_volume)}")
    print(f"Mean combined dose: {combined_volume.mean():.12e}")
    
    write_mhd_file(output_file, combined_volume, 
                   voxel_size=(voxel_size, voxel_size, voxel_size), 
                   origin=origin)
    
    # Report on patient dose (kept separate at native resolution)
    print(f"\n" + "="*60)
    print(f"📋 PATIENT DOSE (kept separate at native 2mm resolution):")
    print(f"="*60)
    if os.path.exists(patient_info['file']):
        try:
            header, patient_data, dims = read_mhd_file(patient_info['file'])
            print(f"  File: {patient_info['file']}")
            print(f"  Dimensions: {patient_data.shape} voxels")
            print(f"  Voxel size: {patient_info['voxel_size']} cm (2mm - native CT resolution)")
            print(f"  Physical size: {patient_info['size_cm']} cm")
            print(f"  Position: {patient_info['position']} cm")
            print(f"  Dose range: {patient_data.min():.12e} to {patient_data.max():.12e}")
            print(f"  Non-zero voxels: {np.count_nonzero(patient_data)}")
            print(f"  ✅ Patient dose preserved at full 2mm resolution (not resampled)")
        except Exception as e:
            print(f"  ⚠️ Could not read patient dose: {e}")
    else:
        print(f"  ⚠️ Patient dose file not found: {patient_info['file']}")
    
    print(f"\n" + "="*60)
    print(f"✅ Processing complete for {patient_label}!")
    print(f"="*60)
    print(f"📁 Combined water boxes (1cm voxels): {output_file}")
    print(f"📁 Patient dose (2mm voxels): {patient_info['file']}")
    print(f"📊 Water boxes included: first, second, third, fourth, fifth, sixth, seventh")
    print(f"💡 Patient dose kept separate to preserve native 2mm CT resolution")

def discover_patient_folders(dataset=None):
    """Automatically discover all patient folders in the specified dataset directory."""
    if dataset is None:
        dataset = DATASET
    
    output_dir = os.path.join(OUTPUT_ROOT, dataset)
    patient_folders = []
    
    print(f"🔍 Processing dataset: {dataset}")
    
    if not os.path.exists(output_dir):
        print(f"❌ Dataset directory not found: {output_dir}")
        print(f"Available datasets:")
        base_output = OUTPUT_ROOT
        if os.path.exists(base_output):
            for item in os.listdir(base_output):
                if os.path.isdir(os.path.join(base_output, item)):
                    print(f"  - {item}")
        return [], dataset
    
    # Look for directories matching pattern:
    # - patient_<id>
    # - patient_<id>_energy<energy>
    for item in os.listdir(output_dir):
        item_path = os.path.join(output_dir, item)
        if not os.path.isdir(item_path):
            continue

        match = re.match(r'^patient_(\d+)(?:_energy(\d+))?$', item)
        if not match:
            continue

        patient_id = int(match.group(1))
        energy = int(match.group(2)) if match.group(2) else None
        patient_folders.append({
            'folder': item,
            'patient_id': patient_id,
            'energy': energy,
        })
    
    # Sort entries by patient then energy
    patient_folders.sort(key=lambda x: (x['patient_id'], x['energy'] if x['energy'] is not None else -1))
    
    print(f"🔍 Discovered {len(patient_folders)} patient folders in dataset '{dataset}':")
    if patient_folders:
        sample = [entry['folder'] for entry in patient_folders[:10]]
        print(f"   Sample folders: {sample}{'...' if len(patient_folders) > 10 else ''}")
    
    return patient_folders, dataset

def process_all_patients(patient_list=None, dataset=None):
    """Process dose combination for all discovered patients or specified list."""
    if dataset is None:
        dataset = DATASET
    
    discovered_entries, dataset = discover_patient_folders(dataset)

    if patient_list is None:
        entries_to_process = discovered_entries
    else:
        entries_to_process = []
        for item in patient_list:
            if isinstance(item, dict):
                entries_to_process.append(item)
                continue

            try:
                patient_id = int(item)
            except (TypeError, ValueError):
                continue

            matches = [e for e in discovered_entries if e['patient_id'] == patient_id]
            if matches:
                entries_to_process.extend(matches)
            else:
                entries_to_process.append({
                    'folder': f'patient_{patient_id}',
                    'patient_id': patient_id,
                    'energy': None,
                })

        # De-duplicate by folder
        unique = {}
        for entry in entries_to_process:
            unique[entry['folder']] = entry
        entries_to_process = [unique[k] for k in sorted(unique.keys())]
    
    if not entries_to_process:
        print("❌ No patient folders found to process!")
        return
    
    print(f"🚀 Starting dose combination for {len(entries_to_process)} folders in dataset '{dataset}'...")
    successful_count = 0
    failed_count = 0
    
    for index, entry in enumerate(entries_to_process, 1):
        patient_id = entry['patient_id']
        energy = entry['energy']
        folder = entry['folder']
        label = f"Patient {patient_id}" if energy is None else f"Patient {patient_id} (energy {energy})"
        patient_dir = os.path.join(OUTPUT_ROOT, dataset, folder)
        
        # Double-check if patient directory exists
        if not os.path.exists(patient_dir):
            print(f"⏭️  Skipping {label}: Directory not found ({patient_dir})")
            failed_count += 1
            continue
            
        print(f"\n{'='*60}")
        print(f"📊 Processing {label} ({index}/{len(entries_to_process)})")
        print(f"{'='*60}")
        
        try:
            combine_dose_files(patient_id, dataset, energy=energy, patient_folder=folder)
            print(f"✅ {label} completed successfully!")
            successful_count += 1
        except FileNotFoundError as e:
            print(f"⏭️  Skipping {label}: {e}")
            failed_count += 1
            continue
        except Exception as e:
            print(f"❌ Error processing {label}: {e}")
            failed_count += 1
            continue
    
    print(f"\n🏁 Processing Summary for dataset '{dataset}':")
    print(f"   ✅ Successful: {successful_count} patients")
    print(f"   ❌ Failed: {failed_count} patients")
    print(f"   📊 Total processed: {len(entries_to_process)} folders")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) == 1:
        # No arguments - auto-discover and process all patients in configured dataset
        print(f"🔍 Auto-discovering patient folders in {DATASET} dataset (configured at top of script)...")
        process_all_patients()
    elif len(sys.argv) == 2:
        # Single argument: either patient ID or dataset name
        arg = sys.argv[1]
        try:
            patient_id = int(arg)
            # It's a patient ID (process all energies found for this patient)
            process_all_patients([patient_id])
        except ValueError:
            # It's a dataset name
            dataset = arg
            print(f"🔍 Auto-discovering patient folders in {dataset} dataset...")
            process_all_patients(dataset=dataset)
    elif len(sys.argv) == 3:
        # Two arguments: could be range or patient+dataset
        try:
            start_patient = int(sys.argv[1])
            end_patient = int(sys.argv[2])
            # It's a range
            patient_list = list(range(start_patient, end_patient + 1))
            process_all_patients(patient_list)
        except ValueError:
            # First arg is patient ID, second is dataset
            try:
                patient_id = int(sys.argv[1])
                dataset = sys.argv[2]
                process_all_patients([patient_id], dataset)
            except ValueError:
                print("❌ Error: Invalid arguments")
                sys.exit(1)
    elif len(sys.argv) == 4:
        # Three arguments: range + dataset
        try:
            start_patient = int(sys.argv[1])
            end_patient = int(sys.argv[2])
            dataset = sys.argv[3]
            patient_list = list(range(start_patient, end_patient + 1))
            process_all_patients(patient_list, dataset)
        except ValueError:
            print("❌ Error: Patient range must be numbers")
            sys.exit(1)
    else:
        print("Usage:")
        print(f"  python combine_doses200x2mm_energy.py                             # Process all patient-energy folders in {DATASET}")
        print("  python combine_doses200x2mm_energy.py <dataset>                   # Process all folders in specified dataset")
        print(f"  python combine_doses200x2mm_energy.py <patient_id>                # Process all energies for one patient in {DATASET}")
        print("  python combine_doses200x2mm_energy.py <patient_id> <dataset>      # Process all energies for one patient in dataset")
        print(f"  python combine_doses200x2mm_energy.py <start> <end>               # Process range (all energies) in {DATASET}")
        print("  python combine_doses200x2mm_energy.py <start> <end> <dataset>     # Process range (all energies) in dataset")
        print("")
        print(f"Currently configured dataset: {DATASET}")
        print("To change dataset, edit the DATASET variable at the top of this script.")
        print("")
        print("Available datasets:")
        base_output = OUTPUT_ROOT
        if os.path.exists(base_output):
            for item in os.listdir(base_output):
                if os.path.isdir(os.path.join(base_output, item)):
                    print(f"  - {item}")