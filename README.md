# Generate Water Room Dose GGEMS

GGEMS simulation and post-processing tools for water-room radiation dose studies.

## Purpose

- Run a GGEMS tech simulation with multiple water-box phantoms around a patient.
- Dynamically generate a beam plate mask to match source/aperture changes.
- Combine dose, energy-deposition, and uncertainty outputs into room-level volumes.
- Include a local anode heel effect helper so the repository can run independently.

## Quick Start

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Set environment variables:

```bash
export GGEMS_DATA_ROOT=/path/to/folder/containing/data
export GGEMS_OUTPUT_DIR=/path/to/output
```

3. Run the main simulation:

```bash
python3 tech200x1cm_colorectal_liver_metastases.py --patient_id 1 --energy 100
```

4. Combine outputs after simulation:

```bash
python3 combine_doses200x2mm.py colorectal_liver_metastases
python3 combine_edep200x2mm.py colorectal_liver_metastases
python3 combine_uncertainty200x2mm.py colorectal_liver_metastases
```

## Notes

- Requires a local Python binding for GGEMS (C++ library) available as `ggems`.
- Also depends on `spekpy` for spectrum handling.
- Data files expected under `$GGEMS_DATA_ROOT/data/` (materials.txt, patient .mhd files, range_phantom_CT.txt, etc.)
- The bundled `anode_heel_effect_model.py` loads `data/scaler.pkl` and `data/gbr_model.pkl`.
- The `.gitignore` excludes `.mhd` and `.raw` files, so large patient or output volumes should be stored outside Git.

## Files

- `tech200x1cm_colorectal_liver_metastases.py`: main scenario script
- `combine_doses200x2mm*.py`: dose-combination utilities
- `combine_edep200x2mm*.py`: energy-deposition combination utilities
- `combine_uncertainty200x2mm*.py`: uncertainty-combination utilities
- `ggems*.sh`: optional SLURM wrappers
- `process.sh`: optional batch post-processing wrapper
- `data/materials.txt`, `data/range_phantom_CT.txt`, `data/HU2room.dat`: reference configuration files
- `data/scaler.pkl`, `data/gbr_model.pkl`: anode heel effect model files

## Repository

```bash
git clone https://github.com/husseinharb124-code/generate_water_room_dose_ggems.git
cd generate_water_room_dose_ggems
```

## License

This repository contains GGEMS-derived scripts. See `LICENSE`.
