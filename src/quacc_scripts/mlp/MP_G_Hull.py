import torch
# Fix PyTorch 2.6 compatibility with e3nn
torch.serialization.add_safe_globals([slice])

import matplotlib.pyplot as plt
from jobflow import job
from jobflow_remote import submit_flow, set_run_config
from ase.io import write
from ase.optimize import BFGS
from ase.calculators.emt import EMT
from matcalc import PhononCalc, RelaxCalc
import numpy as np
from contextlib import redirect_stdout
from ase.filters import FrechetCellFilter
from ase.optimize import BFGS, FIRE2

from ase.thermochemistry import IdealGasThermo
from ase.vibrations import Vibrations
from ase import units
from emmet.core.symmetry import PointGroupData
from pymatgen.io.ase import AseAtomsAdaptor

from matcalc._qha import QHACalc
from matcalc._phonon import PhononCalc

from ase.calculators.mixing import SumCalculator
from torch_dftd.torch_dftd3_calculator import TorchDFTD3Calculator
from pymatgen.entries.computed_entries import ComputedStructureEntry
from pymatgen.entries.compatibility import MaterialsProject2020Compatibility
from pymatgen.analysis.bond_valence import BVAnalyzer

from pymatgen.io.ase import AseAtomsAdaptor, MSONAtoms

#from dftd4.ase import DFTD4

import json
from monty.json import MontyEncoder

import logging
logging.basicConfig(level=logging.INFO)

import time
from pymatgen.core import Structure
import os

def obtain_energy_correction(calc_name, structure):
    correction = 0.0
    potcar_map = None
    # get unique elements in order they appear in structure
    elements = list(dict.fromkeys(str(s.specie.symbol) for s in structure))
    metals_3d = ["V", "Cr", "Mn", "Fe", "Co", "Ni", "W", "Mo"]
    #just for oxides and flourides

    hubbard_dict = {"Fe": 5.3, "Co": 3.32, "Cr": 3.7, "Mn": 3.9, "Mo": 4.38, "Ni": 6.2, "V": 3.25, "W": 6.2, "O": 0.0, "F": 0.0}
    
    if calc_name in ["MACE_MPA_0", "PET_OAM_XL", "GRACE_3L_OMAT_large_ft_AM", "NequIP_OAM_XL", "TECE_OAM_RRA_1.0"]:
        potcar_base_path = "/home/ROSENGROUP/software/vasp/ase_potcars/vasp_potcars.original/potpaw_PBE"
        # default MP potcar map (from MPRelaxSet.yaml)
        potcar_map = {
            "Ac": "Ac", "Ag": "Ag", "Al": "Al", "Ar": "Ar", "As": "As",
            "Au": "Au", "B": "B", "Ba": "Ba_sv", "Be": "Be_sv", "Bi": "Bi",
            "Br": "Br", "C": "C", "Ca": "Ca_sv", "Cd": "Cd", "Ce": "Ce",
            "Cl": "Cl", "Co": "Co", "Cr": "Cr_pv", "Cs": "Cs_sv", "Cu": "Cu_pv",
            "Dy": "Dy_3", "Er": "Er_3", "Eu": "Eu", "F": "F", "Fe": "Fe_pv",
            "Ga": "Ga_d", "Gd": "Gd", "Ge": "Ge_d", "H": "H", "He": "He",
            "Hf": "Hf_pv", "Hg": "Hg", "Ho": "Ho_3", "I": "I", "In": "In_d",
            "Ir": "Ir", "K": "K_sv", "Kr": "Kr", "La": "La", "Li": "Li_sv",
            "Lu": "Lu_3", "Mg": "Mg_pv", "Mn": "Mn_pv", "Mo": "Mo_pv",
            "N": "N", "Na": "Na_pv", "Nb": "Nb_pv", "Nd": "Nd_3", "Ne": "Ne",
            "Ni": "Ni_pv", "Np": "Np", "O": "O", "Os": "Os_pv", "P": "P",
            "Pa": "Pa", "Pb": "Pb_d", "Pd": "Pd", "Pm": "Pm_3", "Pr": "Pr_3",
            "Pt": "Pt", "Pu": "Pu", "Rb": "Rb_sv", "Re": "Re_pv", "Rh": "Rh_pv",
            "Ru": "Ru_pv", "S": "S", "Sb": "Sb", "Sc": "Sc_sv", "Se": "Se",
            "Si": "Si", "Sm": "Sm_3", "Sn": "Sn_d", "Sr": "Sr_sv", "Ta": "Ta_pv",
            "Tb": "Tb_3", "Tc": "Tc_pv", "Te": "Te", "Th": "Th", "Ti": "Ti_pv",
            "Tl": "Tl_d", "Tm": "Tm_3", "U": "U", "V": "V_pv", "W": "W_pv",
            "Xe": "Xe", "Y": "Y_sv", "Yb": "Yb_2", "Zn": "Zn", "Zr": "Zr_sv",
        }

    elif calc_name in ["UMA_OMAT", "GRACE_2L_SMAX_OMAT_large"]:
        potcar_base_path = "/home/ROSENGROUP/software/vasp/ase_potcars/vasp_potcars.54/potpaw_PBE"
        #defualt OMAT potcar map
        potcar_map = {
            "Ac": "Ac", "Ag": "Ag", "Al": "Al", "Ar": "Ar", "As": "As",
            "Au": "Au", "B": "B", "Ba": "Ba_sv", "Be": "Be_sv", "Bi": "Bi",
            "Br": "Br", "C": "C", "Ca": "Ca_sv", "Cd": "Cd", "Ce": "Ce",
            "Cl": "Cl", "Co": "Co", "Cr": "Cr_pv", "Cs": "Cs_sv", "Cu": "Cu_pv",
            "Dy": "Dy_3", "Er": "Er_3", "Eu": "Eu", "F": "F", "Fe": "Fe_pv",
            "Ga": "Ga_d", "Gd": "Gd", "Ge": "Ge_d", "H": "H", "He": "He",
            "Hf": "Hf_pv", "Hg": "Hg", "Ho": "Ho_3", "I": "I", "In": "In_d",
            "Ir": "Ir", "K": "K_sv", "Kr": "Kr", "La": "La", "Li": "Li_sv",
            "Lu": "Lu_3", "Mg": "Mg_pv", "Mn": "Mn_pv", "Mo": "Mo_pv",
            "N": "N", "Na": "Na_pv", "Nb": "Nb_pv", "Nd": "Nd_3", "Ne": "Ne",
            "Ni": "Ni_pv", "Np": "Np", "O": "O", "Os": "Os_pv", "P": "P",
            "Pa": "Pa", "Pb": "Pb_d", "Pd": "Pd", "Pm": "Pm_3", "Pr": "Pr_3",
            "Pt": "Pt", "Pu": "Pu", "Rb": "Rb_sv", "Re": "Re_pv", "Rh": "Rh_pv",
            "Ru": "Ru_pv", "S": "S", "Sb": "Sb", "Sc": "Sc_sv", "Se": "Se",
            "Si": "Si", "Sm": "Sm_3", "Sn": "Sn_d", "Sr": "Sr_sv", "Ta": "Ta_pv",
            "Tb": "Tb_3", "Tc": "Tc_pv", "Te": "Te", "Th": "Th", "Ti": "Ti_pv",
            "Tl": "Tl_d", "Tm": "Tm_3", "U": "U", "V": "V_pv", "W": "W_sv",
            "Xe": "Xe", "Y": "Y_sv", "Yb": "Yb_3", "Zn": "Zn", "Zr": "Zr_sv",
        }
        

    if potcar_map != None:
        labels = []
        for element in elements:
            subdir = potcar_map.get(element, element)
            potcar_path = os.path.join(potcar_base_path, subdir, "POTCAR")
        
            if not os.path.exists(potcar_path):
                raise FileNotFoundError(f"POTCAR not found for {element} at {potcar_path}")
        
            with open(potcar_path, "r") as f:
                title = f.readline().strip()
        
            labels.append(title)

    if calc_name in ["UMA_OMAT", "PET_OAM_XL", "MACE_MPA_0", "GRACE_3L_OMAT_large_ft_AM", "NequIP_OAM_XL", "TECE_OAM_RRA_1.0", "GRACE_2L_SMAX_OMAT_large"]:
        if  any(element in metals_3d for element in elements) and ("O" in elements or "F" in elements):
            hubbards = {element: hubbard_dict[element] for element in elements if element in hubbard_dict}
            processed_entry = ComputedStructureEntry(
                structure = structure,
                energy = 0.0,
                parameters = {'run_type': 'GGA+U', 'potcar_symbols': labels, 'hubbards': hubbards, 'is_hubbard': True}
            )
        else:
            processed_entry = ComputedStructureEntry( #this will automatically catch a lot of oxides already
                structure = structure,
                energy = 0.0,
                parameters = {'run_type': 'GGA', 'potcar_symbols': labels}
            )

        try:
            bva = BVAnalyzer()
            processed_entry.data["oxidation_states"] = {
                site.species.elements[0].name: bva.get_valences(structure)[i]
                for i, site in enumerate(structure)
            }
        except Exception:
            oxi_states = structure.composition.oxi_state_guesses()
            if oxi_states:
                processed_entry.data["oxidation_states"] = oxi_states[0]

        processed_entry.energy_adjustments = MaterialsProject2020Compatibility().get_adjustments(processed_entry)
        correction = processed_entry.correction #this is returned as a total energy in eV (NOT ev/atom)

    return correction

def choose_calc(calc_name, atoms, dispersion_correction, dtype, alpha=0.1):
    device = "cuda"
    
    if calc_name == "UMA_OMAT":
        from fairchem.core import pretrained_mlip, FAIRChemCalculator
        from fairchem.core.units.mlip_unit import load_predict_unit
        from fairchem.core.units.mlip_unit.predict import InferenceSettings
        
        checkpoint = "/home/bd8619/.cache/fairchem/models--facebook--UMA/snapshots/f611b917d9c68566bbbeccbb0aa0f7cad1696cb2/checkpoints/uma-s-1p2p1.pt"
        predictor = load_predict_unit(checkpoint, device=device, inference_settings=InferenceSettings(base_precision_dtype=dtype))
        calc = FAIRChemCalculator(predictor, task_name="omat")

    elif calc_name == "uma-ft-mofoff-pbe":
        from fairchem.core import FAIRChemCalculator
        from fairchem.core.units.mlip_unit import load_predict_unit
        from fairchem.core.units.mlip_unit.predict import InferenceSettings
        checkpoint = "/scratch/gpfs/ROSENGROUP/bd8619/Amorphous_MOFs/new_gen_project/checkpoints/uma-ft-mofoff-pbe/checkpoint.pt"
        predictor = load_predict_unit(checkpoint, device=device, inference_settings=InferenceSettings(base_precision_dtype=dtype))
        calc = FAIRChemCalculator(predictor, task_name="omat")    
    
    elif calc_name == "UMA_FASTPES_HSE06":
        from fairchem.core import pretrained_mlip, FAIRChemCalculator
        from fairchem.core.units.mlip_unit import load_predict_unit
        from fairchem.core.units.mlip_unit.predict import InferenceSettings

        checkpoint = "/home/bd8619/.cache/aryan/HSE06_UMA/inference_ckpt.pt"
        predictor = load_predict_unit(checkpoint, device=device, inference_settings=InferenceSettings(base_precision_dtype=dtype))
        calc = FAIRChemCalculator(predictor, task_name="omat")

    elif calc_name == "HSE06_Tunable_HF":
        from tunable_exchange_mlip.inference import AlphaMLIPCalculator, load_pretrained
        model, z_table, r_max = load_pretrained("/scratch/gpfs/ROSENGROUP/bd8619/mlip_models/MATPES_HSE06_Hananneh/pretrained", device="cuda")
        calc = AlphaMLIPCalculator(model, alpha=alpha, z_table=z_table, r_max=r_max)
        
    elif calc_name == "PET_OAM_XL":
        from upet.calculator import UPETCalculator
        calc = UPETCalculator(checkpoint_path="/scratch/gpfs/ROSENGROUP/bd8619/checkpoints/PET-OAM-XL/pet-oam-xl-v1.0.0.ckpt", dtype= dtype, device=device)

    elif calc_name == "PET_OMATPES_L":
        from upet.calculator import UPETCalculator
        calc = UPETCalculator(checkpoint_path="/scratch/gpfs/ROSENGROUP/bd8619/checkpoints/PET-OMATPES-L/pet-omatpes-l-v0.1.0.ckpt", dtype=dtype, device=device)

    elif calc_name == "MACE_MPA_0":
        from mace.calculators import MACECalculator
        calc = MACECalculator(model_paths=["/scratch/gpfs/ROSENGROUP/bd8619/mlip_models/MACE-MPA-0/mace-mpa-0-medium.model"], device=device, default_dtype=dtype)

    elif calc_name == "GRACE_2L_SMAX_OMAT_large":
        from tensorpotential.calculator import TPCalculator  #Default for TPCaclulator is Float64
        calc = TPCalculator("/home/bd8619/.cache/grace/GRACE-2L-SMAX-OMAT-large/", mode="uniform")
    
    elif calc_name == "GRACE_3L_OMAT_large_ft_AM":
        from tensorpotential.calculator import TPCalculator
        calc = TPCalculator("/home/bd8619/.cache/grace/GRACE-3L-OMAT-large-ft-AM/", mode="uniform") #check device

    elif calc_name == "NequIP_OAM_XL":
        from nequip.integrations.ase import NequIPCalculator #defualt should be float64
        calc = NequIPCalculator.from_compiled_model(compile_path="/scratch/gpfs/ROSENGROUP/bd8619/mlip_models/NequIP-OAM-XL/NequIP-OAM-XL.nequip.pt2", device="cuda")

    elif calc_name == "SevenNet_Omni_MATPES_R2SCAN":
        from sevenn.calculator import SevenNetCalculator
        calc = SevenNetCalculator(model='/home/bd8619/.conda/envs/nequip/lib/python3.11/site-packages/sevenn/pretrained_potentials/SevenNet_omni/checkpoint_sevennet_omni.pth', modal='matpes_r2scan', device=device)

    elif calc_name == "TECE_OAM_RRA_1.0":
        from tace.foundations import tace_foundations
        from tace.interface.ase import TACEAseCalc, add_dispersion
        calc = TACEAseCalc(model="/home/bd8619/.cache/tace/TECE-OAM-RRA-1.0.pt", dtype=dtype, device=device, fidelity_idx=0) #check fidelity_idx

    elif calc_name == "MACE_MATPES_r2SCAN_0":
        from mace.calculators import MACECalculator
        calc = MACECalculator(model_paths=["/scratch/gpfs/ROSENGROUP/bd8619/mlip_models/MACE-MATPES-r2SCAN-0/MACE-matpes-r2scan-omat-ft.model"], device=device, default_dtype=dtype)

    elif calc_name == "MACE_MH_1_MATPES_r2SCAN":  #the built in dispersion correction here is just the TorchDFTD3Calculator
        from mace.calculators import mace_mp
        calc = mace_mp(model="/scratch/gpfs/ROSENGROUP/bd8619/mlip_models/MACE-MH-1-MATPES-R2SCAN/mace-mh-1.model", default_dtype=dtype, device=device, head="matpes_r2scan")
        
    elif calc_name == "TensorNet_MatPES_r2SCAN":
        import matgl
        from matgl.ext.ase import PESCalculator
        import torch
        model = matgl.load_model("/home/bd8619/.cache/matgl/models--materialyze--TensorNet-PES-MatPES-r2SCAN-2025.2-m/snapshots/0e4ef6457eb41db1e8b957bed9337fd4fbac3d89/")
        
        if dtype == "float64":
            matgl.float_th = torch.float64
            model = model.double()
        elif dtype == "float32":
            matgl.float_th = torch.float32
            model = model.float()
            
        calc = PESCalculator(potential=model)

    return calc

@job
def QHA_material(atoms, calc_name, fmax, scale_factors, pressures, rattles, dispersion_correction, dtype, imaginary_freq_tol):

    start_time = time.perf_counter()
    calc = choose_calc(calc_name, atoms, dispersion_correction, dtype)

    structure = AseAtomsAdaptor.get_structure(atoms)
    energy_correction = obtain_energy_correction(calc_name, structure)
    
    result = QHACalc(
    calc,
    t_step=1.0,
    t_max=None,
    pressure=pressures,
    fmax=fmax,
    max_steps=100000,
    optimizer="FIRE",
    on_imaginary_modes="warn",
    imaginary_freq_tol=imaginary_freq_tol,
    fix_imaginary_attempts=rattles,
    scale_factors= scale_factors,    
    phonon_calc_kwargs={
        "min_length": 20.0,
        "atom_disp": 0.01,
        "write_total_dos": True ,
        "write_band_structure": True,
        "rattle_method": "phonon"
    },
    write_ha_phonon=True,
    store_ha_phonon=True,
    store_qha_raw=True,
    write_qha_raw="qha_raw.json",
    write_contcars=True,
    write_supercells=True,
    extra_T_P_analysis=True, 
    validity_t_cap=10000.0,
    validity_p_cap_gpa=100.0,
    volume_margin_fraction=None,   # None = minimum must be >= 1 computed volume away from each end
    ).calc(atoms)

    end_time = time.perf_counter()
    execution_time = end_time - start_time

    thermal_properties = []      # one array per pressure, columns below
    qha_valid = []
    for pressure, res in zip(pressures, result["qha_results"]):
        # The QHA object only covers the valid temperatures (None if no temperature is valid at this pressure).
        if res["qha"] is not None:
            plt = res["qha"].plot_qha()
            plt.savefig(f"QHA_P{pressure:g}GPa.png", dpi=200)
            plt.close("all")
        # columns: T (K), G (eV), alpha (1/K), C_P (J/K/mol), Gruneisen, B (GPa), V_eq (A^3), S (J/K/mol).
        # T is limited to the valid range of this pressure (None -> nan; none inside the valid range).
        thermal_properties.append(
            np.array(
                [res["temperatures"], res["gibbs_free_energies"], res["thermal_expansion_coefficients"],
                 res["heat_capacity_P"], res["gruneisen_parameters"], res["bulk_modulus_P"],
                 res["equilibrium_volumes"], res["entropies"]],
                dtype=float,
            ).T
        )
        qha_valid.append(bool(res["valid"]))


    scale_factors = result["scale_factors"] # the scale factors that were actually kept
    # Electronic energy depends on the volume, not on T: one row per kept scale factor.
    volume_data = np.column_stack((scale_factors, result["volumes"], result["electronic_energies"]))

    phonopy_settings = None
    frequency_modes = {}
    for i, ha_result in enumerate(result["ha"]):
        volume_index = i
        scale_factor = result["scale_factors"][i]
        phonopy_obj = ha_result["phonon"]
        mesh_dict   = phonopy_obj.get_mesh_dict()
        frequencies_all = mesh_dict["frequencies"]
        qpoints = mesh_dict['qpoints']

        imag_mask = frequencies_all < 0.0
        qidx, _   = np.where(imag_mask)
        frequency_modes[scale_factor] = {
            "scale_factor": scale_factor,
            "n_positive_modes":      int(np.count_nonzero(~imag_mask)),   # freq >= 0
            "n_imaginary_modes":     int(imag_mask.sum()),
            "imaginary_frequencies": frequencies_all[imag_mask],          # (n_imag,), all < 0 THz
            "imaginary_qpoints":     qpoints[qidx],                       # (n_imag, 3)
        }
        
        np.savetxt(f"all_frequencies_vol_{volume_index}_scale_{scale_factor:.3f}.txt", frequencies_all.flatten(),
        header=f"All frequencies from mesh (THz), volume {volume_index}, scale {scale_factor:.3f}")

    # Or save with q-point info
        with open(f"frequencies_by_qpoint_vol_{volume_index}_scale_{scale_factor:.3f}.txt", "w") as f:
            f.write(f"# Volume {volume_index}, scale {scale_factor:.3f}\n")
            f.write("# q-point_index  qx  qy  qz  frequencies(THz)\n")
            for q_indx, (qpt, freqs) in enumerate(zip(qpoints, frequencies_all)):
                f.write(f"{q_indx}  {qpt[0]:.6f}  {qpt[1]:.6f}  {qpt[2]:.6f}  ")
                f.write("  ".join(f"{freq:.6f}" for freq in freqs))
                f.write("\n")

        #Save phonopy mesh settings(not sure if right)
        if i == len(result["ha"]) // 2:  # save from middle (scale~1.0) volume
            phonopy_settings = {
            "supercell_matrix": phonopy_obj.supercell_matrix.tolist(),
            "mesh":             list(phonopy_obj.mesh_numbers),
            "primitive_matrix": phonopy_obj.primitive_matrix.tolist()
                                if hasattr(phonopy_obj.primitive_matrix, "tolist")
                                else str(phonopy_obj.primitive_matrix),
            "symprec":          phonopy_obj.symmetry.tolerance,
            "atom_disp":        0.01,   # from phonon_calc_kwargs
            "n_atoms_supercell": len(phonopy_obj.supercell),
            "n_atoms_primitive": len(phonopy_obj.primitive),
        }

    qha_raw = result["qha_raw"]
    # columns of thermal_properties: T (K), G (eV), alpha (1/K), C_P (J/K/mol), Gruneisen, B (GPa),
    # V_eq (A^3), S (J/K/mol); T is limited to the valid range of this pressure
    return {"pressures_gpa": pressures, "thermal_properties": thermal_properties, "volume_data": volume_data,  "energy_correction": energy_correction, "time": execution_time, "phonopy_settings": phonopy_settings, "supercell_matrices": qha_raw["supercell_matrices"], "frequency_modes": frequency_modes, "imaginary_modes": result["imaginary_modes"], "qha_validity": result["qha_validity"], "qha_valid": qha_valid, "Tstep": 1.0}

@job 
def HA_material(atoms, calc_name, fmax, rattles, dispersion_correction, dtype, imaginary_freq_tol):

    start_time = time.perf_counter()
    calc = choose_calc(calc_name, atoms, dispersion_correction, dtype)

    structure = AseAtomsAdaptor.get_structure(atoms)
    energy_correction = obtain_energy_correction(calc_name, structure)
    
    result = PhononCalc(
    calc,
    t_step=1.0,
    t_max=3000,
    fmax=fmax,
    max_steps=100000,
    optimizer="FIRE",
    on_imaginary_modes="warn",
    imaginary_freq_tol=imaginary_freq_tol,
    fix_imaginary_attempts=rattles,  
    min_length = 20.0,
    atom_disp = 0.01,
    write_total_dos = True ,
    write_band_structure = True,
    write_phonon=True,
    write_force_constants = True
    ).calc(atoms)

    end_time = time.perf_counter()
    execution_time = end_time - start_time

    final_structure = result["final_structure"]
    final_atoms = MSONAtoms(AseAtomsAdaptor.get_atoms(final_structure))
    electronic_energy = result["energy"]
    
    thermal_properties = result["thermal_properties"]
    temperatures = thermal_properties["temperatures"]
    entropy = thermal_properties["entropy"]
    free_energy = thermal_properties["free_energy"]
    heat_capacity = thermal_properties["heat_capacity"]
    
    data = np.column_stack((temperatures, entropy, free_energy, heat_capacity))

    phonon = result["phonon"]
    mesh_dict = phonon.get_mesh_dict()
    frequencies_all = mesh_dict["frequencies"]
    qpoints = mesh_dict["qpoints"]

    imag_mask = frequencies_all < 0.0
    qidx, _ = np.where(imag_mask)
    frequency_modes = {
        "n_positive_modes":      int(np.count_nonzero(~imag_mask)),   # freq >= 0
        "n_imaginary_modes":     int(imag_mask.sum()),
        "imaginary_frequencies": frequencies_all[imag_mask],           # (n_imag,), all < 0 THz
        "imaginary_qpoints":     qpoints[qidx],                        # (n_imag, 3)
    }

    np.savetxt("all_frequencies.txt", frequencies_all.flatten(),
               header="All frequencies from mesh (THz)")

    with open("frequencies_by_qpoint.txt", "w") as f:
        f.write("# q-point_index  qx  qy  qz  frequencies(THz)\n")
        for q_idx, (qpt, freqs) in enumerate(zip(qpoints, frequencies_all)):
            f.write(f"{q_idx}  {qpt[0]:.6f}  {qpt[1]:.6f}  {qpt[2]:.6f}  ")
            f.write("  ".join(f"{freq:.6f}" for freq in freqs))
            f.write("\n")

    phonopy_settings = {
        "supercell_matrix": phonon.supercell_matrix.tolist(),
        "mesh":             list(phonon.mesh_numbers),
        "primitive_matrix": phonon.primitive_matrix.tolist()
                            if hasattr(phonon.primitive_matrix, "tolist")
                            else str(phonon.primitive_matrix),
        "symprec":          phonon.symmetry.tolerance,
        "atom_disp":        0.01,
        "n_atoms_supercell": len(phonon.supercell),
        "n_atoms_primitive": len(phonon.primitive),
    }
    
    return {"thermal_properties": data, "output_atoms": final_atoms, "electronic_energy": electronic_energy, "energy_correction": energy_correction, "time": execution_time, "phonopy_settings": phonopy_settings, "frequency_modes": frequency_modes, "Tstep": 1.0}

@job
def relax_material(atoms, calc_name, fmax, dispersion_correction, dtype, max_steps=30000):
    start_time = time.perf_counter()
    write('POSCAR', atoms, format='vasp')

    calc = choose_calc(calc_name, atoms, dispersion_correction, dtype)
    atoms.calc = calc

    filtered_atoms = FrechetCellFilter(atoms)
    dyn = BFGS(filtered_atoms, trajectory='relaxation.traj', logfile='relax.log')
    converged = dyn.run(fmax=fmax, steps=max_steps)

    if not converged:
        raise RuntimeError(
            f"{calc_name}: relaxation did not reach fmax={fmax} eV/Å "
            f"within {max_steps} steps (final fmax="
            f"{np.sqrt((filtered_atoms.get_forces()**2).sum(axis=1).max()):.4f})"
        )

    structure = AseAtomsAdaptor.get_structure(atoms)
    energy_correction = obtain_energy_correction(calc_name, structure)

    energy = atoms.get_potential_energy()
        
    write('CONTCAR', atoms, format='vasp')
    atoms.info = {}

    end_time = time.perf_counter()
    execution_time = end_time - start_time
    
    return {"output_atoms": atoms, "energy": energy, "energy_correction": energy_correction, "time": execution_time}

@job
def static_material(atoms, calc_name, dispersion_correction, dtype, alpha=0.1):
    start_time = time.perf_counter()
    write('POSCAR', atoms, format='vasp')

    calc = choose_calc(calc_name, atoms, dispersion_correction, dtype, alpha=alpha)
    atoms.calc = calc

    structure = AseAtomsAdaptor.get_structure(atoms)
    energy_correction = obtain_energy_correction(calc_name, structure)

    energy = atoms.get_potential_energy()
        
    write('CONTCAR', atoms, format='vasp')
    atoms.info = {}

    end_time = time.perf_counter()
    execution_time = end_time - start_time
    
    return {"output_atoms": atoms, "energy": energy, "energy_correction": energy_correction, "time": execution_time}

@job
def relax_gas(atoms, fmax, calc_name, dispersion_correction=False, dtype="float64", max_steps=30000):

    calc = choose_calc(calc_name, atoms, dispersion_correction, dtype)
    atoms.calc = calc
    
    dyn = BFGS(atoms, trajectory='relaxation.traj', logfile='relax.log')
    converged = dyn.run(fmax=fmax, steps=max_steps)

    if not converged:
        raise RuntimeError(
            f"{calc_name}: relaxation did not reach fmax={fmax} eV/Å "
            f"within {max_steps} steps (final fmax="
            f"{np.sqrt((atoms.get_forces()**2).sum(axis=1).max()):.4f})"
        )
    
    write('structure.xyz', atoms)
    
    mlip_energy = atoms.get_potential_energy()
    
    with open("output_energy.txt", "w") as file:
        file.write(str(mlip_energy))
    
    return {"output_atoms": atoms, "mlip_energy": mlip_energy}

@job
def gas_vibrations(atoms, mlip_energy, spin_multiplicity, calc_name, dispersion_correction=False, dtype="float64"):
    
    calc = choose_calc(calc_name, atoms, dispersion_correction, dtype)
    atoms.calc = calc
    atoms.info['spin'] = spin_multiplicity
    
    vib = Vibrations(atoms)
    vib.run()
    vib_energies = vib.get_energies()

    real_energies = []
    imag_energies = []

    for energy in vib_energies:
        if np.iscomplex(energy) or energy < 0:
            # Imaginary frequency (unstable mode)
            imag_energies.append(float(np.abs(energy)))
        else:
            real_energies.append(float(energy))

    # Or save both in one file with labels
    with open("vib_energies_summary.txt", "w") as f:
        f.write("# Vibrational Energies Summary\n")
        f.write(f"# Total modes: {len(vib_energies)}\n")
        f.write(f"# Real modes: {len(real_energies)}\n")
        f.write(f"# Imaginary modes: {len(imag_energies)}\n\n")
        f.write("Real energies (eV):\n")
        for e in real_energies:
            f.write(f"{e:.6f}\n")
        f.write("\nImaginary energies (eV, absolute values):\n")  # now outside loop
        for e in imag_energies:
            f.write(f"{e:.6f}\n")
    
    #find the symmetry number
    mol = AseAtomsAdaptor().get_molecule(atoms, charge_spin_check=False)
    point_group_data = PointGroupData().from_molecule(mol)
    sigma = point_group_data.rotation_number or 1
    sym = sigma

    #find the geometry
    natoms = len(atoms)
    if natoms == 1:
        geometry = "monatomic"
    elif point_group_data.linear:
        geometry = "linear"
    else:
        geometry = "nonlinear"

    #find the spin quantum number
    spin = (atoms.info['spin'] - 1)/2 # need to change spin_multiplcity from atoms.info to a total spin
    atoms.pbc = False
    
    true_vib_energy = max(vib_energies, key=lambda e: e.real).real
    vib_energies_for_thermo = [true_vib_energy]
    if true_vib_energy <= 0:
        raise RuntimeError(
            f"{calc_name}/{gas}: expected largest vibrational mode to be real and "
            f"positive (a genuine bond stretch), got {true_vib_energy:.4f} eV — "
            f"structure may not be relaxed to a true minimum. Full modes: {vib_energies}"
        )
    
    igt = IdealGasThermo(vib_energies_for_thermo, geometry, potentialenergy=mlip_energy, atoms=atoms, symmetrynumber=sym, spin=spin)

    #find the corrections
    temperatures = np.arange(0, 1001, 1)  # 0 to 1000 K, step of 1 K
    G_free_energy = []
    enthalpy = []
    entropy = []

    pressure = 101325  # Pa (1bar), 0 atm would diverge to infinity for Gibbs

    kB = units.kB #boltzmann constant

    for T in temperatures:
        G = igt.get_gibbs_energy(T, pressure)
        H = igt.get_enthalpy(T)
        S = igt.get_entropy(T, pressure)

        G_free_energy.append(G)
        enthalpy.append(H)
        entropy.append(S)
    
    temperatures = np.array(temperatures)
    G_free_energy = np.array(G_free_energy)
    enthalpy = np.array(enthalpy)
    entropy = np.array(entropy)

    data = np.column_stack((temperatures, G_free_energy, enthalpy, entropy))

    header_full = "T (K)          Gibbs         Enthalpy         Entropy"
    np.savetxt("thermal_properties_full.txt", data,
           fmt="%12.3f %15.7f %15.7f %15.7f",
           header=header_full)

    
    return {"output_atoms": atoms, "real_vibration_energies": real_energies, "imag_vibration_energies": imag_energies ,"spin_multiplicity": spin_multiplicity, "spin_quantum_number": spin, "geometry": geometry, "thermal_properties": data}

