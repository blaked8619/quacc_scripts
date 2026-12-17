import glob
import gzip
import os
import shutil
import time

import numpy as np
import torch
import torch.serialization

torch.serialization.add_safe_globals([slice])

from ase.constraints import FixCom
from ase.filters import FrechetCellFilter
from ase.io import Trajectory, read, write
from ase.md.langevin import Langevin
from ase.md.nose_hoover_chain import MTKNPT
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase.optimize import BFGS
from ase.units import fs, kB
from fairchem.core import FAIRChemCalculator
from fairchem.core.units.mlip_unit import load_predict_unit
from jobflow import job
from pymatgen.io.ase import AseAtomsAdaptor
from matcalc import QHACalc
from fairchem.core.units.mlip_unit.predict import InferenceSettings

adaptor = AseAtomsAdaptor()
GPa_to_eV_A3 = 0.0062415

def _gzip_outputs(patterns=("*.traj", "*.log", "*.npy")):
  """gzip this job's output files (trajectories, logs, momenta) in the run directory on the cluster.
  jobflow-remote's own files (jfremote_*.json, queue.*) are left alone, it still needs them."""
  for pattern in patterns:
    for f in glob.glob(pattern):
      with open(f, "rb") as src, gzip.open(f + ".gz", "wb") as dst:
        shutil.copyfileobj(src, dst)
      os.remove(f)


@job
def nvt_sim(structure, checkpoint_path, seed):
  atoms = adaptor.get_atoms(structure) * (2,2,2)

  device = "cuda" if torch.cuda.is_available() else "cpu"
  predictor = load_predict_unit(checkpoint_path+"/checkpoint.pt", device=device)
  calc = FAIRChemCalculator(predictor, task_name="omat")
  atoms.calc = calc

  # ── Convergence parameters ────────────────────────────────────────────────────
  TARGET_TEMP    = 300.0   # K
  TEMP_TOL       = 2.0     # K — |avg T - target| must be below this
  STD_SLACK      = 1.25    # std limit = STD_SLACK x expected NVT fluctuation
  WINDOW         = 50      # temperature SAMPLES averaged (x CHECK_INTERVAL = 500 steps)
  CHECK_INTERVAL = 10      # MD steps between samples
  MAX_STEPS      = 10000

  c = FixCom()
  atoms.set_constraint(c)

  # NVT temperature fluctuations scale as T * sqrt(2 / N_dof); the std can't go below this
  n_dof   = atoms.get_number_of_degrees_of_freedom()
  STD_TOL = STD_SLACK * TARGET_TEMP * np.sqrt(2.0 / n_dof)

  rng = np.random.default_rng(seed)
  MaxwellBoltzmannDistribution(atoms, temperature_K=TARGET_TEMP, rng=rng)
  Stationary(atoms)

  dyn = Langevin(
    atoms=atoms,
    timestep=1.0*fs,
    temperature_K=TARGET_TEMP,
    friction=1e-2,
    logfile="nvt_log.log",
    rng=rng,
  )
  traj = Trajectory("md.traj", "w", atoms)
  dyn.attach(traj.write, interval=50)

  temp_history = []
  converged = False
  start = time.time()

  # run in chunks and check between them; real errors (e.g. CUDA OOM) now fail the job
  with open("convergence.log", "w", buffering=1) as conv_log:
    conv_log.write(f"seed = {seed}, STD_TOL = {STD_TOL:.1f} K\n")
    while dyn.get_number_of_steps() < MAX_STEPS:
      dyn.run(CHECK_INTERVAL)
      temp = atoms.get_temperature()   # accounts for the DOF removed by FixCom
      temp_history.append(temp)
      if len(temp_history) < WINDOW:
        continue
      avg_temp = np.mean(temp_history[-WINDOW:])
      std_temp = np.std(temp_history[-WINDOW:])
      conv_log.write(f"Step {dyn.get_number_of_steps()}: "
                     f"T={temp:.1f} K, avg={avg_temp:.1f} K, std={std_temp:.1f} K\n")
      if abs(avg_temp - TARGET_TEMP) < TEMP_TOL and std_temp < STD_TOL:
        conv_log.write(f"Converged at step {dyn.get_number_of_steps()}\n")
        converged = True
        break

  traj.close()
  dyn.close()
  elapsed = time.time() - start
  print("NVT converged" if converged else f"NVT hit MAX_STEPS={MAX_STEPS} without converging", flush=True)
  print(f"NVT took {elapsed:.1f} s ({elapsed/60:.2f} min)")

  momenta = atoms.get_momenta()
  np.save("momenta.npy", momenta)

  atoms.set_constraint([])
  atoms.info = {}
  _gzip_outputs()
  return {"output_atoms": atoms, "time_s": elapsed}


@job
def npt_sim(atoms, checkpoint_path, pressure):
  predictor = load_predict_unit(checkpoint_path+"/checkpoint.pt")
  calc = FAIRChemCalculator(predictor, task_name="omat")
  atoms.calc = calc

  dyn = MTKNPT(
    atoms=atoms,
    timestep=1*fs,
    temperature_K = 300, #K
    pressure_au =  pressure*GPa_to_eV_A3, #eV/Ang^3
    tdamp = 100 * fs,
    pdamp = 1000 * fs,
    logfile="npt_log.log",
    trajectory = "md_npt.traj",
    loginterval = 50
    )

  start = time.time()
  dyn.run(steps=5000)
  elapsed = time.time() - start
  dyn.close()  # close log + trajectory before zipping

  print(f"NPT took {elapsed:.1f} s ({elapsed/60:.2f} min)")
  _gzip_outputs()
  return {"output_atoms": atoms, "time_s": elapsed}


@job
def spring_sim(atoms, checkpoint_path):
  predictor = load_predict_unit(checkpoint_path+"/checkpoint.pt")
  calc = FAIRChemCalculator(predictor, task_name="omat")
  atoms.calc = calc

  dyn = MTKNPT(
    atoms=atoms,
    timestep=1*fs,
    temperature_K = 300, #K
    pressure_au =  0.0001*GPa_to_eV_A3, #eV/Ang^3
    tdamp = 100 * fs,
    pdamp = 1000 * fs,
    logfile="spring_log.log",
    trajectory = "md_spring.traj",
    loginterval = 50
    )

  start = time.time()
  dyn.run(steps=10000)
  elapsed = time.time() - start
  dyn.close()  # close log + trajectory before zipping

  print(f"Spring took {elapsed:.1f} s ({elapsed/60:.2f} min)")
  _gzip_outputs()
  return {"output_atoms": atoms, "time_s": elapsed}

@job
def relax_material(atoms, checkpoint_path, fmax):
    write('POSCAR', atoms, format='vasp')

    predictor = load_predict_unit(checkpoint_path+"checkpoint.pt")
    calc = FAIRChemCalculator(predictor, task_name="omat")
    atoms.calc = calc

    filtered_atoms = FrechetCellFilter(atoms)

    dyn = BFGS(filtered_atoms, logfile='relax.log')
    dyn.run(fmax=fmax)
    
    energy = atoms.get_potential_energy()
    write('CONTCAR', atoms, format='vasp')

    atoms.info = {}
    _gzip_outputs()
    return {"output_atoms": atoms, "energy": energy}

@job
def nvt_sim_random(structure, checkpoint_path, random_number):
  atoms = adaptor.get_atoms(structure) * (2,2,2)
  
  predictor = load_predict_unit(checkpoint_path+"inference_ckpt.pt")
  calc = FAIRChemCalculator(predictor, task_name="odac")
  atoms.calc = calc
  
  BFGS(atoms).run(fmax=0.01)

  # ── Convergence parameters ────────────────────────────────────────────────────  
  TARGET_TEMP    = 300.0   # K
  TEMP_TOL       = 2.0    # K — stop if avg temp within this of target
  WINDOW         = 50     # steps to average temperature over
  CHECK_INTERVAL = 10     # check every N steps
  
  temp_history = []
  conv_log = open("convergence.log", "w", buffering=1)
  converged = False
  def check_convergence():
    global converged
    ekin = atoms.get_kinetic_energy()
    temp = ekin / (1.5 * len(atoms) * kB)
    temp_history.append(temp)
    if len(temp_history) >= WINDOW:
        avg_temp = np.mean(temp_history[-WINDOW:])
        std_temp = np.std(temp_history[-WINDOW:])
        conv_log.write(f"Step {dyn.get_number_of_steps()}: "
                       f"T={temp:.1f} K, avg={avg_temp:.1f} K, std={std_temp:.1f} K\n")
        conv_log.flush()
        if abs(avg_temp - TARGET_TEMP) < TEMP_TOL and std_temp < TEMP_TOL * 3:
            conv_log.write(f"Converged at step {dyn.get_number_of_steps()}\n")
            conv_log.flush()
            converged = True
            raise StopIteration

  c = FixCom()
  atoms.set_constraint(c)
  rng = np.random.default_rng(random_number)
  MaxwellBoltzmannDistribution(atoms, temperature_K=300.0, rng=rng)
  Stationary(atoms)

  dyn = Langevin(
    atoms=atoms,
    timestep=1.0*fs,
    temperature_K=300,
    friction=1e-2,
    logfile="npt_log.log",
  )
  traj = Trajectory("md.traj", "w", atoms)
  dyn.attach(traj.write,          interval=50)
  dyn.attach(check_convergence,   interval=CHECK_INTERVAL)

  start = time.time()

  try:
    dyn.run(steps=10000)
  except (StopIteration, RuntimeError):
    if converged:
        print("NVT converged", flush=True)

  traj.close()
  elapsed = time.time() - start
  conv_log.close()
  print(f"NVT took {elapsed:.1f} s ({elapsed/60:.2f} min)")

  momenta = atoms.get_momenta()
  np.save("momenta.npy", momenta)

  atoms.set_constraint([])
  atoms.info = {}
  return {"output_atoms": atoms}

@job
def mlip_single_point(structure, checkpoint, task_name="omat", device="cpu"):
    """FAIRChem MLIP single point on CPU (by default). Atom order = input order."""
    import torch._dynamo
    torch._dynamo.config.disable = True  # no torch.compile -> no C++ compiler needed on the node

    from fairchem.core import FAIRChemCalculator
    from fairchem.core.units.mlip_unit import load_predict_unit

    atoms = AseAtomsAdaptor.get_atoms(structure)
    atoms.info = {}
    predictor = load_predict_unit(checkpoint, device=device)
    atoms.calc = FAIRChemCalculator(predictor, task_name=task_name)

    return {
        "energy": float(atoms.get_potential_energy()),
        "forces": atoms.get_forces().tolist(),  # eV/Å, (N, 3)
        "stress": atoms.get_stress(voigt=True).tolist(),  # eV/Å^3, [xx,yy,zz,yz,xz,xy]
    }

def _gzip_new_files(files_before):
    """gzip every file this job wrote in the working directory (files present before the job,
    e.g. jobflow-remote's own files, are left alone)."""
    for fname in sorted(os.listdir(".")):
        if fname in files_before or fname.endswith(".gz") or not os.path.isfile(fname):
            continue
        with open(fname, "rb") as f_in, gzip.open(fname + ".gz", "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
        os.remove(fname)


@job
def QHA_material(atoms, checkpoint_path, fmax, scale_factors, pressures, rattles, dtype, imaginary_freq_tol):

    files_before = set(os.listdir("."))
    start_time = time.perf_counter()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    predictor = load_predict_unit(checkpoint_path+"/checkpoint.pt", device=device, inference_settings=InferenceSettings(base_precision_dtype=dtype))
    calc = FAIRChemCalculator(predictor, task_name="omat")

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
    fix_imaginary_attempts=rattles,    # smart rattle below only runs when this is > 0
    scale_factors= scale_factors,
    phonon_calc_kwargs={
        "min_length": 20.0,
        "atom_disp": 0.01,
        "write_total_dos": True ,
        "write_band_structure": True,
        "rattle_method": "phonon"      # Γ-point normal-mode ("smart") rattle, matcalc >= 0.8.0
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
    # all volumes go into two text files (one block per volume) instead of two files per volume
    with open("all_frequencies_combined.txt", "w") as f_all, \
         open("frequencies_by_qpoint_combined.txt", "w") as f_q:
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

            np.savetxt(f_all, frequencies_all.flatten(),
                       header=f"All frequencies from mesh (THz), volume {volume_index}, scale {scale_factor:.3f}")

            # with q-point info
            f_q.write(f"# Volume {volume_index}, scale {scale_factor:.3f}\n")
            f_q.write("# q-point_index  qx  qy  qz  frequencies(THz)\n")
            for q_indx, (qpt, freqs) in enumerate(zip(qpoints, frequencies_all)):
                f_q.write(f"{q_indx}  {qpt[0]:.6f}  {qpt[1]:.6f}  {qpt[2]:.6f}  ")
                f_q.write("  ".join(f"{freq:.6f}" for freq in freqs))
                f_q.write("\n")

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

    _gzip_new_files(files_before)

    qha_raw = result["qha_raw"]
    # columns of thermal_properties: T (K), G (eV), alpha (1/K), C_P (J/K/mol), Gruneisen, B (GPa),
    # V_eq (A^3), S (J/K/mol); T is limited to the valid range of this pressure
    return {"pressures_gpa": pressures, "thermal_properties": thermal_properties, "volume_data": volume_data, "time": execution_time, "phonopy_settings": phonopy_settings, "supercell_matrices": qha_raw["supercell_matrices"], "frequency_modes": frequency_modes, "imaginary_modes": result["imaginary_modes"], "qha_validity": result["qha_validity"], "qha_valid": qha_valid, "Tstep": 1.0}

def _read_final_outcar(dir_name):
    """Read the last ionic step from OUTCAR or OUTCAR.gz in a quacc job directory."""
    matches = sorted(glob.glob(os.path.join(dir_name, "OUTCAR*")))
    if not matches:
        raise FileNotFoundError(f"No OUTCAR found in {dir_name}")
    path = matches[0]
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        return read(f, format="vasp-out", index=-1)


def _match_order(ref_atoms, other_atoms, tol=1e-3):
    """
    Return `order` such that other_atoms[order] lines up with ref_atoms.

    VASP (via ASE) sorts atoms by element, so OUTCAR order generally differs
    from the POSCAR order the MLIP used. Atoms are matched by position using
    the minimum-image convention.
    """
    cell = ref_atoms.cell
    f_ref = ref_atoms.get_scaled_positions(wrap=True)
    f_oth = cell.scaled_positions(other_atoms.positions) % 1.0
    d = f_ref[:, None, :] - f_oth[None, :, :]
    d -= np.round(d)
    dist = np.linalg.norm(d @ cell.array, axis=2)
    order = dist.argmin(axis=1)

    if len(set(order)) != len(order):
        raise ValueError("Atom matching is not one-to-one.")
    if dist[np.arange(len(order)), order].max() > tol:
        raise ValueError("Could not match OUTCAR atoms to input positions.")
    if not np.array_equal(
        ref_atoms.get_chemical_symbols(),
        np.array(other_atoms.get_chemical_symbols())[order],
    ):
        raise ValueError("Element mismatch after atom matching.")
    return order


@job
def compare_dft_mlip(dft_output, mlip_output, structure, snapshot=None):
    """
    Read the DFT OUTCAR, put it in the same atom order as the MLIP run, and
    store DFT and MLIP energies/forces/stresses in one document.
    """
    ref_atoms = AseAtomsAdaptor.get_atoms(structure)
    dft_atoms = _read_final_outcar(dft_output["dir_name"])
    order = _match_order(ref_atoms, dft_atoms)

    dft_forces = dft_atoms.get_forces()[order]
    dft_stress = dft_atoms.get_stress(voigt=True)  # ASE convention, eV/Å^3
    mlip_forces = np.array(mlip_output["forces"])

    # Sanity check against quacc's own parsed results (already in input order)
    quacc_energy = dft_output.get("results", {}).get("energy")
    dft_energy = float(dft_atoms.get_potential_energy())
    if quacc_energy is not None and abs(quacc_energy - dft_energy) > 1e-4:
        print(f"WARNING: OUTCAR energy {dft_energy} != quacc energy {quacc_energy}")

    return {
        "snapshot": snapshot,
        "n_atoms": len(ref_atoms),
        "dft_dir": dft_output["dir_name"],
        "dft_energy": dft_energy,
        "dft_free_energy": float(dft_atoms.get_potential_energy(force_consistent=True)),
        "dft_forces": dft_forces.tolist(),
        "dft_stress": dft_stress.tolist(),
        "dft_max_force": float(np.linalg.norm(dft_forces, axis=1).max()),
        "mlip_energy": mlip_output["energy"],
        "mlip_forces": mlip_forces.tolist(),
        "mlip_stress": mlip_output["stress"],
        "mlip_max_force": float(np.linalg.norm(mlip_forces, axis=1).max()),
    }
