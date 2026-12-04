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
  predictor = load_predict_unit(checkpoint_path+"checkpoint.pt", device=device)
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
  predictor = load_predict_unit(checkpoint_path+"checkpoint.pt")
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
  predictor = load_predict_unit(checkpoint_path+"checkpoint.pt")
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
def relax_mof(atoms, checkpoint_path, fmax):
    write('POSCAR', atoms, format='vasp')

    predictor = load_predict_unit(checkpoint_path+"inference_ckpt.pt")
    calc = FAIRChemCalculator(predictor, task_name="odac")
    atoms.calc = calc

    filtered_atoms = FrechetCellFilter(atoms)

    dyn = BFGS(filtered_atoms, trajectory='relaxation.traj', logfile='relax.log')
    dyn.run(fmax=fmax)
    
    energy = atoms.get_potential_energy()
    write('CONTCAR', atoms, format='vasp')

    atoms.info = {}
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
