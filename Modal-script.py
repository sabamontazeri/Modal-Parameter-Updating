
import random
import os
import time
from abaqus import *
from abaqusConstants import PENALTY, ISOTROPIC, OFF, FRACTION
from odbAccess import openOdb

# Constants and paths
cae_file = r"C:\Temp\Modal.cae"
job_name = "ModalJob"
job_dir_base = r"C:\Temp"

# Target natural frequencies (Hz)
target_freqs = [386.97, 507.58, 528.32, 594.17]

# Spring parameters
spring_names = ['Springs/Dashpots-1', 'Springs/Dashpots-2', 'Springs/Dashpots-3']
spring_min = 10
spring_max = 1000
spring_mutation = 50

def wait_for_odb(odb_path, timeout=60):
    waited = 0
    while not os.path.exists(odb_path) and waited < timeout:
        print("Waiting for ODB file:", odb_path, "... (", waited+1, "s)")
        time.sleep(1)
        waited += 1
    if not os.path.exists(odb_path):
        print("Timeout: ODB file", odb_path, "not found after", timeout, "seconds.")
        return False
    return True

def open_odb_with_retries(odb_path, retries=5, delay=2):
    for attempt in range(retries):
        try:
            odb = openOdb(odb_path)
            return odb
        except Exception as e:
            print("Opening ODB failed attempt", attempt+1, ":", e)
            time.sleep(delay)
    raise RuntimeError("Cannot open ODB file", odb_path, "after", retries, "attempts.")

def run_abaqus_with_params(fraction_value, young_modulus, poisson_ratio, stiffness_values):
    odb_path = os.path.join(job_dir_base, job_name + ".odb")

    print("Opening CAE file:", cae_file)
    openMdb(pathName=cae_file)
    myModel = mdb.models['Model-1']

    # Update friction property
    print("Updating friction fraction to:", fraction_value)
    myModel.interactionProperties['Friction'].TangentialBehavior(
        formulation=PENALTY,
        directionality=ISOTROPIC,
        slipRateDependency=OFF,
        pressureDependency=OFF,
        temperatureDependency=OFF,
        dependencies=0,
        table=((0.3,),),
        shearStressLimit=None,
        maximumElasticSlip=FRACTION,
        fraction=fraction_value,
        elasticSlipStiffness=1e5
    )

    # Update material
    material_name = 'artificial'
    if material_name in myModel.materials.keys():
        print("Updating material", material_name, "with E=", young_modulus, "MPa, ν=", poisson_ratio)
        myModel.materials[material_name].Elastic(
            table=((young_modulus, poisson_ratio),),
            type=ISOTROPIC
        )
    else:
        print("⚠ Material", material_name, "not found.")

    # Update spring stiffness
    myAssembly = myModel.rootAssembly
    if hasattr(myAssembly, 'engineeringFeatures'):
        eng_feat = myAssembly.engineeringFeatures
        for sname, stiffness in zip(spring_names, stiffness_values):
            if hasattr(eng_feat, 'springDashpots') and sname in eng_feat.springDashpots.keys():
                print("Updating spring stiffness", sname, "to", stiffness)
                eng_feat.springDashpots[sname].setValues(springStiffness=stiffness)
            else:
                print("⚠ Spring/Dashpot", sname, "not found.")
    else:
        print("⚠ engineeringFeatures not found in assembly.")

    mdb.saveAs(pathName=r"C:\Temp\modified_modal.cae")

    # Clean old files and job
    for ext in [".odb", ".lck", ".dat", ".com", ".msg", ".sta", ".log"]:
        fpath = os.path.join(job_dir_base, job_name + ext)
        if os.path.exists(fpath):
            os.remove(fpath)
    if job_name in mdb.jobs.keys():
        del mdb.jobs[job_name]

    job = mdb.Job(name=job_name, model=myModel.name)
    try:
        job.submit()
        job.waitForCompletion()
    except Exception as e:
        print("Job failed:", e)
        raise

    if not wait_for_odb(odb_path):
        raise RuntimeError("ODB file not found after job completion.")

    return odb_path

def extract_frequencies(odb_path, n_modes=10):
    odb = open_odb_with_retries(odb_path)

    
    if 'ModalStep' in odb.steps.keys():
        step_name = 'ModalStep'
    else:
        step_name = list(odb.steps.keys())[0]

    step = odb.steps[step_name]
    freqs = []

    for frame in step.frames:
        if hasattr(frame, 'frequency'):
            freqs.append(frame.frequency)
        elif hasattr(frame, 'modes'):
            freqs.extend([m.frequency for m in frame.modes])

    odb.close()

    if not freqs:
        raise ValueError("No frequencies found in ODB.")

    return sorted(freqs)[:n_modes]

def fitness_function(params):
    fraction_value = params[0]
    young_modulus = params[1]
    poisson_ratio = params[2]
    stiffness_values = params[3:6]

    try:
        odb_path = run_abaqus_with_params(fraction_value, young_modulus, poisson_ratio, stiffness_values)
        sim_freqs = extract_frequencies(odb_path, n_modes=6)  # get first 6 modes
        sim_freqs = sim_freqs[1:5]  
    except Exception as e:
        print("Abaqus job failed for params", params, ":", e)
        return -1e6

    if len(sim_freqs) < 4:
        return -1e6

    error = sum([((sim_freqs[i] - target_freqs[i]) / target_freqs[i]) ** 2 for i in range(len(target_freqs))])
    fitness = -error
    print("Params:", fraction_value, young_modulus, poisson_ratio, stiffness_values, "Fitness:", fitness)
    return fitness

def genetic_algorithm_optimization():
    population_size = 30
    generations = 25

    # Initialize population
    population = [
        [
            random.uniform(0.01, 0.9),
            random.randrange(1000, 10000001, 1000),
            random.uniform(0.1, 0.49),
            random.uniform(spring_min, spring_max),
            random.uniform(spring_min, spring_max),
            random.uniform(spring_min, spring_max)
        ]
        for _ in range(population_size)
    ]

    for gen in range(generations):
        print("\n=== Generation", gen+1, "===")
        fitnesses = []

        for params in population:
            fit = fitness_function(params)
            try:
                odb_path = run_abaqus_with_params(params[0], params[1], params[2], params[3:6])
                sim_freqs = extract_frequencies(odb_path, n_modes=5)
                sim_freqs =  sim_freqs[1:5]
            except Exception:
                sim_freqs = [0]*10  # fallback if job fails
            
            fitnesses.append((fit, params, sim_freqs))
            print("Params:", params, "Fitness=", fit, "Frequencies=", sim_freqs)

        # Sort by fitness
        fitnesses.sort(reverse=True, key=lambda x: x[0])
        best_fit_gen, best_params_gen, best_freqs_gen = fitnesses[0]
        print(">> Best fitness this generation:", best_fit_gen)
        print(">> Best simulated frequencies:", best_freqs_gen)

        # GA reproduction
        survivors = fitnesses[:max(1, population_size // 2)]
        new_population = [params for _, params, _ in survivors]

        while len(new_population) < population_size:
            p1 = random.choice(survivors)[1]
            p2 = random.choice(survivors)[1]
            child = [
                (p1[0] + p2[0]) / 2 + random.uniform(-0.005, 0.005),
                random.choice([p1[1], p2[1]]) + random.choice([-1000,0,1000]),
                (p1[2] + p2[2]) / 2 + random.uniform(-0.005, 0.005),
                (p1[3] + p2[3]) / 2 + random.uniform(-spring_mutation, spring_mutation),
                (p1[4] + p2[4]) / 2 + random.uniform(-spring_mutation, spring_mutation),
                (p1[5] + p2[5]) / 2 + random.uniform(-spring_mutation, spring_mutation)
            ]
            # Clip values
            child[0] = max(0.0, min(0.9, child[0]))
            child[1] = max(1000, min(10000000, child[1]))
            child[2] = max(0.1, min(0.49, child[2]))
            for i in range(3,6):
                child[i] = max(spring_min, min(spring_max, child[i]))
            new_population.append(child)

        population = new_population

    print("\n=== Optimization finished ===")
    best_overall = max(fitnesses, key=lambda x: x[0])
    print("Best overall parameters:", best_overall[1])
    print("Best overall fitness:", best_overall[0])
    print("Best overall frequencies:", best_overall[2][0:5])

# Run GA
genetic_algorithm_optimization()
