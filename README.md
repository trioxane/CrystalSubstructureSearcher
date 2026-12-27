![Logo](images/CSS_logo.png)

# CrystalSubstructureSearcher
*CrystalSubstructureSearcher* is an open-source program for analyzing crystal structures and identifying low-periodic substructures (layers, chains, and molecular fragments) within them.

## Overview

The discovery of new two-dimensional materials is vital for advancing electronics and quantum technologies. As most 2D materials originate from layered bulk structures, identifying exfoliable crystals is a critical first step.

## Key Features

- **Automated substructure identification**: Identifies 2D layers, and 1D chains fragments within crystal structures
- **Graph-based analysis**: Constructs structure graphs using Voronoi tessellation to represent atomic connectivity
- **Bond strength characterization**: Allows for selection of bond strength descriptors (distance, Voronoi face area, solid angle, bond valence) as proxies for bond strength
- **Fragment charge estimation**: Analyzes electronegativity differences and bond valences to estimate charge distribution
- **Bond valence sum descriptors**: Computes comprehensive descriptors characterizing bond strength distribution

## Input/Output

- **Input**: CIF files containing crystal structure data
- **Output**: Identified substructures with their periodicities, bond strength descriptors, and charge estimates

## Algorithm
The program uses an iterative edge-removal algorithm that progressively breaks the weakest bonds (based on user-selected bond strength descriptor) and monitors changes in structural periodicity.

![Workflow](images/algo_example.png)

**Figure 1.** *The first iterations of the Ca2Sb structure (ICSD refcode 154) analysis leading to identification of the 2-periodic substructure. The bond valences are selected as edge weight in this example. The edges of the structure graph broken at each iteration are highlighted in red, their characteristics are shown in the table below. The edges restored at the final step are shown in green. BVS total is the sum of the bond valences of the retained edges in the graph components.*

## Installation

Python 3.11 or newer is required.

```bash
git clone https://github.com/trioxane/CrystalSubstructureSearcher.git
cd CrystalSubstructureSearcher
python -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Usage

All calculations are run with `CSS_HPC_run.py`, which processes every CIF file in a folder in parallel
(using [Ray](https://www.ray.io/)) with the calculation parameters taken from `params.yaml`
(see the comments in that file for the description of each parameter).

### Local run

Analyse all CIF files in the `examples` folder on 4 CPU cores:

```bash
python CSS_HPC_run.py -f examples -n 4 -p params.yaml
```

Command line options:

| Option | Description | Default |
|---|---|---|
| `-f`, `--folder` | folder with the input CIF files | required |
| `-n`, `--num-cpus` | number of CPU cores used by Ray | 16 |
| `-t`, `--timeout` | maximum runtime per structure, seconds | 120 |
| `--max-runtime` | maximum total runtime, minutes; the finished results are saved when it is reached | 1435 (23 h 55 min) |
| `-p`, `--params` | file with the calculation parameters | `./params.yaml` |

The results are saved in the current folder as `CSS_HPC_results_<timestamp>.xlsx` and `.json`;
the CIF files of the identified substructures (and slabs) are saved in the folders set in the `paths` section of `params.yaml`.

### Changing the calculation parameters

The search is controlled by `params.yaml`, e.g.:

- search for 1-p (chains) instead of 2-p (layers) substructures: `target_periodicity: 1`
- use another bond strength criterion (the identified substructure may depend on it, try e.g. `examples/25626_AgCrSe2.cif`): `bond_property: "SA"` (options: `BV`, `R`, `SA`, `A`, `PI`)
- increase the vacuum space around the saved layers / chains: `vacuum_space: 25.0`
- save a slab (not just a single layer) with a minimal thickness: `save_slab_as_cif: True` and `min_slab_thickness: 25.0`
- increase the supercell size if the substructure is not found inside the cell: `supercell_extent: 3`

### Run on a SLURM cluster

1. adjust the SLURM settings (account, partition, memory, time) in `job_template.sh`
2. split the CIF files into partitions and submit one job per partition:

```bash
python partition_submit.py -f <cif_folder> -N 10 -s ./CSS_HPC_run.py -p ./params.yaml -v ./venv/bin/activate
```

The CIF files are distributed over `calculation_<timestamp>/partition_<i>` folders, each processed by a separate job.

To run the analysis only for a subset of the structures in `<cif_folder>`, pass a text file with their names using the `-r` (`--run-files`) option:

```bash
python partition_submit.py -f <cif_folder> -r run_files.txt -N 10 -s ./CSS_HPC_run.py -p ./params.yaml -v ./venv/bin/activate
```

The file lists one CIF file name per line, with or without the `.cif` extension:

```
25626_AgCrSe2.cif
filename2
```

Names that do not match any CIF file in the folder are skipped. If `-r` is not given, all CIF files in the folder are processed.

3. once all jobs are finished, merge the results of all partitions and collect the saved CIF files:

```bash
python collect_results.py -r calculation_<timestamp> --cif-folder low_p_components
```

## Citation

If you use *CrystalSubstructureSearcher* in your work, please cite:

P. N. Zolotarev, D. M. Proserpio, D. Campi. Search for Low-Periodic Substructures in Crystalline Solids: A Novel Approach. *ACS Applied Materials & Interfaces* **2026**, *18* (19), 27997–28008. [https://doi.org/10.1021/acsami.6c03558](https://doi.org/10.1021/acsami.6c03558)

```bibtex
@article{Zolotarev_2026,
  title     = {Search for Low-Periodic Substructures in Crystalline Solids: A Novel Approach},
  author    = {Zolotarev, Pavel N. and Proserpio, Davide M. and Campi, Davide},
  journal   = {ACS Applied Materials \& Interfaces},
  volume    = {18},
  number    = {19},
  pages     = {27997--28008},
  year      = {2026},
  doi       = {10.1021/acsami.6c03558},
  publisher = {American Chemical Society}
}
```
