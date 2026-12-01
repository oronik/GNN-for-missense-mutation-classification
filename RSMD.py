import Bio.PDB
import numpy as np

def calculate_rmsd(pdb_file1, pdb_file2):
    """
    Calculates the RMSD between two protein structures (PDB files).
    """

    # 1. Parse PDB files using Bio.PDB.PDBParser
    parser = Bio.PDB.PDBParser(QUIET=True)
    structure1 = parser.get_structure("structure1", pdb_file1)
    structure2 = parser.get_structure("structure2", pdb_file2)

    # 2. Extract coordinates
    # You might want to choose a specific set of atoms for calculation
    # (e.g., C-alpha atoms for backbone)
    atoms1 = []
    atoms2 = []
    for chain in structure1[0].get_chains():
        for residue in chain.get_residues():
            for atom in residue.get_atoms():
                atoms1.append(atom)

    for chain in structure2[0].get_chains():
        for residue in chain.get_residues():
            for atom in residue.get_atoms():
                atoms2.append(atom)

    # 3. Align structures (optional, but recommended for meaningful RMSD)
    # You can use Bio.SVDSuperimposer for this.
    # Example of how to use SVDSuperimposer for alignment
    # See below for the actual code

    # Calculate the RMSD
    coordinates1 = np.array([atom.coord for atom in atoms1])
    coordinates2 = np.array([atom.coord for atom in atoms2])
    print( coordinates1[0:10])
    print( coordinates2[0:10])

    #Ensure that the number of atoms in each structure matches before calculating RMSD
    if len(coordinates1) != len(coordinates2):
        print("Error: Structures have different number of atoms. Cannot calculate RMSD.")
        return None

    # Calculate the RMSD using the formula
    rmsd = np.sqrt(np.mean((coordinates1 - coordinates2) ** 2))

    return rmsd

# Example Usage (replace with your PDB file paths)
pdb_file_1 = "C:/Users/bukol/Desktop/mutation/Train/trainingset/1_wild.pdb"
pdb_file_2 ="C:/Users/bukol/Desktop/mutation/Train/trainingset/1_mut.pdb"

rmsd_value = calculate_rmsd(pdb_file_1, pdb_file_2)

if rmsd_value is not None:
    print(f"The RMSD between {pdb_file_1} and {pdb_file_2} is: {rmsd_value:.3f} Å")
else:
    print("RMSD calculation failed.")
