import matplotlib.pyplot as plt
import seaborn as sns
import torch
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
import torch.optim as optim

from torch.utils.data.sampler import Sampler
import numpy as np
import utils
import random

from rdkit import Chem, RDConfig
from rdkit.Chem import AllChem, rdMolAlign
from scipy.spatial import distance_matrix
from rdkit.Chem.rdmolops import GetAdjacencyMatrix
import pickle

import torch.nn.functional as F
import torch.nn as nn
from utils import *
import time
from multiprocessing import Pool
#from score  import conf

N_atom_features=30





from scipy.spatial.distance import directed_hausdorff
import numpy as np
def hausdroff(u,v):
    did = []
    for i in range(len(u)):
       
        """u = np.array([(1.0, 0.0,1.0),
              (0.0, 1.0,0.0),
              (-1.0, 0.0,2.0),
              (0.0, -1.0,1.0)])
        v = np.array([(2.0, 0.0,1.0),
              (0.0, 2.0,2.0),
              (-2.0, 0.0,1.0),
              (0.0, -4.0,3.0)])"""

        prin = (max(directed_hausdorff(u[i], v[i])[0], directed_hausdorff(v[i], u[i])[0]))
        did.append(prin)
        #did = torch.from_numpy(did)
    did = torch.tensor(did, dtype=torch.float)
        
    return did



def resize(u,v):
    for i in range(len(u)):
        print(len(u[i]),len(u[i]))
   
def hausdroffw(h_w1,h_m1):
    h_w1 = h_w1.cpu()
    h_m1 = h_m1.cpu()
    h_w1= h_w1.detach().numpy()
    h_m1= h_m1.detach().numpy()

        
        
    d_ab = directed_hausdorff(h_w1, h_m1)[0]
    d_ba = directed_hausdorff(h_m1, h_w1)[0]
    

    # Hausdorff distance is the maximum of the directed distances
    h_d1 = max(d_ab, d_ba)
    h_d1 = torch.tensor(h_d1)
    h_d1 = h_d1.reshape([-1,1])
    h_d1 = h_d1.cuda()
    return h_d1

    
"""
def plotit():
    X =  [1., 0., 1., 0., 1., 0., 0., 0., 0., 0., 1., 0., 0., 1., 1., 1., 1., 1., 1., 0., 1.]
    
    Y= [-0.58726358, -0.35403618,  0.11734423,  0.78787494, -0.17458302, -0.04212585,
        0.69123292,  1.1538564,  -0.47191682,  0.37503579, -0.65736586,  0.45706362,
        0.50422651 , 0.35354984,  0.10640827, -0.94279635,  0.0065577,   0.20502792,
        -0.22527777,  0.22263949,  0.6698277 ]

#sns.scatterplot(x=X,y=Y)
#print(X)
#plot()


def get_atom_feature(m):
    n = m.GetNumAtoms()
    H = []
    for i in range(n):
        H.append(utils.atom_feature(m, i, None, None))
    H = np.array(H)
    return H+0    


def testfeatures(key):
        data_dir = "C:/Users/HP/Desktop/mutation/Test/benign/"
        key = str(key)
        mol_w=Chem.MolFromPDBFile(data_dir+'/'+key+'_wild.pdb')
        mol_m=Chem.MolFromPDBFile(data_dir+'/'+key+'_mut.pdb')
        
       
        # Align them with OPEN3DAlign
        
        
        #mutation type information
        
        n_m = mol_m.GetNumAtoms()
        c_m = mol_m.GetConformers()[0]
        p_m = np.array(c_m.GetPositions())#xyz of each atom
        adj_m = GetAdjacencyMatrix(mol_m)+np.eye(n_m)
        H_m = get_atom_feature(mol_m)
        print(H_m)
        #print('/n')
        #print(adj_m)

        #wild type information
        n_w = mol_w.GetNumAtoms()
        c_w = mol_w.GetConformers()[0]
        p_w = np.array(c_w.GetPositions())  
        adj_w = GetAdjacencyMatrix(mol_w)+np.eye(n_w)
        H_w = get_atom_feature(mol_w)
        print(H_w)
        #print('/n')
        #print(adj_w)
        #print(n_m, n_w)
        #print(c_m, c_w)
       
        #print(H_m, H_w)
        data = H_m,H_w, adj_m,adj_w,p_m,p_w
        return data
testfeatures(901)  

"""
