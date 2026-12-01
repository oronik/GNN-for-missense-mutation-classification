from rdkit import Chem
from scipy.spatial import distance_matrix
from rdkit.Chem.rdmolops import GetAdjacencyMatrix
from plot_hausdorff_distance import hausdroff
from proteinfeat import torsoin, pdb_to_graph
import utils
import torch
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
import numpy as np




def get_atom_feature(m):
    n = m.GetNumAtoms()
    H = []
    for i in range(n):
        H.append(utils.atom_feature(m, i, None, None))
    H = np.array(H)
    return H+0



class Dataset(Dataset):
    

    def __init__(self, keys,labels,data_dir):
        self.keys = keys
        self.data_dir = data_dir
        self.labels = labels
       
       
        
    def __len__(self):
        #print(len.keys)
        return len(self.keys)

    def __getitem__(self, index):

        key = self.keys[index]
        labels = self.labels[index]
        labels = int(labels)
        mol_w=Chem.MolFromPDBFile(self.data_dir+'/'+key+'_wild.pdb')
        mol_m=Chem.MolFromPDBFile(self.data_dir+'/'+key+'_mut.pdb')
        torw =torsoin(self.data_dir+'/'+key+'_wild.pdb')
        torm =torsoin(self.data_dir+'/'+key+'_mut.pdb')
        adj_rw,resn_w =  pdb_to_graph(self.data_dir+'/'+key+'_wild.pdb')
        adj_rm,resn_m =  pdb_to_graph(self.data_dir+'/'+key+'_mut.pdb')
        
       
        
        #mutation type information
        n_m = mol_m.GetNumAtoms()
        c_m = mol_m.GetConformers()[0]
        p_m = np.array(c_m.GetPositions())
        adj_m = GetAdjacencyMatrix(mol_m)+np.eye(n_m)
        H_m = get_atom_feature(mol_m)
        

        #wild type information
        n_w = mol_w.GetNumAtoms()
        c_w = mol_w.GetConformers()[0]
        P_w = np.array(c_w.GetPositions())  
        adj_w = GetAdjacencyMatrix(mol_w)+np.eye(n_w)
        H_w = get_atom_feature(mol_w)
        labels=labels
        sample = {'H_m': H_m,\
                  'H_w': H_w,\
                  'A1': adj_m, \
                  'A2': adj_w, \
                  'P_m': p_m,\
                  'P_w': P_w,\
                  'torw':torw,\
                  'torm':torm,\
                  'adj_rw':adj_rw,\
                  'adj_rm':adj_rm,\
                  'resn_w':resn_w,\
                  'resn_m':resn_m,\

                  
                  'labels': labels, \
                  'key': key, \
                  }
       
        return sample







def collate_fn(batch):
    
    max_natoms_m = max([len(item['H_m']) for item in batch if item is not None])
    max_natoms_w = max([len(item['H_w']) for item in batch if item is not None])
    #max_res_m = max([len(item['torm']) for item in batch if item is not None])
    #max_res_w = max([len(item['torw']) for item in batch if item is not None])
    max_res_m = max([len(item['resn_m']) for item in batch if item is not None])
    max_res_w = max([len(item['resn_w']) for item in batch if item is not None])
    H_m = np.zeros((len(batch), max_natoms_m, 30))
    H_w = np.zeros((len(batch), max_natoms_w, 30))
    A1 = np.zeros((len(batch), max_natoms_m, max_natoms_m))
    A2 = np.zeros((len(batch), max_natoms_w, max_natoms_w))
    P_m = np.zeros((len(batch), max_natoms_m, 3))
    P_w = np.zeros((len(batch), max_natoms_w, 3))
    adj_rw = np.zeros((len(batch), max_res_w, max_res_w))
    adj_rm = np.zeros((len(batch), max_res_m, max_res_m))
    torm = np.zeros((len(batch), max_res_m, 2))
    torw = np.zeros((len(batch), max_res_w, 2))

    keys = [] 
    labels=[]   
    for i in range(len(batch)):
        natom1 = len(batch[i]['H_m'])
        natom2 = len(batch[i]['H_w'])
        resm = len(batch[i]['resn_m'])
        resw = len(batch[i]['resn_w'])
        ntorm = len(batch[i]['torm'])
        ntorw = len(batch[i]['torw'])

        
        
        H_m[i,:natom1] = batch[i]['H_m']
        H_w[i,:natom2] = batch[i]['H_w']
        A1[i,:natom1,:natom1] = batch[i]['A1']
        A2[i,:natom2,:natom2] = batch[i]['A2']
        P_m[i,:natom1,:natom1] = batch[i]['P_m']
        P_w[i,:natom2,:natom2] = batch[i]['P_w']
        #print(batch[i]['key'])
        adj_rw[i,:resw,:resw] = batch[i]['adj_rw']
        adj_rm[i,:resm,:resm] = batch[i]['adj_rm']
        torm[i,:ntorm,:ntorm] = batch[i]['torm']
        torw[i,:ntorw,:ntorw] = batch[i]['torw']
        keys.append(batch[i]['key'])
        #print(keys)
        labels.append(batch[i]['labels'])
    H_m = torch.from_numpy(H_m).float()
    H_w = torch.from_numpy(H_w).float()
    A1 = torch.from_numpy(A1).float()
    A2 = torch.from_numpy(A2).float()
    P_m = torch.from_numpy(P_m).float()
    P_w = torch.from_numpy(P_w).float()
    adj_rw = torch.from_numpy(adj_rw).float()
    adj_rm = torch.from_numpy(adj_rm).float()
    torm = torch.from_numpy(torm).float()
    torw = torch.from_numpy(torw).float()
    #print(len(keys),len(labels))
    #print((keys))
          
    
    return H_m, H_w, A1, A2,P_m,P_w,torm,torw,adj_rw,adj_rm, labels, keys



