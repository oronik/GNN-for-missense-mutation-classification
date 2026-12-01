import torch
import torch.nn.functional as F
import torch.nn as nn
import gc
from plot_hausdorff_distance import hausdroff
from proteinfeat import torsoin, pdb_to_graph

N_atom_features=30

device =  torch.device('xla:0')
class GAT_gate(torch.nn.Module):
    
    def __init__(self, n_in_feature, n_out_feature):
        super(GAT_gate, self).__init__()
        self.W = nn.Linear(n_in_feature, n_out_feature)
        #self.A = nn.Parameter(torch.zeros(size=(n_out_feature, n_out_feature)))
        self.gate = nn.Linear(n_out_feature*2, 1)
        

    def forward(self, x, adj):
        h = self.W(x)   
        h_prime = F.leaky_relu(torch.matmul(adj, h))
        #print(h_prime.size())
        del adj
        del h
        coeff = self.gate(torch.cat([x,h_prime], -1))
        
        coeff = coeff.repeat(1,1,x.size(-1))
       

        coeff = torch.sigmoid(coeff)
        #print(coeff.size())
        retval = coeff*x+(1-coeff)*h_prime
        #print(retval.size())
        
        del x
        
        del coeff
        del h_prime
        gc.collect()
       
        return retval

class GAT_gate1(torch.nn.Module):
    
   
    def __init__(self, n_in_feature, n_out_feature):
        super(GAT_gate1, self).__init__()
        self.W = nn.Linear(n_in_feature, n_out_feature)
        #self.A = nn.Parameter(torch.zeros(size=(n_out_feature, n_out_feature)))
        self.gate = nn.Linear(n_out_feature*2, 1)
        

    def forward(self,d, x, adj):
        prin = d.size()
        h = self.W(x)   
        h_prime = F.leaky_relu(torch.matmul(adj, h))
        psize = h_prime.size()
        p = torch.empty([ psize[1],psize[2]])
        
        #print(h_prime.size())
        i=0
        while(i<(prin[0])):
            result = torch.mul((d[i].view(-1,1)), h_prime[i])
            result = result.cuda()
            p = torch.cat((p,result), 0)
    
            i =i+1
    
        pri = (p.view(psize[0]+1,psize[1], psize[2]))
        prine = (pri[1:])
                      
        coeff = self.gate(torch.cat([x,prine], -1))
        
        coeff = coeff.repeat(1,1,x.size(-1))
       
        coeff = torch.sigmoid(coeff)
        #print(coeff.size())
        retval = coeff*x+(1-coeff)*h_prime
        del h
        del coeff
        del h_prime
        torch.cuda.empty_cache()
        gc.collect()
        #print(retval.size())
        
        return retval
    




class gnn(torch.nn.Module):
    def __init__(self):
        super(gnn, self).__init__()
        n_graph_layer = 4
        d_graph_layer = 1024
        n_FC_layer = 4
        d_FC_layer = 1024
        self.layers1 = [d_graph_layer for i in range(n_graph_layer+1)]
        self.gconv1 = nn.ModuleList([GAT_gate(self.layers1[i], self.layers1[i+1]) for i in range(len(self.layers1)-1)])        
        self.FC = nn.ModuleList([nn.Linear(self.layers1[-1]+4, d_FC_layer) if i==0 else
                                 nn.Linear(d_FC_layer, 1) if i==n_FC_layer-1 else
                                 nn.Linear(d_FC_layer, d_FC_layer) for i in range(n_FC_layer)])

        self.embede = nn.Linear(N_atom_features, d_graph_layer, bias = False)
        self.embede1 = nn.Linear(2, d_graph_layer, bias = False)
        self.gcovres = GAT_gate1(d_graph_layer,d_graph_layer)

    """def forward(self,data):
        self.train_model(data)"""
        


    def embede_graph(self, data):
        
        h_m,h_w, adj_m,adj_w,p_m,p_w,torm,torw,adj_rw,adj_rm = data
        
       
        del data
        #h_d = hausdroff(torm,torw)
        #print(h_d)
        
        torw = self.embede1(torw)
        torm = self.embede1(torm)

       

        
        pdist = torch.nn.PairwiseDistance(p=2)



        
  
        # compute the pairwise distance 
        tord = pdist(torw,torm)
        
        #h_d = hausdroff(torm,torw)
        c_dw = self.gcovres(tord,torw,adj_rw)
        c_dm = self.gcovres(tord,torm,adj_rm)
        c_dw1 = c_dw.cpu()
        c_dm1 = c_dm.cpu()
        del torw
        del torm
        

        # Convert the CPU tensor to a NumPy array
        #c_dw2 = c_dw1.numpy()
        c_dw1= c_dw1.detach().numpy()
        c_dm1= c_dm1.detach().numpy()

        h_d = hausdroff(c_dm1,c_dw1)
       
        
        
        
        h_d = torch.Tensor(h_d)
        h_d = h_d.reshape([-1,1])
        
        tord = torch.cat((tord,h_d),1)
       
        

        
        # all atom embedding start here
        h_m = self.embede(h_m) 
        h_w = self.embede(h_w)
        n1=h_m.shape[1]
        n2=h_w.shape[1]
        
        bn1 = nn.BatchNorm1d(n1)
        bn2 = nn.BatchNorm1d(n2
       
                   
         h_m_sc=h_m
        h_w_sc=h_w
        self.gconv1[0](h_m, adj_m)
        h_m=bn1(h_m)
        self.gconv1[1](h_m, adj_m)
        h_m=bn1(h_m)
        self.gconv1[2](h_m, adj_m)
        h_m=bn1(h_m)
        self.gconv1[3](h_m, adj_m)
        h_m=bn1(h_m)
                   
        del adj_m    
        self.gconv1[0](h_w, adj_w)
        h_w=bn2(h_w)
        self.gconv1[1](h_w, adj_w)
        h_w=bn2(h_w)
        self.gconv1[2](h_w, adj_w)
        h_w=bn2(h_w)
        self.gconv1[3](h_w, adj_w)
        h_w=bn2(h_w)    
            
            
           
      del adj_w
            
        h_m=h_m+h_m_sc
        
        h_w=h_w+h_w_sc
        del h_m_sc
        del h_w_sc
        h_m=torch.cat((h_m,p_m),2)
        h_w=torch.cat((h_w,p_w),2)
        h_m = h_m.sum(1)
        h_w = h_w.sum(1)
        #print(h_m.size())
        

       
       

        h = h_m-h_w
        
        h = torch.cat((h,h_d),1)
       

        h1 = torch.cat((h,tord),1)
        
        
        j = nn.Linear(h1.shape[1], 1024)
        
        h1 = j(h1)
        
        
        
        del h_m
        del h_w
        
        del p_m,p_w,adj_rw,adj_rm
        
        gc.collect()
              
        return h1

    def fully_connected(self, h):
        n=h.shape[0]
        fc_bn = nn.BatchNorm1d(n)
        
        h = self.FC[0](h)
        h=h.unsqueeze(0)
        h=fc_bn(h)
        h=h.squeeze(0)
        h = F.dropout(h, p=0.5, training=self.training)
        h = F.leaky_relu(h)        
       

        h = self.FC[1](h)
        h=h.unsqueeze(0)
        h=fc_bn(h)
        h=h.squeeze(0)
        h = F.dropout(h, p=0.5, training=self.training)
        h = F.leaky_relu(h)        
       

        h = self.FC[2](h)
        h=h.unsqueeze(0)
        h=fc_bn(h)
        h=h.squeeze(0)
        h = F.dropout(h, p=0.5, training=self.training)
        h = F.leaky_relu(h)        
        

        h = self.FC[3](h)
        h = torch.sigmoid(h)        
        return h

    def train_model(self, data):
        h = self.embede_graph(data)
        del data
        
        gc.collect()
        
        h = self.fully_connected(h)
        h = h.view(-1)
        return h
    def test_model(self, data):
        h = self.embede_graph(data)
        del data
        
        gc.collect()
        
        h = self.fully_connected(h)
        h = h.view(-1)
        return h

