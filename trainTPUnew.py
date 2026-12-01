import torch
import torch.nn.functional as F
import torch.nn as nn
import torch.optim as optim
from modelsTPUnew import *
import utils
from utilsTPU import *
import pickle

import gc

from graphs import *
from dataprocess import dataloadernew
from datasource import *
from sklearn import metrics
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

device = 
from sklearn.metrics import roc_curve
from sklearn.metrics import roc_auc_score

from sklearn.metrics import ( precision_score, recall_score,f1_score)

model = gnn()


filename = './mutGNNmodelh1.pkl'
    
optimizer = optim.Adam(model.parameters(),
                        lr=0.0001, weight_decay=0)
def checkpoint(model, filename):
    torch.save({
    'optimizer': optimizer.state_dict(),
    'model': model.state_dict(),},"best_model.pth" )
    
def resume(model, filename):
    checkpoint = torch.load("best_model.pth")
    model.load_state_dict(checkpoint['model'])
    optimizer.load_state_dict(checkpoint['optimizer'])

def trainmodel(train_dataloader,test_dataloader):   
   
    
    loss_fn =  nn.BCEWithLogitsLoss()
    
    num_epochs = 80
    best_acc = - np.inf   # init to negative infinity
    best_weights = None
    
    scaler = GradScaler()
    taccc =0
    vaccc =0
    min_valid_loss = np.inf
    early_stop_thresh = 30
    best_accuracy = -1
    best_epoch = -1
    verbose = True
    j = 0
    
    
    for e in range(num_epochs):
        list1_test = []
        list2_test = []
        list1_train = []
        list2_train = []
        test_losses = []    
        train_losses = []
        st = time.time()
        model.train()
        tacc = 0
        train_loss = 0.0
        for i_batch, sample in enumerate(train_dataloader):
            
            H1, H2, A1, A2, P1, P2,tm,tw,adj_rw,adj_rm, label,key = sample
            label = torch.Tensor(label)
            label=label.cuda()
              
            datam = H1, H2, A1, A2, P1, P2,tm,tw,adj_rw,adj_rm
          
            
            # Clear the gradients
            optimizer.zero_grad()
            # Forward Pass
            pred = model.train_model(datam)
            # Find the Loss
            loss = loss_fn(pred,label)
            # Calculate gradients 
            loss.backward()
            # Update Weights
            optimizer.step()
            # Calculate Loss
            train_loss += loss.item()
            tac = (pred.round() == label).float().mean()
            tac =  float(tac)*100# batch accuracy
            tacc = tacc+tac# epoch accuracy
            del datam
            del loss
            del pred
            
            gc.collect()
        train_loss = train_loss/len(train_dataloader)
        train_losses.append(train_loss)
        tacc = tacc/len(train_dataloader)    
        taccc=taccc+tacc# total accuracy
        j = j+1
        vacc = 0
        valid_loss = 0.0
        model.eval()     # Optional when not using Model Specific layer"""
        for i_batch, sample in enumerate(test_dataloader):
            H1, H2, A1, A2, P1, P2,tm,tw,adj_rw,adj_rm, label,key = sample
            label = torch.Tensor(label)
            
                
            datam = H1, H2, A1, A2, P1, P2,tm,tw,adj_rw,adj_rm

           
            pred = model.train_model(datam)
            del datam
            
            gc.collect()
            vac = (pred.round() == label).float().mean()
            vac =  float(vac)*100 #batch accuracy
            vacc = vacc+vac # epoch accuracy
            loss = loss_fn(pred,label)
            
            valid_loss += loss.item()
            del loss
            del pred
        valid_loss = valid_loss/len(test_dataloader)   
        vacc = vacc/len(test_dataloader)    
        vaccc=vaccc+vacc    
        if tacc > best_accuracy:
            best_accuracy = tacc
            best_epoch = e
            checkpoint(model, "best_model.pth")
            pickle.dump(model, open(filename, 'wb'))
        elif e - best_epoch > early_stop_thresh:
            print("Early stopped training at epoch %d" % e)
            break  # terminate the training loop
            
        if verbose: 
            print(f"Epoch [{e+1}/{num_epochs}] | Train Loss: {train_loss:.4f} | Train Accuracy: {tacc:.4f}| valid_loss: {valid_loss:.4f} | Valid_Accuracy: {vacc:.4f}")

        resume(model, "best_model.pth")
    taccc = taccc/j
    vaccc = vaccc/j    
    print(f"Final Train Accuracy: is :{taccc:.4f}| Final Validation Accuracy: {vaccc:.4f}")
    losscurve(train_losses)
    
            
         
            
        
 
       
                  
     
            
        



def get_dataload(keys,labels,batch_size,data_dir):
    
    dataset = Dataset(keys,labels,data_dir)
  

    

    dataload = DataLoader(dataset, batch_size, \
    shuffle=True, num_workers = 0, collate_fn=collate_fn)
    del dataset
    torch.cuda.empty_cache()
    gc.collect()

    
    
    return dataload




def main():
      
         
    data_dir = "C:/Users/bukol/Desktop/mutation/Train/trainingset"
    dataroll = 1
    u = 0
    
        
    trainkeys,validkeys,trainlabels,validlabels =  dataloadernew()
    batchsize =25
    batchsizet =25
    train_dataloader = get_dataload(trainkeys,trainlabels,batchsize,data_dir)
    test_dataloader = get_dataload(validkeys,validlabels,batchsizet,data_dir)
        
    print(len((train_dataloader)))
    print(len(test_dataloader)) 
    trainmodel(train_dataloader,test_dataloader)
        
        
            
         
      
    



if __name__ == "__main__":
    main()



    
