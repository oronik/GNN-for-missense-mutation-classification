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


from sklearn.metrics import roc_curve
from sklearn.metrics import roc_auc_score

from sklearn.metrics import ( precision_score, recall_score,f1_score)

model = gnn()


filename = './mutGNNmodelhf.pkl'
    
optimizer = optim.Adam(model.parameters(),
                        lr=0.0001, weight_decay=0.01)
def checkpoint(model, filename):
    torch.save({
    'optimizer': optimizer.state_dict(),
    'model': model.state_dict(),},"best_modelnewf.pth" )
    
def resume(model, filename):
    checkpoint = torch.load("best_modelnewf.pth")
    model.load_state_dict(checkpoint['model'])
    optimizer.load_state_dict(checkpoint['optimizer'])

def trainmodel(train_dataloader,test_dataloader):   
   
    
    loss_fn = nn.MSELoss()
    
    num_epochs = 80
    best_acc = - np.inf   # init to negative infinity
    best_weights = None
    
    scaler = GradScaler()
    taccc =0
    vaccc =0
    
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
        if verbose: 
            print(f"Epoch [{e+1}/{num_epochs}] | Train Loss: {train_loss:.4f} | Train Accuracy: {tacc:.4f}| valid_loss: {valid_loss:.4f} | Valid_Accuracy: {vacc:.4f}")


           
        if vacc > best_acc:
            best_acc = vacc
            
            checkpoint(model, "best_modelnewf.pth")
            pickle.dump(model, open(filename, 'wb'))
            
    model.load_state_dict(best_weights)              
    vaccc = vaccc/j
    return best_acc,best_weights)
    
   
            
         
            
        
 
       
                  
     
            
        



def get_dataload(keys,labels,batch_size,data_dir):
    
    dataset = Dataset(keys,labels,data_dir)
  

    

    dataload = DataLoader(dataset, batch_size, \
    shuffle=True, num_workers = 0, collate_fn=collate_fn)
    del dataset
    torch.cuda.empty_cache()
    gc.collect()

    
    
    return dataload




def main():
      
         
       
    data_dir = "/content/drive/MyDrive/mutmodel/trainingsetf"

    dataroll = 1
    u = 0
    
        
    train_keys, labels =  dataloadernew()
    #X_train, X_test, y_train, y_test = train_test_split(trainkeys,trainlabels, train_size=0.7, shuffle=True)
    kfold = StratifiedKFold(n_splits=5, shuffle=True)
    cv_scores_wide = []
    accuracy = 0
    k = 0
    for trainkeys, testkeys in kfold.split(train_keys, labels):
        k = k+1
        i=0
        keys = []
        label = []
        while(i<len(trainkeys)):
            keys.append(train_keys[trainkeys[i]])
            label.append(labels[trainkeys[i]])      
            i= i+1
        batchsize =25
        train_dataloader = get_dataload(keys, labels,batchsize,data_dir)    
        
        
        
        j=0
        keys = []
        label = []
        while(j<len(testkeys)):
            keys.append(train_keys[testkeys[j]])
            label.append(labels[testkeys[j]])      
            j= j+1
            
              
 
        
        batchsizet =25
        test_dataloader = get_dataload(keys, labels,batchsizet,data_dir)
        
        
        print(len((train_dataloader)))
        print(len(test_dataloader))
        acc,bestweight = trainmodel(train_dataloader,test_dataloader)
        
        print("Accuracy (wide): %.2f" % acc)
        accuracy = accuracy+acc
        cv_scores_wide.append(acc)
    accuracy = accuracy/5
    print(cv_scores_wide)    
    print(f"final Accuracy : {accuracy:.4f}")
      
         
      
    



if __name__ == "__main__":
    main()



    
