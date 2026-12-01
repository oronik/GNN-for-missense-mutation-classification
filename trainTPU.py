import torch
import torch.nn.functional as F
import torch.nn as nn
import torch.optim as optim
from models import *
import utils
from utils import *
import pickle
import gc
from dataprocess import getnextbatch
from datasource import *
from sklearn import metrics
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve
from sklearn.metrics import roc_auc_score
from sklearn.metrics import ( precision_score, recall_score,f1_score)


device =  torch.device('xla:0')
datadir =  "/content/drive/MyDrive/mutmodel/trainingset"
model = gnn()
model = utils.initialize_model(model, device)


def trainmodel(train_dataloader,test_dataloader):   
    
    
    loss_fn = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(),
                        lr=0.0001, weight_decay=0)
    num_epochs = 1
    best_acc = - np.inf   # init to negative infinity
    best_weights = None
    
    
    taccc =0
    min_valid_loss = np.inf
    
    
    
    for e in range(num_epochs):
        list1_test = []
        list2_test = []
        list1_train = []
        list2_train = []
        test_losses = []    
        train_losses = []
        st = time.time()
        model.train()
        
        for i_batch, sample in enumerate(train_dataloader):
            train_loss = 0.0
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
            del datam
            del loss
            del pred
            
            gc.collect()
            
        valid_loss = 0.0
        model.eval()     # Optional when not using Model Specific layer"""
        for i_batch, sample in enumerate(test_dataloader):
            H1, H2, A1, A2, P1, P2,tm,tw,adj_rw,adj_rm, label,key = sample
            label = torch.Tensor(label)
            
                
            datam = H1, H2, A1, A2, P1, P2,tm,tw,adj_rw,adj_rm
            
            pred = model.train_model(datam)
            del datam
            
            gc.collect()
            acc = (pred.round() == label).float().mean()                
              
            
            # Find the Loss
            loss = loss_fn(pred,label)
            # Calculate Loss
            valid_loss += loss.item()
            del loss
            del pred
 
        print(f'Epoch {e+1} \t\t Training Loss: {\
        train_loss / len(train_dataloader)} \t\t Validation Loss: {\
        valid_loss / len(test_dataloader)}')
                  
     
        if min_valid_loss > valid_loss:
            print(f'Validation Loss Decreased({min_valid_loss\
            }--->{valid_loss}) \t Saving The Model')
            min_valid_loss = valid_loss
            
            # Saving State Dict
            torch.save(model.state_dict(), 'saved_model.pth')
            
        

def score():
        """
        Scoring on the test set.
        """
        data_dir = "C:/Users/bukol/Desktop/mutation/Train/testingset"

        print("\n\nModel evaluation.\n")
        
        model.to(device)
        model.eval()
        prediction =[]
        labe =[]
        labeldir = './labelt.pkl'
        keydir = './keyt.pkl'             
              
        batch_size = 10
           
    
        with open (keydir, 'rb') as fp:
            test_keys = pickle.load(fp)
        with open (labeldir, 'rb') as fp:
            labels = pickle.load(fp)
                
        keys = test_keys[0:2] + test_keys[-3:-1]
        label = labels[0:2] + labels[-3:-1]
       
        test_dataloader = get_dataload(keys,label,batch_size,data_dir)
        with torch.no_grad():
               
        
            for i_batch, sample in enumerate(test_dataloader):
                #tacc =0
                H1, H2, A1, A2, P1, P2,tm,tw, adj_rw,adj_rm,label,key = sample
                label = torch.Tensor((label))
                label = label.to(device)
                datam = H1, H2, A1, A2, P1, P2,tm,tw,adj_rw,adj_rm
                print("i am passing data to model")
                pred = model.test_model(datam)
                print("i am done with model")
                acc = (pred.round() == label).float().mean()
                print(pred,label,acc)
                pred=pred.data.cpu().numpy()
                pred = pred.round()
                
                
                prediction.append(pred)
                label=label.data.cpu().numpy()
                labe.append(label)
                del datam
                gc.collect()
            

            # Convert the CPU tensor to a NumPy array
            print((prediction[0]))
            print((labe[0]))
            conf(labe[0],prediction[0])   



def conf(y_true, y_pred):
        
        #print(y_true[0].size())
        #print(y_pred[0].size())
   
        
        class_labels = ["Negative", "Positive"]
        confu= confusion_matrix(y_true, y_pred)
        
           
        cm_display = ConfusionMatrixDisplay(confusion_matrix = confu, display_labels = None)

        cm_display.plot()
        plt.show()


       
                

        
def get_dataload(keys,labels,batch_size,data_dir):
    
    dataset = Dataset(keys,labels,data_dir)
    print(len(labels))

    

    dataload = DataLoader(dataset, batch_size, \
    shuffle=True, num_workers = 0, collate_fn=collate_fn)
    del dataset
    gc.collect()

    
    
    return dataload




def main():
    print("we have started")
    print("this is before training allocations")
    print(torch.cuda.memory_allocated())
    print(torch.cuda.memory_reserved())      
         
    data_dir = "C:/Users/bukol/Desktop/mutation/Train/trainingset"
    dataroll = 3
    u = 0
    while(u<dataroll):
            
        trainkeys,validkeys,trainlabels,validlabels = getnextbatch(u)
        batchsize =10
        batchsizet =4
        train_dataloader = get_dataload(trainkeys,trainlabels,batchsize,data_dir)
        test_dataloader = get_dataload(validkeys,validlabels,batchsizet,data_dir)
       
        trainmodel(train_dataloader,test_dataloader)
        score()
        
            
         
        u= u+1
    



if __name__ == "__main__":
    main()



    
