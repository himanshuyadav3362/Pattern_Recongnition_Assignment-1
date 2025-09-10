import numpy as np
import collections
import random
import math
import matplotlib.pyplot as plt
class BayesClassifier:
    def __init__(self):
        # initialize the classifier with specific type as if we not call any classifier then autmatically naive bayes will be called.
      
        self.class_priors = {}
        self.class_means = {}
        self.class_covariance = {}
        self.epsilon = 1e-9
        self.avg_covariance = None
    
    def fit(self, X_train, y_train):
        X_train = np.array(X_train)
        self.classes =sorted(list(set(y_train)))#it will extract unique labels convert into list and then sort them
        
        # calculating class prior and mean
        total_samples = len(X_train)
        class_counts =collections.Counter(y_train) # it will tell how many samples belonging each class label eg.{'class1':23,'class2':43}
        #and will help in calculating class_priors
        for c in self.classes :
            self.class_priors[c] = class_counts[c]/float(total_samples)
            X_class =  X_train[np.where(np.array(y_train) == c)] # it will return a list of  samples of particular class say class1
            if X_class.size > 0 :
                self.class_means[c] = np.mean(X_class,axis =0)
                cov =np.cov(X_class.T)
                #Ensure all classes have covrarinace entry to prevent KeyErrors
                self.class_covariance[c] = cov+ np.identity(X_train.shape[1])
            else:
                #handle the case when they are no training samples for a particular class due to spliting
                self.class_means = np.zeros(X_train.shape[1])
                self.class_covariance[c] =np.identity(X_train.shape[1])
        
    def predict(self, X_test):
        predictions = []
        for sample in np.array(X_test):
            best_class = None
            max_posterior = -np.inf   
            for c in self.classes :
                log_prior = math.log(self.class_priors[c] + 1e-9)
                log_likelihood = self.multivariate_gaussian_pdf(sample, self.class_means[c],self.class_covariance[c])
                log_posterior = log_prior + log_likelihood
                
                if log_posterior > max_posterior:
                    max_posterior = log_posterior
                    best_class = c
            predictions.append(best_class)
        return np.array(predictions)
                
    def multivariate_gaussian_pdf(self,x , mean ,cov):
        n_features = len(x)
        try:
            cov_det = np.linalg.det(cov)
            if cov_det == 0:
                return -np.inf
            cov_inv = np.linalg.inv(cov)
            diff = x - mean
            exponent_terms =-0.5* np.dot(np.dot(diff.T,cov_inv),diff)
            normalized_terms =  normalization_term = -0.5 * (n_features * math.log(2 * math.pi) + math.log(cov_det))
            return normalization_term + exponent_terms
        except np.linalg.LinAlgError:
            # Handle cases where the matrix is singular and cannot be inverted
            return -np.inf
 
    def class_errors(self,X_test,y_test):
        class_errors =collections.defaultdict(int)#it will assign value 0 for the key not present in the dictionary and increment the value every time we access the same key by 1
        class_counts = collections.Counter(y_test)#it will count the no. of each classes  in the y_test
        predictions = self.predict(X_test)
        for pred , true in zip(predictions,y_test):
         if pred!= true:
          class_errors[true] +=1
        print("ClassWiseErrors and Accuracies")
        for c in self.classes:
            Error_in_class = class_errors[c]
            Total_in_Class = class_counts[c]
            if Total_in_Class > 0:
                Error_percentage =(Error_in_class/Total_in_Class)*100
                Accuracy_percentage = 100 - Error_percentage
            print(f"{c}")
            print(f"Number of misclassified points :{Error_in_class}")
            print(f"Error percentage :{Error_percentage:.8f}")
            print(f"Accuracy percentage :{Accuracy_percentage:.8f}")
    def scatter_plot(self,X_test,y_test):
    #get unique classes
         classes = np.unique(y_test)
         predictions =self.predict(X_test)
    # create the scatter_Plot
         plt.figure(figsize=(10,6))
         for cls in classes:
             # get data points from current  class
             X_cls = X_test[predictions == cls]
             plt.scatter(X_cls[:,0],X_cls[:,1],label = cls)
         plt.title('Scatter plot of Test data  after classification')
         plt.xlabel('feature1')
         plt.ylabel('feature2')
         plt.legend()
         plt.grid(True)
         plt.show()
                
if __name__ == '__main__' :
    def load_data(filepath , class_label):
        X = []
        y = []
        try:
            with open(filepath, 'r') as f :
                for line in f :
                    parts = line.strip().split()
                    if len(parts) ==2:
                        X.append ([float(parts[0]),float(parts[1])])
                        y.append(class_label)
            return X ,y
        except FileNotFoundError:
            print(f"Error : the file {filepath} was not found. ")
            return [], []
    print ("Loading data for linearseparable group1....")
    x1 ,y1 = (load_data('dataset/LS_Group01/Class1.txt','Class1'))
    x2 ,y2 =(load_data('dataset/LS_Group01/Class2.txt','Class2'))
    x3 ,y3 = (load_data('dataset/LS_Group01/Class3.txt','Class3'))
     
    X_combined = x1 + x2 + x3
    y_combined = y1 + y2 + y3
    if not X_combined:
        print("No training data is loaded....")
    else:
        combined_data =list(zip(X_combined,y_combined))
        random.shuffle(combined_data)
        
        split_index = int(0.75 *len(combined_data))
        train_data  = combined_data[:split_index]
        test_data = combined_data[split_index:]

        X_train =np.array([d[0] for d in train_data])
        y_train = np.array([d[1] for d in train_data])
        X_test = np.array([d[0] for d in test_data])
        y_test = np.array([d[1] for d in test_data])
print(f"Length of total samples : {len(combined_data)}")
print(f"Training set size : {len(X_train)} ({len(X_train)/len(combined_data):.0%})")
print(f"Testing set size : {len(X_test)} ({len(X_test)/len(combined_data):.0%})")
model =BayesClassifier()
model.fit(X_train,y_train)
model.class_errors(X_test,y_test)
model.scatter_plot(X_test,y_test)





        