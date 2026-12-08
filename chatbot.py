
#this is a predictive chatbot based on an intents json
#a way to learn how machine learning works

#pip install torch numpy nltk

#core python

import os
import json
import random

#external

import nltk # tokenization and lemmatization of words
import numpy as np

#torch 

import torch # training and the overal AI architecture
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from torch.utils.data import DataLoader, TensorDataset

#

#nltk.download('punkt_tab') # only needs to be run once if not installed

class chatbotModel(nn.Module):

    def __init__(self, input_size, output_size):

        super(chatbotModel, self).__init__()

        self.fc1 = nn.Linear(input_size, 128) #represents two layers, one layer of input_size number of neurons and another of 128 neurons
        self.fc2 = nn.Linear(128,64)
        self.fc3 = nn.Linear(64, output_size)

        self.relu = nn.ReLU() #activation function where if input is smaller than or equal to zero output is 0 and when it is bigger then input is equal to output

        self.droput = nn.Dropout(0.5)

    def forward(self, x):

        #where X is the input

        #feed X through first layer, apply relu and dropout
        #feed X through second layer, apply relu and dropout
        #feed X through third layer, apply SOFTMAX function instead and then dropout

        x = self.relu(self.fc1(x))
        x = self.droput(x)
        x = self.relu(self.fc2(x))
        x = self.droput(x)
        x = self.fc3(x)

        return x

class ChatbotAssistant: # the actual chatbot which makes use of the model

    def __init__(self, intents_path, function_mappings = None):

        self.model = None
        self.intents_path = intents_path

        self.documents = []
        self.vocabulary = []

        #lists above will be used to turn example sentences into numbers

        self.intents = []
        self.intents_responses = {}

        #lists above will be used choose from for outputs, used to assign probabilities

        self.function_mappings = function_mappings

        self.X = None 
        # type: Matrix
        self.y = None 
        # type: Vector

    #text preprocessing

    @staticmethod
    def tokenize_and_lemmatize(text):

        lemmatizer = nltk.WordNetLemmatizer()
        words = nltk.word_tokenize(text)# we take a sentence and reduce them into words 
        words = [lemmatizer.lemmatize(word.lower()) for word in words]#we then take the individual words and reduce them down to a "stem word"

        return words

    #@staticmethod
    #def bag_of_words(words, vocabulary):

        #return [1 if word in words else 0 for word in vocabulary] #going through all words that the ai knows and checking if the words are apart of the words collection

    def bag_of_words(self, words):
        return[1 if word in words else 0 for word in self.vocabulary]

    #bag_of_words(tokenize_and_lemmatize(sentence), self.vocabulary)

    #data parsing and prep

    def parse_intents(self):

        lemmatizer = nltk.WordNetLemmatizer()

        if os.path.exists(self.intents_path):
            with open(self.intents_path, 'r') as f:

                intents_data = json.load(f)

            for intent in intents_data['intents']:

                if intent['tag'] not in self.intents:

                    self.intents.append(intent['tag'])
                    self.intents_responses[intent['tag']] = intent['responses']

                for pattern in intent['patterns']:
                    pattern_words = self.tokenize_and_lemmatize(pattern)
                    self.vocabulary.extend(pattern_words)
                    self.documents.append( (pattern_words, intent['tag']) )

                self.vocabulary = sorted(set(self.vocabulary)) # set removes duplicates, sorted sorts the list


    def prepare_data(self):

        bags = []
        indices = []

        for document in self.documents:

            #self.documents.append, (patternwords, intent["tag"])

            words = document[0] #refers to pattern words
            bag = self.bag_of_words(words)

            intent_index = self.intents.index(document[1]) #refers tp intent["tag"]

            bags.append(bag)
            indices.append(intent_index)

        self.X = np.array(bags)
        self.y = np.array(indices)

    #training and saving

    def train_model(self, batch_size, lr, epochs):

        #batch_size how many instances processed in parallel
        #learning rate how quickly the model will move into the direction of "steepest descent"
        #epochs how many times we will see the same data

        X_tensor = torch.tensor(self.X, dtype=torch.float32)
        y_tensor = torch.tensor(self.y, dtype=torch.long)

        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        self.model = chatbotModel(self.X.shape[1], len(self.intents))

        #self.X.shape[1] dimension or size of an individual bag of words our input size

        #shape 0 is the amount of bag of words

        #len(self.intents) is our output size

        criterion = nn.CrossEntropyLoss() # loss function

        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        for epoch in range(epochs):
            running_loss = 0.0

            for batch_X, batch_y in loader:

                optimizer.zero_grad()
                outputs = self.model(batch_X)

                loss = criterion(outputs, batch_y) #how wrong are our outputs

                loss.backward() #backpropagate to get the gradient/error for the direction of improvement

                optimizer.step() # dependant on learning rate how much it will step in a direction, lr will be around 0.001

                running_loss += loss

            print(f"Epoch {epoch+1}: Loss: {running_loss/len(loader):.4f}")

    def save_model(self, model_path, dimensions_path):

        torch.save(self.model.state_dict(), model_path)

        with open(dimensions_path, "w") as f:

            json.dump({ 'input_size' : self.X.shape[1], 'output_size' : len(self.intents)}, f)

    def load_model(self, model_path, dimensions_path):

        with open(dimensions_path, "r") as f:

            dimensions = json.load(f)

        self.model = chatbotModel(dimensions['input_size'], dimensions['output_size'])
        self.model.load_state_dict(torch.load(model_path, weights_only=True))

    #implementation

    def process_message(self, input_message):

        words = self.tokenize_and_lemmatize(input_message)

        bag = self.bag_of_words(words)

        bag_tensor = torch.tensor([bag], dtype=torch.float32)

        self.model.eval()
        with torch.no_grad():

            predictions = self.model(bag_tensor)

        predicted_class_index = torch.argmax(predictions, dim=1).item()
        predicted_intent = self.intents[predicted_class_index]

        if self.function_mappings:
            if predicted_intent in self.function_mappings:
                self.function_mappings[predicted_intent]()

        if self.intents_responses[predicted_intent]:
            return random.choice(self.intents_responses[predicted_intent])
        else:
            return None
    

#

#demonstration one of chatbot tokenization and lemmatization

# chatbot = ChatbotAssistant('intents.json')
# print(chatbot.tokenize_and_lemmatize("Hello world how are you, I am programming in Python today"))

#['hello', 'world', 'how', 'are', 'you', ',', 'i', 'am', 'programming', 'in', 'python', 'today']

#demonstration two of chatbot tokenization and lemmatization

# chatbot = ChatbotAssistant('intents.json')
# print(chatbot.tokenize_and_lemmatize("run running runs ran"))

#['run', 'running', 'run', 'ran']

#reduces complexity

def get_stocks():

    stocks = ["APPL", "META", "NVDA", "GS", "MSFT"]

    print( random.sample(stocks, 3) )

#if __name__ == '__main__':

assistant = ChatbotAssistant('intents.json', function_mappings={"stocks":get_stocks})

print("Do you want to train a new model (y/n)? or enter /quit")
TrainFlag = input("> ")

if TrainFlag != "/quit":

    if TrainFlag.lower() == "y":

        #creates new model

        assistant.parse_intents()
        assistant.prepare_data()
        assistant.train_model(batch_size=8, lr=0.001, epochs=10000)

        assistant.save_model("chatbot_model.pth", 'dimensions.json')

    else:
        #loads model

        assistant.parse_intent()
        assistant.load_model('chatbot_model.pth', 'dimensions.json')

    while True:

        message = input("Enter your message: ")
        if message == '/quit':
            break

        print(assistant.process_message(message))